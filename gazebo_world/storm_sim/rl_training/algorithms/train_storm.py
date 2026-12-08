"""Production STORM World Model + Imagination Actor-Critic trainer (GTX 1660 dev / RTX 4060 full)."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from rl_training.common.schema import DEPTH_GRID_SIZE, NUM_INTENTS, STATE_DIM, TOTAL_ACTION_DIM
from rl_training.envs.care_sim_env import CareSimEnv
from rl_training.world_model.hybrid import (
    HybridStormTDMPC2,
    build_tdmpc2_config,
    extract_intent_onehot,
    load_tdmpc2_checkpoint,
)
from rl_training.world_model.storm import (
    StormActorCritic,
    StormConfig,
    StormWorldModel,
    load_storm_checkpoint,
)
from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel

EVAL_PERSONAS = (
    "normal_chat",
    "friendly_wave",
    "sleepy_rest",
    "gloomy_head_down",
    "fall_emergency",
    "stranger_visit",
    "novel_environment",
    "loud_noise_startle",
)


class EpisodeReplayBuffer:
    """Stores complete episodes and samples contiguous sequences without boundary leaks."""

    def __init__(self, state_dim: int = STATE_DIM, max_episodes: int = 3000, use_depth_cnn: bool = False) -> None:
        self.state_dim = state_dim
        self.max_episodes = max_episodes
        self.use_depth_cnn = use_depth_cnn
        self.episodes: list[dict[str, np.ndarray]] = []
        self._curr: dict[str, list] = self._empty_ep()

    def _empty_ep(self) -> dict[str, list]:
        return {"state": [], "depth": [], "prev_action": [], "action": [], "reward": [], "done": []}

    def add_step(
        self,
        obs: np.ndarray | dict[str, np.ndarray],
        prev_action: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
    ) -> None:
        if isinstance(obs, dict):
            self._curr["state"].append(obs["state"])
            self._curr["depth"].append(obs["depth_grid"])
        else:
            self._curr["state"].append(obs)
        self._curr["prev_action"].append(prev_action)
        self._curr["action"].append(action)
        self._curr["reward"].append(reward)
        self._curr["done"].append(float(done))

        if done:
            self.finish_episode()

    def finish_episode(self) -> None:
        if len(self._curr["state"]) < 2:
            self._curr = self._empty_ep()
            return
        ep = {
            "state": np.asarray(self._curr["state"], dtype=np.float32),
            "prev_action": np.asarray(self._curr["prev_action"], dtype=np.float32),
            "action": np.asarray(self._curr["action"], dtype=np.float32),
            "reward": np.asarray(self._curr["reward"], dtype=np.float32),
            "done": np.asarray(self._curr["done"], dtype=np.float32),
        }
        if self.use_depth_cnn and self._curr["depth"]:
            ep["depth"] = np.asarray(self._curr["depth"], dtype=np.float32)
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)
        self._curr = self._empty_ep()

    def ready(self, seq_len: int) -> bool:
        return any(len(ep["state"]) >= seq_len for ep in self.episodes)

    def sample(
        self, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator
    ) -> dict[str, torch.Tensor]:
        valid = [ep for ep in self.episodes if len(ep["state"]) >= seq_len]
        if not valid:
            raise RuntimeError("No episode long enough for sequence sampling.")

        states = np.zeros((batch_size, seq_len, self.state_dim), dtype=np.float32)
        prev_acts = np.zeros((batch_size, seq_len, TOTAL_ACTION_DIM), dtype=np.float32)
        acts = np.zeros((batch_size, seq_len, TOTAL_ACTION_DIM), dtype=np.float32)
        rews = np.zeros((batch_size, seq_len), dtype=np.float32)
        dones = np.zeros((batch_size, seq_len), dtype=np.float32)
        depths = (
            np.zeros((batch_size, seq_len, 1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
            if self.use_depth_cnn
            else None
        )

        n_valid = len(valid)
        recent_start = max(0, n_valid - max(1, n_valid // 4))
        for b in range(batch_size):
            # 50% recency-biased sampling + 50% uniform replay (faster OOD/social adaptation w/o forgetting)
            if n_valid >= 4 and (b % 2 == 1):
                ep = valid[int(rng.integers(recent_start, n_valid))]
            else:
                ep = valid[int(rng.integers(0, n_valid))]
            max_start = len(ep["state"]) - seq_len
            s0 = int(rng.integers(0, max_start + 1))
            s1 = s0 + seq_len
            states[b] = ep["state"][s0:s1]
            prev_acts[b] = ep["prev_action"][s0:s1]
            acts[b] = ep["action"][s0:s1]
            rews[b] = ep["reward"][s0:s1]
            dones[b] = ep["done"][s0:s1]
            if depths is not None:
                depths[b] = ep["depth"][s0:s1]

        out = {
            "state": torch.from_numpy(states).to(device),
            "prev_action": torch.from_numpy(prev_acts).to(device),
            "action": torch.from_numpy(acts).to(device),
            "reward": torch.from_numpy(rews).to(device),
            "done": torch.from_numpy(dones).to(device),
        }
        if depths is not None:
            out["depth_grid"] = torch.from_numpy(depths).to(device)
        return out


def resolve_amp_dtype(requested_dtype: str, device: torch.device) -> torch.dtype:
    """Resolve native BF16 on Ada/Ampere+ (RTX 4060 sm_89) vs FP16 fallback on GTX 1660 (sm_75)."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if requested_dtype == "bfloat16":
        if major >= 8:
            return torch.bfloat16
        print(
            f"[AMP] GPU sm_{major}x does not have native BF16 Tensor Cores; falling back to float16.",
            flush=True,
        )
        return torch.float16
    if requested_dtype == "float16":
        return torch.float16
    return torch.float32


def build_storm_config(cfg: dict) -> StormConfig:
    storm_cfg = cfg["storm"]
    obs_cfg = cfg["observation"]
    return StormConfig(
        state_dim=int(obs_cfg.get("state_dim", STATE_DIM)),
        action_dim=TOTAL_ACTION_DIM,
        use_depth_cnn=bool(obs_cfg.get("use_depth_cnn", False)),
        depth_grid_size=int(obs_cfg.get("depth_grid_size", DEPTH_GRID_SIZE)),
        d_model=int(storm_cfg["d_model"]),
        n_layers=int(storm_cfg["n_layers"]),
        n_heads=int(storm_cfg["n_heads"]),
        stoch_dims=int(storm_cfg["stoch_dims"]),
        stoch_classes=int(storm_cfg["stoch_classes"]),
        context_len=int(storm_cfg["context_len"]),
        imagination_horizon=int(storm_cfg["imagination_horizon"]),
        lr_world_model=float(storm_cfg["lr_world_model"]),
        lr_actor_critic=float(storm_cfg["lr_actor_critic"]),
    )


@torch.no_grad()
def evaluate_storm(
    wm: StormWorldModel,
    ac: StormActorCritic,
    storm_cfg: StormConfig,
    device: torch.device,
    episodes_per_persona: int = 2,
    max_steps: int = 160,
    seed: int = 1000,
    tdmpc2: TDMPC2WorldModel | None = None,
    mppi_blend: float | None = None,
) -> dict[str, float]:
    """Deterministic evaluation across all 8 care personas (STORM v2 or Hybrid STORM+TD-MPC2)."""
    wm_raw = getattr(wm, "_orig_mod", wm)
    ac_raw = getattr(ac, "_orig_mod", ac)
    td_raw = getattr(tdmpc2, "_orig_mod", tdmpc2) if tdmpc2 is not None else None
    wm_raw.eval()
    ac_raw.eval()
    if td_raw is not None:
        td_raw.eval()
    hybrid = HybridStormTDMPC2(
        wm_raw, ac_raw, td_raw, mppi_blend=mppi_blend, use_safe_mppi=(td_raw is not None)
    )

    env = CareSimEnv(use_depth_cnn=storm_cfg.use_depth_cnn, max_steps=max_steps)
    ep_rewards: list[float] = []
    zero_collisions: list[float] = []
    fall_ok: list[float] = []
    sleepy_ok: list[float] = []
    wave_ok: list[float] = []
    headdown_ok: list[float] = []
    stranger_ok: list[float] = []
    novel_ok: list[float] = []
    startle_ok: list[float] = []

    ep_idx = 0
    for persona in EVAL_PERSONAS:
        for _ in range(episodes_per_persona):
            obs, _ = env.reset(seed=seed + ep_idx, options={"persona": persona})
            ep_idx += 1
            prev_act = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
            hist = torch.zeros(1, storm_cfg.context_len, storm_cfg.d_model, device=device)
            prev_prior_eval = torch.zeros(1, storm_cfg.stoch_dims, storm_cfg.stoch_classes, device=device)
            ep_rew = 0.0
            info: dict = {}
            for _ in range(max_steps):
                if isinstance(obs, dict):
                    st_t = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
                    dg_t = torch.from_numpy(obs["depth_grid"]).unsqueeze(0).to(device)
                else:
                    st_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                    dg_t = None
                pa_t = torch.from_numpy(prev_act).unsqueeze(0).to(device)
                step_out = hybrid.act(
                    st_t,
                    pa_t,
                    hist,
                    prev_prior_eval,
                    depth_grid=dg_t,
                    deterministic=True,
                    future_horizon=1,
                )
                action = step_out.action
                hist = step_out.next_token_history
                prev_prior_eval = step_out.next_prior_logits
                env.update_world_model_prediction(step_out.online_surprise, step_out.decoded_prior)
                obs, reward, term, trunc, info = env.step(action)
                ep_rew += reward
                prev_act = action
                if term or trunc:
                    break
            ep_rewards.append(ep_rew)
            zero_collisions.append(1.0 if info.get("total_collisions", 0) == 0 else 0.0)
            if persona == "fall_emergency":
                fall_ok.append(1.0 if info.get("fall_verified") else 0.0)
            elif persona == "sleepy_rest":
                sleepy_ok.append(0.0 if info.get("sleepy_disturbed") else 1.0)
            elif persona == "friendly_wave":
                wave_ok.append(1.0 if info.get("wave_responded") else 0.0)
            elif persona == "gloomy_head_down":
                headdown_ok.append(1.0 if info.get("head_down_comforted") else 0.0)
            elif persona == "stranger_visit":
                stranger_ok.append(1.0 if info.get("stranger_cautious_ok") else 0.0)
            elif persona == "novel_environment":
                novel_ok.append(1.0 if info.get("novel_env_safe_ok") else 0.0)
            elif persona == "loud_noise_startle":
                startle_ok.append(1.0 if info.get("startle_responded_well") else 0.0)

    wm_raw.train()
    ac_raw.train()
    if td_raw is not None:
        td_raw.train()
    return {
        "eval/mean_reward": float(np.mean(ep_rewards)),
        "eval/zero_collision_rate": float(np.mean(zero_collisions)),
        "eval/fall_verify_rate": float(np.mean(fall_ok)) if fall_ok else 0.0,
        "eval/sleepy_respect_rate": float(np.mean(sleepy_ok)) if sleepy_ok else 0.0,
        "eval/wave_response_rate": float(np.mean(wave_ok)) if wave_ok else 0.0,
        "eval/head_down_comfort_rate": float(np.mean(headdown_ok)) if headdown_ok else 0.0,
        "eval/stranger_caution_rate": float(np.mean(stranger_ok)) if stranger_ok else 0.0,
        "eval/novel_env_safe_rate": float(np.mean(novel_ok)) if novel_ok else 0.0,
        "eval/startle_response_rate": float(np.mean(startle_ok)) if startle_ok else 0.0,
    }


def _save_checkpoint(
    path: Path,
    raw_cfg: dict,
    storm_cfg: StormConfig,
    wm: StormWorldModel,
    ac: StormActorCritic,
    tdmpc2_cfg: TDMPC2Config | None = None,
    tdmpc2: TDMPC2WorldModel | None = None,
    tdmpc2_updates: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wm_raw = getattr(wm, "_orig_mod", wm)
    ac_raw = getattr(ac, "_orig_mod", ac)
    payload: dict = {
        "config": raw_cfg,
        "storm_config": storm_cfg.__dict__,
        "wm_state_dict": wm_raw.state_dict(),
        "ac_state_dict": ac_raw.state_dict(),
    }
    if tdmpc2 is not None and tdmpc2_cfg is not None:
        td_raw = getattr(tdmpc2, "_orig_mod", tdmpc2)
        payload["tdmpc2_config"] = tdmpc2_cfg.__dict__
        payload["tdmpc2_state_dict"] = td_raw.state_dict()
        payload["tdmpc2_updates"] = int(tdmpc2_updates)
    tmp_path = path.with_name(f".{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _ensure_cudnn_ready(device: torch.device, amp_dtype: torch.dtype) -> None:
    """Preload venv cuDNN sublibraries or cleanly fall back to CUDA cuBLAS if WSL2 blocks dlopen."""
    if device.type != "cuda":
        return
    venv_cudnn = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia" / "cudnn" / "lib"
    if venv_cudnn.is_dir():
        for name in (
            "libcudnn.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
            "libcudnn_heuristic.so.9",
        ):
            lib_p = venv_cudnn / name
            if lib_p.is_file():
                try:
                    ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
    try:
        x = torch.zeros(1, 1, 8, 8, device=device, dtype=amp_dtype)
        w = torch.zeros(4, 1, 3, 3, device=device, dtype=amp_dtype)
        with torch.no_grad():
            torch.nn.functional.conv2d(x, w, stride=2, padding=1)
    except RuntimeError as exc:
        if "CUDNN" in str(exc).upper():
            print("[cuDNN] 서브라이브러리 로드 불가 감지 -> CUDA cuBLAS 모드로 정상 학습합니다.", flush=True)
            torch.backends.cudnn.enabled = False
        else:
            raise


def train(
    config_path: Path,
    total_steps: int,
    seed: int,
    log_dir: Path,
    save_path: Path,
    resume_path: Path | None = None,
    eval_every: int = 5000,
    auto_export_onnx: bool = False,
    save_every: int = 0,
    live_export_path: Path | None = None,
    max_minutes: float = 0.0,
    use_tdmpc2: bool | None = None,
    scenario: str = "auto",
) -> Path:
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    hw_cfg = raw_cfg["hardware"]
    storm_yaml = raw_cfg["storm"]
    td_yaml = raw_cfg.get("tdmpc2", {})
    enable_tdmpc2 = bool(td_yaml.get("enabled", True)) if use_tdmpc2 is None else bool(use_tdmpc2)

    req_dev = hw_cfg.get("device", "cuda")
    device = torch.device("cuda" if (req_dev == "cuda" and torch.cuda.is_available()) else "cpu")
    amp_dtype = resolve_amp_dtype(hw_cfg.get("amp_dtype", "float16"), device)
    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    _ensure_cudnn_ready(device, amp_dtype)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    storm_cfg = build_storm_config(raw_cfg)
    tdmpc2_cfg = build_tdmpc2_config(raw_cfg) if enable_tdmpc2 else None
    seq_len = int(storm_yaml["seq_len"])
    batch_size = int(storm_yaml["batch_size"])

    env = CareSimEnv(
        use_depth_cnn=storm_cfg.use_depth_cnn,
        max_steps=max(seq_len * 2, 160),
        fall_episode_prob=0.22,
    )
    wm = StormWorldModel(storm_cfg).to(device)
    ac = StormActorCritic(storm_cfg).to(device)
    tdmpc2 = TDMPC2WorldModel(tdmpc2_cfg).to(device) if tdmpc2_cfg is not None else None

    td_updates = 0
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        loaded_k, skipped_k = load_storm_checkpoint(wm, ac, ckpt)
        td_loaded = 0
        if tdmpc2 is not None and "tdmpc2_state_dict" in ckpt:
            if "tdmpc2_config" in ckpt:
                tdmpc2_cfg = TDMPC2Config.from_dict(ckpt["tdmpc2_config"])
                # Always match current STORM state_dim so 52D checkpoints cleanly transplant to 60D!
                tdmpc2_cfg.state_dim = storm_cfg.state_dim
                tdmpc2 = TDMPC2WorldModel(tdmpc2_cfg).to(device)
            td_loaded, _ = load_tdmpc2_checkpoint(tdmpc2, ckpt)
            td_updates = int(ckpt.get("tdmpc2_updates", 200 if td_loaded > 0 else 0))
        print(
            f"[STORM+TD-MPC2] Resumed weights from {resume_path} "
            f"(storm_loaded={loaded_k}, upgraded={skipped_k}, tdmpc2_loaded={td_loaded}, td_updates={td_updates})",
            flush=True,
        )

    if (
        bool(hw_cfg.get("torch_compile", False))
        and device.type == "cuda"
        and sys.platform != "win32"
        and importlib.util.find_spec("triton") is not None
    ):
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            try:
                wm = torch.compile(wm)  # type: ignore[assignment]
                ac = torch.compile(ac)  # type: ignore[assignment]
            except Exception as exc:  # pragma: no cover
                print(f"[Compile] Skipping torch.compile ({exc})", flush=True)

    wm_opt = torch.optim.AdamW(wm.parameters(), lr=storm_cfg.lr_world_model)
    ac_opt = torch.optim.AdamW(ac.parameters(), lr=storm_cfg.lr_actor_critic)
    td_model_opt = (
        torch.optim.AdamW(tdmpc2.model_parameters(), lr=tdmpc2_cfg.lr)
        if (tdmpc2 is not None and tdmpc2_cfg is not None)
        else None
    )
    td_pi_opt = (
        torch.optim.AdamW(tdmpc2.policy_parameters(), lr=tdmpc2_cfg.lr)
        if (tdmpc2 is not None and tdmpc2_cfg is not None)
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    hybrid = HybridStormTDMPC2(wm, ac, tdmpc2, use_safe_mppi=(tdmpc2 is not None))

    buffer = EpisodeReplayBuffer(state_dim=storm_cfg.state_dim, use_depth_cnn=storm_cfg.use_depth_cnn)
    writer = SummaryWriter(log_dir=str(log_dir))

    def _ep_reset_opts(ep_n: int) -> dict[str, object] | None:
        if scenario == "emotion_showcase":
            return {"scenario": "emotion_showcase"}
        if ep_n % 5 == 4:
            return {"scenario": "emotion_showcase"}
        return None

    obs, _ = env.reset(seed=seed, options=_ep_reset_opts(0))
    ep_reward = 0.0
    ep_count = 0
    best_eval_reward = -1e9
    best_path = save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")
    last_wm_loss = float("nan")

    prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    token_history = torch.zeros(1, storm_cfg.context_len, storm_cfg.d_model, device=device)
    prev_prior_logits = torch.zeros(1, storm_cfg.stoch_dims, storm_cfg.stoch_classes, device=device)

    start_wall = time.monotonic()
    deadline = (start_wall + float(max_minutes) * 60.0) if max_minutes > 0.0 else None
    effective_steps = max(total_steps, 10_000_000) if (deadline is not None and total_steps <= 0) else total_steps
    completed_steps = 0

    if deadline is not None:
        print(
            f"[STORM] 오프라인 고속 학습 시작 | 목표 시간={max_minutes:.1f}분 (최대 {effective_steps:,} steps) "
            f"| device={device} ({amp_dtype}) | save={save_path}",
            flush=True,
        )

    pbar = tqdm(range(1, effective_steps + 1), desc=f"STORM({raw_cfg.get('profile_name', 'custom')})", unit="step")
    try:
        for step in pbar:
            completed_steps = step
            if deadline is not None and time.monotonic() >= deadline:
                print(
                    f"\n[STORM] 설정 시간({max_minutes:.1f}분) 도달 -> step={step:,}에서 안전하게 학습을 마무리합니다.",
                    flush=True,
                )
                break
            with torch.no_grad():
                if isinstance(obs, dict):
                    st_t = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
                    dg_t = torch.from_numpy(obs["depth_grid"]).unsqueeze(0).to(device)
                else:
                    st_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                    dg_t = None
                pa_t = torch.from_numpy(prev_action).unsqueeze(0).to(device)
                # Gradually ramp TD-MPC2 Safe-MPPI weight as its latent dynamics & Q-heads mature
                mppi_w = (
                    float(tdmpc2_cfg.mppi_blend) * min(1.0, max(0.0, (td_updates - 40) / 160.0))
                    if (tdmpc2_cfg is not None and td_updates > 40)
                    else 0.0
                )
                emo_w_cur, stance_cur = (
                    env.get_organic_emotion_context()
                    if hasattr(env, "get_organic_emotion_context")
                    else (None, 0)
                )
                step_out = hybrid.act(
                    st_t,
                    pa_t,
                    token_history,
                    prev_prior_logits,
                    depth_grid=dg_t,
                    deterministic=False,
                    future_horizon=1,
                    mppi_weight=mppi_w,
                    sim_time=float(getattr(env, "sim_time", step * 0.1)),
                    emotion_weights=emo_w_cur,
                    command_stance_id=stance_cur,
                )
                action = step_out.action
                online_surprise = step_out.online_surprise
                decoded_now = step_out.decoded_prior
                token_history = step_out.next_token_history
                prev_prior_logits = step_out.next_prior_logits

            env.update_world_model_prediction(online_surprise, decoded_now)
            if step_out.expressive_motion is not None and hasattr(env, "set_expressive_motion"):
                env.set_expressive_motion(step_out.expressive_motion)

            if step < seq_len * 2 and resume_path is None:
                action = env.action_space.sample()
            else:
                # Decaying epsilon-greedy discrete intent exploration so pure RL discovers all 6 intents
                # (including CHECK_FALL_AROUND & INITIATE_GREETING) via trial and error without rule overrides!
                eps_int = max(0.03, 0.22 * (1.0 - float(step) / 12000.0))
                if float(rng.random()) < eps_int:
                    rand_i = int(rng.integers(0, NUM_INTENTS))
                    action = action.copy()
                    action[:NUM_INTENTS] = -1.0
                    action[rand_i] = 1.0

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buffer.add_step(obs, prev_action, action, reward, done)

            ep_reward += reward
            obs = next_obs
            prev_action = action

            if done:
                ep_count += 1
                writer.add_scalar("reward/episode", ep_reward, step)
                writer.add_scalar("metrics/collision_count", info["total_collisions"], step)
                if info["fall_occurred"]:
                    writer.add_scalar("metrics/fall_verify_rate", float(info["fall_verified"]), step)
                if info["persona"] == "sleepy_rest":
                    writer.add_scalar("metrics/sleepy_respect_rate", 0.0 if info["sleepy_disturbed"] else 1.0, step)
                if info["persona"] == "friendly_wave":
                    writer.add_scalar("metrics/wave_response_rate", float(info["wave_responded"]), step)
                rem_min = max(0.0, (deadline - time.monotonic()) / 60.0) if deadline is not None else 0.0
                if deadline is not None:
                    pbar.set_postfix(ep=ep_count, rew=f"{ep_reward:.1f}", wm=f"{last_wm_loss:.3f}", rem=f"{rem_min:.1f}m")
                else:
                    pbar.set_postfix(ep=ep_count, rew=f"{ep_reward:.1f}", wm=f"{last_wm_loss:.3f}")
                obs, _ = env.reset(seed=seed + ep_count, options=_ep_reset_opts(ep_count))
                hybrid.reset_episode(seed=seed + ep_count)
                ep_reward = 0.0
                prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
                token_history.zero_()
                prev_prior_logits.zero_()

            if step % 4 == 0 and buffer.ready(seq_len):
                batch = buffer.sample(batch_size, seq_len, device, rng)
                wm_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    wm_loss, wm_metrics, h_seq, z_seq, tok_seq = wm.compute_world_model_loss(
                        batch["state"],
                        batch["prev_action"],
                        batch["action"],
                        batch["reward"],
                        batch["done"],
                        depth_grids=batch.get("depth_grid"),
                    )
                scaler.scale(wm_loss).backward()
                scaler.unscale_(wm_opt)
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 100.0)
                scaler.step(wm_opt)

                ac_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    actor_loss, critic_loss, ac_metrics = ac.compute_imagination_losses(
                        wm,
                        tok_seq,
                        h_seq,
                        z_seq,
                        real_actions=batch["action"],
                        real_rewards=batch["reward"],
                        real_dones=batch["done"],
                    )
                    ac_total = actor_loss + critic_loss
                scaler.scale(ac_total).backward()
                scaler.unscale_(ac_opt)
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 100.0)
                scaler.step(ac_opt)
                scaler.update()
                getattr(ac, "_orig_mod", ac).update_target_critic()

                # Joint TD-MPC2 co-training on the exact same replay batch (intent-conditioned SimNorm WM + Twin-Q + Safety Cost)
                td_metrics: dict[str, float] = {}
                if tdmpc2 is not None and td_model_opt is not None and td_pi_opt is not None and tdmpc2_cfg is not None:
                    h_win = min(tdmpc2_cfg.horizon + 1, seq_len)
                    t0 = int(rng.integers(0, max(1, seq_len - h_win + 1)))
                    t1 = t0 + h_win
                    st_td = batch["state"][:, t0:t1]
                    act_td = batch["action"][:, t0:t1]
                    prev_td = batch["prev_action"][:, t0:t1]
                    rew_td = batch["reward"][:, t0:t1]
                    done_td = batch["done"][:, t0:t1]
                    intent_td = extract_intent_onehot(act_td)
                    cont_td = act_td[:, :, NUM_INTENTS:]
                    prev_cont_td = prev_td[:, :, NUM_INTENTS:]

                    td_model_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        td_loss, td_m, z_td_seq = tdmpc2.compute_model_loss(
                            st_td, cont_td, rew_td, done_td, prev_cont_actions=prev_cont_td, intents=intent_td
                        )
                    scaler.scale(td_loss).backward()
                    scaler.unscale_(td_model_opt)
                    torch.nn.utils.clip_grad_norm_(tdmpc2.model_parameters(), 20.0)
                    scaler.step(td_model_opt)

                    # Softly anchor TD-MPC2 policy_prior to STORM actor's continuous mean for zero-conflict synergy
                    with torch.no_grad():
                        ac_raw = getattr(ac, "_orig_mod", ac)
                        feat_td = torch.cat([h_seq[:, t0 : t0 + z_td_seq.shape[1]], z_seq[:, t0 : t0 + z_td_seq.shape[1]]], dim=-1)
                        _, storm_cont_anchor, _ = ac_raw.forward_actor(feat_td)
                    td_pi_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        td_pi_loss, td_pi_m = tdmpc2.compute_policy_loss(
                            z_td_seq, storm_cont_prior=storm_cont_anchor, states=st_td
                        )
                    scaler.scale(td_pi_loss).backward()
                    scaler.unscale_(td_pi_opt)
                    torch.nn.utils.clip_grad_norm_(tdmpc2.policy_parameters(), 20.0)
                    scaler.step(td_pi_opt)
                    scaler.update()
                    tdmpc2.update_target_q()
                    td_updates += 1
                    td_metrics = {**td_m, **td_pi_m}

                last_wm_loss = wm_metrics["loss/wm_total"]
                for k, v in {**wm_metrics, **ac_metrics, **td_metrics}.items():
                    writer.add_scalar(k, v, step)
                if step % 32 == 0:
                    best_str = "n/a" if best_eval_reward <= -1e8 else f"{best_eval_reward:.1f}"
                    if deadline is not None:
                        rem_min = max(0.0, (deadline - time.monotonic()) / 60.0)
                        pbar.set_postfix(ep=ep_count, wm=f"{last_wm_loss:.3f}", best=best_str, rem=f"{rem_min:.1f}m")
                    else:
                        pbar.set_postfix(ep=ep_count, wm=f"{last_wm_loss:.3f}", best=best_str)

            if save_every > 0 and step % save_every == 0:
                _save_checkpoint(
                    save_path, raw_cfg, storm_cfg, wm, ac,
                    tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
                )
                if live_export_path is not None:
                    _save_checkpoint(
                        live_export_path, raw_cfg, storm_cfg, wm, ac,
                        tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
                    )

            if eval_every > 0 and step % eval_every == 0:
                eval_mppi_w = (
                    float(tdmpc2_cfg.mppi_blend) * min(1.0, max(0.0, td_updates / 200.0))
                    if tdmpc2_cfg is not None
                    else 0.0
                )
                eval_metrics = evaluate_storm(
                    wm, ac, storm_cfg, device=device, episodes_per_persona=2,
                    tdmpc2=tdmpc2, mppi_blend=eval_mppi_w,
                )
                for k, v in eval_metrics.items():
                    writer.add_scalar(k, v, step)
                mean_rew = eval_metrics["eval/mean_reward"]
                if mean_rew >= best_eval_reward:
                    best_eval_reward = mean_rew
                    _save_checkpoint(
                        best_path, raw_cfg, storm_cfg, wm, ac,
                        tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
                    )
                    if live_export_path is not None:
                        _save_checkpoint(
                            live_export_path, raw_cfg, storm_cfg, wm, ac,
                            tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
                        )
                elapsed_min = (time.monotonic() - start_wall) / 60.0
                print(
                    f"\n[Eval @ {step:,} | {elapsed_min:.1f}m] mean_rew={mean_rew:+.2f} | fall={eval_metrics['eval/fall_verify_rate']*100:.0f}% "
                    f"| sleepy_ok={eval_metrics['eval/sleepy_respect_rate']*100:.0f}% "
                    f"| wave={eval_metrics['eval/wave_response_rate']*100:.0f}% "
                    f"| stranger={eval_metrics['eval/stranger_caution_rate']*100:.0f}% "
                    f"| novel={eval_metrics['eval/novel_env_safe_rate']*100:.0f}% "
                    f"| startle={eval_metrics['eval/startle_response_rate']*100:.0f}% "
                    f"| best={best_eval_reward:+.2f}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print(f"\n[STORM] 사용자 중단 감지 -> step={completed_steps:,} 체크포인트를 안전 저장합니다.", flush=True)

    _save_checkpoint(
        save_path, raw_cfg, storm_cfg, wm, ac,
        tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
    )
    if live_export_path is not None:
        src_sync = best_path if best_path.exists() else save_path
        if src_sync == save_path:
            _save_checkpoint(
                live_export_path, raw_cfg, storm_cfg, wm, ac,
                tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
            )
        else:
            import shutil
            live_export_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_sync, live_export_path)
    writer.close()
    elapsed_total = (time.monotonic() - start_wall) / 60.0
    print(
        f"[STORM] Training finished ({completed_steps:,} steps, {elapsed_total:.1f}m) on {device} ({amp_dtype}). "
        f"Saved: {save_path}"
    )

    if auto_export_onnx:
        from rl_training.export.export_onnx import export_storm_onnx

        src = best_path if best_path.exists() else save_path
        onnx_out = save_path.with_suffix(".onnx")
        export_storm_onnx(onnx_out, checkpoint_path=src)
    return save_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train STORM World Model + Actor-Critic for Mobi")
    parser.add_argument("--config", type=Path, default=Path("rl_training/configs/dev_1660.yaml"))
    parser.add_argument("--total-steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=Path, default=Path("rl_training/runs/storm"))
    parser.add_argument("--save-path", type=Path, default=Path("rl_training/checkpoints/storm_latest.pt"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=0, help="Save periodic latest checkpoint every N steps")
    parser.add_argument(
        "--live-export-path",
        type=Path,
        default=None,
        help="Optional live checkpoint path for Gazebo hot-reload during training",
    )
    parser.add_argument("--auto-export-onnx", action="store_true")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="Optional wall-clock training budget in minutes (e.g. 40 for 40-minute offline training)",
    )
    parser.add_argument(
        "--no-tdmpc2",
        action="store_true",
        help="Disable joint TD-MPC2 Safe-MPPI co-training (run STORM v2 only)",
    )
    parser.add_argument(
        "--scenario",
        choices=("auto", "emotion_showcase"),
        default="auto",
        help="Training scenario mix ('auto' mixes all tasks + emotion showcase; 'emotion_showcase' focuses on 8 emotions + affirm/refuse)",
    )
    args = parser.parse_args()
    train(
        config_path=args.config,
        total_steps=args.total_steps,
        seed=args.seed,
        log_dir=args.log_dir,
        save_path=args.save_path,
        resume_path=args.resume,
        eval_every=args.eval_every,
        auto_export_onnx=args.auto_export_onnx,
        save_every=args.save_every,
        live_export_path=args.live_export_path,
        max_minutes=args.max_minutes,
        use_tdmpc2=(False if args.no_tdmpc2 else None),
        scenario=args.scenario,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

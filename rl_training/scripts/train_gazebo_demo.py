"""Live 3D Gazebo Harmonic STORM World Model + Imagination Actor-Critic training script.

Supports `train_4060.yaml` (RTX 4060 8GB, BF16, 52D + 64x64 Depth CNN) directly in 3D Gazebo:
  - `--world-profile plan_home`        : Expanded 15m x 15m house + TurtleBot3 Waffle + doorway A* detour
  - `--world-profile mobi_living_room` : 6m x 6m Mobi living room
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from rl_training.algorithms.train_storm import (
    EpisodeReplayBuffer,
    build_storm_config,
    resolve_amp_dtype,
)
from rl_training.common.schema import NUM_INTENTS, STATE_DIM, TOTAL_ACTION_DIM
from rl_training.envs.gazebo_care_env import GazeboCareEnv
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


def _ensure_cudnn_ready(device: torch.device, amp_dtype: torch.dtype) -> None:
    """Preload venv cuDNN 9 sublibraries and fall back cleanly to CUDA cuBLAS conv2d if needed."""
    if device.type != "cuda":
        return
    # Preload cuDNN 9 sublibraries from the active venv so ROS 2 LD_LIBRARY_PATH cannot break dlopen
    site_pkgs = Path(torch.__file__).resolve().parents[1]
    cudnn_dir = site_pkgs / "nvidia" / "cudnn" / "lib"
    if cudnn_dir.is_dir():
        for name in (
            "libcudnn.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
            "libcudnn_heuristic.so.9",
            "libcudnn_adv.so.9",
        ):
            lib_path = cudnn_dir / name
            if lib_path.is_file():
                try:
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    # Quick 1ms conv2d check in float32 & amp_dtype; auto-disable cuDNN if WSL2/Gazebo blocks it
    try:
        x = torch.zeros(2, 1, 64, 64, device=device)
        w = torch.zeros(16, 1, 4, 4, device=device)
        torch.nn.functional.conv2d(x, w, stride=2, padding=1)
        if amp_dtype in (torch.float16, torch.bfloat16):
            torch.nn.functional.conv2d(x.to(amp_dtype), w.to(amp_dtype), stride=2, padding=1)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        if "cudnn" in str(exc).lower():
            print(
                "[cuDNN] 서브라이브러리 로드 불가 감지 -> torch.backends.cudnn.enabled=False "
                "(RTX 4060 CUDA cuBLAS 모드로 정상 실행)",
                flush=True,
            )
            torch.backends.cudnn.enabled = False
        else:
            raise


def _atomic_save_checkpoint(
    path: Path,
    raw_cfg: dict,
    storm_cfg: StormConfig,
    wm: StormWorldModel,
    ac: StormActorCritic,
    step: int = 0,
    tdmpc2_cfg: TDMPC2Config | None = None,
    tdmpc2: TDMPC2WorldModel | None = None,
    tdmpc2_updates: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    payload: dict = {
        "step": step,
        "config": raw_cfg,
        "storm_config": storm_cfg.__dict__,
        "wm_state_dict": wm.state_dict(),
        "ac_state_dict": ac.state_dict(),
    }
    if tdmpc2 is not None and tdmpc2_cfg is not None:
        payload["tdmpc2_config"] = tdmpc2_cfg.__dict__
        payload["tdmpc2_state_dict"] = tdmpc2.state_dict()
        payload["tdmpc2_updates"] = int(tdmpc2_updates)
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def run_gazebo_storm_training(
    config_path: Path,
    backend: str = "ros2",
    world_profile: str = "mobi_living_room",
    world_file: Path | None = None,
    total_steps: int = 1000,
    episode_steps: int = 100,
    seed: int = 42,
    resume_path: Path | None = None,
    log_dir: Path = Path("runs/storm_gazebo"),
    save_path: Path = Path("checkpoints/storm_gazebo.pt"),
    live_export_path: Path | None = None,
    save_every: int = 200,
    print_every: int = 10,
    sim_speed: float = 2.0,
    eval_only: bool = False,
    scenario: str = "auto",
    use_tdmpc2: bool | None = None,
    device_override: str | None = None,
) -> Path:
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    hw_cfg = raw_cfg["hardware"]
    storm_yaml = raw_cfg["storm"]
    td_yaml = raw_cfg.get("tdmpc2", {})
    enable_tdmpc2 = bool(td_yaml.get("enabled", True)) if use_tdmpc2 is None else bool(use_tdmpc2)

    if device_override in ("cpu", "cuda"):
        dev_name = "cuda" if (device_override == "cuda" and torch.cuda.is_available()) else "cpu"
    else:
        dev_name = "cuda" if (hw_cfg.get("device", "cuda") == "cuda" and torch.cuda.is_available()) else "cpu"
    device = torch.device(dev_name)
    amp_dtype = resolve_amp_dtype(hw_cfg.get("amp_dtype", "float16"), device)
    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    _ensure_cudnn_ready(device, amp_dtype)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Honor use_depth_cnn from config (e.g. train_4060.yaml uses 52D + 64x64 Depth CNN!)
    storm_cfg = build_storm_config(raw_cfg)
    tdmpc2_cfg = build_tdmpc2_config(raw_cfg) if enable_tdmpc2 else None
    seq_len = min(int(storm_yaml["seq_len"]), max(8, episode_steps // 2))
    batch_size = int(storm_yaml["batch_size"])

    wm = StormWorldModel(storm_cfg).to(device)
    ac = StormActorCritic(storm_cfg).to(device)
    tdmpc2 = TDMPC2WorldModel(tdmpc2_cfg).to(device) if tdmpc2_cfg is not None else None
    td_ready = False
    td_updates = 0
    resume_mtime: float = -1.0
    if resume_path is not None and resume_path.exists():
        resume_mtime = float(resume_path.stat().st_mtime)
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        ckpt_cfg = StormConfig.from_dict(ckpt["storm_config"])
        # Seamlessly hot-upgrade legacy 52D checkpoints to 60D (lossless zero-padded Gemma VLM channels)
        if ckpt_cfg.state_dim < STATE_DIM:
            ckpt_cfg.state_dim = STATE_DIM
        wm = StormWorldModel(ckpt_cfg).to(device)
        ac = StormActorCritic(ckpt_cfg).to(device)
        loaded_k, skipped_k = load_storm_checkpoint(wm, ac, ckpt)
        storm_cfg = ckpt_cfg
        td_loaded = 0
        if enable_tdmpc2 and "tdmpc2_state_dict" in ckpt:
            tdmpc2_cfg = TDMPC2Config.from_dict(ckpt.get("tdmpc2_config", {}))
            tdmpc2_cfg.state_dim = storm_cfg.state_dim
            tdmpc2 = TDMPC2WorldModel(tdmpc2_cfg).to(device)
            td_loaded, _ = load_tdmpc2_checkpoint(tdmpc2, ckpt)
            td_ready = td_loaded > 0
            td_updates = int(ckpt.get("tdmpc2_updates", 200 if td_ready else 0))
        elif eval_only:
            # In eval-only mode on a legacy STORM-only checkpoint, do NOT run untrained TD-MPC2!
            tdmpc2 = None
            tdmpc2_cfg = None
        print(
            f"[Gazebo-STORM+TD-MPC2] Resumed weights from {resume_path} "
            f"(use_depth_cnn={storm_cfg.use_depth_cnn}, storm={loaded_k}, upgraded={skipped_k}, tdmpc2={td_loaded})",
            flush=True,
        )

    if eval_only:
        wm.eval()
        ac.eval()
        if tdmpc2 is not None:
            tdmpc2.eval()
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

    sim_speed = max(0.5, float(sim_speed))
    is_multi = world_profile in ("plan_home", "unseen_studio")
    env = GazeboCareEnv(
        backend=backend,
        max_steps=episode_steps,
        fall_episode_prob=0.50,
        step_dt=0.01 if backend == "mock" else max(0.02, 0.1 / sim_speed),
        use_depth_cnn=storm_cfg.use_depth_cnn,
        world_profile=world_profile,
        world_file=world_file,
        continuous_sim=(backend == "ros2" and is_multi),
    )
    buffer = EpisodeReplayBuffer(
        state_dim=storm_cfg.state_dim, use_depth_cnn=storm_cfg.use_depth_cnn
    )
    writer = SummaryWriter(log_dir=str(log_dir))

    stress_cycle = (
        "unseen_fall_behind_wall",
        "stranger_crowd",
        "loud_bang_startle",
        "novel_with_family",
        "moving_owner_wm",
        "face_id_and_flee",
        "social_bonding",
        "lookalike_mismatch",
        "name_call_seek",
        "emotion_showcase",
        "fear_and_owner_rescue",
    )

    def _ep_options(idx: int) -> dict[str, object] | None:
        if scenario == "stress_all":
            return {"scenario": stress_cycle[(idx - 1) % len(stress_cycle)]}
        if scenario and scenario != "auto":
            return {"scenario": scenario}
        return None

    obs, _ = env.reset(seed=seed, options=_ep_options(1))
    prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    token_history = torch.zeros(1, storm_cfg.context_len, storm_cfg.d_model, device=device)
    prev_prior_logits = torch.zeros(1, storm_cfg.stoch_dims, storm_cfg.stoch_classes, device=device)

    ep_idx = 1
    ep_reward = 0.0
    ep_stats: dict[str, float] = {
        "steps": 0, "collisions": 0, "fall_occ": 0, "fall_conf": 0, "fall_ver": 0,
        "false_fall": 0, "visible": 0, "wm_follow": 0, "caution_sum": 0.0,
    }
    eval_summary: list[dict[str, object]] = []
    last_wm_loss = float("nan")
    last_actor_loss = float("nan")

    mode_tag = "EVAL(추론전용)" if eval_only else "TRAIN(실시간학습)"
    td_tag = "ON(Safe-MPPI)" if tdmpc2 is not None else "OFF"
    steps_label = "무제한(Ctrl+C 종료)" if total_steps <= 0 else str(total_steps)
    print(
        f"[Gazebo-STORM+TD-MPC2:{mode_tag}] 시작 | config={config_path.name} | world={world_profile} | scenario={scenario} "
        f"| backend={backend} | depth_cnn={storm_cfg.use_depth_cnn} | tdmpc2={td_tag} | device={device} ({amp_dtype}) | speed={sim_speed:.1f}x | total_steps={steps_label}",
        flush=True,
    )
    last_td_info: dict[str, float] = {}
    step = 0
    try:
        while total_steps <= 0 or step < total_steps:
            step += 1
            with torch.no_grad():
                if isinstance(obs, dict):
                    st_t = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
                    dg_t = torch.from_numpy(obs["depth_grid"]).unsqueeze(0).to(device)
                else:
                    st_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                    dg_t = None
                pa_t = torch.from_numpy(prev_action).unsqueeze(0).to(device)
                mppi_w = (
                    float(tdmpc2_cfg.mppi_blend) * min(1.0, max(0.0, td_updates / 200.0))
                    if (tdmpc2_cfg is not None and eval_only)
                    else (
                        float(tdmpc2_cfg.mppi_blend) * min(1.0, max(0.0, (td_updates - 40) / 160.0))
                        if (tdmpc2_cfg is not None and td_updates > 40)
                        else 0.0
                    )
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
                    deterministic=eval_only,
                    future_horizon=3,
                    mppi_weight=mppi_w,
                    sim_time=float(getattr(env, "sim_time", step * 0.1)),
                    emotion_weights=emo_w_cur,
                    command_stance_id=stance_cur,
                )
                action = step_out.action
                online_surprise = step_out.online_surprise
                decoded_now = step_out.decoded_prior
                future_decoded = step_out.future_decoded
                token_history = step_out.next_token_history
                prev_prior_logits = step_out.next_prior_logits
                last_td_info = step_out.tdmpc2_info

            # Feed online STORM surprise + predicted elder position/path into environment's belief tracker
            env.update_world_model_prediction(online_surprise, decoded_now, future_decoded_seq=future_decoded)
            if step_out.expressive_motion is not None and hasattr(env, "set_expressive_motion"):
                env.set_expressive_motion(step_out.expressive_motion)

            if (not eval_only) and step < seq_len and resume_path is None:
                action = env.action_space.sample()

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if not eval_only:
                buffer.add_step(obs, prev_action, action, reward, done)

            ep_reward += reward
            ep_stats["steps"] += 1
            ep_stats["collisions"] += int(bool(info.get("collision")))
            ep_stats["fall_occ"] += int(bool(info.get("fall_occurred")))
            ep_stats["fall_conf"] += int(bool(info.get("fall_confirmed")))
            ep_stats["fall_ver"] += int(bool(info.get("fall_verified")))
            if (not info.get("fall_occurred")) and (info.get("fall_confirmed") or info.get("fall_verified")):
                ep_stats["false_fall"] += 1
            ep_stats["visible"] += int(bool(info.get("person_visible")))
            ep_stats["wm_follow"] += int(info.get("patrol_mode") == "wm_follow")
            ep_stats["caution_sum"] += float(info.get("caution", 0.0))
            obs = next_obs
            prev_action = action

            if (not eval_only) and step % 8 == 0 and buffer.ready(seq_len):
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
                ac.update_target_critic()

                # Joint TD-MPC2 co-training on the same live Gazebo replay batch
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

                    with torch.no_grad():
                        feat_td = torch.cat([h_seq[:, t0 : t0 + z_td_seq.shape[1]], z_seq[:, t0 : t0 + z_td_seq.shape[1]]], dim=-1)
                        _, storm_cont_anchor, _ = ac.forward_actor(feat_td)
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
                last_actor_loss = ac_metrics["loss/actor"]
                for k, v in {**wm_metrics, **ac_metrics, **td_metrics, **last_td_info}.items():
                    writer.add_scalar(k, v, step)

            if step % print_every == 0 or done:
                fall_tag = (
                    "낙상현장확인!(시야고정)"
                    if info["fall_verified"]
                    else (
                        ("낙상(카메라주시접근)" if info.get("person_visible") else "낙상(시야재포착중)")
                        if info.get("fall_confirmed")
                        else ("낙상미발견" if info["fall_occurred"] else "평상시")
                    )
                )
                phase_map = {"companion": "주인동행", "explore": "자유탐험", "return_to_owner": "주인복귀"}
                phase_tag = phase_map.get(str(info.get("activity_phase", "")), str(info.get("activity_phase", "")))
                vis_tag = "시야감지" if info.get("person_visible") else f"가림({info.get('belief_source', 'none')})"
                id_map = {
                    "face_verified": "얼굴확인",
                    "appearance_inferred": "외형인식",
                    "wm_inferred": "WM추정",
                    "unverified": "미확인",
                    "none": "없음",
                }
                id_tag = id_map.get(str(info.get("identity_source", "none")), str(info.get("identity_source", "")))
                n_perc = int(info.get("perceived_num_people", info.get("num_people", 0)))
                own_vis = bool(info.get("owner_visible", False))
                n_unend = int(info.get("unendorsed_strangers", 0))
                n_end = int(info.get("endorsed_visitors", 0))
                if own_vis and (n_unend + n_end) > 0:
                    who_tag = f"주인+외부{n_unend}(친숙{n_end})"
                elif own_vis or not info.get("is_stranger"):
                    who_tag = "주인/가족"
                elif n_end > 0:
                    who_tag = f"외부{n_unend}(친숙{n_end})"
                else:
                    who_tag = "외부"
                crowd_tag = f"인지{n_perc}명({id_tag}|{who_tag})"
                face_tag = f"{info.get('esp32_expression', 'neutral')}/{info.get('robot_gesture', 'none')}"
                neck_y = float(info.get("neck_yaw_deg", 0.0))
                neck_p = float(info.get("neck_pitch_deg", 0.0))
                caut = info.get("caution", 0.0)
                conf = info.get("activity_confidence", 0.7)
                fam = info.get("env_familiarity", 0.5)
                buf = info.get("social_buffer", 0.0)
                eps = info.get("explore_epsilon", 0.15)
                pmode = info.get("patrol_mode", "family_vicinity")
                style = info.get("motion_style", "calm")
                shield_tag = info["override_reason"] or "정상"
                gaze_b = str(info.get("gaze_behavior", "owner_focus"))
                emo_dom = str(info.get("organic_dominant", info.get("emotion_regime", "calm")))
                emo_sec = str(info.get("organic_secondary", "none"))
                emo_sty = int(info.get("expression_style_id", 0))
                st_str = str(info.get("command_stance", "none"))
                emo_tag = f"{emo_dom}{('+' + emo_sec) if emo_sec not in ('none', emo_dom) else ''}#{emo_sty}"
                if st_str != "none":
                    emo_tag += f"[{st_str}]"
                td_str = (
                    f" | MPPI비용={last_td_info['tdmpc2/pred_cost']:.2f}"
                    if "tdmpc2/pred_cost" in last_td_info
                    else ""
                )
                cap_str = f" | {info['showcase_caption']}" if info.get("showcase_caption") else ""
                print(
                    f"[Ep {ep_idx:02d} | Step {step:04d}] [{info.get('persona', ''):<16}] "
                    f"의도={info['intent']:<20} | {crowd_tag} 경계={caut:.2f}({style}) 감정={emo_tag}({face_tag}) "
                    f"| 목(Y:{neck_y:+.0f}°/P:{neck_p:+.0f}°,{gaze_b}) | 친숙={fam:.2f}/확신={conf:.2f}/완충={buf:.2f} | [{phase_tag}]{pmode}(ε={eps:.2f}) "
                    f"| {vis_tag} | 거리={info['elder_dist_m']:.2f}m "
                    f"| 상태={fall_tag} | WM놀람={info.get('wm_surprise', 0.0):.2f}{td_str} | Shield={shield_tag}{cap_str}",
                    flush=True,
                )

            if (not eval_only) and save_every > 0 and step % save_every == 0:
                _atomic_save_checkpoint(
                    save_path, raw_cfg, storm_cfg, wm, ac, step=step,
                    tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
                )
                if live_export_path is not None:
                    _atomic_save_checkpoint(
                        live_export_path, raw_cfg, storm_cfg, wm, ac, step=step,
                        tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
                    )

            if done:
                writer.add_scalar("reward/episode", ep_reward, step)
                n_st = max(1, int(ep_stats["steps"]))
                rec = {
                    "ep": ep_idx,
                    "scenario": info.get("scenario", scenario),
                    "persona": info.get("persona", ""),
                    "reward": round(ep_reward, 2),
                    "collisions": int(ep_stats["collisions"]),
                    "fall_confirmed": bool(ep_stats["fall_conf"] > 0),
                    "fall_verified": bool(ep_stats["fall_ver"] > 0),
                    "false_fall": int(ep_stats["false_fall"]),
                    "vis_pct": round(100.0 * ep_stats["visible"] / n_st, 1),
                    "wm_follow": int(ep_stats["wm_follow"]),
                    "mean_caution": round(ep_stats["caution_sum"] / n_st, 2),
                }
                eval_summary.append(rec)
                if eval_only:
                    print(
                        f"  -> [Ep {ep_idx:02d} 요약] 시나리오={rec['scenario']}({rec['persona']}) | 보상={rec['reward']:+.1f} "
                        f"| 충돌={rec['collisions']} | 낙상확인={rec['fall_verified']} | 오탐지={rec['false_fall']} "
                        f"| 시야율={rec['vis_pct']}% | WM추적={rec['wm_follow']}틱 | 평균경계={rec['mean_caution']:.2f}",
                        flush=True,
                    )
                ep_idx += 1
                # In eval_only mode, automatically hot-reload newer weights if background training saved an update!
                if eval_only and resume_path is not None and resume_path.exists():
                    try:
                        cur_mtime = float(resume_path.stat().st_mtime)
                        if cur_mtime > resume_mtime + 0.5:
                            new_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
                            load_storm_checkpoint(wm, ac, new_ckpt)
                            if tdmpc2 is not None and "tdmpc2_state_dict" in new_ckpt:
                                load_tdmpc2_checkpoint(tdmpc2, new_ckpt)
                                td_updates = int(new_ckpt.get("tdmpc2_updates", td_updates))
                            wm.eval()
                            ac.eval()
                            if tdmpc2 is not None:
                                tdmpc2.eval()
                            resume_mtime = cur_mtime
                            print(
                                f"  -> [Hot-Reload] 최신 학습 체크포인트 자동 반영 완료 (td_updates={td_updates})",
                                flush=True,
                            )
                    except Exception:
                        pass
                ep_reward = 0.0
                ep_stats = {
                    "steps": 0, "collisions": 0, "fall_occ": 0, "fall_conf": 0, "fall_ver": 0,
                    "false_fall": 0, "visible": 0, "wm_follow": 0, "caution_sum": 0.0,
                }
                obs, _ = env.reset(seed=seed + ep_idx, options=_ep_options(ep_idx))
                hybrid.reset_episode(seed=seed + ep_idx)
                prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
                token_history.zero_()
                prev_prior_logits.zero_()
    finally:
        env.close()

    if not eval_only:
        _atomic_save_checkpoint(
            save_path, raw_cfg, storm_cfg, wm, ac, step=total_steps,
            tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
        )
        if live_export_path is not None:
            _atomic_save_checkpoint(
                live_export_path, raw_cfg, storm_cfg, wm, ac, step=total_steps,
                tdmpc2_cfg=tdmpc2_cfg, tdmpc2=tdmpc2, tdmpc2_updates=td_updates,
            )
        print(f"[Gazebo-STORM+TD-MPC2] 완료! 통합 체크포인트 저장: {save_path}", flush=True)
    else:
        print(f"[Gazebo-STORM:EVAL] 시뮬레이션 평가 종료 ({total_steps} steps)", flush=True)
    writer.close()
    return save_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Live 3D Gazebo STORM World Model + RL training (train_4060)")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/train_4060.yaml",
    )
    parser.add_argument("--backend", choices=("ros2", "mock"), default="ros2")
    parser.add_argument(
        "--world-profile",
        choices=("plan_home", "unseen_studio", "mobi_living_room"),
        default="plan_home",
        help="plan_home (15m 아파트), unseen_studio (미학습 12x10m OOD 스튜디오), mobi_living_room (6m 거실)",
    )
    parser.add_argument(
        "--scenario",
        choices=(
            "auto",
            "unseen_fall_behind_wall",
            "stranger_crowd",
            "loud_bang_startle",
            "novel_with_family",
            "moving_owner_wm",
            "face_id_and_flee",
            "social_bonding",
            "lookalike_mismatch",
            "name_call_seek",
            "emotion_showcase",
            "fear_and_owner_rescue",
            "stress_all",
        ),
        default="auto",
        help="과적합/일반화 검증 시나리오 프리셋",
    )
    parser.add_argument("--world-file", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=2000)
    parser.add_argument("--episode-steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("rl_training/runs/storm_4060_gazebo"))
    parser.add_argument(
        "--save-path",
        type=Path,
        default=Path("rl_training/checkpoints/storm_4060_gazebo.pt"),
    )
    parser.add_argument(
        "--live-export-path",
        type=Path,
        default=Path("/home/ubuntu/ros2_ws/src/lidar_wander/models/storm/storm_4060_latest.pt"),
    )
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--sim-speed", type=float, default=2.0, help="Gazebo real-time speed multiplier (default 2.0x)")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Deterministic inference-only simulation playback using a trained checkpoint",
    )
    parser.add_argument(
        "--no-tdmpc2",
        action="store_true",
        help="Disable TD-MPC2 Safe-MPPI refinement (run STORM v2 only)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference/training device override (default: auto from YAML)",
    )
    args = parser.parse_args()
    run_gazebo_storm_training(
        config_path=args.config,
        backend=args.backend,
        world_profile=args.world_profile,
        world_file=args.world_file,
        total_steps=args.total_steps,
        episode_steps=args.episode_steps,
        seed=args.seed,
        resume_path=args.resume,
        log_dir=args.log_dir,
        save_path=args.save_path,
        live_export_path=args.live_export_path,
        save_every=args.save_every,
        print_every=args.print_every,
        sim_speed=args.sim_speed,
        eval_only=args.eval_only,
        scenario=args.scenario,
        use_tdmpc2=(False if args.no_tdmpc2 else None),
        device_override=(None if args.device == "auto" else args.device),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Native care-robot STORM World Model (60D Gemma VLM v2 + 64x64 Depth CNN; 52D backward-compatible) plugin for lidar_wander.

Automatically loads checkpoints produced by:
  - `rl_training/algorithms/train_storm.py --config rl_training/configs/train_4060.yaml`
  - `rl_training/scripts/train_gazebo_demo.py --config rl_training/configs/train_4060.yaml`

Supports live hot-reloading whenever training saves a newer checkpoint into `models/storm/`.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Auto-discover care-robot rl_training (gazebo_world/storm_sim or repo root rl_training) & Python venv
_THIS_FILE = Path(__file__).resolve()
_CANDIDATE_RL_ROOTS = [
    os.environ.get("CARE_ROBOT_RL_DIR", ""),
    str(_THIS_FILE.parents[4] / "storm_sim") if len(_THIS_FILE.parents) > 4 else "",
    str(_THIS_FILE.parents[5]) if len(_THIS_FILE.parents) > 5 else "",
    os.path.expanduser("~/care-robot/gazebo_world/storm_sim"),
    os.path.expanduser("~/care-robot"),
]
for _root in _CANDIDATE_RL_ROOTS:
    if _root and os.path.isdir(os.path.join(_root, "rl_training")) and _root not in sys.path:
        sys.path.insert(0, _root)
        break

_VENV_SITE = os.environ.get("MOBI_VENV_SITE") or os.path.expanduser(
    "~/mobi_wsl_venv/lib/python3.12/site-packages"
)
if os.path.isdir(_VENV_SITE) and _VENV_SITE not in sys.path:
    sys.path.append(_VENV_SITE)

import torch  # noqa: E402

from rl_training.common.affective_model import PersonCue, ProbabilisticAffectiveEngine  # noqa: E402
from rl_training.common.safety_shield import SafetyShield  # noqa: E402
from rl_training.common.schema import (  # noqa: E402
    DEPTH_GRID_SIZE,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    HighLevelIntent,
    MicInteractionPacket,
    RpiBasePacket,
    Stm32BodyPacket,
    decode_raw_action,
)
from rl_training.common.state_aggregator import StateAggregator  # noqa: E402
from rl_training.world_model.hybrid import HybridStormTDMPC2  # noqa: E402
from rl_training.world_model.storm import (  # noqa: E402
    StormActorCritic,
    StormConfig,
    StormWorldModel,
    load_storm_checkpoint,
)


def _find_latest_storm_ckpt(model_dir: str, preferred_name: str = "auto") -> Path:
    d = Path(model_dir)
    if preferred_name and preferred_name != "auto":
        p = Path(preferred_name) if os.path.isabs(preferred_name) else d / preferred_name
        if p.is_file():
            return p
    if not d.is_dir():
        raise FileNotFoundError(f"Model dir not found: {model_dir}")
    candidates = [
        p
        for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in (".pt", ".pth") and not p.name.startswith(".")
    ]
    if not candidates:
        raise FileNotFoundError(f"No care-robot STORM checkpoint (.pt/.pth) found in {model_dir}")
    # Prefer the most recently updated checkpoint so live training syncs automatically
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _lidar_bins_to_depth_grid(lidar_bins: np.ndarray, max_range: float = 3.5) -> np.ndarray:
    """Convert normalized 360-deg LiDAR bins [0, 1] into a 1x64x64 egocentric local depth grid."""
    grid = np.ones((1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
    n = lidar_bins.size
    if n == 0:
        return grid
    ranges = np.asarray(lidar_bins, dtype=np.float32) * max_range
    angles = np.linspace(-math.pi, math.pi, n, endpoint=False, dtype=np.float32)
    xs = ranges * np.cos(angles)
    ys = ranges * np.sin(angles)
    mask = (ranges < max_range * 0.98) & (xs >= 0.0) & (xs <= 4.0) & (ys >= -2.0) & (ys <= 2.0)
    if not np.any(mask):
        return grid
    ix = np.clip((xs[mask] / 4.0 * (DEPTH_GRID_SIZE - 1)).astype(np.int32), 0, DEPTH_GRID_SIZE - 1)
    iy = np.clip(((2.0 - ys[mask]) / 4.0 * (DEPTH_GRID_SIZE - 1)).astype(np.int32), 0, DEPTH_GRID_SIZE - 1)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            grid[0, np.clip(ix + dx, 0, DEPTH_GRID_SIZE - 1), np.clip(iy + dy, 0, DEPTH_GRID_SIZE - 1)] = 0.0
    return grid


class STORMInference:
    """Drop-in care-robot STORM World Model + Actor-Critic + SafetyShield controller."""

    def __init__(self, model_dir: str, config: dict[str, Any]) -> None:
        self.model_dir = model_dir
        self.config = config
        req_dev = str(config.get("device", "auto")).lower()
        self.device = (
            "cuda" if (req_dev == "auto" and torch.cuda.is_available()) else ("cpu" if req_dev == "auto" else req_dev)
        )
        self.ckpt_path = _find_latest_storm_ckpt(
            model_dir, str(config.get("world_model_file", "auto"))
        )
        self.ckpt_mtime = self.ckpt_path.stat().st_mtime
        self._last_check_s = time.monotonic()

        self.aggregator = StateAggregator()
        self.shield = SafetyShield(delegate_confirmed_fall=False)
        self.affective = ProbabilisticAffectiveEngine()

        self.storm_cfg: StormConfig
        self.wm: StormWorldModel
        self.ac: StormActorCritic
        self.token_history: torch.Tensor
        self.prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        self.sim_time = 0.0
        self.fall_hold = 0.0
        self.last_intent = "WAIT"
        self.last_mood = "neutral"
        self.last_expression = "neutral"
        self.last_motion_style = "calm"
        self.last_activity_confidence = 0.7
        self.last_env_familiarity = 0.0
        self.last_override_reason = ""
        self.loaded_step = 0

        self._load_weights(self.ckpt_path)

    def _load_weights(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if not isinstance(ckpt, dict) or "storm_config" not in ckpt or "wm_state_dict" not in ckpt:
            raise ValueError(f"{path} is not a care-robot STORM checkpoint")
        self.hybrid, self.storm_cfg, self.tdmpc2_cfg = HybridStormTDMPC2.from_checkpoint(
            ckpt, device=self.device, use_safe_mppi=True
        )
        self.wm = self.hybrid.wm.eval()
        self.ac = self.hybrid.ac.eval()
        if self.hybrid.tdmpc2 is not None:
            self.hybrid.tdmpc2.eval()
        self.loaded_step = int(ckpt.get("step", 0))
        self.ckpt_path = path
        self.ckpt_mtime = path.stat().st_mtime
        self.reset()

    def _maybe_hot_reload(self) -> None:
        now = time.monotonic()
        if now - self._last_check_s < 3.0:
            return
        self._last_check_s = now
        try:
            latest = _find_latest_storm_ckpt(
                self.model_dir, str(self.config.get("world_model_file", "auto"))
            )
            mtime = latest.stat().st_mtime
            if latest != self.ckpt_path or mtime > self.ckpt_mtime + 0.1:
                self._load_weights(latest)
                print(
                    f"[STORM-Plugin] Hot-reloaded updated checkpoint: {latest.name} (step={self.loaded_step})",
                    flush=True,
                )
        except Exception:
            pass

    def reset(self) -> None:
        self.prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        self.token_history = torch.zeros(
            1, self.storm_cfg.context_len, self.storm_cfg.d_model, device=self.device
        )
        self.prev_prior_logits = torch.zeros(
            1, self.storm_cfg.stoch_dims, self.storm_cfg.stoch_classes, device=self.device
        )
        self.sim_time = 0.0
        self.fall_hold = 0.0
        # Preserve visited room memory across navigation resets so returning to visited spaces raises confidence
        self.aggregator.reset(now_sec=0.0, clear_memory=False)
        self.shield.reset()

    def act(self, obs: dict[str, Any]) -> tuple[float, float]:
        self._maybe_hot_reload()

        lidar = np.asarray(obs["lidar"], dtype=np.float32)
        goal_vec = np.asarray(obs["goal_vec"], dtype=np.float32)  # [dist_norm, sin_err, cos_err, is_fall]
        max_v = float(obs.get("max_v", 0.26))
        max_w = float(obs.get("max_w", 0.95))

        dist_m = float(goal_vec[0]) * 5.0
        sin_e = float(goal_vec[1])
        cos_e = float(goal_vec[2])
        angle_err = math.atan2(sin_e, cos_e)
        is_fall = float(goal_vec[3]) > 0.5

        self.sim_time += 0.1
        self.fall_hold = (self.fall_hold + 0.1) if is_fall else 0.0

        robot_pose = obs.get("robot_pose")
        if robot_pose is not None and len(robot_pose) >= 2:
            self.aggregator.record_spatial_pose(float(robot_pose[0]), float(robot_pose[1]), dt=0.1)

        max_lidar = float(self.config.get("obs_max_lidar_range", 3.5))
        n = lidar.size
        min_lidar = float(np.min(lidar) * max_lidar) if n > 0 else 3.5
        # Bins are angle-canonical over [-pi, +pi] (bin center ~0 rad is robot front)
        angles = np.linspace(-math.pi, math.pi, n, endpoint=False) if n > 0 else np.array([0.0])
        front_m = float(np.min(lidar[np.abs(angles) <= 0.52]) * max_lidar) if n > 0 else 3.5
        left_m = float(np.min(lidar[(angles > 0.52) & (angles <= 2.2)]) * max_lidar) if n > 0 else 3.5
        right_m = float(np.min(lidar[(angles < -0.52) & (angles >= -2.2)]) * max_lidar) if n > 0 else 3.5
        depth_grid = _lidar_bins_to_depth_grid(lidar, max_range=max_lidar)

        self.aggregator.update_camera(
            CameraPerceptionPacket(
                stamp=self.sim_time,
                person_detected=is_fall or dist_m < 3.5,
                num_people=1 if (is_fall or dist_m < 3.5) else 0,
                person_id="elder_01",
                rel_dist_m=min(dist_m, 5.0),
                bearing_rad=angle_err,
                face_match_conf=0.85 if is_fall else 0.6,
                face_emotion="sad" if is_fall else "neutral",
                qwen_action="cover_face" if is_fall else "none",
                valence=-0.8 if is_fall else 0.1,
                arousal=0.7 if is_fall else 0.25,
                fall_prob=0.95 if is_fall else 0.02,
                fall_level=("confirmed" if self.fall_hold >= 0.6 else "suspect") if is_fall else "",
                torso_angle_deg=85.0 if is_fall else 5.0,
                fall_hold_sec=self.fall_hold,
                emergency_suspected=is_fall,
                depth_grid=depth_grid,
            )
        )
        self.aggregator.update_rpi(
            RpiBasePacket(
                stamp=self.sim_time,
                lin_vel_mps=0.0,
                ang_vel_rps=0.0,
                min_lidar_dist_m=min_lidar,
                lidar_left_m=left_m,
                lidar_front_m=front_m,
                lidar_right_m=right_m,
                nav_state=1,
            )
        )
        self.aggregator.update_stm32(Stm32BodyPacket(stamp=self.sim_time))
        self.aggregator.update_esp32(Esp32FacePacket(stamp=self.sim_time))
        self.aggregator.update_mic(MicInteractionPacket(stamp=self.sim_time, since_last_chat_min=10.0))
        env_fam = self.aggregator.emotion.env_familiarity
        cues = [PersonCue(intimacy=0.78, familiarity=0.88, distance_m=dist_m, is_stranger=False)] if (is_fall or dist_m < 3.5) else []
        snap = self.affective.step(
            env_familiarity=env_fam,
            wm_surprise=self.aggregator.emotion.wm_surprise,
            people=cues,
            lidar_clearance_m=min_lidar,
            dt=0.1,
            stochastic=True,
        )
        self.aggregator.last_affective = snap
        self.aggregator.emotion.stamp = self.sim_time
        self.aggregator.emotion.caution = snap.caution

        state_vec, dg = self.aggregator.build_observation(self.sim_time)

        with torch.no_grad():
            st_t = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
            dg_t = (
                torch.from_numpy(dg).unsqueeze(0).to(self.device)
                if self.storm_cfg.use_depth_cnn
                else None
            )
            pa_t = torch.from_numpy(self.prev_action).unsqueeze(0).to(self.device)
            step_out = self.hybrid.act(
                st_t,
                pa_t,
                self.token_history,
                self.prev_prior_logits,
                depth_grid=dg_t,
                deterministic=True,
                future_horizon=1,
            )
            self.token_history = step_out.next_token_history
            self.prev_prior_logits = step_out.next_prior_logits
            self.aggregator.update_wm_surprise(step_out.online_surprise)
            raw_act = step_out.action

        self.prev_action = raw_act
        cmd = self.shield.filter(decode_raw_action(raw_act), self.aggregator)
        self.last_intent = cmd.intent.name
        self.last_mood = cmd.emotion_mood
        self.last_expression = cmd.esp32_expression
        self.last_motion_style = cmd.motion_style
        self.last_activity_confidence = cmd.activity_confidence
        self.last_env_familiarity = self.aggregator.emotion.env_familiarity
        self.last_override_reason = cmd.override_reason

        is_emergency = is_fall or cmd.emergency_fall_alert
        # Emergency overrides ALL hesitation, cowering, and eye-covering immediately!
        if cmd.stop_wheels and not is_emergency:
            return 0.0, 0.0

        speed_scale = 1.0 if is_emergency else float(np.clip(cmd.speed_scale, 0.40, 1.0))
        eff_v = max_v * speed_scale
        eff_w = max_w
        obstacle_stop = 0.34 if is_emergency else 0.40

        if front_m < obstacle_stop:
            v = -0.05 if front_m < 0.24 else 0.0
            w = eff_w if left_m >= right_m else -eff_w
        elif abs(angle_err) > 0.55:
            v = 0.0
            w = float(np.clip(1.45 * angle_err, -eff_w, eff_w))
        else:
            v = float(np.clip(eff_v * max(0.30, math.cos(angle_err)), 0.0, eff_v))
            repel = 0.0
            if left_m < 0.42:
                repel -= 0.40
            if right_m < 0.42:
                repel += 0.40
            w = float(np.clip(1.55 * angle_err + repel, -eff_w, eff_w))
        return v, w

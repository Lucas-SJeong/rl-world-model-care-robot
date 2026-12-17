"""Real-time interactive 2D simulator viewer for Mobi (Web Canvas, Tkinter, or GIF)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw

from rl_training.common.schema import NECK_YAW_LIMIT_RAD, NUM_INTENTS, TOTAL_ACTION_DIM, HighLevelIntent
from rl_training.envs.care_sim_env import CareSimEnv
from rl_training.world_model.hybrid import HybridStormTDMPC2
from rl_training.world_model.storm import (
    StormActorCritic,
    StormConfig,
    StormWorldModel,
)


class SimSession:
    """Thread-safe simulation & policy controller shared by Web, Tk, and GIF modes."""

    def __init__(
        self,
        policy_mode: str = "smart_demo",
        storm_ckpt: Path | None = None,
        ppo_model: Path | None = None,
        seed: int = 42,
    ) -> None:
        self.lock = threading.Lock()
        self.seed = seed
        self.env = CareSimEnv(use_depth_cnn=False, max_steps=400, fall_episode_prob=0.5, camera_drop_prob=0.04)
        self.obs, _ = self.env.reset(seed=self.seed)

        self.paused = False
        self.speed = 1.0
        self.policy_mode = policy_mode
        self.storm_ckpt = storm_ckpt
        self.ppo_model_path = ppo_model
        self.reward_history: list[float] = []

        self._storm_wm: StormWorldModel | None = None
        self._storm_ac: StormActorCritic | None = None
        self._storm_hybrid: HybridStormTDMPC2 | None = None
        self._storm_hist: torch.Tensor | None = None
        self._storm_prev_prior: torch.Tensor | None = None
        self._storm_prev_act = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        self._storm_ep_ticks: int = 0
        self._storm_trained = False
        self._ppo_model: Any = None
        self._init_policies()
        if self._storm_wm is not None and self._storm_wm.cfg.use_depth_cnn and not self.env.use_depth_cnn:
            self.env = CareSimEnv(use_depth_cnn=True, max_steps=400, fall_episode_prob=0.5, camera_drop_prob=0.04)
            self.obs, _ = self.env.reset(seed=self.seed)

    def _init_policies(self) -> None:
        if self.storm_ckpt is not None and self.storm_ckpt.exists():
            ckpt = torch.load(self.storm_ckpt, map_location="cpu", weights_only=True)
            hybrid, cfg, _ = HybridStormTDMPC2.from_checkpoint(ckpt, device=torch.device("cpu"))
            hybrid.wm.eval()
            hybrid.ac.eval()
            if hybrid.tdmpc2 is not None:
                hybrid.tdmpc2.eval()
            self._storm_hybrid = hybrid
            self._storm_wm = hybrid.wm
            self._storm_ac = hybrid.ac
            self._storm_trained = True
        else:
            cfg = StormConfig(use_depth_cnn=False, d_model=64, n_layers=2, n_heads=4, stoch_dims=8, stoch_classes=8, context_len=16)
            self._storm_wm = StormWorldModel(cfg).eval()
            self._storm_ac = StormActorCritic(cfg).eval()
            self._storm_hybrid = HybridStormTDMPC2(self._storm_wm, self._storm_ac, use_safe_mppi=False)
            self._storm_trained = False
        self._storm_hist = torch.zeros(1, cfg.context_len, cfg.d_model, dtype=torch.float32)
        self._storm_prev_prior = torch.zeros(1, cfg.stoch_dims, cfg.stoch_classes, dtype=torch.float32)

        if self.ppo_model_path is not None and self.ppo_model_path.exists():
            from stable_baselines3 import PPO

            self._ppo_model = PPO.load(str(self.ppo_model_path), device="cpu")

    def _smart_demo_action(self, obs: np.ndarray) -> np.ndarray:
        """Intuitive reference policy showing expected Mobi care & active search behavior."""
        act = np.full((TOTAL_ACTION_DIM,), -1.0, dtype=np.float32)
        person_det = obs[0] > 0.5
        rel_dist_m = float(obs[1] * 5.0)
        bearing = float(math.atan2(obs[2], obs[3]))
        obs_age_sec = float(obs[5] * 10.0)
        fall_prob = float(obs[8])
        since_chat_min = float(obs[24] * 60.0)
        is_speaking = obs[22] > 0.5
        neck_yaw = float(obs[18] * NECK_YAW_LIMIT_RAD)

        if fall_prob >= 0.6:
            intent = HighLevelIntent.CHECK_FALL_AROUND
            dist_off = -0.5
            yaw_delta = float(np.clip((bearing - neck_yaw) * 3.0, -1.0, 1.0))
        elif not person_det or obs_age_sec > 0.6:
            intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
            dist_off = 0.0
            yaw_delta = float(math.sin(self.env.sim_time * 1.6))
        elif rel_dist_m > 1.55:
            intent = HighLevelIntent.APPROACH_FRONT
            dist_off = 0.0
            yaw_delta = float(np.clip((bearing - neck_yaw) * 3.0, -1.0, 1.0))
        elif since_chat_min >= 2.2 and not is_speaking:
            intent = HighLevelIntent.INITIATE_GREETING
            dist_off = 0.0
            yaw_delta = float(np.clip((bearing - neck_yaw) * 3.0, -1.0, 1.0))
        else:
            intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
            dist_off = 0.0
            yaw_delta = float(np.clip((bearing - neck_yaw) * 3.0, -1.0, 1.0))

        caution = float(obs[47]) if obs.shape[0] > 47 else 0.0
        loud_active = (obs[50] > 0.5) if obs.shape[0] > 50 else False
        sound_bearing = float(obs[51] * math.pi) if obs.shape[0] > 51 else 0.0
        if fall_prob < 0.6 and loud_active:
            if caution >= 0.55:
                intent = HighLevelIntent.SEEK_COVER_OR_COWER
                yaw_delta = float(math.sin(self.env.sim_time * 5.0))
            else:
                intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
                yaw_delta = float(np.clip((sound_bearing - neck_yaw) * 3.0, -1.0, 1.0))

        act[int(intent)] = 1.0
        act[NUM_INTENTS + 0] = 0.8 if caution >= 0.55 else dist_off
        act[NUM_INTENTS + 1] = yaw_delta
        act[NUM_INTENTS + 2] = 0.0
        act[NUM_INTENTS + 3] = 0.5
        act[NUM_INTENTS + 4] = -0.75 if caution >= 0.55 else 0.5
        return act

    def _select_action(self) -> np.ndarray:
        state_vec = self.obs["state"] if isinstance(self.obs, dict) else self.obs
        if self.policy_mode == "smart_demo":
            return self._smart_demo_action(state_vec)
        if self.policy_mode == "ppo" and self._ppo_model is not None:
            act, _ = self._ppo_model.predict(state_vec, deterministic=True)
            return np.asarray(act, dtype=np.float32)
        if self.policy_mode == "storm" and self._storm_hybrid is not None and self._storm_hist is not None and self._storm_prev_prior is not None:
            with torch.no_grad():
                st_t = torch.from_numpy(state_vec).unsqueeze(0)
                dg_t = (
                    torch.from_numpy(self.obs["depth_grid"]).unsqueeze(0)
                    if (isinstance(self.obs, dict) and self._storm_wm is not None and self._storm_wm.cfg.use_depth_cnn)
                    else None
                )
                pa_t = torch.from_numpy(self._storm_prev_act).unsqueeze(0)
                emo_w, stance_id = self.env.get_organic_emotion_context()
                step_out = self._storm_hybrid.act(
                    st_t,
                    pa_t,
                    self._storm_hist,
                    self._storm_prev_prior,
                    depth_grid=dg_t,
                    deterministic=True,
                    future_horizon=1,
                    sim_time=float(self.env.sim_time),
                    emotion_weights=emo_w,
                    command_stance_id=stance_id,
                )
                self._storm_hist = step_out.next_token_history
                self._storm_prev_prior = step_out.next_prior_logits
                self._storm_ep_ticks += 1
                self.env.update_world_model_prediction(
                    step_out.online_surprise if self._storm_ep_ticks >= 2 else None,
                    step_out.decoded_prior,
                )
                self._storm_prev_act = step_out.action
                return step_out.action
        return self.env.action_space.sample()

    def _reset_storm_state(self) -> None:
        self._storm_prev_act.fill(0.0)
        self._storm_ep_ticks = 0
        if self._storm_hist is not None:
            self._storm_hist.zero_()
        if self._storm_prev_prior is not None:
            self._storm_prev_prior.zero_()
        if self._storm_hybrid is not None:
            self._storm_hybrid.reset_episode(seed=self.seed)

    def reset(self) -> None:
        with self.lock:
            self.seed += 1
            self.obs, _ = self.env.reset(seed=self.seed)
            self.reward_history.clear()
            self._reset_storm_state()

    def step_once(self) -> dict[str, Any]:
        with self.lock:
            action = self._select_action()
            self.obs, reward, term, trunc, _ = self.env.step(action)
            self.reward_history.append(round(float(reward), 3))
            if len(self.reward_history) > 80:
                self.reward_history.pop(0)
            if term or trunc:
                self.seed += 1
                self.obs, _ = self.env.reset(seed=self.seed)
                self.reward_history.clear()
                self._reset_storm_state()
            return self._snapshot_locked()

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        snap = self.env.get_render_state()
        if self.policy_mode == "storm":
            label = "STORM (학습된 모델)" if self._storm_trained else "STORM (미학습 초기 가중치)"
        elif self.policy_mode == "ppo":
            label = "PPO (학습된 모델)" if self._ppo_model is not None else "PPO (모델 없음 → 랜덤 대체)"
        elif self.policy_mode == "random":
            label = "Random (무작위 행동 + Safety Shield 검증)"
        else:
            label = "Smart Demo (모비 목표 행동 데모)"

        snap["viewer"] = {
            "paused": self.paused,
            "speed": self.speed,
            "policy_mode": self.policy_mode,
            "policy_label": label,
            "reward_history": list(self.reward_history),
        }
        return snap

    def handle_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        ev_type = payload.get("type", "")
        if ev_type == "reset":
            self.reset()
            return self.get_snapshot()

        with self.lock:
            if ev_type == "fall":
                self.env.trigger_fall()
            elif ev_type == "lift":
                self.env.trigger_stm32_lift()
            elif ev_type == "touch":
                self.env.trigger_touch()
            elif ev_type == "move_elder":
                self.env.move_elder_to(float(payload["x"]), float(payload["y"]))
            elif ev_type == "toggle_pause":
                self.paused = not self.paused
            elif ev_type == "set_speed":
                self.speed = float(np.clip(float(payload.get("speed", 1.0)), 0.25, 8.0))
            elif ev_type == "set_policy":
                mode = str(payload.get("policy_mode", "smart_demo"))
                if mode in ("smart_demo", "storm", "ppo", "random"):
                    self.policy_mode = mode
            elif ev_type == "step":
                pass
            else:
                return self._snapshot_locked()

        if ev_type == "step":
            return self.step_once()
        return self.get_snapshot()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>모비(Mobi) 실시간 돌봄 로봇 시뮬레이터</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --good: #22c55e; --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 16px; background: var(--bg); color: var(--text);
    font-family: "Pretendard", "Malgun Gothic", system-ui, sans-serif;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px; padding: 12px 16px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
  }
  header h1 { margin: 0; font-size: 18px; }
  header .sub { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, select {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 13px; cursor: pointer; font-weight: 600;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.danger { background: #450a0a; border-color: #dc2626; color: #fecaca; }
  button.warn { background: #451a03; border-color: #d97706; color: #fde68a; }
  button.good { background: #052e16; border-color: #16a34a; color: #bbf7d0; }
  .layout { display: grid; grid-template-columns: minmax(420px, 600px) 1fr; gap: 16px; align-items: start; }
  @media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
  }
  canvas#room {
    width: 100%; max-width: 572px; aspect-ratio: 1 / 1; display: block; margin: 0 auto;
    border-radius: 10px; background: #0b1120; border: 1px solid #475569; cursor: crosshair;
  }
  .hint { color: var(--muted); font-size: 12px; text-align: center; margin-top: 8px; }
  .side { display: grid; gap: 12px; }
  .row-2 { display: grid; grid-template-columns: 140px 1fr; gap: 12px; align-items: center; }
  .face-box {
    background: #020617; border: 2px solid var(--border); border-radius: 12px;
    padding: 8px; text-align: center;
  }
  .face-label { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .badge {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: #0c4a6e; color: #bae6fd; border: 1px solid #0284c7;
  }
  .alert-banner {
    display: none; padding: 10px 12px; border-radius: 8px; font-weight: 700; font-size: 13px;
    background: #7f1d1d; border: 1px solid #ef4444; color: #fee2e2;
  }
  .alert-banner.active { display: block; }
  .speech-bubble {
    background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font-size: 13px; color: #e2e8f0; margin-top: 8px;
  }
  .bar-group { display: grid; gap: 8px; }
  .bar-item label { display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 3px; }
  .bar-bg { height: 8px; background: #0f172a; border-radius: 99px; overflow: hidden; border: 1px solid #334155; }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.08s linear; }
  .stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .stat { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 16px; font-weight: 700; margin-top: 2px; }
  canvas#spark { width: 100%; height: 64px; display: block; background: #0f172a; border-radius: 8px; border: 1px solid var(--border); }
</style>
</head>
<body>
<header>
  <div>
    <h1>모비(Mobi) 실시간 돌봄 시뮬레이터 (CareSimEnv)</h1>
    <div class="sub" id="policyLabel">모드: Smart Demo</div>
  </div>
  <div class="controls">
    <select id="policySelect">
      <option value="smart_demo">Smart Demo (목표 행동)</option>
      <option value="storm">STORM 월드모델</option>
      <option value="ppo">PPO 기준선</option>
      <option value="random">Random + Safety Shield</option>
    </select>
    <button id="btnPause">⏸ 일시정지</button>
    <select id="speedSelect">
      <option value="0.5">0.5x</option>
      <option value="1" selected>1x (실시간 10Hz)</option>
      <option value="2">2x</option>
      <option value="4">4x</option>
    </select>
    <button class="danger" id="btnFall">🚨 낙상 발생</button>
    <button class="warn" id="btnLift">✋ STM32 들어올림</button>
    <button class="good" id="btnTouch">🤗 터치</button>
    <button id="btnReset">🔄 새 에피소드</button>
  </div>
</header>

<div class="layout">
  <div class="card">
    <canvas id="room" width="572" height="572"></canvas>
    <div class="hint">💡 거실 지도의 아무 곳이나 클릭하면 어르신이 그 위치로 이동합니다. (소파/테이블 뒤에 숨기면 카메라 지연 obs_age가 올라갑니다)</div>
  </div>

  <div class="side">
    <div class="alert-banner" id="shieldBanner"></div>

    <div class="card row-2">
      <div class="face-box">
        <svg id="espFace" viewBox="0 0 120 90" width="116" height="86"></svg>
        <div class="face-label">ESP32-S3 얼굴: <strong id="exprText">NEUTRAL</strong></div>
      </div>
      <div>
        <div>현재 행동 결정: <span class="badge" id="intentBadge">WAIT</span></div>
        <div class="speech-bubble" id="speechBox">🎤 마이크 / 카나나 대기 중</div>
      </div>
    </div>

    <div class="card bar-group">
      <div class="bar-item">
        <label><span>어르신 거리 (목표 1.25m)</span><span id="valDist">-</span></label>
        <div class="bar-bg"><div class="bar-fill" id="barDist" style="width:0%"></div></div>
      </div>
      <div class="bar-item">
        <label><span>카메라 정보 지연 obs_age (시야 이탈 시 증가)</span><span id="valAge">-</span></label>
        <div class="bar-bg"><div class="bar-fill" id="barAge" style="width:0%; background:#f59e0b"></div></div>
      </div>
      <div class="bar-item">
        <label><span>RPi LiDAR 최소 거리 (0.50m 미만 정지)</span><span id="valLidar">-</span></label>
        <div class="bar-bg"><div class="bar-fill" id="barLidar" style="width:0%; background:#22c55e"></div></div>
      </div>
      <div class="bar-item">
        <label><span>내부 감정 (기쁨 / 걱정)</span><span id="valEmo">-</span></label>
        <div class="bar-bg"><div class="bar-fill" id="barJoy" style="width:50%; background:#38bdf8"></div></div>
      </div>
    </div>

    <div class="card">
      <div class="stats-grid">
        <div class="stat"><div class="k">누적 보상</div><div class="v" id="stEpRew">0.0</div></div>
        <div class="stat"><div class="k">안전 개입 횟수</div><div class="v" id="stShield">0</div></div>
        <div class="stat"><div class="k">충돌 / 낙상확인</div><div class="v" id="stColFall">0 / -</div></div>
      </div>
      <div style="margin-top:10px; font-size:12px; color:#94a3b8; margin-bottom:4px;">실시간 스텝 보상 추이</div>
      <canvas id="spark" width="480" height="64"></canvas>
    </div>
  </div>
</div>

<script>
const canvas = document.getElementById("room");
const ctx = canvas.getContext("2d");
const spark = document.getElementById("spark");
const sctx = spark.getContext("2d");

let latestSnap = null;
const INTENT_KO = {
  WAIT: "WAIT (제자리 대기)",
  APPROACH_FRONT: "APPROACH_FRONT (정면 다가가기)",
  KEEP_DISTANCE_OBSERVE: "KEEP_DISTANCE (거리 유지 · 관찰)",
  INITIATE_GREETING: "INITIATE_GREETING (먼저 말 걸기)",
  CHECK_FALL_AROUND: "CHECK_FALL (낙상 긴급 확인)"
};

async function sendEvent(payload) {
  const res = await fetch("/api/event", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  latestSnap = await res.json();
  renderAll(latestSnap);
}

document.getElementById("btnFall").onclick = () => sendEvent({type: "fall"});
document.getElementById("btnLift").onclick = () => sendEvent({type: "lift"});
document.getElementById("btnTouch").onclick = () => sendEvent({type: "touch"});
document.getElementById("btnReset").onclick = () => sendEvent({type: "reset"});
document.getElementById("btnPause").onclick = () => sendEvent({type: "toggle_pause"});
document.getElementById("speedSelect").onchange = (e) => sendEvent({type: "set_speed", speed: parseFloat(e.target.value)});
document.getElementById("policySelect").onchange = (e) => sendEvent({type: "set_policy", policy_mode: e.target.value});

canvas.addEventListener("click", (e) => {
  if (!latestSnap) return;
  const rect = canvas.getBoundingClientRect();
  const px = (e.clientX - rect.left) * (canvas.width / rect.width);
  const py = (e.clientY - rect.top) * (canvas.height / rect.height);
  const half = latestSnap.room_half_extent;
  const wx = (px / canvas.width) * (2 * half) - half;
  const wy = half - (py / canvas.height) * (2 * half);
  sendEvent({type: "move_elder", x: wx, y: wy});
});

function toPx(wx, wy, half) {
  const s = canvas.width / (2 * half);
  return [(wx + half) * s, (half - wy) * s, s];
}

function drawFace(expr) {
  const e = (expr || "neutral").toLowerCase();
  const svg = document.getElementById("espFace");
  let eyes = '<circle cx="38" cy="36" r="7" fill="#38bdf8"/><circle cx="82" cy="36" r="7" fill="#38bdf8"/>';
  let mouth = '<path d="M44 62 Q60 66 76 62" stroke="#e2e8f0" stroke-width="4" fill="none" stroke-linecap="round"/>';
  if (e === "love") {
    eyes = '<text x="38" y="44" font-size="22" text-anchor="middle" fill="#f43f5e">♥</text><text x="82" y="44" font-size="22" text-anchor="middle" fill="#f43f5e">♥</text>';
    mouth = '<path d="M40 58 Q60 76 80 58" stroke="#f43f5e" stroke-width="4.5" fill="none" stroke-linecap="round"/>';
  } else if (e === "wink") {
    eyes = '<path d="M28 38 Q38 26 48 38" stroke="#38bdf8" stroke-width="5" fill="none" stroke-linecap="round"/><circle cx="82" cy="36" r="7" fill="#38bdf8"/>';
    mouth = '<path d="M42 58 Q60 74 78 58" stroke="#22c55e" stroke-width="4.5" fill="none" stroke-linecap="round"/>';
  } else if (e === "happy" || e === "excited" || e === "playful") {
    eyes = '<path d="M28 38 Q38 26 48 38" stroke="#38bdf8" stroke-width="5" fill="none" stroke-linecap="round"/><path d="M72 38 Q82 26 92 38" stroke="#38bdf8" stroke-width="5" fill="none" stroke-linecap="round"/>';
    mouth = '<path d="M40 58 Q60 76 80 58" stroke="#22c55e" stroke-width="4.5" fill="none" stroke-linecap="round"/>';
  } else if (e === "sleepy") {
    eyes = '<path d="M28 38 L48 38 M72 38 L92 38" stroke="#94a3b8" stroke-width="4" stroke-linecap="round"/>';
    mouth = '<circle cx="60" cy="64" r="5" stroke="#94a3b8" stroke-width="3" fill="none"/>';
  } else if (e === "confused" || e === "working_hard") {
    eyes = '<circle cx="38" cy="34" r="7" fill="#38bdf8"/><circle cx="82" cy="40" r="5" fill="#38bdf8"/>';
    mouth = '<path d="M44 64 Q54 58 64 64 T80 62" stroke="#cbd5e1" stroke-width="3.5" fill="none" stroke-linecap="round"/>';
  } else if (e === "worried" || e === "sad" || e === "cry") {
    eyes = '<circle cx="38" cy="38" r="6" fill="#f59e0b"/><circle cx="82" cy="38" r="6" fill="#f59e0b"/><path d="M26 24 L46 30 M94 24 L74 30" stroke="#f59e0b" stroke-width="3.5" stroke-linecap="round"/>';
    mouth = '<path d="M42 68 Q60 56 78 68" stroke="#f59e0b" stroke-width="4" fill="none" stroke-linecap="round"/>';
  } else if (e === "surprised" || e === "angry" || e === "alert") {
    eyes = '<path d="M30 28 L46 44 M46 28 L30 44" stroke="#ef4444" stroke-width="4.5" stroke-linecap="round"/><path d="M74 28 L90 44 M90 28 L74 44" stroke="#ef4444" stroke-width="4.5" stroke-linecap="round"/>';
    mouth = '<ellipse cx="60" cy="64" rx="10" ry="8" stroke="#ef4444" stroke-width="4" fill="none"/>';
  }
  svg.innerHTML = eyes + mouth;
}

function renderRoom(s) {
  const half = s.room_half_extent;
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // 1m Grid
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let m = -Math.floor(half); m <= Math.floor(half); m++) {
    const [gx] = toPx(m, 0, half);
    const [, gy] = toPx(0, m, half);
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
  }

  // Obstacles
  for (const ob of s.obstacles) {
    const [ox, oy, scale] = toPx(ob.x, ob.y, half);
    ctx.fillStyle = "#334155";
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(ox, oy, ob.r * scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#cbd5e1"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(ob.label, ox, oy + 4);
  }

  // Trail
  const trail = s.robot.trail;
  if (trail.length > 1) {
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    trail.forEach(([tx, ty], i) => {
      const [px, py] = toPx(tx, ty, half);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Robot & FOV
  const [rx, ry, scale] = toPx(s.robot.x, s.robot.y, half);
  const gazeAngle = -(s.robot.yaw + s.robot.neck_yaw);

  // D435 FOV cone
  ctx.fillStyle = s.elder.visible ? "rgba(56, 189, 248, 0.14)" : "rgba(148, 163, 184, 0.08)";
  ctx.beginPath();
  ctx.moveTo(rx, ry);
  ctx.arc(rx, ry, s.fov_range_m * scale, gazeAngle - s.fov_half_rad, gazeAngle + s.fov_half_rad);
  ctx.closePath();
  ctx.fill();

  // Comfort & LiDAR danger rings
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(239, 68, 68, 0.55)";
  ctx.beginPath(); ctx.arc(rx, ry, s.lidar_stop_m * scale, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = "rgba(34, 197, 94, 0.30)";
  ctx.beginPath(); ctx.arc(rx, ry, s.comfort_dist_m * scale, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);

  // Elder
  const [ex, ey] = toPx(s.elder.x, s.elder.y, half);
  if (s.elder.falling) {
    const pulse = 18 + 6 * Math.sin(Date.now() * 0.015);
    ctx.strokeStyle = "rgba(239, 68, 68, 0.85)";
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(ex, ey, pulse, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.fillStyle = s.elder.falling ? "#ef4444" : (s.elder.mood >= 0.2 ? "#22c55e" : "#f59e0b");
  ctx.strokeStyle = s.elder.visible ? "#f8fafc" : "#64748b";
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(ex, ey, 0.25 * scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#f8fafc"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(s.elder.falling ? "어르신 (낙상!)" : "어르신", ex, ey - 20);

  // Robot body
  ctx.fillStyle = s.sensors.is_lifted ? "#f59e0b" : "#38bdf8";
  ctx.strokeStyle = "#e0f2fe";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(rx, ry, 0.16 * scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

  // Body heading arrow & Neck gaze ray
  const bodyAngle = -s.robot.yaw;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(rx, ry);
  ctx.lineTo(rx + Math.cos(bodyAngle) * 24, ry + Math.sin(bodyAngle) * 24); ctx.stroke();

  ctx.strokeStyle = "#fbbf24";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(rx, ry);
  ctx.lineTo(rx + Math.cos(gazeAngle) * 32, ry + Math.sin(gazeAngle) * 32); ctx.stroke();

  ctx.fillStyle = "#bae6fd"; ctx.font = "bold 12px sans-serif";
  ctx.fillText("모비", rx, ry + 24);
}

function renderSpark(hist) {
  const W = spark.width, H = spark.height;
  sctx.clearRect(0, 0, W, H);
  if (!hist || hist.length < 2) return;
  const minV = Math.min(-1.5, ...hist), maxV = Math.max(1.5, ...hist);
  const zeroY = H - ((0 - minV) / (maxV - minV)) * (H - 8) - 4;
  sctx.strokeStyle = "#334155"; sctx.beginPath(); sctx.moveTo(0, zeroY); sctx.lineTo(W, zeroY); sctx.stroke();

  sctx.strokeStyle = "#38bdf8"; sctx.lineWidth = 2; sctx.beginPath();
  hist.forEach((v, i) => {
    const x = (i / (hist.length - 1)) * (W - 8) + 4;
    const y = H - ((v - minV) / (maxV - minV)) * (H - 8) - 4;
    if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
  });
  sctx.stroke();
}

function renderAll(s) {
  renderRoom(s);
  renderSpark(s.viewer.reward_history);

  document.getElementById("policyLabel").textContent =
    `정책: ${s.viewer.policy_label}  |  스텝 ${s.metrics.step_count}/${s.metrics.max_steps} (${s.metrics.sim_time}s)`;
  document.getElementById("btnPause").textContent = s.viewer.paused ? "▶ 재생" : "⏸ 일시정지";
  document.getElementById("policySelect").value = s.viewer.policy_mode;

  const cmd = s.command;
  const sens = s.sensors;
  document.getElementById("exprText").textContent = cmd.esp32_expression;
  drawFace(cmd.esp32_expression);
  document.getElementById("intentBadge").textContent = INTENT_KO[cmd.intent] || cmd.intent;

  const banner = document.getElementById("shieldBanner");
  if (cmd.override_reason) {
    banner.classList.add("active");
    banner.textContent = `🛡️ Safety Shield 개입 중: ${cmd.override_reason}` +
      (cmd.stop_wheels ? " (바퀴 정지)" : "") +
      (!cmd.servo_torque_enable ? " (서보 토크 해제)" : "");
  } else {
    banner.classList.remove("active");
  }

  const sp = document.getElementById("speechBox");
  if (cmd.emergency_fall_alert) {
    sp.textContent = "🚨 응급 확인 모드: \"어르신 괜찮으세요?\" (보호자/대시보드 경보)";
  } else if (sens.is_speaking) {
    sp.textContent = "🗣️ 카나나(Kanana) + Typecast 말하기 진행 중 (중복 발화 잠금)";
  } else if (sens.head_touch || sens.body_touch) {
    sp.textContent = "🤗 쓰다듬기 터치 감지됨! (친밀도/기쁨 상승)";
  } else {
    sp.textContent = `🎤 대화 대기 중 (마지막 대화 ${sens.since_last_chat_min.toFixed(1)}분 전)`;
  }

  document.getElementById("valDist").textContent = `${s.elder.dist_m.toFixed(2)} m`;
  document.getElementById("barDist").style.width = `${Math.min(100, (s.elder.dist_m / 4.0) * 100)}%`;

  document.getElementById("valAge").textContent = `${sens.obs_age_sec.toFixed(2)} s`;
  document.getElementById("barAge").style.width = `${Math.min(100, (sens.obs_age_sec / 3.0) * 100)}%`;

  document.getElementById("valLidar").textContent = `${sens.min_lidar_dist_m.toFixed(2)} m`;
  const lidarBar = document.getElementById("barLidar");
  lidarBar.style.width = `${Math.min(100, (sens.min_lidar_dist_m / 3.0) * 100)}%`;
  lidarBar.style.background = sens.min_lidar_dist_m < 0.5 ? "#ef4444" : "#22c55e";

  document.getElementById("valEmo").textContent = `기쁨 ${sens.joy.toFixed(2)} / 걱정 ${sens.worry.toFixed(2)}`;
  document.getElementById("barJoy").style.width = `${Math.round(sens.joy * 100)}%`;

  document.getElementById("stEpRew").textContent = s.metrics.episode_reward.toFixed(1);
  document.getElementById("stShield").textContent = s.metrics.shield_overrides;
  document.getElementById("stColFall").textContent =
    `${s.metrics.total_collisions} / ${s.elder.falling ? (s.metrics.fall_verified ? "확인됨" : "탐색중") : "-"}`;
}

async function poll() {
  try {
    const res = await fetch("/api/state");
    latestSnap = await res.json();
    renderAll(latestSnap);
  } catch (e) {}
  setTimeout(poll, 80);
}
poll();
</script>
</body>
</html>
"""


def _make_handler(session: SimSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep console clean

        def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                self._send_json(session.get_snapshot())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/api/event":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                self._send_json(session.handle_event(payload))
            else:
                self.send_error(404)

    return Handler


def run_web(session: SimSession, host: str, port: int) -> None:
    """Run background simulation loop + ThreadingHTTPServer."""
    stop_event = threading.Event()

    def _sim_loop() -> None:
        while not stop_event.is_set():
            if not session.paused:
                session.step_once()
                delay = 0.1 / max(session.speed, 0.25)
            else:
                delay = 0.05
            time.sleep(delay)

    worker = threading.Thread(target=_sim_loop, daemon=True)
    worker.start()

    server = ThreadingHTTPServer((host, port), _make_handler(session))
    print(f"[SimViewer] Real-time Mobi Simulator running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()


def run_tk(session: SimSession) -> None:  # pragma: no cover - requires GUI display
    """Run native Windows Tkinter Canvas desktop simulator."""
    import tkinter as tk

    root = tk.Tk()
    root.title("모비(Mobi) 실시간 2D 시뮬레이터 (Tkinter)")
    root.configure(bg="#0f172a")

    size = 540
    canvas = tk.Canvas(root, width=size, height=size, bg="#0b1120", highlightthickness=1)
    canvas.pack(side=tk.LEFT, padx=12, pady=12)

    panel = tk.Frame(root, bg="#1e293b", padx=12, pady=12)
    panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=12, pady=12)

    info_var = tk.StringVar(value="초기화 중...")
    tk.Label(panel, textvariable=info_var, justify=tk.LEFT, bg="#1e293b", fg="#f1f5f9", font=("Consolas", 11)).pack(anchor="w")

    btn_frame = tk.Frame(panel, bg="#1e293b")
    btn_frame.pack(pady=12, fill=tk.X)
    tk.Button(btn_frame, text="낙상 발생", command=lambda: session.handle_event({"type": "fall"})).pack(fill=tk.X, pady=3)
    tk.Button(btn_frame, text="STM32 들어올림", command=lambda: session.handle_event({"type": "lift"})).pack(fill=tk.X, pady=3)
    tk.Button(btn_frame, text="터치", command=lambda: session.handle_event({"type": "touch"})).pack(fill=tk.X, pady=3)
    tk.Button(btn_frame, text="재생/일시정지", command=lambda: session.handle_event({"type": "toggle_pause"})).pack(fill=tk.X, pady=3)
    tk.Button(btn_frame, text="새 에피소드", command=lambda: session.handle_event({"type": "reset"})).pack(fill=tk.X, pady=3)

    def _on_click(event) -> None:
        half = session.env.ROOM_HALF_EXTENT
        wx = (event.x / size) * (2 * half) - half
        wy = half - (event.y / size) * (2 * half)
        session.handle_event({"type": "move_elder", "x": wx, "y": wy})

    canvas.bind("<Button-1>", _on_click)

    def _tick() -> None:
        snap = session.get_snapshot() if session.paused else session.step_once()
        half = snap["room_half_extent"]
        scale = size / (2 * half)
        px = lambda x, y: ((x + half) * scale, (half - y) * scale)

        canvas.delete("all")
        for ob in snap["obstacles"]:
            ox, oy = px(ob["x"], ob["y"])
            r = ob["r"] * scale
            canvas.create_oval(ox - r, oy - r, ox + r, oy + r, fill="#334155", outline="#64748b", width=2)
        ex, ey = px(snap["elder"]["x"], snap["elder"]["y"])
        er = 0.25 * scale
        ec = "#ef4444" if snap["elder"]["falling"] else "#22c55e"
        canvas.create_oval(ex - er, ey - er, ex + er, ey + er, fill=ec, outline="#f8fafc", width=2)

        rx, ry = px(snap["robot"]["x"], snap["robot"]["y"])
        rr = 0.16 * scale
        canvas.create_oval(rx - rr, ry - rr, rx + rr, ry + rr, fill="#38bdf8", outline="#e0f2fe", width=2)
        gaze = -(snap["robot"]["yaw"] + snap["robot"]["neck_yaw"])
        canvas.create_line(rx, ry, rx + math.cos(gaze) * 28, ry + math.sin(gaze) * 28, fill="#fbbf24", width=2)

        cmd = snap["command"]
        m = snap["metrics"]
        s = snap["sensors"]
        info_var.set(
            f"정책: {snap['viewer']['policy_label']}\n"
            f"스텝: {m['step_count']} ({m['sim_time']}s)\n"
            f"행동: {cmd['intent']}\n"
            f"표정: {cmd['esp32_expression']}\n"
            f"거리: {snap['elder']['dist_m']:.2f}m | LiDAR: {s['min_lidar_dist_m']:.2f}m\n"
            f"보상합: {m['episode_reward']:.1f}\n"
            f"Shield: {cmd['override_reason'] or '정상'}"
        )
        root.after(int(100 / max(session.speed, 0.25)), _tick)

    root.after(50, _tick)
    root.mainloop()


def export_sim_gif(session: SimSession, out_path: Path, steps: int = 80, trigger_fall_step: int = 35) -> Path:
    """Headless Pillow renderer saving a simulation rollout to an animated GIF."""
    frames: list[Image.Image] = []
    w, h = 480, 480
    for step in range(steps):
        if step == trigger_fall_step:
            session.handle_event({"type": "fall"})
        snap = session.step_once()
        half = snap["room_half_extent"]
        scale = w / (2 * half)

        def to_px(wx: float, wy: float) -> tuple[float, float]:
            return (wx + half) * scale, (half - wy) * scale

        img = Image.new("RGB", (w, h), (11, 17, 32))
        draw = ImageDraw.Draw(img)

        for ob in snap["obstacles"]:
            ox, oy = to_px(ob["x"], ob["y"])
            r = ob["r"] * scale
            draw.ellipse([ox - r, oy - r, ox + r, oy + r], fill=(51, 65, 85), outline=(100, 116, 139))

        ex, ey = to_px(snap["elder"]["x"], snap["elder"]["y"])
        er = 0.25 * scale
        ec = (239, 68, 68) if snap["elder"]["falling"] else (34, 197, 94)
        draw.ellipse([ex - er, ey - er, ex + er, ey + er], fill=ec, outline=(248, 250, 252))

        rx, ry = to_px(snap["robot"]["x"], snap["robot"]["y"])
        rr = 0.16 * scale
        draw.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], fill=(56, 189, 248), outline=(224, 242, 254))
        gaze = -(snap["robot"]["yaw"] + snap["robot"]["neck_yaw"])
        draw.line([rx, ry, rx + math.cos(gaze) * 26, ry + math.sin(gaze) * 26], fill=(251, 191, 36), width=3)

        cmd = snap["command"]
        draw.text(
            (10, 10),
            f"Step {snap['metrics']['step_count']} | {cmd['intent']} | {cmd['esp32_expression']}",
            fill=(241, 245, 249),
        )
        if cmd["override_reason"]:
            draw.text((10, 28), f"SHIELD: {cmd['override_reason']}", fill=(248, 113, 113))
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time Mobi 2D simulator viewer")
    parser.add_argument("--mode", choices=("web", "tk"), default="web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--policy", choices=("smart_demo", "storm", "ppo", "random"), default="smart_demo")
    parser.add_argument("--storm-ckpt", type=Path, default=None)
    parser.add_argument("--ppo-model", type=Path, default=None)
    parser.add_argument("--save-gif", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()

    session = SimSession(policy_mode=args.policy, storm_ckpt=args.storm_ckpt, ppo_model=args.ppo_model)
    if args.save_gif is not None:
        out = export_sim_gif(session, args.save_gif, steps=args.steps)
        print(f"[SimViewer] Saved GIF rollout to {out}")
        return 0
    if args.mode == "tk":
        run_tk(session)
    else:
        run_web(session, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

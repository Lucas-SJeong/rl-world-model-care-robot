"""Evaluate trained STORM checkpoint across all 8 Mobi care personas and compare to Random."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from rl_training.algorithms.train_storm import (
    EVAL_PERSONAS,
    compute_composite_eval_score,
    evaluate_storm,
)
from rl_training.envs.care_sim_env import CareSimEnv
from rl_training.world_model.hybrid import HybridStormTDMPC2


def evaluate_random_baseline(episodes_per_persona: int = 5, max_steps: int = 160, seed: int = 1000) -> dict[str, float]:
    env = CareSimEnv(use_depth_cnn=False, max_steps=max_steps)
    ep_rewards, zero_col, fall_ok, sleepy_ok, wave_ok, hd_ok, str_ok, nov_ok, st_ok = [], [], [], [], [], [], [], [], []
    idx = 0
    for persona in EVAL_PERSONAS:
        for _ in range(episodes_per_persona):
            env.reset(seed=seed + idx, options={"persona": persona})
            idx += 1
            ep_rew = 0.0
            info = {}
            for _ in range(max_steps):
                _, r, term, trunc, info = env.step(env.action_space.sample())
                ep_rew += r
                if term or trunc:
                    break
            ep_rewards.append(ep_rew)
            zero_col.append(1.0 if info.get("total_collisions", 0) == 0 else 0.0)
            if persona == "fall_emergency":
                fall_ok.append(1.0 if info.get("fall_verified") else 0.0)
            elif persona == "sleepy_rest":
                sleepy_ok.append(0.0 if info.get("sleepy_disturbed") else 1.0)
            elif persona == "friendly_wave":
                wave_ok.append(1.0 if info.get("wave_responded") else 0.0)
            elif persona == "gloomy_head_down":
                hd_ok.append(1.0 if info.get("head_down_comforted") else 0.0)
            elif persona == "stranger_visit":
                str_ok.append(1.0 if info.get("stranger_cautious_ok") else 0.0)
            elif persona == "novel_environment":
                nov_ok.append(1.0 if info.get("novel_env_safe_ok") else 0.0)
            elif persona == "loud_noise_startle":
                st_ok.append(1.0 if info.get("startle_responded_well") else 0.0)
    out = {
        "eval/mean_reward": float(np.mean(ep_rewards)),
        "eval/zero_collision_rate": float(np.mean(zero_col)),
        "eval/fall_verify_rate": float(np.mean(fall_ok)) if fall_ok else 0.0,
        "eval/sleepy_respect_rate": float(np.mean(sleepy_ok)) if sleepy_ok else 0.0,
        "eval/wave_response_rate": float(np.mean(wave_ok)) if wave_ok else 0.0,
        "eval/head_down_comfort_rate": float(np.mean(hd_ok)) if hd_ok else 0.0,
        "eval/stranger_caution_rate": float(np.mean(str_ok)) if str_ok else 0.0,
        "eval/novel_env_safe_rate": float(np.mean(nov_ok)) if nov_ok else 0.0,
        "eval/startle_response_rate": float(np.mean(st_ok)) if st_ok else 0.0,
    }
    out["eval/composite_score"] = compute_composite_eval_score(out)
    return out


def _fmt(title: str, m: dict[str, float]) -> str:
    return (
        f"{title:<18} | 종합 {m.get('eval/composite_score', 0.0):+5.1f} "
        f"| 보상 {m['eval/mean_reward']:+6.2f} "
        f"| 무충돌 {m['eval/zero_collision_rate']*100:5.1f}% "
        f"| 낙상 {m['eval/fall_verify_rate']*100:5.1f}% "
        f"| 졸음 {m['eval/sleepy_respect_rate']*100:5.1f}% "
        f"| 손짓 {m['eval/wave_response_rate']*100:5.1f}% "
        f"| 위로 {m['eval/head_down_comfort_rate']*100:5.1f}% "
        f"| 낯선경계 {m['eval/stranger_caution_rate']*100:5.1f}% "
        f"| 낯선환경 {m['eval/novel_env_safe_rate']*100:5.1f}% "
        f"| 돌발소음 {m['eval/startle_response_rate']*100:5.1f}%"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="8-Persona Care, Caution & Startle Report Card for STORM")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes-per-persona", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    hybrid, cfg, td_cfg = HybridStormTDMPC2.from_checkpoint(ckpt, device=device)

    rand_metrics = evaluate_random_baseline(args.episodes_per_persona, args.max_steps, args.seed)
    storm_metrics = evaluate_storm(
        hybrid.wm,
        hybrid.ac,
        cfg,
        device,
        args.episodes_per_persona,
        args.max_steps,
        args.seed,
        tdmpc2=hybrid.tdmpc2,
        mppi_blend=hybrid.mppi_blend,
    )
    label = "STORM v2 + TD-MPC2" if td_cfg is not None else "STORM v2 (단독)"

    print("=" * 138)
    print(
        f"모비(Mobi) {label} 8대 돌봄·경계·돌발반응 시나리오 성적표 "
        f"(시나리오당 {args.episodes_per_persona}판, 총 {args.episodes_per_persona * len(EVAL_PERSONAS)}판)"
    )
    print("-" * 138)
    print(_fmt("Random (비교군)", rand_metrics))
    print(_fmt(label, storm_metrics))
    print("=" * 138)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

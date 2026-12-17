"""Hierarchical STORM v2 + Intent-Conditioned TD-MPC2 Safe-MPPI Unified Coordinator.

Architecture (Zero-Conflict Two-Timescale Division of Labor):
  1. High-Level STORM v2 (Causal Transformer + Categorical Latents + 64x64 Depth CNN):
     - Maintains long episodic context (`context_len = 32..64`), computes real-time novelty
       `wm_surprise = tanh(KL(post || prev_prior) / 1.5)`, forecasts 52D prior state for
       identity inference & behind-wall elder tracking, selects discrete `intent[6]`, and
       proposes continuous action prior `a_storm[5]`.
  2. Low-Level TD-MPC2 (SimNorm Implicit WM + Two-Hot Twin-Q + Explicit Safety Cost + Safe-MPPI):
     - Conditioned on `(state[52], intent_onehot[6])`, warm-started by `a_storm[5]`, performs
       short-horizon (`H=3..5`) constraint-aware Safe-MPPI optimization to output smooth,
       collision-free, anti-tipping refined continuous controls `a_cont*[5]`.
  3. Joint Co-Training:
     - Both models train simultaneously from the exact same `EpisodeReplayBuffer` and save
       into a single unified checkpoint (`.pt`), remaining 100% backward compatible with
       STORM-only checkpoints & Jetson Orin ONNX export.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl_training.common.schema import CONT_ACTION_DIM, NUM_INTENTS, STATE_DIM, TOTAL_ACTION_DIM
from rl_training.world_model.expressive_motion import ExpressiveMotionOutput, ExpressiveStyleScheduler
from rl_training.world_model.storm import (
    StormActorCritic,
    StormConfig,
    StormWorldModel,
    load_storm_checkpoint,
)
from rl_training.world_model.tdmpc2 import (
    SafeMPPIPlanner,
    TDMPC2Config,
    TDMPC2WorldModel,
)


def build_tdmpc2_config(raw_cfg: dict[str, Any]) -> TDMPC2Config:
    """Build intent-conditioned TDMPC2Config aligned with YAML config & STORM discrete intents."""
    obs_cfg = raw_cfg.get("observation", {})
    td_cfg = raw_cfg.get("tdmpc2", {})
    return TDMPC2Config(
        state_dim=int(obs_cfg.get("state_dim", STATE_DIM)),
        intent_dim=NUM_INTENTS,
        action_dim=CONT_ACTION_DIM,
        latent_dim=int(td_cfg.get("latent_dim", 128)),
        mlp_dim=int(td_cfg.get("mlp_dim", 256)),
        horizon=int(td_cfg.get("horizon", 3)),
        num_samples=int(td_cfg.get("num_samples", 128)),
        num_iterations=int(td_cfg.get("num_iterations", 3)),
        num_elites=int(td_cfg.get("num_elites", 16)),
        temperature=float(td_cfg.get("temperature", 0.5)),
        gamma=float(td_cfg.get("gamma", 0.99)),
        safety_cost_weight=float(td_cfg.get("safety_cost_weight", 10.0)),
        lr=float(td_cfg.get("lr", 3.0e-4)),
        action_smooth_weight=float(td_cfg.get("action_smooth_weight", 0.05)),
        mppi_blend=float(td_cfg.get("mppi_blend", 0.80)),
    )


def extract_intent_onehot(actions: torch.Tensor) -> torch.Tensor:
    """Convert raw 11D action tensor's first 6 intent scores into clean one-hot (..., 6)."""
    idx = actions[..., :NUM_INTENTS].argmax(dim=-1)
    return F.one_hot(idx, num_classes=NUM_INTENTS).to(dtype=actions.dtype)


def load_tdmpc2_checkpoint(
    tdmpc2: TDMPC2WorldModel,
    ckpt: dict[str, Any],
) -> tuple[int, int]:
    """Load `tdmpc2_state_dict` safely if present in a unified STORM+TD-MPC2 checkpoint."""
    src = ckpt.get("tdmpc2_state_dict")
    if not isinstance(src, dict):
        return 0, 0
    dst = tdmpc2.state_dict()
    filtered = {}
    loaded, skipped = 0, 0
    skip_buffers = {
        "expressive_policy.emotion_anchors",
        "expressive_policy.emotion_radii",
        "expressive_policy.style_basis",
    }
    src_td_cfg = ckpt.get("tdmpc2_config", {})
    old_intent_dim = int(src_td_cfg.get("intent_dim", tdmpc2.cfg.intent_dim)) if isinstance(src_td_cfg, dict) else int(tdmpc2.cfg.intent_dim)
    for k, v in src.items():
        if k in skip_buffers:
            skipped += 1
            continue
        if k not in dst:
            skipped += 1
            continue
        dst_t = dst[k]
        if tuple(v.shape) == tuple(dst_t.shape):
            filtered[k] = v
            loaded += 1
        elif (
            k == "encoder.0.weight"
            and v.ndim == 2
            and dst_t.ndim == 2
            and v.shape[0] == dst_t.shape[0]
            and v.shape[1] < dst_t.shape[1]
            and old_intent_dim == tdmpc2.cfg.intent_dim
        ):
            # Lossless state-dim upgrade (e.g. [state(52), intent(6)] -> [state(60), intent(6)])!
            old_sdim = v.shape[1] - old_intent_dim
            new_sdim = dst_t.shape[1] - tdmpc2.cfg.intent_dim
            if old_sdim > 0 and new_sdim > old_sdim:
                upgraded = torch.zeros_like(dst_t)
                upgraded[:, :old_sdim] = v[:, :old_sdim].to(device=dst_t.device, dtype=dst_t.dtype)
                if old_intent_dim > 0:
                    upgraded[:, new_sdim:] = v[:, old_sdim:].to(device=dst_t.device, dtype=dst_t.dtype)
                filtered[k] = upgraded
                loaded += 1
            else:
                skipped += 1
        else:
            skipped += 1
    tdmpc2.load_state_dict(filtered, strict=False)
    if not any(k.startswith("target_q1.") for k in src):
        tdmpc2.update_target_q(tau=1.0)
    return loaded, skipped


@dataclass
class HybridStepOutput:
    """Structured output of one 10 Hz Hybrid STORM v2 + TD-MPC2 inference step."""

    action: np.ndarray  # (11,) final fused [intent_oh(6), cont_refined(5)]
    online_surprise: float
    decoded_prior: np.ndarray  # (52,) 1-step STORM prior prediction
    future_decoded: list[np.ndarray]  # multi-step STORM imagined path
    next_token_history: torch.Tensor
    next_prior_logits: torch.Tensor
    tdmpc2_info: dict[str, float]
    expressive_motion: ExpressiveMotionOutput | None = None


class HybridStormTDMPC2:
    """Coordinates STORM v2 (high-level intent + memory + KL) with TD-MPC2 Safe-MPPI (low-level continuous)."""

    def __init__(
        self,
        wm: StormWorldModel,
        ac: StormActorCritic,
        tdmpc2: TDMPC2WorldModel | None = None,
        mppi_blend: float | None = None,
        use_safe_mppi: bool = True,
        style_seed: int | None = None,
    ) -> None:
        self.wm = wm
        self.ac = ac
        self.tdmpc2 = tdmpc2
        self.planner = SafeMPPIPlanner(tdmpc2) if (tdmpc2 is not None and use_safe_mppi) else None
        self.style_scheduler = ExpressiveStyleScheduler(seed=style_seed)
        self.mppi_blend = (
            float(mppi_blend)
            if mppi_blend is not None
            else (float(tdmpc2.cfg.mppi_blend) if tdmpc2 is not None else 0.0)
        )

    def reset_episode(self, seed: int | None = None) -> None:
        """Reset expressive anti-repetition style scheduler cleanly at episode boundaries."""
        self.style_scheduler.reset(seed=seed)

    @torch.no_grad()
    def act(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        token_history: torch.Tensor,
        prev_prior_logits: torch.Tensor,
        depth_grid: torch.Tensor | None = None,
        deterministic: bool = True,
        future_horizon: int = 1,
        mppi_weight: float | None = None,
        sim_time: float = 0.0,
        emotion_weights: np.ndarray | torch.Tensor | None = None,
        command_stance_id: int = 0,
    ) -> HybridStepOutput:
        """Execute one hierarchical tick: STORM v2 intent/context -> TD-MPC2 Safe-MPPI continuous refinement."""
        wm_raw = getattr(self.wm, "_orig_mod", self.wm)
        ac_raw = getattr(self.ac, "_orig_mod", self.ac)
        cfg = wm_raw.cfg

        # Auto-adapt state width if a legacy 52D model evaluates inside a 60D environment
        wm_state = state[..., : cfg.state_dim] if state.shape[-1] > cfg.state_dim else state
        post_logits = wm_raw.encode_posterior_logits(wm_state, depth_grid)
        z_flat, post_probs = wm_raw.sample_stoch(post_logits, deterministic=deterministic)

        unimix = 0.01 / float(cfg.stoch_classes)
        prior_u = 0.99 * torch.softmax(prev_prior_logits, dim=-1) + unimix
        kl_val = (
            post_probs * (torch.log(post_probs.clamp_min(1e-6)) - torch.log(prior_u.clamp_min(1e-6)))
        ).sum(dim=-1).mean()
        online_surprise = float(torch.tanh(kl_val.clamp_min(0.0) / 1.5).item())

        tok = wm_raw.encode_tokens(z_flat, prev_action).unsqueeze(1)
        next_history = torch.cat([token_history[:, 1:, :], tok], dim=1)
        h_t = wm_raw.run_transformer(next_history)[:, -1, :]
        feat = torch.cat([h_t, z_flat], dim=-1)
        act_t, _, _ = ac_raw.sample_action(feat, deterministic=deterministic)

        # Refine the 5D continuous sub-action via TD-MPC2 Safe-MPPI conditioned on STORM's intent & prior!
        blend = float(self.mppi_blend if mppi_weight is None else mppi_weight)
        td_info: dict[str, float] = {}
        intent_oh = extract_intent_onehot(act_t)
        if self.planner is not None and blend > 1e-4:
            storm_cont = act_t[:, NUM_INTENTS:]
            prev_cont = prev_action[:, NUM_INTENTS:]
            # Adapt safety penalty dynamically from robot's current caution (obs[47]),
            # but NEVER amplify stranger-caution drag when RL is checking a fall or fall_prob/worry is high!
            caution_now = float(torch.clamp(state[0, 47], 0.0, 1.0).item())
            fall_prob_now = float(torch.clamp(state[0, 8], 0.0, 1.0).item())
            worry_now = float(torch.clamp(state[0, 28], 0.0, 1.0).item())
            is_check_fall = bool(int(act_t[0, :NUM_INTENTS].argmax().item()) == 4)
            caution_scale = 1.0 if (is_check_fall or fall_prob_now >= 0.45 or worry_now >= 0.65) else (1.0 + 1.5 * caution_now)
            td_sdim = int(self.tdmpc2.cfg.state_dim) if self.tdmpc2 is not None else state.shape[-1]
            td_state = state[..., :td_sdim] if state.shape[-1] > td_sdim else state
            mppi_cont, td_info = self.planner.plan(
                td_state,
                intent=intent_oh,
                storm_prior_action=storm_cont,
                prev_action=prev_cont,
                caution_scale=caution_scale,
                return_info=True,
            )
            fused_cont = torch.clamp((1.0 - blend) * storm_cont + blend * mppi_cont, -1.0, 1.0)
            act_t = torch.cat([act_t[:, :NUM_INTENTS], fused_cont], dim=-1)

        # Sample continuous-intersection multi-modal 6-DOF expressive motion from TD-MPC2's RL actor
        expr_out: ExpressiveMotionOutput | None = None
        if self.tdmpc2 is not None:
            exp_gain = float((torch.clamp(act_t[0, NUM_INTENTS + 3], -1.0, 1.0).item() + 1.0) * 0.5)
            caution_val = float(torch.clamp(state[0, 47], 0.0, 1.0).item())
            # Strictly gate arm trembling to EXTREME fear only (never tremble in moderate tension or happiness!)
            if emotion_weights is not None:
                ew_arr = (
                    emotion_weights.detach().cpu().numpy().reshape(-1)
                    if isinstance(emotion_weights, torch.Tensor)
                    else np.asarray(emotion_weights, dtype=np.float32).reshape(-1)
                )
                if ew_arr.size >= 9:
                    org_fear = float(ew_arr[7])
                    org_happy = float(ew_arr[8])
                    tremble_val = (
                        float(np.clip((org_fear - 0.84) / 0.16, 0.45, 1.0))
                        if (org_fear >= 0.86 and org_happy < 0.38)
                        else 0.0
                    )
                else:
                    tremble_val = float(np.clip((caution_val - 0.84) / 0.16, 0.0, 1.0)) if caution_val >= 0.86 else 0.0
            else:
                tremble_val = float(np.clip((caution_val - 0.84) / 0.16, 0.0, 1.0)) if caution_val >= 0.86 else 0.0
            td_sdim = int(self.tdmpc2.cfg.state_dim)
            td_state = state[..., :td_sdim] if state.shape[-1] > td_sdim else state
            expr_out = self.tdmpc2.sample_expressive_motion(
                state=td_state,
                intent=intent_oh,
                scheduler=self.style_scheduler,
                now_sec=sim_time,
                expressiveness=exp_gain,
                tremble_intensity=tremble_val,
                emotion_weights=emotion_weights,
                stance_id=int(command_stance_id),
                stochastic=True,
            )
            td_info["expr/regime_id"] = float(expr_out.emotion_regime_id)
            td_info["expr/style_id"] = float(expr_out.style_id)
            td_info["expr/stance_id"] = float(command_stance_id)

        # Predict STORM prior state using the FINAL executed hybrid action (keeps WM 100% consistent!)
        next_prior_logits, decoded_prior_t, h_f, z_f, ctx_f = wm_raw.predict_prior_state(
            h_t, z_flat, act_t, next_history
        )
        decoded_now = decoded_prior_t.squeeze(0).cpu().numpy().astype(np.float32)
        future_decoded: list[np.ndarray] = [decoded_now]
        for _ in range(max(0, future_horizon - 1)):
            a_f, _, _ = ac_raw.sample_action(torch.cat([h_f, z_f], dim=-1), deterministic=True)
            _, dec_f_t, h_f, z_f, ctx_f = wm_raw.predict_prior_state(h_f, z_f, a_f, ctx_f)
            future_decoded.append(dec_f_t.squeeze(0).cpu().numpy().astype(np.float32))

        return HybridStepOutput(
            action=act_t.squeeze(0).cpu().numpy().astype(np.float32),
            online_surprise=online_surprise,
            decoded_prior=decoded_now,
            future_decoded=future_decoded,
            next_token_history=next_history,
            next_prior_logits=next_prior_logits,
            tdmpc2_info=td_info,
            expressive_motion=expr_out,
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict[str, Any],
        device: torch.device,
        use_safe_mppi: bool = True,
        mppi_blend: float | None = None,
    ) -> tuple["HybridStormTDMPC2", StormConfig, TDMPC2Config | None]:
        """Instantiate HybridStormTDMPC2 from a unified `.pt` checkpoint (supports legacy STORM-only too)."""
        storm_cfg = StormConfig.from_dict(ckpt["storm_config"])
        wm = StormWorldModel(storm_cfg).to(device)
        ac = StormActorCritic(storm_cfg).to(device)
        load_storm_checkpoint(wm, ac, ckpt)

        td_cfg: TDMPC2Config | None = None
        td_model: TDMPC2WorldModel | None = None
        eff_blend = mppi_blend
        if "tdmpc2_config" in ckpt and "tdmpc2_state_dict" in ckpt:
            td_cfg = TDMPC2Config.from_dict(ckpt["tdmpc2_config"])
            td_model = TDMPC2WorldModel(td_cfg).to(device)
            load_tdmpc2_checkpoint(td_model, ckpt)
            if eff_blend is None:
                # Smoothly gate MPPI authority by TD-MPC2 training maturity so early checkpoints stay safe
                td_upd = int(ckpt.get("tdmpc2_updates", 200))
                maturity = min(1.0, max(0.0, td_upd / 200.0))
                eff_blend = float(td_cfg.mppi_blend) * maturity
        return cls(wm, ac, td_model, mppi_blend=eff_blend, use_safe_mppi=use_safe_mppi), storm_cfg, td_cfg

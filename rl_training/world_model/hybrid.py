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

import math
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
    """Build intent-conditioned TDMPC2Config forwarding all valid YAML hyperparameters."""
    obs_cfg = raw_cfg.get("observation", {}) or {}
    td_cfg = dict(raw_cfg.get("tdmpc2", {}) or {})
    td_cfg["state_dim"] = int(obs_cfg.get("state_dim", STATE_DIM))
    td_cfg["intent_dim"] = NUM_INTENTS
    td_cfg["action_dim"] = CONT_ACTION_DIM
    defaults = TDMPC2Config()
    for k, v in list(td_cfg.items()):
        if not hasattr(defaults, k) or v is None:
            continue
        dv = getattr(defaults, k)
        if isinstance(dv, bool):
            td_cfg[k] = bool(v)
        elif isinstance(dv, int):
            td_cfg[k] = int(v)
        elif isinstance(dv, float):
            td_cfg[k] = float(v)
    return TDMPC2Config.from_dict(td_cfg)


def sample_clean_random_action(rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample an 11D warmup action matching policy encoding: {-1, +1} one-hot intent + [-1, 1] cont."""
    gen = rng if rng is not None else np.random.default_rng()
    act = np.full((TOTAL_ACTION_DIM,), -1.0, dtype=np.float32)
    intent_idx = int(gen.integers(0, NUM_INTENTS))
    act[intent_idx] = 1.0
    act[NUM_INTENTS:] = gen.uniform(-1.0, 1.0, size=(CONT_ACTION_DIM,)).astype(np.float32)
    return act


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
    twohot_range_changed = isinstance(src_td_cfg, dict) and (
        abs(float(src_td_cfg.get("twohot_low", tdmpc2.cfg.twohot_low)) - float(tdmpc2.cfg.twohot_low)) > 1e-6
        or abs(float(src_td_cfg.get("twohot_high", tdmpc2.cfg.twohot_high)) - float(tdmpc2.cfg.twohot_high)) > 1e-6
    )
    twohot_head_prefixes = ("reward_head.3.", "q1.3.", "q2.3.", "target_q1.3.", "target_q2.3.")
    for k, v in src.items():
        if k in skip_buffers or (twohot_range_changed and k.startswith(twohot_head_prefixes)):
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
    if twohot_range_changed or not any(k.startswith("target_q1.") for k in filtered):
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
    behavior_log_prob: float = 0.0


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
        """Reset expressive style scheduler & Safe-MPPI warm-start cleanly at episode boundaries."""
        self.style_scheduler.reset(seed=seed)
        if self.planner is not None:
            self.planner.reset()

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
        intent_epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
        force_action: np.ndarray | torch.Tensor | None = None,
        compute_expressive: bool = True,
        compute_mppi_info: bool = True,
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
        prior_u = 0.99 * torch.softmax(prev_prior_logits.float(), dim=-1) + unimix
        post_f = post_probs.float()
        kl_val = (
            post_f * (torch.log(post_f.clamp_min(1e-6)) - torch.log(prior_u.clamp_min(1e-6)))
        ).sum(dim=-1).mean()
        online_surprise = float(torch.tanh(kl_val.clamp_min(0.0) / 1.5).item())

        tok = wm_raw.encode_tokens(z_flat, prev_action).unsqueeze(1)
        next_history = torch.cat([token_history[:, 1:, :], tok], dim=1)
        h_t = wm_raw.run_transformer(next_history)[:, -1, :]
        feat = torch.cat([h_t, z_flat], dim=-1)

        td_info: dict[str, float] = {}
        if force_action is not None:
            act_t = (
                force_action.to(device=state.device, dtype=state.dtype)
                if isinstance(force_action, torch.Tensor)
                else torch.as_tensor(force_action, device=state.device, dtype=state.dtype)
            )
            if act_t.ndim == 1:
                act_t = act_t.unsqueeze(0)
            beh_log_prob = -math.log(float(NUM_INTENTS))
            intent_oh = extract_intent_onehot(act_t)
        else:
            act_t, disc_lp, intent_probs = ac_raw.sample_action_with_disc_log_prob(
                feat, deterministic=deterministic
            )
            eps = 0.0 if deterministic else float(np.clip(intent_epsilon, 0.0, 1.0))
            if eps > 0.0:
                gen = rng if rng is not None else np.random.default_rng()
                if float(gen.random()) < eps:
                    chosen_idx = int(gen.integers(0, NUM_INTENTS))
                    act_t = act_t.clone()
                    act_t[:, :NUM_INTENTS] = -1.0
                    act_t[:, chosen_idx] = 1.0
                else:
                    chosen_idx = int(act_t[0, :NUM_INTENTS].argmax().item())
                p_pi = float(intent_probs[0, chosen_idx].item())
                p_mix = (1.0 - eps) * p_pi + eps / float(NUM_INTENTS)
                beh_log_prob = math.log(max(p_mix, 1e-8))
            else:
                beh_log_prob = float(disc_lp[0].item())

            # Refine the 5D continuous sub-action via TD-MPC2 Safe-MPPI conditioned on the FINAL intent & prior
            blend = float(self.mppi_blend if mppi_weight is None else mppi_weight)
            intent_oh = extract_intent_onehot(act_t)
            if self.planner is not None and blend > 1e-4:
                storm_cont = act_t[:, NUM_INTENTS:]
                prev_cont = prev_action[:, NUM_INTENTS:]
                caution_now = float(torch.clamp(state[0, 47], 0.0, 1.0).item())
                fall_prob_now = float(torch.clamp(state[0, 8], 0.0, 1.0).item())
                worry_now = float(torch.clamp(state[0, 28], 0.0, 1.0).item())
                is_check_fall = bool(int(act_t[0, :NUM_INTENTS].argmax().item()) == 4)
                caution_scale = 1.0 if (is_check_fall or fall_prob_now >= 0.45 or worry_now >= 0.65) else (1.0 + 1.5 * caution_now)
                td_sdim = int(self.tdmpc2.cfg.state_dim) if self.tdmpc2 is not None else state.shape[-1]
                td_state = state[..., :td_sdim] if state.shape[-1] > td_sdim else state
                plan_res = self.planner.plan(
                    td_state,
                    intent=intent_oh,
                    storm_prior_action=storm_cont,
                    prev_action=prev_cont,
                    caution_scale=caution_scale,
                    return_info=compute_mppi_info,
                )
                if compute_mppi_info:
                    mppi_cont, td_info = plan_res  # type: ignore[misc]
                else:
                    mppi_cont = plan_res  # type: ignore[assignment]
                fused_cont = torch.clamp((1.0 - blend) * storm_cont + blend * mppi_cont, -1.0, 1.0)
                act_t = torch.cat([act_t[:, :NUM_INTENTS], fused_cont], dim=-1)

        # Sample continuous-intersection multi-modal 6-DOF expressive motion from TD-MPC2's RL actor
        expr_out: ExpressiveMotionOutput | None = None
        if self.tdmpc2 is not None and compute_expressive:
            exp_gain = float((torch.clamp(act_t[0, NUM_INTENTS + 3], -1.0, 1.0).item() + 1.0) * 0.5)
            caution_val = float(torch.clamp(state[0, 47], 0.0, 1.0).item())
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
                stochastic=not deterministic,
            )
            td_info["expr/regime_id"] = float(expr_out.emotion_regime_id)
            td_info["expr/style_id"] = float(expr_out.style_id)
            td_info["expr/stance_id"] = float(command_stance_id)

        # Predict STORM prior state using the FINAL executed hybrid/explored action (zero WM shift)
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
            behavior_log_prob=float(beh_log_prob),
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


def joint_update_step(
    *,
    wm: StormWorldModel,
    ac: StormActorCritic,
    wm_opt: torch.optim.Optimizer,
    ac_opt: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    scaler_storm: torch.amp.GradScaler,
    tdmpc2: TDMPC2WorldModel | None = None,
    tdmpc2_cfg: TDMPC2Config | None = None,
    td_model_opt: torch.optim.Optimizer | None = None,
    td_pi_opt: torch.optim.Optimizer | None = None,
    scaler_td: torch.amp.GradScaler | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, float], bool]:
    """Run one shared STORM v2 + multi-window TD-MPC2 co-training step on a replay batch.

    Returns (merged_metrics, tdmpc2_updated).
    """
    term_flags = batch.get("terminated", batch["done"])
    beh_lp = batch.get("behavior_log_prob")

    wm_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        wm_loss, wm_metrics, h_seq, z_seq, tok_seq = wm.compute_world_model_loss(
            batch["state"],
            batch["prev_action"],
            batch["action"],
            batch["reward"],
            term_flags,
            depth_grids=batch.get("depth_grid"),
        )
    scaler_storm.scale(wm_loss).backward()
    scaler_storm.unscale_(wm_opt)
    torch.nn.utils.clip_grad_norm_(wm.parameters(), 100.0)
    scaler_storm.step(wm_opt)

    ac_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        actor_loss, critic_loss, ac_metrics = ac.compute_imagination_losses(
            wm,
            tok_seq,
            h_seq,
            z_seq,
            real_actions=batch["action"],
            real_rewards=batch["reward"],
            real_dones=term_flags,
            real_behavior_log_probs=beh_lp,
        )
        ac_total = actor_loss + critic_loss
    scaler_storm.scale(ac_total).backward()
    scaler_storm.unscale_(ac_opt)
    torch.nn.utils.clip_grad_norm_(ac.parameters(), 100.0)
    scaler_storm.step(ac_opt)
    scaler_storm.update()
    getattr(ac, "_orig_mod", ac).update_target_critic()

    td_metrics: dict[str, float] = {}
    td_did_update = False
    if tdmpc2 is not None and td_model_opt is not None and td_pi_opt is not None and tdmpc2_cfg is not None:
        seq_len = int(batch["state"].shape[1])
        h_win = min(int(tdmpc2_cfg.horizon) + 1, seq_len)
        max_t0 = max(1, seq_len - h_win + 1)
        k_win = min(max(1, int(tdmpc2_cfg.num_train_windows)), max_t0)
        gen = rng if rng is not None else np.random.default_rng()
        if k_win == 1:
            starts = [int(gen.integers(0, max_t0))]
        else:
            # Stratified offsets covering the entire sequence window without duplicates
            starts = sorted(int(x) for x in gen.choice(max_t0, size=k_win, replace=False).tolist())

        st_td = torch.cat([batch["state"][:, s : s + h_win] for s in starts], dim=0)
        act_td = torch.cat([batch["action"][:, s : s + h_win] for s in starts], dim=0)
        prev_td = torch.cat([batch["prev_action"][:, s : s + h_win] for s in starts], dim=0)
        rew_td = torch.cat([batch["reward"][:, s : s + h_win] for s in starts], dim=0)
        term_td = torch.cat([term_flags[:, s : s + h_win] for s in starts], dim=0)
        intent_td = extract_intent_onehot(act_td)
        cont_td = act_td[:, :, NUM_INTENTS:]
        prev_cont_td = prev_td[:, :, NUM_INTENTS:]

        eff_scaler = scaler_td if scaler_td is not None else scaler_storm
        td_model_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            td_loss, td_m, z_td_seq = tdmpc2.compute_model_loss(
                st_td, cont_td, rew_td, term_td, prev_cont_actions=prev_cont_td, intents=intent_td
            )
        eff_scaler.scale(td_loss).backward()
        eff_scaler.unscale_(td_model_opt)
        torch.nn.utils.clip_grad_norm_(tdmpc2.model_parameters(), 20.0)
        eff_scaler.step(td_model_opt)

        # Softly anchor TD-MPC2 policy_prior to STORM actor's continuous mean across all K windows
        h_roll = int(z_td_seq.shape[1])
        with torch.no_grad():
            ac_raw = getattr(ac, "_orig_mod", ac)
            h_td = torch.cat([h_seq[:, s : s + h_roll] for s in starts], dim=0)
            z_td = torch.cat([z_seq[:, s : s + h_roll] for s in starts], dim=0)
            _, storm_cont_anchor, _ = ac_raw.forward_actor(torch.cat([h_td, z_td], dim=-1))
        td_pi_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            td_pi_loss, td_pi_m = tdmpc2.compute_policy_loss(
                z_td_seq, storm_cont_prior=storm_cont_anchor, states=st_td
            )
        eff_scaler.scale(td_pi_loss).backward()
        eff_scaler.unscale_(td_pi_opt)
        torch.nn.utils.clip_grad_norm_(tdmpc2.policy_parameters(), 20.0)
        eff_scaler.step(td_pi_opt)
        eff_scaler.update()
        tdmpc2.update_target_q()
        td_metrics = {**td_m, **td_pi_m}
        td_did_update = True

    return {**wm_metrics, **ac_metrics, **td_metrics}, td_did_update

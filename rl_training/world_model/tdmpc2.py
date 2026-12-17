"""TD-MPC2 (SimNorm Decoder-Free Latent Dynamics + Two-Hot Distributional Q + Safe-MPPI).

Designed for hierarchical fusion with STORM v2 (`HybridStormTDMPC2`):
  - STORM v2 owns long-context episodic memory (Causal Transformer), online KL novelty (`wm_surprise`),
    52D prior state prediction (identity inference / behind-wall tracking), discrete high-level intent (6D),
    and a continuous policy prior (`a_storm[5]`).
  - TD-MPC2 owns short-horizon (`H=3..5`) continuous control refinement (`a_cont*[5]`: target distance offset,
    neck pan/tilt deltas, expressiveness gain, motion speed scale) using:
      1. SimNorm decoder-free implicit latent dynamics (`z_{t+1} = f(z_t, a_t)`) conditioned on `(state[52], intent[6])`
      2. Two-Hot SymLog distributional reward & twin Q-networks with slow EMA targets (`target_q1`, `target_q2`)
      3. Explicit physical safety cost head (`cost_head`: LiDAR collision risk, stranger crowding, high-CoG jerk)
      4. STORM-warm-started Constraint-Aware Safe-MPPI planning with caution-adaptive safety penalty.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_training.common.schema import CONT_ACTION_DIM, STATE_DIM
from rl_training.world_model.expressive_motion import (
    ExpressiveMotionOutput,
    ExpressiveStyleScheduler,
    StyleConditionedExpressivePolicy,
    _normalize_emotion_weights,
    classify_emotion_regime_tensor,
    command_stance_name,
    decode_expressive_motor,
    emotion_regime_name,
    infer_emotion_weights_from_state,
)
from rl_training.world_model.storm import symexp, symlog, twohot_ce_loss, twohot_decode


class SimNorm(nn.Module):
    """Simplicial Normalization (L = latent_dim / V groups of softmax)."""

    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        xf = x.float().view(*shp[:-1], -1, self.dim)
        xf = F.softmax(xf, dim=-1)
        return xf.view(*shp).to(dtype=x.dtype)


@dataclass
class TDMPC2Config:
    state_dim: int = STATE_DIM
    intent_dim: int = 0  # 0 for standalone TD-MPC2; NUM_INTENTS (6) when paired with STORM v2
    action_dim: int = CONT_ACTION_DIM
    latent_dim: int = 128
    mlp_dim: int = 256
    horizon: int = 3
    num_samples: int = 128
    num_iterations: int = 3
    num_elites: int = 16
    temperature: float = 0.5
    gamma: float = 0.99
    safety_cost_weight: float = 10.0
    # Training & distributional stabilization hyperparameters (Hansen et al. TD-MPC2 + Safety Cost)
    num_twohot_bins: int = 41
    twohot_low: float = -20.0
    twohot_high: float = 20.0
    lr: float = 3.0e-4
    rho: float = 0.5
    consistency_coef: float = 20.0
    reward_coef: float = 0.5
    value_coef: float = 0.1
    cost_coef: float = 2.0
    prior_anchor_coef: float = 0.25
    target_tau: float = 0.01
    action_smooth_weight: float = 0.05
    policy_smooth_weight: float = 0.02
    target_policy_noise: float = 0.15
    target_noise_clip: float = 0.30
    min_mppi_std: float = 0.05
    max_mppi_std: float = 0.80
    q_scale_ema_decay: float = 0.99
    num_train_windows: int = 6  # Multi-window slices per replay sequence for higher sample efficiency
    expressive_coef: float = 0.40  # Weight for Style-Conditioned 6-DOF expressive RL loss inside TD-MPC2
    mppi_blend: float = 0.80  # Blend factor between STORM prior (0.0) and TD-MPC2 Safe-MPPI (1.0)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TDMPC2Config":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})


def compute_physical_safety_cost(
    states: torch.Tensor,
    cont_actions: torch.Tensor,
    prev_cont_actions: torch.Tensor | None = None,
    include_jerk: bool = False,
) -> torch.Tensor:
    """Compute bounded physical safety cost c_t in [0, 1] (FP32) from state kinematics & hazards.

    Captures real Mobi (454mm / 4.7kg Waffle Pi) hardware constraints without privileged oracle info:
      - LiDAR proximity / collision risk: obs[14] = min_lidar_dist_m / 5.0 (< 0.44m ramps sharply)
      - Stranger / unverified crowding risk: obs[44] * (rel_dist_m < 1.25m)
      - Gemma VLM visual hazard risk: obs[58] gated by freshness obs[52]
      - Absolute neck-yaw saturation near +/-90 deg hard stop: |obs[18]| > 0.78
      - Optional action jerk (disabled by default for `cost_head` training since `a_{t-1}` is
        unobserved by `cost_head(z_t, a_t)` and already penalized explicitly inside Safe-MPPI).
    """
    sf = states.float()
    min_lidar_m = sf[..., 14] * 5.0
    lidar_cost = torch.sigmoid((0.44 - min_lidar_m) * 14.0)

    person_det = sf[..., 0]
    rel_dist_m = sf[..., 1] * 5.0
    fall_prob = sf[..., 8]
    worry_obs = sf[..., 28]
    is_stranger = sf[..., 44]
    # When an emergency fall or high owner-distress is detected, attenuate stranger-crowd cost so
    # Safe-MPPI still avoids physical LiDAR collisions without blocking urgent owner approach.
    fall_urgency = torch.clamp(torch.maximum((fall_prob - 0.40) * 2.5, (worry_obs - 0.65) * 2.0), 0.0, 1.0)
    visual_hazard_cost = torch.zeros_like(lidar_cost)
    rapport_relief = torch.ones_like(lidar_cost)
    if sf.shape[-1] >= 60:
        gemma_fresh = torch.clamp(sf[..., 52], 0.0, 1.0)
        gemma_rapport = torch.clamp(sf[..., 53], -1.0, 1.0)
        gemma_fall_sem = torch.clamp(sf[..., 54], 0.0, 1.0)
        gemma_hazard = torch.clamp(sf[..., 58], 0.0, 1.0)
        fall_urgency = torch.clamp(torch.maximum(fall_urgency, gemma_fresh * (gemma_fall_sem - 0.55) * 2.2), 0.0, 1.0)
        rapport_relief = torch.clamp(1.0 - 0.45 * gemma_fresh * F.relu(gemma_rapport - 0.35), 0.55, 1.0)
        visual_hazard_cost = torch.clamp(0.30 * gemma_fresh * gemma_hazard, 0.0, 0.30)

    stranger_crowd_cost = (
        person_det
        * is_stranger
        * rapport_relief
        * torch.sigmoid((1.25 - rel_dist_m) * 6.0)
        * (1.0 - 0.85 * fall_urgency)
    )

    # Penalize approaching +/-90 deg absolute neck-yaw limit (obs[18]), NOT neck-yaw delta action!
    neck_yaw_abs = torch.abs(sf[..., 18]) if sf.shape[-1] > 18 else torch.zeros_like(lidar_cost)
    neck_yaw_sat = torch.clamp(F.relu(neck_yaw_abs - 0.78).pow(2) * 0.65, 0.0, 0.15)

    if include_jerk and prev_cont_actions is not None:
        jerk = (cont_actions.float() - prev_cont_actions.float()).pow(2).mean(dim=-1)
        jerk_cost = torch.clamp(0.35 * jerk, 0.0, 0.35)
    else:
        jerk_cost = torch.zeros_like(lidar_cost)

    return torch.clamp(lidar_cost + 0.65 * stranger_crowd_cost + visual_hazard_cost + jerk_cost + neck_yaw_sat, 0.0, 1.0)


class TDMPC2WorldModel(nn.Module):
    """Decoder-free SimNorm implicit world model with distributional Twin-Q & safety cost prediction."""

    def __init__(self, cfg: TDMPC2Config) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.latent_dim % 8 != 0:
            raise ValueError("latent_dim must be divisible by 8 for SimNorm")

        enc_in = cfg.state_dim + cfg.intent_dim
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, cfg.latent_dim),
            SimNorm(8),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, cfg.latent_dim),
            SimNorm(8),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, cfg.num_twohot_bins),
        )
        self.cost_head = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, 1),
        )
        self.q1 = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, cfg.num_twohot_bins),
        )
        self.q2 = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, cfg.num_twohot_bins),
        )
        # Zero-init distributional reward & Q output layers (TD-MPC2); low-cost prior on cost_head
        for head in (self.reward_head, self.q1, self.q2):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        nn.init.zeros_(self.cost_head[-1].weight)
        nn.init.constant_(self.cost_head[-1].bias, -1.5)

        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)
        for p in self.target_q1.parameters():
            p.requires_grad_(False)
        for p in self.target_q2.parameters():
            p.requires_grad_(False)

        self.policy_prior = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.mlp_dim),
            nn.LayerNorm(cfg.mlp_dim),
            nn.Mish(),
            nn.Linear(cfg.mlp_dim, cfg.action_dim),
        )
        # RL-trained style-conditioned multi-modal non-overlapping 6-DOF expressive motion policy
        self.expressive_policy = StyleConditionedExpressivePolicy(
            latent_dim=cfg.latent_dim,
            mlp_dim=max(128, cfg.mlp_dim // 2),
        )

        bins = torch.linspace(cfg.twohot_low, cfg.twohot_high, cfg.num_twohot_bins)
        self.register_buffer("twohot_bins", bins, persistent=False)
        # Running EMA 5th-95th percentile Q scale for offset-invariant policy gradients (TD-MPC2)
        self.register_buffer("q_ema_low", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("q_ema_high", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("q_ema_initialized", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def _update_q_scale(self, q_vals: torch.Tensor) -> float:
        flat = q_vals.detach().float().reshape(-1)
        if flat.numel() < 2:
            return 1.0
        q_lo = torch.quantile(flat, 0.05)
        q_hi = torch.quantile(flat, 0.95)
        if float(self.q_ema_initialized.item()) < 0.5:
            self.q_ema_low.copy_(q_lo)
            self.q_ema_high.copy_(q_hi)
            self.q_ema_initialized.fill_(1.0)
        else:
            d = float(self.cfg.q_scale_ema_decay)
            self.q_ema_low.mul_(d).add_(q_lo, alpha=1.0 - d)
            self.q_ema_high.mul_(d).add_(q_hi, alpha=1.0 - d)
        return float(max(1.0, (self.q_ema_high - self.q_ema_low).item()))

    @torch.no_grad()
    def update_target_q(self, tau: float | None = None) -> None:
        """Polyak EMA update of slow target twin-Q networks."""
        alpha = float(self.cfg.target_tau if tau is None else tau)
        for tgt, src in ((self.target_q1, self.q1), (self.target_q2, self.q2)):
            for p_t, p_s in zip(tgt.parameters(), src.parameters()):
                p_t.data.mul_(1.0 - alpha).add_(p_s.data, alpha=alpha)

    def encode(self, state: torch.Tensor, intent: torch.Tensor | None = None) -> torch.Tensor:
        if self.cfg.intent_dim > 0:
            if intent is None:
                intent = torch.zeros(
                    *state.shape[:-1], self.cfg.intent_dim, device=state.device, dtype=state.dtype
                )
            x = torch.cat([state, intent.to(dtype=state.dtype)], dim=-1)
        else:
            x = state
        return self.encoder(x)

    def next(self, z: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict (next_z, expected_reward_scalar_fp32, safety_cost_prob_fp32)."""
        za = torch.cat([z, action], dim=-1)
        next_z = self.dynamics(za)
        rew_logits = self.reward_head(za)
        reward = symexp(twohot_decode(rew_logits, self.twohot_bins))
        safety_cost = torch.sigmoid(self.cost_head(za).float().squeeze(-1))
        return next_z, reward, safety_cost

    def cost(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict safety cost probability in FP32 without stepping dynamics."""
        za = torch.cat([z, action], dim=-1)
        return torch.sigmoid(self.cost_head(za).float().squeeze(-1))

    def q_value(self, z: torch.Tensor, action: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        """Return conservative min(Q1, Q2) expected scalar value."""
        za = torch.cat([z, action], dim=-1)
        n1, n2 = (self.target_q1, self.target_q2) if use_target else (self.q1, self.q2)
        v1 = symexp(twohot_decode(n1(za), self.twohot_bins))
        v2 = symexp(twohot_decode(n2(za), self.twohot_bins))
        return torch.minimum(v1, v2)

    def pi(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.policy_prior(z))

    def model_parameters(self) -> list[nn.Parameter]:
        """World-model + twin-Q parameters (excludes policy_prior, expressive_policy & frozen target_q)."""
        params: list[nn.Parameter] = []
        for mod in (self.encoder, self.dynamics, self.reward_head, self.cost_head, self.q1, self.q2):
            params.extend(mod.parameters())
        return params

    def policy_parameters(self) -> list[nn.Parameter]:
        """Continuous policy_prior + style-conditioned 6-DOF expressive_policy parameters."""
        params: list[nn.Parameter] = []
        for mod in (self.policy_prior, self.expressive_policy):
            params.extend(mod.parameters())
        return params

    @torch.no_grad()
    def sample_expressive_motion(
        self,
        state: torch.Tensor,
        intent: torch.Tensor | None,
        scheduler: ExpressiveStyleScheduler,
        now_sec: float,
        expressiveness: float = 0.75,
        tremble_intensity: float = 0.0,
        emotion_weights: torch.Tensor | Any | None = None,
        stance_id: int = 0,
        stochastic: bool = True,
    ) -> ExpressiveMotionOutput:
        """Evaluate TD-MPC2's continuous-intersection & stance-conditioned multi-modal 6-DOF policy."""
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if intent is not None and intent.ndim == 1:
            intent = intent.unsqueeze(0)
        z = self.encode(state, intent)

        if emotion_weights is not None:
            emo_raw = (
                emotion_weights.to(device=state.device, dtype=state.dtype)
                if isinstance(emotion_weights, torch.Tensor)
                else torch.as_tensor(emotion_weights, device=state.device, dtype=state.dtype)
            )
            if emo_raw.ndim == 1:
                emo_raw = emo_raw.unsqueeze(0)
            emo_raw = torch.clamp(emo_raw, 0.0, 1.0)
            # Determine dominant & secondary regime from raw intensities, then normalize + sharpen
            # to match the simplex distribution (sum=1, pow(1.6)) that expressive_policy was trained on!
            w_raw_np = emo_raw[0].detach().cpu().numpy().astype(np.float32)
            active_raw = w_raw_np[1:]
            order = active_raw.argsort()[::-1]
            top_idx = int(order[0])
            sec_idx = int(order[1])
            dom_id = (top_idx + 1) if float(active_raw[top_idx]) >= 0.24 else 0
            sec_name = emotion_regime_name(sec_idx + 1) if float(active_raw[sec_idx]) >= 0.24 else "none"
            emo_w = _normalize_emotion_weights(emo_raw.pow(1.8))
            w_np = emo_w[0].detach().cpu().numpy().astype(np.float32)
        else:
            emo_w = infer_emotion_weights_from_state(state)
            w_np = emo_w[0].detach().cpu().numpy().astype(np.float32)
            active_slice = w_np[1:]
            order = active_slice.argsort()[::-1]
            top_idx = int(order[0])
            sec_idx = int(order[1])
            dom_id = (top_idx + 1) if float(active_slice[top_idx]) >= 0.20 else 0
            sec_name = emotion_regime_name(sec_idx + 1) if float(active_slice[sec_idx]) >= 0.20 else "none"

        st_id = int(stance_id)
        style_id, style_noise_np, phase_rad = scheduler.select(dom_id, now_sec, stance_id=st_id)
        style_t = torch.tensor([style_id], device=state.device, dtype=torch.long)
        stance_t = torch.tensor([st_id], device=state.device, dtype=torch.long)
        phase_t = torch.tensor([[phase_rad]], device=state.device, dtype=state.dtype)
        noise_t = torch.tensor(style_noise_np, device=state.device, dtype=state.dtype).unsqueeze(0)

        raw_motor = (
            self.expressive_policy(
                z, emo_w, style_t, phase_t, style_noise=noise_t, stance_id=stance_t, sample=stochastic
            )
            .squeeze(0)
            .cpu()
            .numpy()
        )
        mirrored_m = scheduler.apply_lateral_mirror(raw_motor)
        smooth_m = scheduler.smooth_motor(mirrored_m)
        arm_pose, neck_yaw_mod, neck_pitch_mod, body_sway = decode_expressive_motor(
            smooth_m,
            expressiveness=expressiveness,
            tremble_intensity=tremble_intensity,
            sim_time=now_sec,
        )
        return ExpressiveMotionOutput(
            emotion_regime_id=dom_id,
            emotion_regime=emotion_regime_name(dom_id),
            secondary_regime=sec_name,
            style_id=style_id,
            command_stance=command_stance_name(st_id),
            emotion_weights=w_np,
            motor_norm=smooth_m,
            arm_pose_rad=arm_pose,
            neck_yaw_mod_rad=neck_yaw_mod,
            neck_pitch_mod_rad=neck_pitch_mod,
            body_sway_rps=body_sway,
        )

    def compute_model_loss(
        self,
        states: torch.Tensor,
        cont_actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        prev_cont_actions: torch.Tensor | None = None,
        intents: torch.Tensor | None = None,
        safety_costs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Multi-step TD-MPC2 latent consistency, distributional reward, twin-Q TD, and safety-cost loss.

        Expects sequences of shape (B, T, ...) where T >= 2; rolls out H_roll = min(horizon, T - 1) steps.
        Returns (total_loss, metrics, detached_z_seq[B, H_roll, L]).
        """
        bsz, seq_len, _ = states.shape
        h_roll = min(self.cfg.horizon, seq_len - 1)
        if h_roll < 1:
            raise ValueError(f"Sequence length must be >= 2 for TD-MPC2 rollout, got {seq_len}")

        next_states = states[:, 1 : h_roll + 1]
        if safety_costs is None:
            # Strictly causal transition safety cost c(s_t, a_t, s_{t+1}) (excludes unobserved jerk)
            safety_costs = compute_physical_safety_cost(
                next_states,
                cont_actions[:, :h_roll],
                prev_cont_actions[:, :h_roll] if prev_cont_actions is not None else None,
                include_jerk=False,
            )
        else:
            safety_costs = safety_costs[:, :h_roll].float()

        # Target next latents & smoothed Twin-Q TD targets (FP32, stop-grad) for steps 1..h_roll
        with torch.no_grad():
            next_intents = intents[:, 1 : h_roll + 1] if intents is not None else None
            z_targets = self.encode(next_states, next_intents)  # (B, H, L)
            next_pi = self.pi(z_targets)
            if self.cfg.target_policy_noise > 0.0:
                noise = (torch.randn_like(next_pi) * float(self.cfg.target_policy_noise)).clamp(
                    -float(self.cfg.target_noise_clip), float(self.cfg.target_noise_clip)
                )
                next_pi = (next_pi + noise).clamp(-1.0, 1.0)
            next_q = self.q_value(z_targets, next_pi, use_target=True)  # (B, H) FP32
            cont_flags = (1.0 - dones[:, :h_roll].float()).clamp(0.0, 1.0)
            td_targets = rewards[:, :h_roll].float() + self.cfg.gamma * cont_flags * next_q
            if intents is not None and self.cfg.intent_dim > 0:
                init_intent_idx = intents[:, 0:1].argmax(dim=-1)
                same_intent = (next_intents.argmax(dim=-1) == init_intent_idx).float()  # (B, H)
                same_intent = torch.cumprod(same_intent, dim=1)
                cons_intent_w = 0.05 + 0.95 * same_intent
            else:
                cons_intent_w = torch.ones(bsz, h_roll, device=states.device, dtype=torch.float32)

        z = self.encode(states[:, 0], intents[:, 0] if intents is not None else None)  # (B, L)
        z_rollout = [z]

        cons_loss = torch.zeros((), device=states.device, dtype=torch.float32)
        cons_mse_raw = torch.zeros((), device=states.device, dtype=torch.float32)
        rew_loss = torch.zeros((), device=states.device, dtype=torch.float32)
        val_loss = torch.zeros((), device=states.device, dtype=torch.float32)
        cost_loss = torch.zeros((), device=states.device, dtype=torch.float32)
        alive = torch.ones(bsz, device=states.device, dtype=torch.float32)
        num_simplices = float(max(1, self.cfg.latent_dim // 8))

        rho_t = 1.0
        rho_sum = 0.0
        for t in range(h_roll):
            a_t = cont_actions[:, t]
            za = torch.cat([z, a_t], dim=-1)
            next_z = self.dynamics(za)

            sq_z = (next_z.float() - z_targets[:, t].float()).pow(2)
            cons_w = alive * cons_intent_w[:, t]
            cons_mse_raw = cons_mse_raw + rho_t * (sq_z.mean(dim=-1) * alive).mean()
            # Per-simplex squared L2 error is invariant to latent_dim width (128 / 256 / 512)
            cons_step = ((sq_z.sum(dim=-1) / num_simplices) * cons_w).sum() / cons_w.sum().clamp_min(1e-6)
            cons_loss = cons_loss + rho_t * cons_step

            rew_loss = rew_loss + rho_t * twohot_ce_loss(
                self.reward_head(za), symlog(rewards[:, t]), self.twohot_bins, weights=alive
            )
            q1_loss = twohot_ce_loss(self.q1(za), symlog(td_targets[:, t]), self.twohot_bins, weights=alive)
            q2_loss = twohot_ce_loss(self.q2(za), symlog(td_targets[:, t]), self.twohot_bins, weights=alive)
            val_loss = val_loss + rho_t * 0.5 * (q1_loss + q2_loss)
            bce = F.binary_cross_entropy_with_logits(
                self.cost_head(za).float().squeeze(-1),
                safety_costs[:, t].to(device=za.device, dtype=torch.float32),
                reduction="none",
            )
            cost_loss = cost_loss + rho_t * (bce * alive).mean()

            alive = alive * cont_flags[:, t]
            z = next_z
            if t + 1 < h_roll:
                z_rollout.append(z)
            rho_sum += rho_t
            rho_t *= float(self.cfg.rho)

        inv_rho = 1.0 / max(rho_sum, 1e-6)
        cons_loss = cons_loss * inv_rho
        cons_mse_raw = cons_mse_raw * inv_rho
        rew_loss = rew_loss * inv_rho
        val_loss = val_loss * inv_rho
        cost_loss = cost_loss * inv_rho

        total = (
            float(self.cfg.consistency_coef) * cons_loss
            + float(self.cfg.reward_coef) * rew_loss
            + float(self.cfg.value_coef) * val_loss
            + float(self.cfg.cost_coef) * cost_loss
        )
        metrics = {
            "loss/tdmpc2_total": float(total.detach().item()),
            "loss/tdmpc2_cons": float(cons_loss.detach().item()),
            "loss/tdmpc2_cons_mse": float(cons_mse_raw.detach().item()),
            "loss/tdmpc2_rew": float(rew_loss.detach().item()),
            "loss/tdmpc2_val": float(val_loss.detach().item()),
            "loss/tdmpc2_cost": float(cost_loss.detach().item()),
        }
        return total, metrics, torch.stack(z_rollout, dim=1).detach()

    def compute_policy_loss(
        self,
        z_seq: torch.Tensor,
        storm_cont_prior: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
        safety_costs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train TD-MPC2 policy prior `pi(z)` + style-conditioned 6-DOF `expressive_policy`."""
        # Freeze Q & cost heads cleanly so policy gradients ONLY update policy_prior + expressive_policy
        frozen_mods = (self.q1, self.q2, self.cost_head)
        req_states = [[p.requires_grad for p in m.parameters()] for m in frozen_mods]
        for m in frozen_mods:
            for p in m.parameters():
                p.requires_grad_(False)
        expr_metrics: dict[str, float] = {}
        try:
            a_pi = self.pi(z_seq)  # (B, H, A)
            za = torch.cat([z_seq, a_pi], dim=-1)
            v1 = symexp(twohot_decode(self.q1(za), self.twohot_bins))
            v2 = symexp(twohot_decode(self.q2(za), self.twohot_bins))
            q_min = torch.minimum(v1, v2)
            cost_pred = torch.sigmoid(self.cost_head(za).float().squeeze(-1))
            safe_q = q_min - 0.5 * float(self.cfg.safety_cost_weight) * cost_pred
            # Offset-invariant EMA 5th-95th percentile Q scale (avoids gradient vanishing under large |Q|)
            q_scale = self._update_q_scale(safe_q)
            pi_q_loss = -(safe_q / q_scale).mean()
            pi_loss = pi_q_loss
            if a_pi.shape[1] >= 2 and float(self.cfg.policy_smooth_weight) > 0.0:
                pi_smooth = (a_pi[:, 1:].float() - a_pi[:, :-1].float()).pow(2).mean()
                pi_loss = pi_loss + float(self.cfg.policy_smooth_weight) * pi_smooth
            anchor_loss = torch.zeros((), device=z_seq.device, dtype=torch.float32)
            if storm_cont_prior is not None and self.cfg.prior_anchor_coef > 0.0:
                anchor_loss = F.mse_loss(a_pi.float(), storm_cont_prior.detach().float())
                pi_loss = pi_loss + float(self.cfg.prior_anchor_coef) * anchor_loss
            if states is not None and float(self.cfg.expressive_coef) > 0.0:
                h_steps = z_seq.shape[1]
                st_slice = states[:, :h_steps]
                sc_slice = safety_costs[:, :h_steps] if safety_costs is not None else cost_pred.detach()
                expr_loss, expr_metrics = self.expressive_policy.compute_loss(
                    z_seq, st_slice, safety_cost=sc_slice
                )
                pi_loss = pi_loss + float(self.cfg.expressive_coef) * expr_loss.float()
        finally:
            for m, reqs in zip(frozen_mods, req_states):
                for p, req in zip(m.parameters(), reqs):
                    p.requires_grad_(req)

        out_metrics = {
            "loss/tdmpc2_pi": float(pi_loss.detach().item()),
            "loss/tdmpc2_pi_q": float(pi_q_loss.detach().item()),
            "loss/tdmpc2_q_scale": float(q_scale),
            "loss/tdmpc2_anchor": float(anchor_loss.detach().item()),
            **expr_metrics,
        }
        return pi_loss, out_metrics


class SafeMPPIPlanner:
    """Constraint-aware MPPI planner over TD-MPC2 latent rollouts with STORM Warm-Start."""

    def __init__(self, model: TDMPC2WorldModel) -> None:
        self.model = model
        self.cfg = model.cfg
        self._prev_mean: torch.Tensor | None = None
        self._prev_intent: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear warm-start trajectory buffer at episode boundaries."""
        self._prev_mean = None
        self._prev_intent = None

    @torch.no_grad()
    def plan(
        self,
        state: torch.Tensor,
        intent: torch.Tensor | None = None,
        storm_prior_action: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        caution_scale: float = 1.0,
        return_info: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Return safe continuous action of shape (B, action_dim) in [-1, 1].

        When `storm_prior_action` (B, 5) is supplied, warm-starts MPPI and injects 25% STORM-guided
        candidates so Safe-MPPI refines STORM's continuous action smoothly without conflict.
        """
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if intent is not None and intent.ndim == 1:
            intent = intent.unsqueeze(0)
        if storm_prior_action is not None and storm_prior_action.ndim == 1:
            storm_prior_action = storm_prior_action.unsqueeze(0)
        if prev_action is not None and prev_action.ndim == 1:
            prev_action = prev_action.unsqueeze(0)

        bsz = state.shape[0]
        device = state.device
        dtype = state.dtype

        z0 = self.model.encode(state, intent)  # (B, L)
        horizon = self.cfg.horizon
        num_samples = self.cfg.num_samples
        act_dim = self.cfg.action_dim
        elites_k = min(self.cfg.num_elites, num_samples)
        eff_safety_w = float(self.cfg.safety_cost_weight) * float(max(0.5, caution_scale))
        smooth_w = float(self.cfg.action_smooth_weight)

        mean = torch.zeros(bsz, horizon, act_dim, device=device, dtype=dtype)
        std = torch.full((bsz, horizon, act_dim), 0.45, device=device, dtype=dtype)

        # Warm-start horizon mean using blend of STORM continuous prior & TD-MPC2 policy prior
        z_pi = z0
        storm_seq = torch.zeros(bsz, horizon, act_dim, device=device, dtype=dtype)
        for t in range(horizon):
            a_pi = self.model.pi(z_pi)
            if storm_prior_action is not None:
                a_st = torch.clamp(storm_prior_action.to(device=device, dtype=dtype), -1.0, 1.0)
                a_init = (0.5 * a_st + 0.5 * a_pi) if t == 0 else (0.3 * a_st + 0.7 * a_pi)
                storm_seq[:, t] = a_st if t == 0 else a_init
            else:
                a_init = a_pi
                storm_seq[:, t] = a_pi
            mean[:, t] = a_init
            z_pi, _, _ = self.model.next(z_pi, a_init)

        # Blend shifted previous MPPI solution when batch shape & high-level intent are unchanged
        if (
            self._prev_mean is not None
            and horizon >= 2
            and self._prev_mean.shape == mean.shape
            and self._prev_mean.device == device
        ):
            same_int = (
                intent is None
                or self._prev_intent is None
                or (
                    self._prev_intent.shape == intent.shape
                    and bool(torch.equal(self._prev_intent.argmax(dim=-1), intent.argmax(dim=-1)))
                )
            )
            if same_int:
                mean[:, :-1] = 0.5 * mean[:, :-1] + 0.5 * self._prev_mean[:, 1:].to(dtype=dtype)

        n_prior = max(1, num_samples // 4) if storm_prior_action is not None else 0
        n_gauss = num_samples - n_prior
        prev_a_exp = (
            prev_action.to(device=device, dtype=dtype).unsqueeze(1).expand(bsz, num_samples, act_dim)
            if prev_action is not None
            else None
        )
        min_std = float(self.cfg.min_mppi_std)
        max_std = float(self.cfg.max_mppi_std)
        inv_temp = 1.0 / max(float(self.cfg.temperature), 0.1)

        elite_vals_last: torch.Tensor | None = None
        elite_idx_last: torch.Tensor | None = None
        total_cost_last: torch.Tensor | None = None
        for _ in range(self.cfg.num_iterations):
            eps_g = torch.randn(bsz, n_gauss, horizon, act_dim, device=device, dtype=dtype)
            cand_g = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * eps_g, -1.0, 1.0)
            if n_prior > 0:
                eps_p = torch.randn(bsz, n_prior, horizon, act_dim, device=device, dtype=dtype) * 0.18
                cand_p = torch.clamp(storm_seq.unsqueeze(1) + eps_p, -1.0, 1.0)
                actions = torch.cat([cand_p, cand_g], dim=1)
            else:
                actions = cand_g

            z = z0.unsqueeze(1).expand(bsz, num_samples, -1).reshape(bsz * num_samples, -1)
            total_value = torch.zeros(bsz * num_samples, device=device, dtype=torch.float32)
            total_cost = torch.zeros(bsz * num_samples, device=device, dtype=torch.float32)
            discount = 1.0
            a_prev_flat = prev_a_exp.reshape(bsz * num_samples, act_dim) if prev_a_exp is not None else None

            for t in range(horizon):
                a_t = actions[:, :, t, :].reshape(bsz * num_samples, act_dim)
                z, rew, cost = self.model.next(z, a_t)
                jerk_pen = (
                    smooth_w * (a_t.float() - a_prev_flat.float()).pow(2).mean(dim=-1)
                    if (a_prev_flat is not None and smooth_w > 0.0)
                    else 0.0
                )
                total_value = total_value + discount * (rew - eff_safety_w * cost - jerk_pen)
                total_cost = total_cost + discount * cost
                a_prev_flat = a_t
                discount *= self.cfg.gamma

            terminal_a = self.model.pi(z)
            terminal_q = self.model.q_value(z, terminal_a)
            terminal_cost = self.model.cost(z, terminal_a)
            total_value = total_value + discount * (terminal_q - 0.5 * eff_safety_w * terminal_cost)
            total_value = total_value.view(bsz, num_samples)
            total_cost = total_cost.view(bsz, num_samples)

            elite_vals, elite_idx = torch.topk(total_value, elites_k, dim=-1)
            elite_actions = torch.gather(
                actions, 1, elite_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, horizon, act_dim)
            )
            max_v = elite_vals.max(dim=-1, keepdim=True).values
            val_scale = elite_vals.std(dim=-1, keepdim=True).clamp_min(1.0) if elites_k >= 2 else 1.0
            weights = F.softmax(inv_temp * (elite_vals - max_v) / val_scale, dim=-1)
            weights_exp = weights.to(dtype=dtype).unsqueeze(-1).unsqueeze(-1)

            mean = (weights_exp * elite_actions).sum(dim=1)
            var = (weights_exp * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1).clamp_min(1e-8)
            std = torch.sqrt(var).clamp(min=min_std, max=max_std)
            elite_vals_last = elite_vals
            elite_idx_last = elite_idx
            total_cost_last = total_cost

        self._prev_mean = mean.detach().clone()
        self._prev_intent = intent.detach().clone() if intent is not None else None
        planned = torch.clamp(mean[:, 0, :], -1.0, 1.0)
        if return_info:
            best_val = float(elite_vals_last[:, 0].mean().item()) if elite_vals_last is not None else 0.0
            best_cost = (
                float(torch.gather(total_cost_last, 1, elite_idx_last[:, :1]).mean().item())
                if (total_cost_last is not None and elite_idx_last is not None)
                else 0.0
            )
            delta_l2 = (
                float((planned - storm_prior_action.to(device=device, dtype=dtype)).pow(2).mean().sqrt().item())
                if storm_prior_action is not None
                else 0.0
            )
            return planned, {
                "tdmpc2/planned_value": best_val,
                "tdmpc2/pred_cost": best_cost,
                "tdmpc2/storm_delta_l2": delta_l2,
            }
        return planned

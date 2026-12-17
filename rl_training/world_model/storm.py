"""STORM v2 (DreamerV3-Stabilized Stochastic Transformer World Model) + ONNX Deploy Policy.

Key upgrades tailored to the physical 6-DOF Mobi care robot (454mm / 4.7kg Waffle Pi + D435):
  1. Two-Hot SymLog Distributional Critic & Reward Heads (41 bins in [-20, +20] symlog space):
     scale-invariant bounded gradients across dense social/navigation shaping (+0.05) and sparse
     fall/collision events (+15 / -10).
  2. Slow EMA Target Critic (`target_critic_net`, tau=0.02) + Slow-Target Regularization:
     prevents imagination value bootstrapping drift & overestimation.
  3. DreamerV3 EMA Percentile Return Normalization (5th-95th percentile scale):
     keeps actor advantages well-conditioned without hand-tuned reward scaling.
  4. Salience-Weighted 52D State Reconstruction:
     upweights person pose/face-conf, fall state, LiDAR/neck kinematics, intimacy & caution (2.5x)
     to sharpen online WM identity inference, behind-wall tracking, and departure prediction.
  5. High-CoG Action Smoothness (Jerk) Regularization:
     discourages abrupt continuous velocity/neck jerk on the 454mm / 4.7kg tall Waffle Pi chassis.
  6. Zero-Overhead ONNX / TensorRT FP16 Deployment (`StormDeployPolicy`):
     strips decoder, reward head, and critic nets so Jetson Orin Nano 8GB stays ultra-fast.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_training.common.schema import (
    CONT_ACTION_DIM,
    DEPTH_GRID_SIZE,
    NUM_INTENTS,
    STATE_DIM,
    TOTAL_ACTION_DIM,
)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm compression in FP32 for reward/value stability (DreamerV3/STORM)."""
    xf = x.float()
    return torch.sign(xf) * torch.log1p(torch.abs(xf))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog in FP32 with safe clamping to avoid FP16/FP32 overflow."""
    xf = torch.clamp(x.float(), -25.0, 25.0)
    return torch.sign(xf) * torch.expm1(torch.abs(xf))


def twohot_encode(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Encode scalar tensor `x` (in symlog space) into a two-hot categorical target over `bins` (FP32)."""
    xf = x.float()
    bf = bins.to(device=xf.device, dtype=torch.float32)
    num_bins = bf.shape[0]
    x_clamped = torch.clamp(xf, bf[0], bf[-1])
    low = bf[0]
    step = (bf[-1] - bf[0]) / float(num_bins - 1)
    pos = (x_clamped - low) / step
    idx_lo = torch.floor(pos).long().clamp(0, num_bins - 2)
    idx_hi = idx_lo + 1
    w_hi = (pos - idx_lo.float()).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi

    target = torch.zeros(*xf.shape, num_bins, device=xf.device, dtype=torch.float32)
    target.scatter_add_(-1, idx_lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    target.scatter_add_(-1, idx_hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return target


def twohot_decode(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Compute expected value (in symlog space, FP32) from categorical two-hot logits."""
    probs = F.softmax(logits.float(), dim=-1)
    return torch.sum(probs * bins.to(device=logits.device, dtype=torch.float32), dim=-1)


def twohot_ce_loss(
    logits: torch.Tensor,
    target_symlog: torch.Tensor,
    bins: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """DreamerV3 two-hot categorical cross-entropy loss in FP32 with optional element weights."""
    target_probs = twohot_encode(target_symlog, bins)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    ce = -(target_probs * log_probs).sum(dim=-1)
    if weights is not None:
        return (ce * weights.to(device=ce.device, dtype=torch.float32)).mean()
    return ce.mean()


def _prepare_transformer_inputs(
    tokens: torch.Tensor,
    pos_emb: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    all_valid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Attach left-aligned positional embeddings so zero-padded prefix slots match training exactly.

    When `token_history` starts zero-padded on the left during episode start (`[0, ..., 0, t_0]`),
    the first valid token receives `pos_emb[0]` and never attends to padded slots.
    """
    seq_len = tokens.shape[1]
    max_pos = pos_emb.shape[1] - 1
    if all_valid:
        pos = pos_emb[:, :seq_len, :].to(dtype=tokens.dtype)
        return tokens + pos, None
    if valid_mask is None:
        # Real tokens come from Linear->LayerNorm->SiLU so their L1 norm is strictly positive,
        # whereas unused prefix slots are exact zeros.
        valid_mask = tokens.abs().sum(dim=-1) > 1e-6
    pos_idx = (valid_mask.to(torch.long).cumsum(dim=1) - 1).clamp(min=0, max=max_pos)
    pos = F.embedding(pos_idx, pos_emb[0]).to(dtype=tokens.dtype)
    return tokens + pos, valid_mask


# High-salience channels in the 60D state vector for sharp WM identity, fall, acoustic, VLM & kinematics prediction
_SALIENCE_INDICES = (
    0, 1, 2, 3, 4, 5, 6,  # person_detected, rel_dist, sin/cos(bearing), face_match_conf, cam_age, valence
    8, 9, 10, 11,         # fall_prob, torso_angle, fall_hold, fall_confirmed
    12, 13, 14, 15, 16, 17, 18, 19,  # lin/ang vel, LiDAR sectors, neck_yaw/pitch
    28, 29,               # worry, intimacy
    35, 36, 37, 38,       # VLM actions: sleepy, wave, clap, head_down
    43, 44, 45, 46, 47, 48,  # num_people, is_stranger, env_fam, wm_surprise, caution, person_fam
    49, 50, 51,           # ambient_noise_level, loud_sound_active, sound_bearing_rad
    52, 53, 54, 55, 56, 57, 58, 59,  # Gemma VLM v2 semantic, freshness, tone, hazard & room channels
)


@dataclass
class StormConfig:
    state_dim: int = STATE_DIM
    action_dim: int = TOTAL_ACTION_DIM
    use_depth_cnn: bool = False
    depth_grid_size: int = DEPTH_GRID_SIZE
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 4
    stoch_dims: int = 16
    stoch_classes: int = 16
    context_len: int = 32
    imagination_horizon: int = 10
    lr_world_model: float = 1.0e-4
    lr_actor_critic: float = 3.0e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    # STORM v2 / DreamerV3 stabilization hyperparameters
    num_twohot_bins: int = 41
    twohot_low: float = -20.0
    twohot_high: float = 20.0
    target_critic_tau: float = 0.02
    slow_critic_reg: float = 1.0
    return_ema_decay: float = 0.99
    action_smooth_weight: float = 0.015
    entropy_weight: float = 3.0e-3
    cont_entropy_scale: float = 0.15
    cont_pg_scale: float = 0.20
    actor_unimix: float = 0.01
    use_squashed_gaussian: bool = True
    salience_recon_boost: float = 2.5
    recon_weight: float = 0.5  # Gaussian NLL scale (0.5 * sum over state_dim) to prevent posterior collapse
    free_nats: float = 1.0
    dyn_loss_weight: float = 0.5
    rep_loss_weight: float = 0.1
    real_critic_weight: float = 0.50
    real_awr_weight: float = 0.25
    vtrace_rho_bar: float = 1.0
    vtrace_c_bar: float = 1.0
    imag_num_starts: int = 8
    imag_context_len: int = 0  # 0 uses full min(context_len, seq_len) without truncating history

    @property
    def stoch_flat_dim(self) -> int:
        return self.stoch_dims * self.stoch_classes

    @property
    def feat_dim(self) -> int:
        return self.d_model + self.stoch_flat_dim

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StormConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})


class DepthGridEncoder(nn.Module):
    """Lightweight CNN encoding 1x64x64 local occupancy/depth grid into an embedding."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, depth_grid: torch.Tensor) -> torch.Tensor:
        try:
            return self.net(depth_grid)
        except RuntimeError as exc:
            if "cudnn" in str(exc).lower() and torch.backends.cudnn.enabled:
                print(
                    "[cuDNN] WSL2/Gazebo 환경에서 cuDNN 서브라이브러리 로드 실패 감지 -> "
                    "PyTorch CUDA 네이티브 Conv2d(cuBLAS)로 자동 전환하여 학습을 계속합니다.",
                    flush=True,
                )
                torch.backends.cudnn.enabled = False
                return self.net(depth_grid)
            raise


class CausalSelfAttention(nn.Module):
    """Explicit matmul + additive causal mask attention for clean ONNX/TensorRT export."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 128) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        mask = torch.triu(torch.full((max_seq_len, max_seq_len), -1e4), diagonal=1)
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len), persistent=False)
        non_diag = 1.0 - torch.eye(max_seq_len)
        self.register_buffer("non_diag_mask", non_diag.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, D)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        bias = self.causal_mask[:, :, :seq_len, :seq_len].float()
        if valid_mask is not None:
            key_pad = (~valid_mask).to(dtype=torch.float32).view(bsz, 1, 1, seq_len)
            # Keep diagonal unmasked so all-pad prefix queries produce finite softmax weights;
            # valid queries never attend to padded keys because key_pad=1 there and non_diag=1.
            bias = bias - 1e4 * key_pad * self.non_diag_mask[:, :, :seq_len, :seq_len].float()
        weights = F.softmax(attn + bias, dim=-1).to(dtype=v.dtype)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class CausalTransformerBlock(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 128) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.SiLU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), valid_mask=valid_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class StormWorldModel(nn.Module):
    """Causal Transformer World Model with discrete categorical latents & two-hot symlog rewards."""

    def __init__(self, cfg: StormConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.state_enc = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
        )
        self.depth_enc = DepthGridEncoder(out_dim=cfg.d_model) if cfg.use_depth_cnn else None
        obs_fuse_in = cfg.d_model * 2 if cfg.use_depth_cnn else cfg.d_model
        self.post_head = nn.Sequential(
            nn.Linear(obs_fuse_in, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.stoch_flat_dim),
        )

        self.token_proj = nn.Sequential(
            nn.Linear(cfg.stoch_flat_dim + cfg.action_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
        )
        max_len = max(128, cfg.context_len * 2)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, cfg.d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(cfg.d_model, cfg.n_heads, max_seq_len=max_len) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)

        # Transition heads conditioned on (h_t, z_t, a_t)
        trans_in = cfg.feat_dim + cfg.action_dim
        self.prior_head = nn.Sequential(
            nn.Linear(trans_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.stoch_flat_dim),
        )
        # Two-hot symlog distributional reward head (41 bins in [-20, +20])
        self.reward_head = nn.Sequential(
            nn.Linear(trans_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.num_twohot_bins),
        )
        self.continue_head = nn.Sequential(
            nn.Linear(trans_in, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, 1),
        )
        # Training-only state decoder (stripped during ONNX/TensorRT export)
        self.state_decoder = nn.Sequential(
            nn.Linear(cfg.feat_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.state_dim),
        )

        # Zero-init distributional reward head output so initial expected reward is exactly 0.0 (DreamerV3)
        nn.init.zeros_(self.reward_head[-1].weight)
        nn.init.zeros_(self.reward_head[-1].bias)

        bins = torch.linspace(cfg.twohot_low, cfg.twohot_high, cfg.num_twohot_bins)
        self.register_buffer("twohot_bins", bins, persistent=False)

        # Salience weights prioritizing person pose, fall, LiDAR/neck kinematics, intimacy & caution
        w = torch.ones(cfg.state_dim, dtype=torch.float32)
        for idx in _SALIENCE_INDICES:
            if idx < cfg.state_dim:
                w[idx] = float(cfg.salience_recon_boost)
        w = w / w.mean()
        self.register_buffer("state_recon_weights", w, persistent=False)

    def encode_posterior_logits(
        self, state: torch.Tensor, depth_grid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode observation(s) into logits of shape (..., stoch_dims, stoch_classes)."""
        feat = self.state_enc(state)
        if self.depth_enc is not None:
            if depth_grid is None:
                raise ValueError("depth_grid is required when use_depth_cnn=True")
            orig_shape = depth_grid.shape[:-3]
            flat_grid = depth_grid.reshape(-1, 1, self.cfg.depth_grid_size, self.cfg.depth_grid_size)
            grid_emb = self.depth_enc(flat_grid).reshape(*orig_shape, self.cfg.d_model)
            feat = torch.cat([feat, grid_emb], dim=-1)
        logits = self.post_head(feat)
        return logits.view(*logits.shape[:-1], self.cfg.stoch_dims, self.cfg.stoch_classes)

    @staticmethod
    def sample_stoch(logits: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Unimix 1% categorical probabilities (FP32) + straight-through one-hot sample."""
        num_classes = logits.shape[-1]
        probs = F.softmax(logits.float(), dim=-1)
        probs = 0.99 * probs + 0.01 / float(num_classes)
        if deterministic:
            max_vals = probs.max(dim=-1, keepdim=True).values
            one_hot = (probs >= max_vals).to(probs.dtype)
            one_hot = one_hot / one_hot.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return one_hot.flatten(-2).to(logits.dtype), probs
        idx = torch.distributions.Categorical(probs=probs).sample()
        one_hot = F.one_hot(idx, num_classes=num_classes).to(probs.dtype)
        st = one_hot + probs - probs.detach()
        return st.flatten(-2).to(logits.dtype), probs

    def encode_tokens(self, z_flat: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        return self.token_proj(torch.cat([z_flat, prev_action], dim=-1))

    def run_transformer(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        all_valid: bool = False,
    ) -> torch.Tensor:
        x, eff_mask = _prepare_transformer_inputs(tokens, self.pos_emb, valid_mask=valid_mask, all_valid=all_valid)
        for blk in self.blocks:
            x = blk(x, valid_mask=eff_mask)
        return self.ln_f(x)

    def predict_transition(
        self, h: torch.Tensor, z_flat: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (prior_logits, reward_symlog_expected, continue_logit)."""
        x = torch.cat([h, z_flat, action], dim=-1)
        prior_logits = self.prior_head(x).view(*x.shape[:-1], self.cfg.stoch_dims, self.cfg.stoch_classes)
        rew_logits = self.reward_head(x)
        reward_symlog = twohot_decode(rew_logits, self.twohot_bins)
        continue_logit = self.continue_head(x).squeeze(-1)
        return prior_logits, reward_symlog, continue_logit

    def predict_prior_state(
        self,
        h: torch.Tensor,
        z_flat: torch.Tensor,
        action: torch.Tensor,
        token_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance 1 step purely in World Model prior space and decode predicted 52D state.

        Unlike posterior reconstruction (which mirrors current occluded observations), this yields
        the World Model's true predictive expectation of unseen people, identity familiarity & departures.
        """
        prior_logits, _, _ = self.predict_transition(h, z_flat, action)
        next_z, _ = self.sample_stoch(prior_logits, deterministic=True)
        next_tok = self.encode_tokens(next_z, action).unsqueeze(1)
        next_ctx = (
            torch.cat([token_history[:, 1:, :], next_tok], dim=1)
            if token_history.shape[1] >= self.cfg.context_len
            else torch.cat([token_history, next_tok], dim=1)
        )
        next_h = self.run_transformer(next_ctx)[:, -1, :]
        decoded = self.state_decoder(torch.cat([next_h, next_z], dim=-1))
        return prior_logits, decoded, next_h, next_z, next_ctx

    def compute_world_model_loss(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        depth_grids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute salience-weighted recon, two-hot reward, continue, and KL-balanced dynamics losses."""
        post_logits = self.encode_posterior_logits(states, depth_grids)  # (B, T, D, C)
        z_flat, post_probs = self.sample_stoch(post_logits, deterministic=False)

        tokens = self.encode_tokens(z_flat, prev_actions)  # (B, T, d_model)
        h = self.run_transformer(tokens, all_valid=True)  # (B, T, d_model)

        feat = torch.cat([h, z_flat], dim=-1)
        pred_states = self.state_decoder(feat)
        sq_err = (pred_states.float() - states.float()).pow(2)
        recon_mse = sq_err.mean()
        recon_loss = float(self.cfg.recon_weight) * (sq_err * self.state_recon_weights.float()).sum(dim=-1).mean()

        trans_in = torch.cat([h, z_flat, actions], dim=-1)
        prior_logits = self.prior_head(trans_in).view(
            *trans_in.shape[:-1], self.cfg.stoch_dims, self.cfg.stoch_classes
        )
        rew_logits = self.reward_head(trans_in)
        pred_cont_logit = self.continue_head(trans_in).squeeze(-1)

        rew_loss = twohot_ce_loss(rew_logits, symlog(rewards), self.twohot_bins)
        cont_targets = 1.0 - dones.float()
        cont_loss = F.binary_cross_entropy_with_logits(pred_cont_logit.float(), cont_targets)

        # Dynamics + representation KL loss between transition prior_{t+1} and posterior_{t+1} (FP32, free nats)
        prior_probs = 0.99 * F.softmax(prior_logits[:, :-1].float(), dim=-1) + 0.01 / float(self.cfg.stoch_classes)
        post_probs_next = post_probs[:, 1:].float()
        free_nats = float(self.cfg.free_nats)

        def _kl_cat(p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            kl = (p * (torch.log(p.clamp_min(1e-6)) - torch.log(q.clamp_min(1e-6)))).sum(dim=(-1, -2))
            return torch.clamp(kl, min=free_nats).mean(), kl.mean()

        dyn_loss, kl_raw = _kl_cat(post_probs_next.detach(), prior_probs)
        rep_loss, _ = _kl_cat(post_probs_next, prior_probs.detach())
        total_loss = (
            recon_loss
            + rew_loss
            + cont_loss
            + float(self.cfg.dyn_loss_weight) * dyn_loss
            + float(self.cfg.rep_loss_weight) * rep_loss
        )

        metrics = {
            "loss/wm_total": float(total_loss.detach().item()),
            "loss/wm_recon": float(recon_loss.detach().item()),
            "loss/wm_recon_mse": float(recon_mse.detach().item()),
            "loss/wm_reward": float(rew_loss.detach().item()),
            "loss/wm_cont": float(cont_loss.detach().item()),
            "loss/wm_kl": float(dyn_loss.detach().item()),
            "loss/wm_kl_raw": float(kl_raw.detach().item()),
            "loss/wm_rep": float(rep_loss.detach().item()),
        }
        return total_loss, metrics, h.detach(), z_flat.detach(), tokens.detach()


class StormActorCritic(nn.Module):
    """DreamerV3-stabilized Hybrid Actor-Critic trained inside STORM imagination rollouts.

    Features:
      - Two-Hot SymLog distributional critic (41 bins) + Slow EMA target critic
      - EMA 5th-95th percentile return normalization for scale-invariant policy advantages
      - Continuous action smoothness (jerk) regularization for high-CoG Mobi stability
    """

    def __init__(self, cfg: StormConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.actor_net = nn.Sequential(
            nn.Linear(cfg.feat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
        )
        self.intent_head = nn.Linear(cfg.d_model, NUM_INTENTS)
        self.cont_mean_head = nn.Linear(cfg.d_model, CONT_ACTION_DIM)
        self.cont_log_std = nn.Parameter(torch.full((CONT_ACTION_DIM,), -0.5))

        self.critic_net = nn.Sequential(
            nn.Linear(cfg.feat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.num_twohot_bins),
        )
        # Zero-init critic output layer so initial expected value is exactly 0.0 (DreamerV3)
        nn.init.zeros_(self.critic_net[-1].weight)
        nn.init.zeros_(self.critic_net[-1].bias)
        # Slow EMA target critic (never directly backpropped; synced via update_target_critic)
        self.target_critic_net = copy.deepcopy(self.critic_net)
        for p in self.target_critic_net.parameters():
            p.requires_grad_(False)

        bins = torch.linspace(cfg.twohot_low, cfg.twohot_high, cfg.num_twohot_bins)
        self.register_buffer("twohot_bins", bins, persistent=False)
        # DreamerV3 EMA 5th & 95th percentile return statistics
        self.register_buffer("ret_ema_low", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ret_ema_high", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ret_ema_initialized", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def update_target_critic(self, tau: float | None = None) -> None:
        """Polyak / EMA update of slow target critic parameters."""
        alpha = float(self.cfg.target_critic_tau if tau is None else tau)
        for p_tgt, p_src in zip(self.target_critic_net.parameters(), self.critic_net.parameters()):
            p_tgt.data.mul_(1.0 - alpha).add_(p_src.data, alpha=alpha)

    @torch.no_grad()
    def _update_return_scale(self, returns: torch.Tensor) -> float:
        flat = returns.detach().float().reshape(-1)
        if flat.numel() < 2:
            return 1.0
        q_lo = torch.quantile(flat, 0.05)
        q_hi = torch.quantile(flat, 0.95)
        if float(self.ret_ema_initialized.item()) < 0.5:
            self.ret_ema_low.copy_(q_lo)
            self.ret_ema_high.copy_(q_hi)
            self.ret_ema_initialized.fill_(1.0)
        else:
            d = float(self.cfg.return_ema_decay)
            self.ret_ema_low.mul_(d).add_(q_lo, alpha=1.0 - d)
            self.ret_ema_high.mul_(d).add_(q_hi, alpha=1.0 - d)
        return float(max(1.0, (self.ret_ema_high - self.ret_ema_low).item()))

    def _forward_actor_raw(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.actor_net(feat)
        intent_logits = self.intent_head(x).float()
        cont_pre_mean = torch.clamp(self.cont_mean_head(x).float(), -5.0, 5.0)
        log_std_hi = 0.0 if self.cfg.use_squashed_gaussian else -0.35
        cont_std = torch.exp(torch.clamp(self.cont_log_std.float(), -2.5, log_std_hi)).expand_as(cont_pre_mean)
        return intent_logits, cont_pre_mean, cont_std

    def _intent_probs(self, intent_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(intent_logits.float(), dim=-1)
        unimix = float(self.cfg.actor_unimix)
        if unimix > 0.0:
            probs = (1.0 - unimix) * probs + unimix / float(NUM_INTENTS)
        return probs

    def forward_actor(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        intent_logits, cont_pre_mean, cont_std = self._forward_actor_raw(feat)
        cont_mean = torch.tanh(cont_pre_mean)
        return intent_logits, cont_mean, cont_std

    def forward_critic_logits(self, feat: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        net = self.target_critic_net if use_target else self.critic_net
        return net(feat)

    def forward_critic(self, feat: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        """Return expected value in symlog space (scalar FP32 per batch/timestep)."""
        logits = self.forward_critic_logits(feat, use_target=use_target)
        return twohot_decode(logits, self.twohot_bins)

    def evaluate_action_log_prob(
        self, feat: torch.Tensor, raw_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate (disc_lp, cont_lp, disc_ent, cont_ent) in FP32 for given 11D actions."""
        intent_logits, cont_pre_mean, cont_std = self._forward_actor_raw(feat)
        intent_probs = self._intent_probs(intent_logits)
        cat_dist = torch.distributions.Categorical(probs=intent_probs)
        intent_idx = raw_actions[..., :NUM_INTENTS].argmax(dim=-1)
        disc_lp = cat_dist.log_prob(intent_idx)
        disc_ent = cat_dist.entropy()

        cont_act = raw_actions[..., NUM_INTENTS:].float()
        if self.cfg.use_squashed_gaussian:
            a_safe = cont_act.clamp(-1.0 + 1e-5, 1.0 - 1e-5)
            u = torch.atanh(a_safe)
            norm_dist = torch.distributions.Normal(cont_pre_mean, cont_std)
            log_jac = torch.log((1.0 - a_safe * a_safe).clamp_min(1e-6))
            cont_lp = (norm_dist.log_prob(u) - log_jac).sum(dim=-1)
            cont_ent = (norm_dist.entropy() + log_jac.clamp(-6.0, 0.0)).sum(dim=-1)
        else:
            cont_mean = torch.tanh(cont_pre_mean)
            norm_dist = torch.distributions.Normal(cont_mean, cont_std)
            cont_lp = norm_dist.log_prob(cont_act.clamp(-1.0, 1.0)).sum(dim=-1)
            cont_ent = norm_dist.entropy().sum(dim=-1)
        return disc_lp, cont_lp, disc_ent, cont_ent

    def _sample_action_detailed(
        self, feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (raw_action, disc_lp, cont_lp, disc_ent, cont_ent, cont_mean) in FP32."""
        intent_logits, cont_pre_mean, cont_std = self._forward_actor_raw(feat)
        intent_probs = self._intent_probs(intent_logits)
        cat_dist = torch.distributions.Categorical(probs=intent_probs)
        intent_idx = cat_dist.sample()
        intent_one_hot = F.one_hot(intent_idx, num_classes=NUM_INTENTS).to(torch.float32)
        intent_st = (intent_one_hot + intent_probs - intent_probs.detach()) * 2.0 - 1.0
        disc_lp = cat_dist.log_prob(intent_idx)
        disc_ent = cat_dist.entropy()

        cont_mean = torch.tanh(cont_pre_mean)
        if self.cfg.use_squashed_gaussian:
            norm_dist = torch.distributions.Normal(cont_pre_mean, cont_std)
            u = norm_dist.rsample()
            cont_sample = torch.tanh(u)
            log_jac = torch.log((1.0 - cont_sample * cont_sample).clamp_min(1e-6))
            cont_lp = (norm_dist.log_prob(u) - log_jac).sum(dim=-1)
            cont_ent = (norm_dist.entropy() + log_jac.clamp(-6.0, 0.0)).sum(dim=-1)
        else:
            norm_dist = torch.distributions.Normal(cont_mean, cont_std)
            cont_raw = norm_dist.rsample()
            cont_sample = torch.clamp(cont_raw, -1.0, 1.0)
            cont_lp = norm_dist.log_prob(cont_raw).sum(dim=-1)
            cont_ent = norm_dist.entropy().sum(dim=-1)
        raw_action = torch.cat([intent_st, cont_sample], dim=-1).to(feat.dtype)
        return raw_action, disc_lp, cont_lp, disc_ent, cont_ent, cont_mean

    def sample_action(
        self, feat: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (raw_action[B,11], log_prob[B], entropy[B])."""
        intent_logits, cont_mean, _ = self.forward_actor(feat)
        intent_probs = self._intent_probs(intent_logits)
        if deterministic:
            max_vals = intent_probs.max(dim=-1, keepdim=True).values
            intent_one_hot = (intent_probs >= max_vals).to(intent_probs.dtype)
            intent_one_hot = intent_one_hot / intent_one_hot.sum(dim=-1, keepdim=True).clamp_min(1.0)
            raw = torch.cat([intent_one_hot * 2.0 - 1.0, cont_mean], dim=-1).to(feat.dtype)
            dummy = torch.zeros(feat.shape[0], device=feat.device, dtype=torch.float32)
            return raw, dummy, dummy

        raw_action, disc_lp, cont_lp, disc_ent, cont_ent, _ = self._sample_action_detailed(feat)
        return raw_action, disc_lp + cont_lp, disc_ent + cont_ent

    def sample_action_with_disc_log_prob(
        self, feat: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (raw_action[B,11], disc_log_prob[B], intent_probs[B,6]) for exact behavior tracking."""
        intent_logits, cont_mean, _ = self.forward_actor(feat)
        intent_probs = self._intent_probs(intent_logits)
        if deterministic:
            max_vals = intent_probs.max(dim=-1, keepdim=True).values
            intent_one_hot = (intent_probs >= max_vals).to(intent_probs.dtype)
            intent_one_hot = intent_one_hot / intent_one_hot.sum(dim=-1, keepdim=True).clamp_min(1.0)
            intent_idx = intent_one_hot.argmax(dim=-1)
            disc_lp = torch.log(intent_probs.gather(-1, intent_idx.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8))
            raw = torch.cat([intent_one_hot * 2.0 - 1.0, cont_mean], dim=-1).to(feat.dtype)
            return raw, disc_lp, intent_probs
        raw_action, disc_lp, _, _, _, _ = self._sample_action_detailed(feat)
        return raw_action, disc_lp, intent_probs

    def compute_imagination_losses(
        self,
        wm: StormWorldModel,
        start_tokens: torch.Tensor,
        start_h: torch.Tensor,
        start_z: torch.Tensor,
        real_actions: torch.Tensor | None = None,
        real_rewards: torch.Tensor | None = None,
        real_dones: torch.Tensor | None = None,
        real_behavior_log_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Multi-timestep parallel STORM imagination + V-trace off-policy critic/AWR grounding.

        Preserves exact causal prefix alignment (left-padded with explicit `valid_mask`), runs all
        returns/KL/two-hot math in FP32, weights imagination by cumulative `gamma * continue`, and
        normalizes advantages using DreamerV3's EMA 5th-95th percentile return scale.
        """
        bsz, seq_len, d_model = start_tokens.shape
        device = start_tokens.device
        tok_dtype = start_tokens.dtype

        # 1) Multi-timestep stratified starting states with full aligned causal prefix (zero pos_emb jump!)
        max_ctx = self.cfg.context_len if int(self.cfg.imag_context_len) <= 0 else int(self.cfg.imag_context_len)
        ctx_w = min(max_ctx, seq_len)
        num_starts = min(max(1, int(self.cfg.imag_num_starts)), seq_len)
        t_min = min(3, seq_len - 1)
        if num_starts > 1 and seq_len - 1 > t_min:
            t_grid = torch.linspace(t_min, seq_len - 1, steps=num_starts, device=device).long().unique(sorted=True)
        else:
            t_grid = torch.tensor([seq_len - 1], device=device, dtype=torch.long)

        ctx_slices = []
        valid_slices = []
        h_slices = []
        z_slices = []
        for t_i in t_grid.tolist():
            seg_start = max(0, t_i - ctx_w + 1)
            seg = start_tokens[:, seg_start : t_i + 1, :]
            seg_len = seg.shape[1]
            pad_len = ctx_w - seg_len
            if pad_len > 0:
                pad = torch.zeros(bsz, pad_len, d_model, device=device, dtype=tok_dtype)
                ctx_sl = torch.cat([pad, seg], dim=1)
                v_sl = torch.cat(
                    [
                        torch.zeros(bsz, pad_len, device=device, dtype=torch.bool),
                        torch.ones(bsz, seg_len, device=device, dtype=torch.bool),
                    ],
                    dim=1,
                )
            else:
                ctx_sl = seg
                v_sl = torch.ones(bsz, ctx_w, device=device, dtype=torch.bool)
            ctx_slices.append(ctx_sl)
            valid_slices.append(v_sl)
            if seg_start > 0:
                with torch.no_grad():
                    h_slices.append(wm.run_transformer(ctx_sl, all_valid=True)[:, -1, :].detach())
            else:
                h_slices.append(start_h[:, t_i, :])
            z_slices.append(start_z[:, t_i, :])

        ctx = torch.cat(ctx_slices, dim=0)        # (B*K, ctx_w, d_model)
        ctx_valid = torch.cat(valid_slices, dim=0)  # (B*K, ctx_w)
        h = torch.cat(h_slices, dim=0)            # (B*K, d_model)
        z = torch.cat(z_slices, dim=0)            # (B*K, stoch_flat_dim)
        one_valid = torch.ones(ctx.shape[0], 1, device=device, dtype=torch.bool)

        feats = [torch.cat([h, z], dim=-1)]
        rew_preds = []
        cont_preds = []
        disc_lps = []
        cont_lps = []
        disc_ents = []
        cont_ents = []
        cont_means = []

        # Roll out World Model transitions strictly under torch.no_grad() (actor uses REINFORCE/AWR).
        for _ in range(self.cfg.imagination_horizon):
            feat = feats[-1]
            act, dlp, clp, dent, cent, c_mean = self._sample_action_detailed(feat.detach())
            with torch.no_grad():
                act_det = act.detach().to(dtype=z.dtype)
                prior_logits, rew_sym, cont_logit = wm.predict_transition(h, z, act_det)
                next_z, _ = wm.sample_stoch(prior_logits, deterministic=False)

                next_tok = wm.encode_tokens(next_z, act_det).unsqueeze(1)
                if ctx.shape[1] >= max_ctx:
                    ctx = torch.cat([ctx[:, 1:, :], next_tok], dim=1)
                    ctx_valid = torch.cat([ctx_valid[:, 1:], one_valid], dim=1)
                else:
                    ctx = torch.cat([ctx, next_tok], dim=1)
                    ctx_valid = torch.cat([ctx_valid, one_valid], dim=1)
                h = wm.run_transformer(ctx, valid_mask=ctx_valid)[:, -1, :]
                z = next_z

            feats.append(torch.cat([h, z], dim=-1))
            rew_preds.append(symexp(rew_sym))
            cont_preds.append(torch.sigmoid(cont_logit.float()))
            disc_lps.append(dlp)
            cont_lps.append(clp)
            disc_ents.append(dent)
            cont_ents.append(cent)
            cont_means.append(c_mean)

        feat_seq = torch.stack(feats, dim=1)  # (B*K, H+1, feat_dim)
        with torch.no_grad():
            target_val_sym = self.forward_critic(feat_seq, use_target=True)
            target_values = symexp(target_val_sym)  # (B*K, H+1) FP32
            target_logits_slow = self.forward_critic_logits(feat_seq[:, :-1], use_target=True).float()
            target_probs_slow = F.softmax(target_logits_slow, dim=-1)

        rews = torch.stack(rew_preds, dim=1).float()    # (B*K, H)
        conts = torch.stack(cont_preds, dim=1).float()  # (B*K, H)
        dlp_seq = torch.stack(disc_lps, dim=1).float()
        clp_seq = torch.stack(cont_lps, dim=1).float()
        dent_seq = torch.stack(disc_ents, dim=1).float()
        cent_seq = torch.stack(cont_ents, dim=1).float()
        cmean_seq = torch.stack(cont_means, dim=1).float()  # (B*K, H, CONT_ACTION_DIM)

        # Lambda-returns with slow EMA target critic (FP32)
        returns = torch.zeros_like(rews)
        next_ret = target_values[:, -1]
        for t in reversed(range(self.cfg.imagination_horizon)):
            bootstrap = (1.0 - self.cfg.gae_lambda) * target_values[:, t + 1] + self.cfg.gae_lambda * next_ret
            next_ret = rews[:, t] + self.cfg.gamma * conts[:, t] * bootstrap
            returns[:, t] = next_ret

        # Cumulative trajectory discount weights w_t = prod_{j<t} (gamma * cont_j)
        if self.cfg.imagination_horizon > 1:
            step_disc = self.cfg.gamma * conts[:, :-1]
            imag_weights = torch.cumprod(torch.cat([torch.ones_like(step_disc[:, :1]), step_disc], dim=1), dim=1).detach()
        else:
            imag_weights = torch.ones_like(rews)

        # DreamerV3 EMA 5th-95th percentile return scale normalization
        ret_scale = self._update_return_scale(returns)
        raw_adv = (returns - target_values[:, :-1]).detach()
        advantage = torch.clamp(raw_adv / ret_scale, -4.0, 4.0)

        # High-CoG smoothness (jerk) penalty on consecutive continuous actor means
        if cmean_seq.shape[1] >= 2 and self.cfg.action_smooth_weight > 0.0:
            smooth_loss = (cmean_seq[:, 1:, :] - cmean_seq[:, :-1, :]).pow(2).mean()
        else:
            smooth_loss = torch.zeros((), device=feat_seq.device, dtype=torch.float32)

        eff_lp = dlp_seq + float(self.cfg.cont_pg_scale) * clp_seq
        ent_w = float(self.cfg.entropy_weight)
        ent_bonus = ent_w * (dent_seq + float(self.cfg.cont_entropy_scale) * cent_seq)
        imag_actor_loss = -(imag_weights * (eff_lp * advantage + ent_bonus)).mean()

        # Two-Hot SymLog distributional critic loss on imagined rollouts + DreamerV3 slow-target regularizer
        pred_critic_logits = self.forward_critic_logits(feat_seq[:, :-1].detach(), use_target=False)
        ce_ret = twohot_ce_loss(pred_critic_logits, symlog(returns.detach()), self.twohot_bins, weights=imag_weights)
        slow_reg = (imag_weights * -(target_probs_slow * F.log_softmax(pred_critic_logits.float(), dim=-1)).sum(dim=-1)).mean()
        critic_loss = ce_ret + float(self.cfg.slow_critic_reg) * slow_reg

        # 2) Off-policy Real-Replay Critic & Advantage-Weighted Actor Grounding (V-trace when behavior log_probs supplied)
        real_awr_loss = torch.zeros((), device=feat_seq.device, dtype=torch.float32)
        real_critic_loss = torch.zeros((), device=feat_seq.device, dtype=torch.float32)
        vtrace_rho_mean = 1.0
        awr_pos_frac = 0.0
        if real_rewards is not None and real_dones is not None and seq_len >= 2:
            real_feats = torch.cat([start_h, start_z], dim=-1).detach()  # (B, T, feat_dim)
            r_disc_lp = r_cont_lp = None
            if real_actions is not None:
                r_disc_lp, r_cont_lp, _, _ = self.evaluate_action_log_prob(real_feats[:, :-1], real_actions[:, :-1])

            with torch.no_grad():
                rv_tgt = symexp(self.forward_critic(real_feats, use_target=True))  # (B, T) FP32
                rv_slow_probs = F.softmax(
                    self.forward_critic_logits(real_feats[:, :-1], use_target=True).float(), dim=-1
                )
                real_cont = (1.0 - real_dones[:, :-1].float()).clamp(0.0, 1.0)
                real_rews_t = real_rewards[:, :-1].float()

                use_vtrace = (
                    real_behavior_log_probs is not None
                    and r_disc_lp is not None
                    and bool(torch.isfinite(real_behavior_log_probs[:, :-1]).all().item())
                )
                if use_vtrace and real_behavior_log_probs is not None and r_disc_lp is not None:
                    beh_lp = real_behavior_log_probs[:, :-1].float()
                    log_ratio = torch.clamp(r_disc_lp.detach().float() - beh_lp, -10.0, 10.0)
                    ratios = torch.exp(log_ratio)
                    rhos = torch.clamp(ratios, max=float(self.cfg.vtrace_rho_bar))
                    cs = torch.clamp(ratios, max=float(self.cfg.vtrace_c_bar)) * float(self.cfg.gae_lambda)
                    vtrace_rho_mean = float(rhos.mean().item())
                    vs_minus_v = torch.zeros_like(real_rews_t)
                    acc = torch.zeros(bsz, device=device, dtype=torch.float32)
                    for t in reversed(range(seq_len - 1)):
                        delta = rhos[:, t] * (
                            real_rews_t[:, t] + self.cfg.gamma * real_cont[:, t] * rv_tgt[:, t + 1] - rv_tgt[:, t]
                        )
                        acc = delta + self.cfg.gamma * real_cont[:, t] * cs[:, t] * acc
                        vs_minus_v[:, t] = acc
                    real_rets = rv_tgt[:, :-1] + vs_minus_v
                    vs_next = torch.cat([real_rets[:, 1:], rv_tgt[:, -1:]], dim=1)
                    raw_real_adv = real_rews_t + self.cfg.gamma * real_cont * vs_next - rv_tgt[:, :-1]
                else:
                    # Without behavior log-probs, use conservative TD(0) to avoid stale off-policy lambda drift
                    real_rets = real_rews_t + self.cfg.gamma * real_cont * rv_tgt[:, 1:]
                    raw_real_adv = real_rets - rv_tgt[:, :-1]
                real_adv_norm = torch.clamp(raw_real_adv / ret_scale, -4.0, 4.0)

            real_v_logits = self.forward_critic_logits(real_feats[:, :-1], use_target=False)
            real_ce = twohot_ce_loss(real_v_logits, symlog(real_rets.detach()), self.twohot_bins)
            real_slow = -(rv_slow_probs * F.log_softmax(real_v_logits.float(), dim=-1)).sum(dim=-1).mean()
            real_critic_loss = real_ce + 0.5 * float(self.cfg.slow_critic_reg) * real_slow
            rc_w = float(self.cfg.real_critic_weight)
            critic_loss = (1.0 - 0.5 * rc_w) * critic_loss + rc_w * real_critic_loss

            if r_disc_lp is not None and r_cont_lp is not None and float(self.cfg.real_awr_weight) > 0.0:
                awr_w = torch.exp(torch.clamp(real_adv_norm * 2.0, -3.0, 3.0)).detach()
                pos_mask = (real_adv_norm > 0.05).to(torch.float32)
                pos_frac = pos_mask.mean()
                awr_pos_frac = float(pos_frac.item())
                w_sum = (pos_mask * awr_w).sum().clamp_min(1e-6)
                # Scale by pos_frac so a single positive sample in a batch never gets full weight 1.0
                w_eff = (pos_mask * awr_w) / w_sum * pos_frac
                real_awr_loss = -(w_eff * (r_disc_lp + float(self.cfg.cont_pg_scale) * r_cont_lp)).sum()

        actor_loss = (
            imag_actor_loss
            + float(self.cfg.real_awr_weight) * real_awr_loss
            + float(self.cfg.action_smooth_weight) * smooth_loss
        )

        metrics = {
            "loss/actor": float(actor_loss.detach().item()),
            "loss/critic": float(critic_loss.detach().item()),
            "loss/actor_smooth": float(smooth_loss.detach().item()),
            "loss/actor_awr": float(real_awr_loss.detach().item()),
            "loss/critic_real": float(real_critic_loss.detach().item()),
            "imagination/mean_return": float(returns.mean().detach().item()),
            "imagination/return_scale": float(ret_scale),
            "imagination/disc_entropy": float(dent_seq.mean().detach().item()),
            "imagination/cont_std": float(torch.exp(self.cont_log_std.detach().float()).mean().item()),
            "imagination/vtrace_rho": float(vtrace_rho_mean),
            "imagination/awr_pos_frac": float(awr_pos_frac),
        }
        return actor_loss, critic_loss, metrics


def load_storm_checkpoint(
    wm: StormWorldModel,
    ac: StormActorCritic,
    ckpt: dict[str, Any],
) -> tuple[int, int]:
    """Load STORM v2 (strict) or legacy v1 (shape-filtered upgrade) checkpoint cleanly.

    Returns (loaded_keys, skipped_keys). Syncs target_critic_net when missing from legacy checkpoints.
    """
    loaded, skipped = 0, 0
    src_cfg = ckpt.get("storm_config", {})
    twohot_range_changed = isinstance(src_cfg, dict) and (
        abs(float(src_cfg.get("twohot_low", wm.cfg.twohot_low)) - float(wm.cfg.twohot_low)) > 1e-6
        or abs(float(src_cfg.get("twohot_high", wm.cfg.twohot_high)) - float(wm.cfg.twohot_high)) > 1e-6
    )
    twohot_head_prefixes = ("reward_head.3.", "critic_net.6.", "target_critic_net.6.")
    for module, key in ((wm, "wm_state_dict"), (ac, "ac_state_dict")):
        src = ckpt.get(key, {})
        dst = module.state_dict()
        filtered = {}
        for k, v in src.items():
            if twohot_range_changed and k.startswith(twohot_head_prefixes):
                skipped += 1
                continue
            if k not in dst:
                skipped += 1
                continue
            dst_t = dst[k]
            if tuple(v.shape) == tuple(dst_t.shape):
                filtered[k] = v
                loaded += 1
            elif k == "state_enc.0.weight" and v.ndim == 2 and dst_t.ndim == 2 and v.shape[0] == dst_t.shape[0] and v.shape[1] < dst_t.shape[1]:
                # Lossless state-dim upgrade (e.g. 52D -> 60D): copy original columns, zero-init new Gemma channels
                upgraded = torch.zeros_like(dst_t)
                upgraded[:, : v.shape[1]] = v.to(device=dst_t.device, dtype=dst_t.dtype)
                filtered[k] = upgraded
                loaded += 1
            elif k == "state_decoder.2.weight" and v.ndim == 2 and dst_t.ndim == 2 and v.shape[1] == dst_t.shape[1] and v.shape[0] < dst_t.shape[0]:
                upgraded = torch.zeros_like(dst_t)
                upgraded[: v.shape[0], :] = v.to(device=dst_t.device, dtype=dst_t.dtype)
                filtered[k] = upgraded
                loaded += 1
            elif k == "state_decoder.2.bias" and v.ndim == 1 and dst_t.ndim == 1 and v.shape[0] < dst_t.shape[0]:
                upgraded = torch.zeros_like(dst_t)
                upgraded[: v.shape[0]] = v.to(device=dst_t.device, dtype=dst_t.dtype)
                filtered[k] = upgraded
                loaded += 1
            else:
                skipped += 1
        module.load_state_dict(filtered, strict=False)
    # If legacy checkpoint lacked target_critic_net or two-hot bin bounds changed, sync slow target cleanly
    if twohot_range_changed or not any(k.startswith("target_critic_net.") for k in ckpt.get("ac_state_dict", {})):
        ac.update_target_critic(tau=1.0)
    return loaded, skipped


class StormDeployPolicy(nn.Module):
    """Decoder-free inference wrapper for ONNX / TensorRT FP16 deployment on Jetson Orin.

    Also retains `prior_head` (tiny 2-layer MLP) to compute real-time online world-model
    surprise KL(posterior || prior) on every 10 Hz tick so Mobi detects novel environments.
    """

    def __init__(self, wm: StormWorldModel, ac: StormActorCritic) -> None:
        super().__init__()
        self.cfg = wm.cfg
        self.state_enc = wm.state_enc
        self.depth_enc = wm.depth_enc
        self.post_head = wm.post_head
        self.prior_head = wm.prior_head
        self.token_proj = wm.token_proj
        self.pos_emb = wm.pos_emb
        self.blocks = wm.blocks
        self.ln_f = wm.ln_f
        self.actor_net = ac.actor_net
        self.intent_head = ac.intent_head
        self.cont_mean_head = ac.cont_mean_head

    def forward(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        token_history: torch.Tensor,
        prev_prior_logits: torch.Tensor,
        depth_grid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape 10 Hz tick returning (raw_action, next_history, next_prior_logits, wm_surprise)."""
        feat = self.state_enc(state)
        if self.depth_enc is not None:
            if depth_grid is None:
                raise ValueError("depth_grid is required when use_depth_cnn=True")
            grid_emb = self.depth_enc(depth_grid)
            feat = torch.cat([feat, grid_emb], dim=-1)

        logits = self.post_head(feat).view(-1, self.cfg.stoch_dims, self.cfg.stoch_classes)
        probs = F.softmax(logits.float(), dim=-1)
        unimix = 0.01 / float(self.cfg.stoch_classes)
        post_u = 0.99 * probs + unimix
        prior_u = 0.99 * F.softmax(prev_prior_logits.float(), dim=-1) + unimix
        kl = (
            post_u * (torch.log(post_u.clamp_min(1e-6)) - torch.log(prior_u.clamp_min(1e-6)))
        ).sum(dim=-1).mean(dim=-1, keepdim=True)
        wm_surprise = torch.tanh(kl.clamp_min(0.0) / 1.5).to(state.dtype)

        max_vals = probs.max(dim=-1, keepdim=True).values
        one_hot = (probs >= max_vals).to(probs.dtype)
        one_hot = one_hot / one_hot.sum(dim=-1, keepdim=True).clamp_min(1.0)
        z_flat = one_hot.flatten(-2).to(state.dtype)

        new_token = self.token_proj(torch.cat([z_flat, prev_action], dim=-1)).unsqueeze(1)
        next_history = torch.cat([token_history[:, 1:, :], new_token], dim=1)

        # Left-aligned positional encoding + pad masking for zero-initialized episode prefix
        x, eff_mask = _prepare_transformer_inputs(next_history, self.pos_emb)
        for blk in self.blocks:
            x = blk(x, valid_mask=eff_mask)
        h_t = self.ln_f(x)[:, -1, :]

        ac_in = torch.cat([h_t, z_flat], dim=-1)
        ac_feat = self.actor_net(ac_in)
        intent_logits = self.intent_head(ac_feat)
        # Match training distribution exactly (discrete one-hot in {-1, +1}) so WM prior_head sees zero shift!
        intent_max = intent_logits.max(dim=-1, keepdim=True).values
        intent_oh = (intent_logits >= intent_max).to(intent_logits.dtype)
        intent_oh = intent_oh / intent_oh.sum(dim=-1, keepdim=True).clamp_min(1.0)
        intent_scores = intent_oh * 2.0 - 1.0
        cont_mean = torch.tanh(self.cont_mean_head(ac_feat))
        raw_action = torch.cat([intent_scores, cont_mean], dim=-1)

        # Predict next latent prior for next tick's novelty/surprise measurement
        trans_in = torch.cat([h_t, z_flat, raw_action], dim=-1)
        next_prior_logits = self.prior_head(trans_in).view(-1, self.cfg.stoch_dims, self.cfg.stoch_classes)
        return raw_action, next_history, next_prior_logits, wm_surprise

"""STORM (Stochastic Transformer World Model) + Imagination Actor-Critic & ONNX Deploy Policy."""

from __future__ import annotations

import math
from dataclasses import dataclass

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
    """Symmetric logarithm compression for reward/value stability (DreamerV3/STORM)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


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

    @property
    def stoch_flat_dim(self) -> int:
        return self.stoch_dims * self.stoch_classes

    @property
    def feat_dim(self) -> int:
        return self.d_model + self.stoch_flat_dim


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, D)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn + self.causal_mask[:, :, :seq_len, :seq_len]
        weights = F.softmax(attn, dim=-1)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class StormWorldModel(nn.Module):
    """Causal Transformer World Model with discrete categorical latents."""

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
        self.reward_head = nn.Sequential(
            nn.Linear(trans_in, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, 1),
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
        """Unimix 1% categorical probabilities + straight-through one-hot sample."""
        num_classes = logits.shape[-1]
        probs = F.softmax(logits, dim=-1)
        probs = 0.99 * probs + 0.01 / float(num_classes)
        if deterministic:
            max_vals = probs.max(dim=-1, keepdim=True).values
            one_hot = (probs >= max_vals).to(probs.dtype)
            # Break exact ties cleanly by normalizing over max positions
            one_hot = one_hot / one_hot.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return one_hot.flatten(-2), probs
        idx = torch.distributions.Categorical(probs=probs).sample()
        one_hot = F.one_hot(idx, num_classes=num_classes).to(probs.dtype)
        st = one_hot + probs - probs.detach()
        return st.flatten(-2), probs

    def encode_tokens(self, z_flat: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        return self.token_proj(torch.cat([z_flat, prev_action], dim=-1))

    def run_transformer(self, tokens: torch.Tensor) -> torch.Tensor:
        seq_len = tokens.shape[1]
        x = tokens + self.pos_emb[:, :seq_len, :]
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def predict_transition(
        self, h: torch.Tensor, z_flat: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([h, z_flat, action], dim=-1)
        prior_logits = self.prior_head(x).view(*x.shape[:-1], self.cfg.stoch_dims, self.cfg.stoch_classes)
        reward_symlog = self.reward_head(x).squeeze(-1)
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
        """Compute reconstruction, reward, continue, and KL-balanced dynamics losses."""
        post_logits = self.encode_posterior_logits(states, depth_grids)  # (B, T, D, C)
        z_flat, post_probs = self.sample_stoch(post_logits, deterministic=False)

        tokens = self.encode_tokens(z_flat, prev_actions)  # (B, T, d_model)
        h = self.run_transformer(tokens)  # (B, T, d_model)

        feat = torch.cat([h, z_flat], dim=-1)
        pred_states = self.state_decoder(feat)
        recon_loss = F.mse_loss(pred_states, states)

        prior_logits, pred_rew_sym, pred_cont_logit = self.predict_transition(h, z_flat, actions)
        rew_loss = F.mse_loss(pred_rew_sym, symlog(rewards))
        cont_targets = 1.0 - dones
        cont_loss = F.binary_cross_entropy_with_logits(pred_cont_logit, cont_targets)

        # Dynamics + representation KL loss between transition prior_{t+1} and posterior_{t+1}
        prior_probs = 0.99 * F.softmax(prior_logits[:, :-1], dim=-1) + 0.01 / float(self.cfg.stoch_classes)
        post_probs_next = post_probs[:, 1:]

        def _kl_cat(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
            kl = (p * (torch.log(p.clamp_min(1e-6)) - torch.log(q.clamp_min(1e-6)))).sum(dim=(-1, -2))
            return torch.clamp(kl, min=1.0).mean()

        dyn_loss = _kl_cat(post_probs_next.detach(), prior_probs)
        rep_loss = _kl_cat(post_probs_next, prior_probs.detach())
        total_loss = recon_loss + rew_loss + cont_loss + 0.5 * dyn_loss + 0.1 * rep_loss

        metrics = {
            "loss/wm_total": float(total_loss.detach().item()),
            "loss/wm_recon": float(recon_loss.detach().item()),
            "loss/wm_reward": float(rew_loss.detach().item()),
            "loss/wm_kl": float(dyn_loss.detach().item()),
        }
        return total_loss, metrics, h.detach(), z_flat.detach(), tokens.detach()


class StormActorCritic(nn.Module):
    """Hybrid Actor-Critic trained inside STORM imagination rollouts."""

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
            nn.SiLU(),
            nn.Linear(cfg.d_model, 1),
        )

    def forward_actor(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.actor_net(feat)
        intent_logits = self.intent_head(x)
        cont_mean = torch.tanh(self.cont_mean_head(x))
        cont_std = torch.exp(torch.clamp(self.cont_log_std, -3.0, 0.5)).expand_as(cont_mean)
        return intent_logits, cont_mean, cont_std

    def forward_critic(self, feat: torch.Tensor) -> torch.Tensor:
        return self.critic_net(feat).squeeze(-1)

    def sample_action(
        self, feat: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (raw_action[B,9], log_prob[B], entropy[B])."""
        intent_logits, cont_mean, cont_std = self.forward_actor(feat)
        intent_probs = F.softmax(intent_logits, dim=-1)
        if deterministic:
            max_vals = intent_probs.max(dim=-1, keepdim=True).values
            intent_one_hot = (intent_probs >= max_vals).to(intent_probs.dtype)
            raw = torch.cat([intent_one_hot * 2.0 - 1.0, cont_mean], dim=-1)
            dummy = torch.zeros(feat.shape[0], device=feat.device, dtype=feat.dtype)
            return raw, dummy, dummy

        cat_dist = torch.distributions.Categorical(probs=intent_probs)
        intent_idx = cat_dist.sample()
        intent_one_hot = F.one_hot(intent_idx, num_classes=NUM_INTENTS).to(feat.dtype)
        # Differentiable straight-through soft intent logits scaled to [-1, 1]
        intent_st = (intent_one_hot + intent_probs - intent_probs.detach()) * 2.0 - 1.0

        norm_dist = torch.distributions.Normal(cont_mean, cont_std)
        cont_sample = torch.clamp(norm_dist.rsample(), -1.0, 1.0)
        log_prob = cat_dist.log_prob(intent_idx) + norm_dist.log_prob(cont_sample).sum(dim=-1)
        entropy = cat_dist.entropy() + norm_dist.entropy().sum(dim=-1)
        raw_action = torch.cat([intent_st, cont_sample], dim=-1)
        return raw_action, log_prob, entropy

    def compute_imagination_losses(
        self,
        wm: StormWorldModel,
        start_tokens: torch.Tensor,
        start_h: torch.Tensor,
        start_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Roll out H steps in latent space and compute Actor & Critic losses."""
        bsz, seq_len, d_model = start_tokens.shape
        # Pick last timestep states as imagination start points
        h = start_h[:, -1, :]
        z = start_z[:, -1, :]
        ctx_len = min(seq_len, self.cfg.context_len)
        ctx = start_tokens[:, -ctx_len:, :]

        feats = [torch.cat([h, z], dim=-1)]
        rew_preds = []
        cont_preds = []
        log_probs = []
        entropies = []

        # Freeze World Model weights cleanly during Actor-Critic imagination so AC gradients never pollute WM
        wm_req_grad = [p.requires_grad for p in wm.parameters()]
        for p in wm.parameters():
            p.requires_grad_(False)
        try:
            for _ in range(self.cfg.imagination_horizon):
                feat = feats[-1]
                act, lp, ent = self.sample_action(feat.detach(), deterministic=False)
                prior_logits, rew_sym, cont_logit = wm.predict_transition(h, z, act)
                next_z, _ = wm.sample_stoch(prior_logits, deterministic=False)

                next_tok = wm.encode_tokens(next_z, act).unsqueeze(1)
                ctx = (
                    torch.cat([ctx[:, 1:, :], next_tok], dim=1)
                    if ctx.shape[1] >= self.cfg.context_len
                    else torch.cat([ctx, next_tok], dim=1)
                )
                h = wm.run_transformer(ctx)[:, -1, :]
                z = next_z

                feats.append(torch.cat([h, z], dim=-1))
                rew_preds.append(symexp(rew_sym))
                cont_preds.append(torch.sigmoid(cont_logit))
                log_probs.append(lp)
                entropies.append(ent)
        finally:
            for p, req in zip(wm.parameters(), wm_req_grad):
                p.requires_grad_(req)

        feat_seq = torch.stack(feats, dim=1)  # (B, H+1, feat_dim)
        values = symexp(self.forward_critic(feat_seq))  # (B, H+1)
        rews = torch.stack(rew_preds, dim=1)  # (B, H)
        conts = torch.stack(cont_preds, dim=1)  # (B, H)
        lp_seq = torch.stack(log_probs, dim=1)  # (B, H)
        ent_seq = torch.stack(entropies, dim=1)  # (B, H)

        # Compute lambda-returns
        returns = torch.zeros_like(rews)
        next_ret = values[:, -1].detach()
        for t in reversed(range(self.cfg.imagination_horizon)):
            bootstrap = (1.0 - self.cfg.gae_lambda) * values[:, t + 1].detach() + self.cfg.gae_lambda * next_ret
            next_ret = rews[:, t] + self.cfg.gamma * conts[:, t] * bootstrap
            returns[:, t] = next_ret

        raw_adv = (returns - values[:, :-1]).detach()
        adv_scale = raw_adv.std().clamp_min(1.0)
        advantage = raw_adv / adv_scale
        actor_loss = -(lp_seq * advantage + 2e-3 * ent_seq).mean()
        critic_loss = F.mse_loss(self.forward_critic(feat_seq[:, :-1].detach()), symlog(returns.detach()))

        metrics = {
            "loss/actor": float(actor_loss.detach().item()),
            "loss/critic": float(critic_loss.detach().item()),
            "imagination/mean_return": float(returns.mean().detach().item()),
        }
        return actor_loss, critic_loss, metrics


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
        probs = F.softmax(logits, dim=-1)
        unimix = 0.01 / float(self.cfg.stoch_classes)
        post_u = 0.99 * probs + unimix
        prior_u = 0.99 * F.softmax(prev_prior_logits, dim=-1) + unimix
        kl = (post_u * (torch.log(post_u) - torch.log(prior_u))).sum(dim=-1).mean(dim=-1, keepdim=True)
        wm_surprise = torch.tanh(kl.clamp_min(0.0) / 1.5)

        max_vals = probs.max(dim=-1, keepdim=True).values
        one_hot = (probs >= max_vals).to(probs.dtype)
        one_hot = one_hot / one_hot.sum(dim=-1, keepdim=True).clamp_min(1.0)
        z_flat = one_hot.flatten(-2)

        new_token = self.token_proj(torch.cat([z_flat, prev_action], dim=-1)).unsqueeze(1)
        next_history = torch.cat([token_history[:, 1:, :], new_token], dim=1)

        seq_len = next_history.shape[1]
        x = next_history + self.pos_emb[:, :seq_len, :]
        for blk in self.blocks:
            x = blk(x)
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

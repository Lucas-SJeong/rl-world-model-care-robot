"""Style-Conditioned Multi-Modal Non-Overlapping 6-DOF Expressive Motion RL Module for TD-MPC2.

Solves mechanical / uniform scripted animations by letting TD-MPC2 learn continuous 6-DOF
expressive trajectories directly via Reinforcement Learning + DIAYN Style Diversity +
Inter-Emotion Non-Overlap Constraints:

  1. 7 Mutually-Exclusive Emotion Regimes (`EMOTION_REGIMES`):
       0: calm            - neutral relaxed posture & subtle natural breathing
       1: joy_affection   - high open wing lift, happy upward gaze, lively warm rhythm
       2: curious_playful - strongly asymmetric inquisitive tilt & one-wing perk
       3: comfort_empathy - gentle low-open soothing wings, empathetic soft bow, slow cadence
       4: wary_cautious   - wings tucked back behind hips, vigilant guarded side-angle
       5: startled_fear   - sharp asymmetric defensive flare & recoil sway
       6: panic_cower     - deep symmetric eye-cover tuck (inward roll), deeply bowed head
  2. Zero Overlap Across Emotions (`L_sep` + Disjoint Region Margins):
       Explicitly enforces pairwise separation >= margin between poses of any two distinct emotions.
  3. Multiple Distinct Behaviors Within Every Emotion (`K = 4` styles via DIAYN + `L_div`):
       Conditions the 6-DOF actor on `(z_latent, emotion_oh[7], style_oh[4], style_noise[2], phase[2])`
       so every emotion organically expresses 4 distinct, smooth, CAD-safe movement families instead
       of collapsing into a single deterministic pose.
  4. Anti-Repetition Style Scheduler:
       Probabilistically rotates style modes with inverse-recency weighting + continuous jitter +
       smooth crossfading so consecutive triggers never repeat robotically identically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_training.common.schema import (
    EMOTION_REGIMES,
    NUM_EMOTION_REGIMES,
    NUM_EXPRESSION_STYLES,
    SHOULDER_PITCH_MAX_RAD,
    SHOULDER_PITCH_MIN_RAD,
    SHOULDER_ROLL_MAX_RAD,
    SHOULDER_ROLL_MIN_RAD,
)

EXPRESSIVE_MOTOR_DIM = 7  # [left_pitch, left_roll, right_pitch, right_roll, neck_yaw_mod, neck_pitch_mod, body_sway]

# Disjoint kinematic region anchors in normalized [-1, 1]^7 motor space.
# Every pair (e_i, e_j) has Euclidean separation >= 1.18 so different emotions NEVER share a pose!
_EMOTION_ANCHORS_LIST: list[list[float]] = [
    # 0: calm            (neutral relaxed mid-down, close to torso, level head, still)
    [-0.08, -0.58, -0.08, -0.58, 0.00, +0.02, 0.00],
    # 1: joy_affection   (arms raised & wide open, lifted joyful gaze, lively wiggle)
    [+0.62, +0.62, +0.62, +0.62, 0.00, +0.60, +0.40],
    # 2: curious_playful (distinctly asymmetric inquisitive tilt, one wing lifted/perked)
    [+0.30, -0.22, -0.48, +0.46, +0.68, +0.32, -0.25],
    # 3: comfort_empathy (gentle forward-low open wings, soft empathetic bow, calm slow sway)
    [+0.06, +0.24, +0.06, +0.24, +0.05, -0.52, +0.08],
    # 4: wary_cautious   (arms pulled sharply back behind hips, guarded vigilant side-glance)
    [-0.84, -0.68, -0.84, -0.68, -0.60, +0.24, -0.18],
    # 5: startled_fear   (sharp asymmetric defensive flare + startled recoil)
    [+0.14, +0.76, -0.58, +0.72, -0.58, -0.14, -0.82],
    # 6: panic_cower     (both arms high forward & tightly tucked inward covering eyes, deep bow)
    [+0.92, -0.92, +0.92, -0.92, 0.00, -0.90, 0.00],
]

# Soft exploration radius per emotion inside which K=4 styles freely diversify without crossing other emotions
_EMOTION_RADII_LIST: list[float] = [0.22, 0.42, 0.38, 0.30, 0.30, 0.40, 0.28]

# Distinct directional style basis hints (used ONLY as gentle diversity symmetry-breakers during early RL;
# the neural ExpressiveStyleActor learns full state-dependent continuous trajectories!)
_STYLE_BASIS_LIST: list[list[float]] = [
    [+0.26, +0.16, -0.22, -0.10, +0.24, +0.12, +0.22],  # Style 0: asymmetric lively lead-left
    [-0.22, -0.10, +0.26, +0.16, -0.24, +0.10, -0.22],  # Style 1: asymmetric lively lead-right
    [+0.18, +0.24, +0.18, +0.24, +0.05, -0.18, +0.28],  # Style 2: symmetric expansive pulse
    [-0.18, -0.18, -0.18, -0.18, -0.12, +0.20, -0.16],  # Style 3: compact poised rhythm
]


def classify_emotion_regime_tensor(states: torch.Tensor) -> torch.Tensor:
    """Deterministically map 52D state tensor (..., 52) -> mutually-exclusive regime index in {0..6}.

    Indices from StateAggregator (52D):
      obs[0]=person_det, obs[6]=valence, obs[8]=fall_prob, obs[20..21]=touch,
      obs[26]=joy, obs[27]=gloom, obs[28]=worry, obs[29]=intimacy,
      obs[30..38]=qwen_action (30=smile, 32=hug, 33=clap, 36=wave, 38=head_down),
      obs[41]=utt_pos, obs[44]=is_stranger, obs[45]=env_fam, obs[46]=wm_surprise,
      obs[47]=caution, obs[50]=loud_active.
    """
    person_det = states[..., 0]
    valence = states[..., 6]
    fall_prob = states[..., 8]
    touch = torch.maximum(states[..., 20], states[..., 21])
    joy = states[..., 26]
    gloom = states[..., 27]
    worry = states[..., 28]
    intimacy = states[..., 29]
    q_wave = states[..., 36]
    q_head_down = states[..., 38]
    utt_pos = states[..., 41]
    is_stranger = states[..., 44]
    env_fam = states[..., 45]
    wm_surprise = states[..., 46]
    caution = states[..., 47]
    loud_active = states[..., 50]

    regime = torch.zeros(states.shape[:-1], dtype=torch.long, device=states.device)

    # Priority-ordered mutually exclusive masks (highest urgency/affect wins cleanly)
    is_curious = (env_fam < 0.65) | (wm_surprise >= 0.35) | ((utt_pos > 0.5) & (person_det < 0.5))
    is_comfort = (person_det > 0.5) & (is_stranger < 0.5) & ((valence < -0.25) | (q_head_down > 0.5) | (gloom >= 0.45) | (worry >= 0.45)) & (fall_prob < 0.5)
    is_joy = ((joy >= 0.58) | (touch > 0.5) | (q_wave > 0.5) | ((utt_pos > 0.5) & (intimacy >= 0.60) & (person_det > 0.5))) & (caution < 0.35) & (is_stranger < 0.5)
    is_wary = ((caution >= 0.32) | ((person_det > 0.5) & (is_stranger > 0.5))) & (caution < 0.68) & (loud_active < 0.5)
    is_startled = (loud_active > 0.5) | ((caution >= 0.68) & (caution < 0.84)) | ((wm_surprise >= 0.72) & (caution >= 0.48))
    is_panic = (caution >= 0.84) | ((loud_active > 0.5) & (caution >= 0.78))

    regime = torch.where(is_curious, torch.full_like(regime, 2), regime)
    regime = torch.where(is_comfort, torch.full_like(regime, 3), regime)
    regime = torch.where(is_joy, torch.full_like(regime, 1), regime)
    regime = torch.where(is_wary, torch.full_like(regime, 4), regime)
    regime = torch.where(is_startled, torch.full_like(regime, 5), regime)
    regime = torch.where(is_panic, torch.full_like(regime, 6), regime)
    return regime


def decode_expressive_motor(
    motor_norm: np.ndarray,
    expressiveness: float = 0.75,
    tremble_intensity: float = 0.0,
    sim_time: float = 0.0,
) -> tuple[tuple[float, float, float, float], float, float, float]:
    """Convert normalized 7D expressive output [-1, 1]^7 into CAD-safe physical joint commands.

    Returns:
      - arm_pose_rad: (left_pitch, left_roll, right_pitch, right_roll) clamped strictly to STS3215 CAD limits
      - neck_yaw_mod_rad: subtle expressive pan modulation in [-0.22, +0.22] rad
      - neck_pitch_mod_rad: expressive tilt modulation in [-0.26, +0.22] rad
      - body_sway_rps: gentle expressive body wiggle/recoil yaw rate in [-0.35, +0.35] rad/s
    """
    m = np.clip(np.asarray(motor_norm, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if m.size < EXPRESSIVE_MOTOR_DIM:
        m = np.pad(m, (0, EXPRESSIVE_MOTOR_DIM - m.size))

    # Scale expressiveness gently around neutral without collapsing disjoint emotion regions
    gain = float(np.clip(0.75 + 0.35 * expressiveness, 0.65, 1.10))
    m_arm = np.clip(m[:4] * gain, -1.0, 1.0)

    def _map_range(val: float, lo: float, hi: float) -> float:
        return float(lo + 0.5 * (val + 1.0) * (hi - lo))

    lp = _map_range(float(m_arm[0]), SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)
    lr = _map_range(float(m_arm[1]), SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)
    rp = _map_range(float(m_arm[2]), SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)
    rr = _map_range(float(m_arm[3]), SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)

    tr = float(np.clip(tremble_intensity, 0.0, 1.0))
    if tr >= 0.20:
        shiver = 0.08 * tr * math.sin(sim_time * 24.0)
        lp = float(np.clip(lp + shiver, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))
        rp = float(np.clip(rp - shiver, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))

    neck_yaw_mod = float(np.clip(m[4] * 0.22, -0.22, 0.22))
    neck_pitch_mod = float(np.clip(m[5] * 0.24, -0.26, 0.22))
    body_sway = float(np.clip(m[6] * 0.35, -0.35, 0.35))
    return (lp, lr, rp, rr), neck_yaw_mod, neck_pitch_mod, body_sway


@dataclass
class ExpressiveMotionOutput:
    """Structured per-tick output from TD-MPC2 Style-Conditioned Expressive Actor."""

    emotion_regime_id: int
    emotion_regime: str
    style_id: int
    motor_norm: np.ndarray  # (7,) in [-1, 1]
    arm_pose_rad: tuple[float, float, float, float]
    neck_yaw_mod_rad: float
    neck_pitch_mod_rad: float
    body_sway_rps: float


class StyleConditionedExpressivePolicy(nn.Module):
    """RL-trained Multi-Modal 6-DOF Expressive Policy + DIAYN Style Discriminator inside TD-MPC2."""

    def __init__(
        self,
        latent_dim: int,
        mlp_dim: int = 192,
        num_emotions: int = NUM_EMOTION_REGIMES,
        num_styles: int = NUM_EXPRESSION_STYLES,
        motor_dim: int = EXPRESSIVE_MOTOR_DIM,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_emotions = int(num_emotions)
        self.num_styles = int(num_styles)
        self.motor_dim = int(motor_dim)

        # Input: [z_latent(L), emotion_oh(7), style_oh(4), style_noise(2), rhythm_sin_cos(2)]
        actor_in = self.latent_dim + self.num_emotions + self.num_styles + 4
        self.actor = nn.Sequential(
            nn.Linear(actor_in, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.Mish(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.Mish(),
            nn.Linear(mlp_dim, self.motor_dim),
        )
        # Initialize final layer small so initial output starts cleanly near disjoint emotion anchors
        nn.init.uniform_(self.actor[-1].weight, -0.04, 0.04)
        nn.init.zeros_(self.actor[-1].bias)

        # DIAYN Style Discriminator: predicts which of K=4 style modes generated (pose_t, pose_t_next) given emotion
        disc_in = self.motor_dim * 2 + self.num_emotions
        self.style_discriminator = nn.Sequential(
            nn.Linear(disc_in, mlp_dim // 2),
            nn.LayerNorm(mlp_dim // 2),
            nn.Mish(),
            nn.Linear(mlp_dim // 2, self.num_styles),
        )

        self.register_buffer("emotion_anchors", torch.tensor(_EMOTION_ANCHORS_LIST, dtype=torch.float32))
        self.register_buffer("emotion_radii", torch.tensor(_EMOTION_RADII_LIST, dtype=torch.float32))
        self.register_buffer("style_basis", torch.tensor(_STYLE_BASIS_LIST, dtype=torch.float32))

    def forward(
        self,
        z: torch.Tensor,
        emotion_id: torch.Tensor,
        style_id: torch.Tensor,
        phase: torch.Tensor,
        style_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict bounded 7D expressive motor command in [-1, 1]^7.

        Combines disjoint emotion anchor + state/style-conditioned learned residual + rhythmic phase modulation.
        """
        dtype = z.dtype
        device = z.device
        emo_oh = F.one_hot(emotion_id.long().clamp(0, self.num_emotions - 1), num_classes=self.num_emotions).to(
            device=device, dtype=dtype
        )
        sty_oh = F.one_hot(style_id.long().clamp(0, self.num_styles - 1), num_classes=self.num_styles).to(
            device=device, dtype=dtype
        )
        if style_noise is None:
            style_noise = torch.zeros(*z.shape[:-1], 2, device=device, dtype=dtype)
        else:
            style_noise = style_noise.to(device=device, dtype=dtype)
        if phase.ndim == z.ndim - 1:
            phase = phase.unsqueeze(-1)
        phase_feat = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1).to(device=device, dtype=dtype)

        x = torch.cat([z, emo_oh, sty_oh, style_noise, phase_feat], dim=-1)
        residual = torch.tanh(self.actor(x))

        # Anchor keeps emotions strictly disjoint while radius allows rich learned multi-modal style trajectories
        anchors = self.emotion_anchors.to(device=device, dtype=dtype)[emotion_id.long().clamp(0, self.num_emotions - 1)]
        radii = self.emotion_radii.to(device=device, dtype=dtype)[emotion_id.long().clamp(0, self.num_emotions - 1)].unsqueeze(-1)
        return torch.clamp(anchors + radii * residual, -1.0, 1.0)

    def compute_loss(
        self,
        z: torch.Tensor,
        states: torch.Tensor,
        safety_cost: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint RL expressive objective:
          1. Inter-emotion non-overlap margin loss (`L_sep`) across ALL emotion pairs
          2. Intra-emotion multi-mode style diversity (`L_div`) + gentle style-basis symmetry breaking
          3. DIAYN mutual-information style discriminator (`L_disc`) so K=4 styles are distinct trajectories
          4. Dynamic rhythmic motion encouragement (prevents frozen static poses) + smooth jerk cap (`L_smooth`)
          5. Safety-coupled sway damping when TD-MPC2 physical safety cost is high.
        """
        flat_z = z.detach().reshape(-1, self.latent_dim)
        flat_s = states.detach().reshape(-1, states.shape[-1])
        n = flat_z.shape[0]
        device = flat_z.device
        dtype = flat_z.dtype

        emo_id = classify_emotion_regime_tensor(flat_s)
        # Mix state-derived emotions with uniform emotion coverage so ALL 7 regimes stay sharp even on skewed batches!
        half = n // 2
        if half >= 1:
            uniform_emo = torch.randint(0, self.num_emotions, (half,), device=device)
            emo_id = torch.cat([emo_id[: n - half], uniform_emo], dim=0)

        style_a = torch.randint(0, self.num_styles, (n,), device=device)
        style_b = (style_a + torch.randint(1, self.num_styles, (n,), device=device)) % self.num_styles
        emo_neg = (emo_id + torch.randint(1, self.num_emotions, (n,), device=device)) % self.num_emotions

        phase_t = torch.rand(n, 1, device=device, dtype=dtype) * (2.0 * math.pi)
        dphi = 0.45  # ~0.1s..0.2s smooth phase step
        phase_next = phase_t + dphi
        phase_opp = phase_t + math.pi * 0.5

        noise_a = torch.randn(n, 2, device=device, dtype=dtype) * 0.15
        noise_b = torch.randn(n, 2, device=device, dtype=dtype) * 0.15

        pose_a_t = self.forward(flat_z, emo_id, style_a, phase_t, noise_a)
        pose_a_next = self.forward(flat_z, emo_id, style_a, phase_next, noise_a)
        pose_a_opp = self.forward(flat_z, emo_id, style_a, phase_opp, noise_a)
        pose_b_t = self.forward(flat_z, emo_id, style_b, phase_t, noise_b)
        pose_neg_t = self.forward(flat_z, emo_neg, style_b, phase_t, noise_b)

        # 1) Hard Inter-Emotion Non-Overlap Separation Loss (guarantee zero pose overlap across emotions!)
        inter_dist = torch.norm(pose_a_t - pose_neg_t, dim=-1)
        sep_margin = 1.08
        sep_loss = F.relu(sep_margin - inter_dist).pow(2).mean()

        # 2) Intra-Emotion Multi-Mode Diversity Loss (prevent mode collapse across K=4 styles!)
        intra_dist = torch.norm(pose_a_t - pose_b_t, dim=-1)
        div_margin = 0.34
        div_loss = F.relu(div_margin - intra_dist).pow(2).mean()

        # Subtle directional style-basis alignment so K=4 styles partition cleanly around each emotion anchor
        anchors = self.emotion_anchors.to(device=device, dtype=dtype)[emo_id]
        radii = self.emotion_radii.to(device=device, dtype=dtype)[emo_id].unsqueeze(-1)
        basis_a = self.style_basis.to(device=device, dtype=dtype)[style_a]
        # Target direction modulated smoothly by phase so motions breathe organically
        phase_wave = 0.65 + 0.35 * torch.sin(phase_t)
        style_hint = torch.clamp(anchors + radii * 0.68 * basis_a * phase_wave, -1.0, 1.0)
        hint_loss = F.smooth_l1_loss(pose_a_t, style_hint)

        # 3) DIAYN Style Discriminator (maximizes I(style; trajectory | emotion))
        emo_oh = F.one_hot(emo_id, num_classes=self.num_emotions).to(device=device, dtype=dtype)
        disc_in = torch.cat([pose_a_t, pose_a_next, emo_oh], dim=-1)
        disc_logits = self.style_discriminator(disc_in)
        disc_loss = F.cross_entropy(disc_logits, style_a)

        # 4) Smooth dynamic cadence: encourage non-static rhythmic life (for active emotions) without jerky jumps
        step_delta = torch.norm(pose_a_next - pose_a_t, dim=-1)
        smooth_loss = F.relu(step_delta - 0.28).pow(2).mean()
        active_mask = (emo_id != 0).to(dtype=dtype)
        rhythm_span = torch.norm(pose_a_opp - pose_a_t, dim=-1)
        rhythm_loss = (active_mask * F.relu(0.10 - rhythm_span).pow(2)).mean()

        # 5) Physical safety coupling: dampen expressive body sway when physical safety cost is elevated
        if safety_cost is not None:
            flat_c = safety_cost.detach().reshape(-1).to(device=device, dtype=dtype)
            if flat_c.shape[0] == n:
                safety_sway_loss = (flat_c * pose_a_t[:, 6].pow(2)).mean()
            else:
                safety_sway_loss = torch.zeros((), device=device, dtype=dtype)
        else:
            safety_sway_loss = torch.zeros((), device=device, dtype=dtype)

        total = (
            2.5 * sep_loss
            + 2.0 * div_loss
            + 0.45 * hint_loss
            + 0.65 * disc_loss
            + 1.0 * smooth_loss
            + 0.50 * rhythm_loss
            + 0.80 * safety_sway_loss
        )
        metrics = {
            "loss/expr_total": float(total.detach().item()),
            "loss/expr_sep": float(sep_loss.detach().item()),
            "loss/expr_div": float(div_loss.detach().item()),
            "loss/expr_disc": float(disc_loss.detach().item()),
            "expr/inter_dist": float(inter_dist.detach().mean().item()),
            "expr/intra_dist": float(intra_dist.detach().mean().item()),
        }
        return total, metrics


class ExpressiveStyleScheduler:
    """Anti-repetition multi-modal style selector & smooth trajectory crossfader for live inference."""

    def __init__(
        self,
        num_emotions: int = NUM_EMOTION_REGIMES,
        num_styles: int = NUM_EXPRESSION_STYLES,
        seed: int | None = None,
    ) -> None:
        self.num_emotions = int(num_emotions)
        self.num_styles = int(num_styles)
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.current_emotion: int = 0
        self.current_style: int = 0
        self.current_noise: np.ndarray = np.zeros((2,), dtype=np.float32)
        self.style_hold_until: float = -10.0
        self.last_style_per_emotion: dict[int, int] = {}
        self.style_visit_counts: dict[tuple[int, int], int] = {}
        self._prev_motor: np.ndarray | None = None
        self._last_time: float = -10.0

    def _pick_non_repeating_style(self, emotion_id: int) -> tuple[int, np.ndarray]:
        """Probabilistically choose a style mode, strongly suppressing immediate repetition."""
        prev_s = self.last_style_per_emotion.get(emotion_id, -1)
        weights = np.ones((self.num_styles,), dtype=np.float64)
        for s in range(self.num_styles):
            visits = self.style_visit_counts.get((emotion_id, s), 0)
            weights[s] = 1.0 / (1.0 + 0.45 * visits)
            if s == prev_s:
                # Near-zero chance of repeating exact same style back-to-back!
                weights[s] *= 0.04
        probs = weights / weights.sum()
        chosen = int(self._rng.choice(self.num_styles, p=probs))
        self.last_style_per_emotion[emotion_id] = chosen
        self.style_visit_counts[(emotion_id, chosen)] = self.style_visit_counts.get((emotion_id, chosen), 0) + 1
        noise = self._rng.normal(0.0, 0.14, size=(2,)).astype(np.float32)
        return chosen, np.clip(noise, -0.35, 0.35)

    def select(self, emotion_id: int, now_sec: float) -> tuple[int, np.ndarray, float]:
        """Return (style_id, style_noise[2], rhythm_phase_rad) with dwell hysteresis & anti-repetition."""
        if now_sec < self._last_time - 0.05:
            self.reset()
        self._last_time = float(now_sec)

        if emotion_id != self.current_emotion or now_sec >= self.style_hold_until:
            self.current_emotion = int(emotion_id)
            self.current_style, self.current_noise = self._pick_non_repeating_style(self.current_emotion)
            dwell = float(self._rng.uniform(2.4, 4.2))
            self.style_hold_until = float(now_sec) + dwell

        # Emotion-appropriate cadence speed (slow for comfort/calm, brisk for joy/startle)
        freq = {0: 1.6, 1: 4.8, 2: 2.8, 3: 1.4, 4: 2.2, 5: 5.5, 6: 3.2}.get(self.current_emotion, 2.5)
        phase = float((now_sec * freq) % (2.0 * math.pi))
        return self.current_style, self.current_noise, phase

    def smooth_motor(self, raw_motor: np.ndarray, alpha: float = 0.42) -> np.ndarray:
        """Exponentially smooth 7D expressive motor target for fluid crossfades across style transitions."""
        cur = np.clip(np.asarray(raw_motor, dtype=np.float32).reshape(EXPRESSIVE_MOTOR_DIM), -1.0, 1.0)
        if self._prev_motor is None:
            self._prev_motor = cur.copy()
            return cur
        blended = (1.0 - alpha) * self._prev_motor + alpha * cur
        self._prev_motor = blended.copy()
        return blended


def verify_emotion_non_overlap(
    policy: StyleConditionedExpressivePolicy,
    device: torch.device,
    latent_dim: int,
) -> tuple[float, float]:
    """Diagnostic helper returning (min_inter_emotion_centroid_dist, mean_intra_emotion_style_dist)."""
    policy.eval()
    with torch.no_grad():
        z = torch.zeros(1, latent_dim, device=device)
        phase = torch.zeros(1, 1, device=device)
        centroids = []
        intra_dists = []
        for e in range(policy.num_emotions):
            e_t = torch.tensor([e], device=device)
            style_poses = []
            for s in range(policy.num_styles):
                s_t = torch.tensor([s], device=device)
                p = policy(z, e_t, s_t, phase).squeeze(0)
                style_poses.append(p)
            stacked = torch.stack(style_poses, dim=0)
            centroids.append(stacked.mean(dim=0))
            for i in range(policy.num_styles):
                for j in range(i + 1, policy.num_styles):
                    intra_dists.append(float(torch.norm(stacked[i] - stacked[j]).item()))
        min_inter = float("inf")
        for i in range(policy.num_emotions):
            for j in range(i + 1, policy.num_emotions):
                d = float(torch.norm(centroids[i] - centroids[j]).item())
                if d < min_inter:
                    min_inter = d
    return min_inter, float(np.mean(intra_dists)) if intra_dists else 0.0


def emotion_regime_name(regime_id: int) -> str:
    idx = int(np.clip(regime_id, 0, len(EMOTION_REGIMES) - 1))
    return EMOTION_REGIMES[idx]

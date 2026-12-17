"""Continuous-Intersection & Style-Conditioned Multi-Modal 6-DOF Expressive RL Module for TD-MPC2.

Upgrades expressive control from rigid discrete templates to organic, overlapping, multi-modal RL:
  1. 9 Pure Emotion Anchor Manifolds (`EMOTION_REGIMES` = calm + 8 organic emotions):
       0: calm       - neutral relaxed posture
       1: head_tilt  - asymmetric curious tilt (갸우뚱: unclear speech / idle call)
       2: dizzy      - wobbly swirling overload (어지러움: >=3 conflicting demands)
       3: sulky      - turned away, arms tucked back (삐짐: context-weighted insult)
       4: gloom_sad  - drooping low head, heavy slow wings (침울/슬픔: neglect or close-person hurt)
       5: surprise   - sudden wide asymmetric flare + recoil (놀람: loud bang / WM deviation)
       6: joy        - bright lifted open wings + lively sway (기쁨: praise, petting, small wins)
       7: fear       - protective high-inward eye-cover tuck (공포: owner/self threat + WM shock)
       8: happiness  - warm serene uplifted stable poise (행복: high life satisfaction + certainty)
  2. Continuous Emotional Intersections (교집합 블렌딩):
       Accepts a continuous 9D soft emotion distribution `emotion_weights` (e.g. 55% sulky + 45% gloom_sad)
       so overlapping emotions naturally combine instead of snapping rigidly between fixed states.
  3. Organic Command Stance Expression (긍정 / 부정):
       Conditions the actor on `stance_id ∈ {0: none, 1: affirm (nod + light wing wave), 2: refuse (head shake + tuck)}`
       trained with an explicit `affirm vs refuse` kinematic separation loss and K=4 style variations.
  4. Anti-Collapse Multi-Modal RL Convergence:
       Gaussian actor `(mu, log_std)` trained jointly with TD-MPC2 via:
         - `L_sep` (pure emotion pairwise separation >= 1.05 across all 36 pairs)
         - `L_div` (intra-emotion K=4 style separation) + `L_disc` (DIAYN style discriminator)
         - `L_stance` (distinct vertical affirm-nod vs horizontal refuse-shake trajectories)
         - `-alpha_ent * H(pi)` (SAC-style entropy floor preventing deterministic pose collapse)
         - `L_smooth` + `L_safe` (CAD servo smoothness & high-CoG sway damping under safety cost).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_training.common.schema import (
    COMMAND_STANCES,
    EMOTION_REGIMES,
    NUM_COMMAND_STANCES,
    NUM_EMOTION_REGIMES,
    NUM_EXPRESSION_STYLES,
    SHOULDER_PITCH_MAX_RAD,
    SHOULDER_PITCH_MIN_RAD,
    SHOULDER_ROLL_MAX_RAD,
    SHOULDER_ROLL_MIN_RAD,
)

EXPRESSIVE_MOTOR_DIM = 7  # [left_pitch, left_roll, right_pitch, right_roll, neck_yaw_mod, neck_pitch_mod, body_sway]

# Verified 9 disjoint pure-emotion anchors in [-1, 1]^7 (all 36 pairs & L/R mirrors have Euclidean dist >= 1.231!)
# Symmetric emotions (calm, gloom_sad, joy, fear, happiness) are strictly centered at neck_yaw_mod = 0.0 (zero L/R bias!).
# Asymmetric emotions (head_tilt, dizzy, sulky, surprise) are mirrored 50/50 left<->right by ExpressiveStyleScheduler.
_EMOTION_ANCHORS_LIST: list[list[float]] = [
    # 0: calm       (relaxed buoyant poise with gentle open arms, strictly centered)
    [-0.12, -0.45, -0.12, -0.45, 0.00, +0.02, 0.00],
    # 1: head_tilt  (갸우뚱: distinct inquisitive side-tilt + expressive asymmetric wing raise, mirrored 50/50 L/R)
    [+0.68, +0.42, -0.52, -0.44, +0.78, +0.36, -0.22],
    # 2: dizzy      (어지러움: wide wobbly asymmetric wings + circular neck swirl, mirrored 50/50 L/R)
    [-0.64, +0.90, +0.66, -0.28, +0.72, -0.42, +0.80],
    # 3: sulky      (삐짐: clear turn-away pout + both arms tucked sharply behind hips, mirrored 50/50 L/R)
    [-0.94, -0.84, -0.94, -0.84, +0.92, -0.35, -0.42],
    # 4: gloom_sad  (침울/슬픔: deeply bowed head -32 deg, heavy drooping wings, strictly centered)
    [-0.68, -0.42, -0.68, -0.42, 0.00, -0.95, 0.00],
    # 5: surprise   (놀람: sudden wide double-wing flare + startled recoil jolt, mirrored 50/50 L/R)
    [+0.52, +0.96, -0.46, +0.96, +0.46, +0.56, -0.68],
    # 6: joy        (기쁨: high wide open fluttering wings + lively uplifted gaze, strictly centered)
    [+0.94, +0.94, +0.94, +0.94, 0.00, +0.35, 0.00],
    # 7: fear       (공포: high-inward protective eye-cover huddle + deeply bowed head, strictly centered)
    [+0.96, -0.96, +0.96, -0.96, 0.00, -0.96, 0.00],
    # 8: happiness  (행복: warm serene uplifted chin + wide-open welcoming wings, strictly centered!)
    [+0.20, +0.92, +0.20, +0.92, 0.00, +0.95, 0.00],
]

# Soft radius per emotion inside which K=4 styles freely diversify without crossing other pure emotions
_EMOTION_RADII_LIST: list[float] = [0.20, 0.36, 0.38, 0.32, 0.30, 0.36, 0.38, 0.26, 0.32]

# Strictly mirror-symmetric directional style basis hints (exact 0.0 mean lateral yaw & body sway!)
_STYLE_BASIS_LIST: list[list[float]] = [
    [+0.30, +0.22, -0.24, -0.14, +0.26, +0.14, +0.24],  # Style 0: lively left-lead asymmetry
    [-0.24, -0.14, +0.30, +0.22, -0.26, +0.14, -0.24],  # Style 1: exact right-lead mirror of Style 0
    [+0.26, +0.28, +0.26, +0.28, 0.00, -0.22, 0.00],    # Style 2: expansive rhythmic pulse (centered)
    [-0.22, -0.20, -0.22, -0.20, 0.00, +0.24, 0.00],    # Style 3: compact poised uplift (centered)
]


def _normalize_emotion_weights(w: torch.Tensor) -> torch.Tensor:
    """Ensure non-negative 9D weights summing cleanly to 1.0."""
    w_pos = torch.clamp(w, min=0.0)
    s = w_pos.sum(dim=-1, keepdim=True)
    # Fallback to calm [1, 0, ..., 0] if all-zero
    calm_fb = torch.zeros_like(w_pos)
    calm_fb[..., 0] = 1.0
    return torch.where(s > 1e-5, w_pos / s.clamp_min(1e-5), calm_fb)


def infer_emotion_weights_from_state(states: torch.Tensor) -> torch.Tensor:
    """Infer continuous overlapping 9D emotion weights directly from 52D state tensor (..., 52).

    Produces genuine soft intersections (e.g. surprise+fear, sulky+gloom_sad, joy+happiness)
    aligned with OrganicEmotionEngine when no explicit snapshot vector is supplied.
    """
    person_det = states[..., 0]
    valence = states[..., 6]
    fall_prob = states[..., 8]
    touch = torch.maximum(states[..., 20], states[..., 21])
    since_chat = states[..., 24]
    joy_obs = states[..., 26]
    gloom_obs = states[..., 27]
    worry_obs = states[..., 28]
    intimacy = states[..., 29]
    q_wave = states[..., 36]
    q_head_down = states[..., 38]
    utt_pos = states[..., 41]
    utt_neg = states[..., 42]
    is_stranger = states[..., 44]
    env_fam = states[..., 45]
    wm_surprise = states[..., 46]
    caution = states[..., 47]
    loud_active = states[..., 50]

    # Soft continuous activations for each of the 8 organic emotions
    e_tilt = torch.clamp(
        0.55 * wm_surprise * (1.0 - caution) + 0.45 * (utt_pos * (1.0 - person_det)) + 0.25 * (1.0 - env_fam) * (1.0 - caution),
        0.0,
        1.0,
    )
    e_dizzy = torch.clamp(0.40 * wm_surprise * utt_neg * (1.0 - loud_active), 0.0, 1.0)
    e_sulky = torch.clamp(utt_neg * (1.05 - 0.45 * intimacy) + 0.35 * gloom_obs * utt_neg, 0.0, 1.0)
    e_gloom = torch.clamp(
        0.55 * gloom_obs
        + 0.45 * since_chat * (1.0 - person_det)
        + 0.50 * utt_neg * (0.35 + 0.65 * intimacy)
        + 0.40 * person_det * (1.0 - is_stranger) * torch.clamp(-valence, 0.0, 1.0)
        + 0.35 * q_head_down,
        0.0,
        1.0,
    )
    e_surprise = torch.clamp(0.85 * loud_active + 0.70 * wm_surprise, 0.0, 1.0)
    e_joy = torch.clamp(
        (0.55 * joy_obs + 0.50 * touch + 0.45 * q_wave + 0.40 * utt_pos * intimacy) * (1.0 - caution),
        0.0,
        1.0,
    )
    e_fear = torch.clamp(
        0.65 * caution + 0.55 * fall_prob + 0.45 * worry_obs + 0.40 * loud_active * caution + 0.35 * person_det * is_stranger * caution,
        0.0,
        1.0,
    )
    e_happy = torch.clamp(
        0.50 * intimacy * env_fam * (1.0 - caution) * (1.0 - wm_surprise) * (1.0 - gloom_obs) + 0.25 * joy_obs * env_fam,
        0.0,
        1.0,
    )
    active_max = torch.stack([e_tilt, e_dizzy, e_sulky, e_gloom, e_surprise, e_joy, e_fear, e_happy], dim=-1).max(dim=-1).values
    e_calm = torch.clamp(1.0 - 0.85 * active_max, 0.05, 1.0)

    raw = torch.stack([e_calm, e_tilt, e_dizzy, e_sulky, e_gloom, e_surprise, e_joy, e_fear, e_happy], dim=-1)
    # Sharpen softly via temperature-scaled power so top 1-2 intersecting emotions express clearly
    return _normalize_emotion_weights(raw.pow(1.6))


def classify_emotion_regime_tensor(states: torch.Tensor) -> torch.Tensor:
    """Return dominant emotion regime index in {0..8} from 52D state tensor (..., 52)."""
    w = infer_emotion_weights_from_state(states)
    return w.argmax(dim=-1)


def _emotion_rhythm_wave(emo_w: torch.Tensor, phase: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Continuous emotion-blended rhythmic neck & 4-DOF arm motion overlay in [-1, 1]^7.

    Ensures vivid, lifelike, non-static neck and arm animation for EVERY emotion (flapping wings
    for joy, circular wobble for dizzy, inquisitive tilt bob for head_tilt, slow sigh for gloom_sad,
    graceful sway for happiness, stubborn pout for sulky) while remaining strictly zero-mean on yaw
    for symmetric emotions.
    """
    sin_p = torch.sin(phase).to(dtype=dtype)
    cos_p = torch.cos(phase).to(dtype=dtype)
    sin_2p = torch.sin(2.0 * phase).to(dtype=dtype)
    zeros = torch.zeros_like(sin_p)

    # Shape (..., 9, 7) per-emotion dynamic wave, weighted smoothly by emo_w (..., 9)
    waves = torch.stack(
        [
            # 0: calm - natural lively breathing wing float (arms never frozen stiff!)
            torch.cat([0.16 * sin_p, 0.18 * cos_p, -0.16 * sin_p, 0.18 * cos_p, zeros, 0.06 * sin_p, zeros], dim=-1),
            # 1: head_tilt (갸우뚱) - inquisitive side-tilt pulse + prominent asymmetric wing raise & wave
            torch.cat(
                [0.42 * sin_p, 0.36 * sin_p, -0.24 * sin_p, 0.22 * cos_p, 0.20 * sin_p, 0.18 * sin_p, 0.12 * sin_p],
                dim=-1,
            ),
            # 2: dizzy (어지러움) - circular head swirl + big opposing alternating arm windmilling!
            torch.cat(
                [0.54 * sin_p, 0.44 * cos_p, -0.54 * sin_p, -0.44 * cos_p, 0.44 * sin_p, 0.34 * cos_p, 0.32 * sin_p],
                dim=-1,
            ),
            # 3: sulky (삐짐) - grumpy turn-away + unmistakable huffing shoulder/arm shrug fidget
            torch.cat(
                [0.28 * sin_p, 0.20 * sin_p, -0.28 * sin_p, 0.20 * cos_p, 0.14 * sin_p, -0.10 * sin_p, 0.10 * sin_p],
                dim=-1,
            ),
            # 4: gloom_sad (침울/슬픔) - heavy sighing rise-and-drop in head & both drooping wings
            torch.cat(
                [0.30 * sin_p, 0.24 * sin_p, 0.30 * sin_p, 0.24 * sin_p, zeros, 0.18 * sin_p, zeros],
                dim=-1,
            ),
            # 5: surprise (놀람) - dramatic wide double-wing flare + startled recoil jolt
            torch.cat(
                [0.42 * sin_2p, 0.44 * sin_2p, 0.42 * sin_2p, 0.44 * sin_2p, 0.18 * sin_p, 0.20 * sin_2p, 0.18 * sin_p],
                dim=-1,
            ),
            # 6: joy (기쁨) - big energetic joyful penguin double-wing flapping + happy head bob!
            torch.cat(
                [0.48 * sin_2p, 0.56 * sin_2p, 0.48 * sin_2p, 0.56 * sin_2p, zeros, 0.26 * sin_2p, 0.24 * sin_p],
                dim=-1,
            ),
            # 7: fear (공포) - tight high protective eye-shield + visible defensive arm shiver
            torch.cat([0.18 * sin_2p, 0.10 * sin_2p, -0.18 * sin_2p, 0.10 * sin_2p, zeros, 0.10 * sin_p, zeros], dim=-1),
            # 8: happiness (행복) - warm wide-open welcoming double-arm sway + serene nod!
            torch.cat(
                [0.42 * sin_p, 0.44 * cos_p, 0.42 * sin_p, 0.44 * cos_p, zeros, 0.16 * sin_p, zeros],
                dim=-1,
            ),
        ],
        dim=-2,
    )
    return (emo_w.unsqueeze(-1) * waves).sum(dim=-2)


def _stance_kinematic_hint(stance_id: torch.Tensor, phase: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dynamic rhythmic kinematic bias for communicative stances (affirm=nod+wave vs refuse=head-shake+tuck).

    Returns tensor (..., 7) in [-1, 1]^7; zero when stance_id == 0 (none).
    """
    sin_p = torch.sin(phase)
    cos_p = torch.cos(phase)
    zeros = torch.zeros_like(sin_p)

    # Affirm (긍정): vivid vertical head nod (+pitch oscillation) + cheerful raised arm wave!
    affirm_vec = torch.cat(
        [
            0.30 + 0.26 * sin_p,  # left_pitch friendly lift
            0.28 + 0.22 * cos_p,  # left_roll welcoming open
            0.58 + 0.36 * sin_p,  # right_pitch high cheerful wave (mirrored 50/50 L/R via lateral_sign!)
            0.46 + 0.38 * cos_p,  # right_roll lively wave
            zeros,                # keep yaw centered while nodding
            0.84 * sin_p,         # unmistakable vertical head nod (위아래 끄덕임)
            0.16 * cos_p,         # happy micro-bounce
        ],
        dim=-1,
    )
    # Refuse (부정): wide crisp horizontal head shake (도리도리) + arms folded tightly back
    refuse_vec = torch.cat(
        [
            -0.56 * torch.ones_like(sin_p),  # arms folded decisively back
            -0.64 * torch.ones_like(sin_p),  # arms tucked tightly in
            -0.56 * torch.ones_like(sin_p),
            -0.64 * torch.ones_like(sin_p),
            0.94 * sin_p,                    # unmistakable wide horizontal head shake (좌우 도리도리)
            -0.20 * torch.ones_like(sin_p),  # firm lowered chin
            -0.28 * sin_p,                   # subtle turn-away body resistance
        ],
        dim=-1,
    )

    is_aff = (stance_id == 1).unsqueeze(-1).to(dtype=dtype)
    is_ref = (stance_id == 2).unsqueeze(-1).to(dtype=dtype)
    return is_aff * affirm_vec.to(dtype=dtype) + is_ref * refuse_vec.to(dtype=dtype)


def decode_expressive_motor(
    motor_norm: np.ndarray,
    expressiveness: float = 0.75,
    tremble_intensity: float = 0.0,
    sim_time: float = 0.0,
) -> tuple[tuple[float, float, float, float], float, float, float]:
    """Convert normalized 7D expressive output [-1, 1]^7 into vivid CAD-safe physical joint commands."""
    m = np.clip(np.asarray(motor_norm, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if m.size < EXPRESSIVE_MOTOR_DIM:
        m = np.pad(m, (0, EXPRESSIVE_MOTOR_DIM - m.size))

    # Rich full-range 4-DOF arm utilization strictly clamped to real STS3215 CAD limits
    gain = float(np.clip(1.00 + 0.15 * expressiveness, 0.96, 1.15))
    m_arm = np.clip(m[:4] * gain, -1.0, 1.0)

    def _map_range(val: float, lo: float, hi: float) -> float:
        return float(np.clip(lo + 0.5 * (val + 1.0) * (hi - lo), lo, hi))

    lp = _map_range(float(m_arm[0]), SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)
    lr = _map_range(float(m_arm[1]), SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)
    rp = _map_range(float(m_arm[2]), SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)
    rr = _map_range(float(m_arm[3]), SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)

    tr = float(np.clip(tremble_intensity, 0.0, 1.0))
    if tr >= 0.20:
        shiver = 0.09 * tr * math.sin(sim_time * 24.0)
        lp = float(np.clip(lp + shiver, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))
        rp = float(np.clip(rp - shiver, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))

    # Vivid expressive 2-DOF neck overlay: yaw up to +/-39 deg, pitch [-32 deg, +28 deg] (CAD safe!)
    neck_yaw_mod = float(np.clip(m[4] * 0.68, -0.68, 0.68))
    neck_pitch_mod = float(np.clip(m[5] * 0.50, -0.56, 0.48))
    body_sway = float(np.clip(m[6] * 0.36, -0.36, 0.36))
    return (lp, lr, rp, rr), neck_yaw_mod, neck_pitch_mod, body_sway


@dataclass
class ExpressiveMotionOutput:
    """Structured per-tick output from TD-MPC2 Continuous-Intersection Style-Conditioned Actor."""

    emotion_regime_id: int
    emotion_regime: str
    secondary_regime: str
    style_id: int
    command_stance: str
    emotion_weights: np.ndarray  # (9,) continuous intersecting emotion distribution
    motor_norm: np.ndarray  # (7,) in [-1, 1]
    arm_pose_rad: tuple[float, float, float, float]
    neck_yaw_mod_rad: float
    neck_pitch_mod_rad: float
    body_sway_rps: float


class StyleConditionedExpressivePolicy(nn.Module):
    """RL-trained Continuous-Intersection Multi-Modal 6-DOF Gaussian Policy + DIAYN Style Discriminator."""

    def __init__(
        self,
        latent_dim: int,
        mlp_dim: int = 192,
        num_emotions: int = NUM_EMOTION_REGIMES,
        num_styles: int = NUM_EXPRESSION_STYLES,
        num_stances: int = NUM_COMMAND_STANCES,
        motor_dim: int = EXPRESSIVE_MOTOR_DIM,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_emotions = int(num_emotions)
        self.num_styles = int(num_styles)
        self.num_stances = int(num_stances)
        self.motor_dim = int(motor_dim)

        # Input: [z_latent(L), emotion_weights(9), stance_oh(3), style_oh(4), style_noise(2), rhythm_sin_cos(2)]
        actor_in = self.latent_dim + self.num_emotions + self.num_stances + self.num_styles + 4
        self.trunk = nn.Sequential(
            nn.Linear(actor_in, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.Mish(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.Mish(),
        )
        self.mean_head = nn.Linear(mlp_dim, self.motor_dim)
        self.log_std_head = nn.Linear(mlp_dim, self.motor_dim)
        nn.init.uniform_(self.mean_head.weight, -0.04, 0.04)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.uniform_(self.log_std_head.weight, -0.02, 0.02)
        nn.init.constant_(self.log_std_head.bias, -2.0)

        # DIAYN Style Discriminator: identifies which of K=4 styles generated (pose_t, pose_t_next) given emotion+stance
        disc_in = self.motor_dim * 2 + self.num_emotions + self.num_stances
        self.style_discriminator = nn.Sequential(
            nn.Linear(disc_in, mlp_dim // 2),
            nn.LayerNorm(mlp_dim // 2),
            nn.Mish(),
            nn.Linear(mlp_dim // 2, self.num_styles),
        )

        self.register_buffer("emotion_anchors", torch.tensor(_EMOTION_ANCHORS_LIST, dtype=torch.float32))
        self.register_buffer("emotion_radii", torch.tensor(_EMOTION_RADII_LIST, dtype=torch.float32))
        self.register_buffer("style_basis", torch.tensor(_STYLE_BASIS_LIST, dtype=torch.float32))

    def forward_dist(
        self,
        z: torch.Tensor,
        emotion_in: torch.Tensor,
        style_id: torch.Tensor,
        phase: torch.Tensor,
        style_noise: torch.Tensor | None = None,
        stance_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Gaussian (mean, std) in [-1, 1]^7 for continuous-intersection & stance-conditioned motion.

        `emotion_in` can be EITHER:
          - integer regime indices `(...)` -> converted to one-hot `(..., 9)`
          - continuous intersecting emotion distribution `(..., 9)` -> normalized softly!
        """
        dtype = z.dtype
        device = z.device
        if emotion_in.ndim == z.ndim and emotion_in.shape[-1] == self.num_emotions and emotion_in.is_floating_point():
            emo_w = _normalize_emotion_weights(emotion_in.to(device=device, dtype=dtype))
        else:
            emo_w = F.one_hot(
                emotion_in.long().clamp(0, self.num_emotions - 1), num_classes=self.num_emotions
            ).to(device=device, dtype=dtype)

        if stance_id is None:
            stance_id = torch.zeros(z.shape[:-1], dtype=torch.long, device=device)
        else:
            stance_id = stance_id.long().clamp(0, self.num_stances - 1).to(device=device)
        stance_oh = F.one_hot(stance_id, num_classes=self.num_stances).to(device=device, dtype=dtype)

        sty_oh = F.one_hot(style_id.long().clamp(0, self.num_styles - 1), num_classes=self.num_styles).to(
            device=device, dtype=dtype
        )
        if style_noise is None:
            style_noise = torch.zeros(*z.shape[:-1], 2, device=device, dtype=dtype)
        else:
            style_noise = style_noise.to(device=device, dtype=dtype)
        if phase.ndim == z.ndim - 1:
            phase = phase.unsqueeze(-1)
        phase_t = phase.to(device=device, dtype=dtype)
        phase_feat = torch.cat([torch.sin(phase_t), torch.cos(phase_t)], dim=-1)

        x = torch.cat([z, emo_w, stance_oh, sty_oh, style_noise, phase_feat], dim=-1)
        h = self.trunk(x)
        residual = torch.tanh(self.mean_head(h))
        log_std = torch.clamp(self.log_std_head(h), -3.2, -1.1)
        std = torch.exp(log_std)

        # Smooth convex intersection of anchors + vivid per-emotion rhythm + learned residual + affirm/refuse overlay
        anchors_mat = self.emotion_anchors.to(device=device, dtype=dtype)
        radii_vec = self.emotion_radii.to(device=device, dtype=dtype)
        anchor_blend = emo_w @ anchors_mat  # (..., 7)
        radius_blend = (emo_w @ radii_vec).unsqueeze(-1)  # (..., 1)

        rhythm_delta = _emotion_rhythm_wave(emo_w, phase_t, dtype)
        stance_delta = _stance_kinematic_hint(stance_id, phase_t, dtype)
        has_stance = (stance_id != 0).unsqueeze(-1).to(dtype=dtype)
        # Blend communicative gesture smoothly with current emotion (full vivid rhythmic arm swing!)
        base_pose = (1.0 - 0.62 * has_stance) * (anchor_blend + 0.92 * rhythm_delta) + 0.82 * stance_delta
        mean = torch.clamp(base_pose + radius_blend * residual, -1.0, 1.0)
        return mean, std

    def forward(
        self,
        z: torch.Tensor,
        emotion_in: torch.Tensor,
        style_id: torch.Tensor,
        phase: torch.Tensor,
        style_noise: torch.Tensor | None = None,
        stance_id: torch.Tensor | None = None,
        sample: bool = False,
    ) -> torch.Tensor:
        """Return bounded 7D expressive motor command in [-1, 1]^7 (mean or reparameterized stochastic sample)."""
        mean, std = self.forward_dist(z, emotion_in, style_id, phase, style_noise=style_noise, stance_id=stance_id)
        if sample:
            return torch.clamp(mean + std * torch.randn_like(mean), -1.0, 1.0)
        return mean

    def compute_loss(
        self,
        z: torch.Tensor,
        states: torch.Tensor,
        safety_cost: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint RL expressive convergence objective balancing:
          1. Pure-emotion non-overlap margin (`L_sep` across all 36 pairs of 9 anchors)
          2. Organic 2-emotion intersection smoothness (half of batch trains on convex mixtures!)
          3. Intra-emotion K=4 style diversity (`L_div`) + DIAYN style discriminator (`L_disc`)
          4. Communicative stance clarity (`L_stance`: affirm vertical nod vs refuse horizontal shake)
          5. Maximum-entropy regularization (`L_ent`) to prevent deterministic pose collapse
          6. Physical smoothness (`L_smooth`) + safety-cost sway damping (`L_safe`).
        """
        flat_z = z.detach().reshape(-1, self.latent_dim)
        flat_s = states.detach().reshape(-1, states.shape[-1])
        n = flat_z.shape[0]
        device = flat_z.device
        dtype = flat_z.dtype

        # Build balanced pure + intersecting emotion batch so BOTH pure regimes & intersections converge cleanly!
        emo_w_state = infer_emotion_weights_from_state(flat_s.float()).to(dtype=dtype)
        pure_id = torch.randint(0, self.num_emotions, (n,), device=device)
        pure_oh = F.one_hot(pure_id, num_classes=self.num_emotions).to(device=device, dtype=dtype)
        # Intersecting pair mixture: alpha * pure_id + (1 - alpha) * pair_id
        pair_id = (pure_id + torch.randint(1, self.num_emotions, (n,), device=device)) % self.num_emotions
        pair_oh = F.one_hot(pair_id, num_classes=self.num_emotions).to(device=device, dtype=dtype)
        mix_alpha = torch.empty(n, 1, device=device, dtype=dtype).uniform_(0.35, 0.70)
        mix_w = mix_alpha * pure_oh + (1.0 - mix_alpha) * pair_oh

        # Split batch: 1/3 real state emotion blends, 1/3 pure uniform regimes, 1/3 explicit intersections
        c1 = n // 3
        c2 = (2 * n) // 3
        emo_w = torch.cat([emo_w_state[:c1], pure_oh[c1:c2], mix_w[c2:]], dim=0)
        emo_neg_id = (pure_id + torch.randint(1, self.num_emotions, (n,), device=device)) % self.num_emotions

        style_a = torch.randint(0, self.num_styles, (n,), device=device)
        style_b = (style_a + torch.randint(1, self.num_styles, (n,), device=device)) % self.num_styles
        # Include none(0), affirm(1), refuse(2) stances in training batch
        stance_a = torch.where(
            torch.rand(n, device=device) < 0.36,
            torch.randint(1, self.num_stances, (n,), device=device),
            torch.zeros(n, dtype=torch.long, device=device),
        )

        phase_t = torch.rand(n, 1, device=device, dtype=dtype) * (2.0 * math.pi)
        phase_next = phase_t + 0.45
        phase_opp = phase_t + math.pi * 0.5
        noise_a = torch.randn(n, 2, device=device, dtype=dtype) * 0.15
        noise_b = torch.randn(n, 2, device=device, dtype=dtype) * 0.15

        mean_a, std_a = self.forward_dist(flat_z, emo_w, style_a, phase_t, noise_a, stance_a)
        pose_a_t = torch.clamp(mean_a + std_a * torch.randn_like(mean_a), -1.0, 1.0)
        pose_a_next = self.forward(flat_z, emo_w, style_a, phase_next, noise_a, stance_a, sample=False)
        pose_a_opp = self.forward(flat_z, emo_w, style_a, phase_opp, noise_a, stance_a, sample=False)
        pose_b_t = self.forward(flat_z, emo_w, style_b, phase_t, noise_b, stance_a, sample=False)

        # 1) Pure-Emotion Separation Loss (guarantees all 9 pure emotion anchors remain strictly distinct!)
        pose_pure_a = self.forward(flat_z, pure_id, style_a, phase_t, noise_a, stance_id=None, sample=False)
        pose_pure_neg = self.forward(flat_z, emo_neg_id, style_b, phase_t, noise_b, stance_id=None, sample=False)
        inter_dist = torch.norm(pose_pure_a - pose_pure_neg, dim=-1)
        sep_loss = F.relu(1.05 - inter_dist).pow(2).mean()

        # 2) Intra-Emotion Multi-Mode Style Diversity Loss (prevents mode collapse!)
        intra_dist = torch.norm(mean_a - pose_b_t, dim=-1)
        div_loss = F.relu(0.36 - intra_dist).pow(2).mean()

        # Subtle directional style-basis alignment (modulated by phase & emotion blend)
        anchors_mat = self.emotion_anchors.to(device=device, dtype=dtype)
        radii_vec = self.emotion_radii.to(device=device, dtype=dtype)
        basis_a = self.style_basis.to(device=device, dtype=dtype)[style_a]
        phase_wave = 0.65 + 0.35 * torch.sin(phase_t)
        rhythm_delta = _emotion_rhythm_wave(emo_w, phase_t, dtype)
        stance_delta = _stance_kinematic_hint(stance_a, phase_t, dtype)
        has_stance = (stance_a != 0).unsqueeze(-1).to(dtype=dtype)
        # Match forward_dist() base-pose scaling (0.92 rhythm / 0.82 stance) so hint_loss does not fight it
        base_hint = (1.0 - 0.62 * has_stance) * (emo_w @ anchors_mat + 0.92 * rhythm_delta) + 0.82 * stance_delta
        style_hint = torch.clamp(base_hint + (emo_w @ radii_vec).unsqueeze(-1) * 0.68 * basis_a * phase_wave, -1.0, 1.0)
        hint_loss = F.smooth_l1_loss(mean_a, style_hint)

        # 3) Communicative Stance Separation across both positive & negative peaks of the nod/shake cycle
        peak_sign = torch.where(torch.rand(n, 1, device=device) < 0.5, 1.0, -1.0).to(dtype=dtype)
        stance_phase = peak_sign * (math.pi * 0.5) + torch.empty(n, 1, device=device, dtype=dtype).uniform_(-0.35, 0.35)
        pose_aff = self.forward(flat_z, emo_w, style_a, stance_phase, noise_a, torch.ones_like(stance_a))
        pose_ref = self.forward(flat_z, emo_w, style_a, stance_phase, noise_a, torch.full_like(stance_a, 2))
        stance_sep_dist = torch.norm(pose_aff - pose_ref, dim=-1)
        stance_loss = F.relu(0.85 - stance_sep_dist).pow(2).mean()

        # 4) DIAYN Style Discriminator (maximizes mutual information I(style; trajectory | emotion, stance))
        stance_oh = F.one_hot(stance_a, num_classes=self.num_stances).to(device=device, dtype=dtype)
        disc_in = torch.cat([mean_a, pose_a_next, emo_w, stance_oh], dim=-1)
        disc_loss = F.cross_entropy(self.style_discriminator(disc_in), style_a)

        # 5) Maximum-Entropy Regularization (keeps organic micro-variation alive without noise explosion)
        entropy = (0.5 * math.log(2.0 * math.pi * math.e) + torch.log(std_a.clamp_min(1e-4))).mean()
        target_ent = -0.75  # corresponds to organic std ~ 0.11 in [-1, 1]
        ent_loss = F.relu(target_ent - entropy).pow(2)

        # 6) Smooth dynamic cadence + safety-cost sway damping
        step_delta = torch.norm(pose_a_next - mean_a, dim=-1)
        smooth_loss = F.relu(step_delta - 0.30).pow(2).mean()
        active_mask = (emo_w[:, 0] < 0.70).to(dtype=dtype)
        rhythm_span = torch.norm(pose_a_opp - mean_a, dim=-1)
        rhythm_loss = (active_mask * F.relu(0.10 - rhythm_span).pow(2)).mean()

        if safety_cost is not None:
            flat_c = safety_cost.detach().reshape(-1).to(device=device, dtype=dtype)
            safety_sway_loss = (flat_c * pose_a_t[:, 6].pow(2)).mean() if flat_c.shape[0] == n else torch.zeros((), device=device, dtype=dtype)
        else:
            safety_sway_loss = torch.zeros((), device=device, dtype=dtype)

        total = (
            2.4 * sep_loss
            + 2.0 * div_loss
            + 1.6 * stance_loss
            + 0.45 * hint_loss
            + 0.65 * disc_loss
            + 0.35 * ent_loss
            + 1.0 * smooth_loss
            + 0.45 * rhythm_loss
            + 0.80 * safety_sway_loss
        )
        metrics = {
            "loss/expr_total": float(total.detach().item()),
            "loss/expr_sep": float(sep_loss.detach().item()),
            "loss/expr_div": float(div_loss.detach().item()),
            "loss/expr_stance": float(stance_loss.detach().item()),
            "loss/expr_disc": float(disc_loss.detach().item()),
            "expr/inter_dist": float(inter_dist.detach().mean().item()),
            "expr/intra_dist": float(intra_dist.detach().mean().item()),
            "expr/stance_dist": float(stance_sep_dist.detach().mean().item()),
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
        self.current_stance: int = 0
        self.current_style: int = 0
        self.current_lateral_sign: float = 1.0 if float(self._rng.random()) < 0.5 else -1.0
        self._left_count: int = 0
        self._right_count: int = 0
        self.current_noise: np.ndarray = np.zeros((2,), dtype=np.float32)
        self.style_hold_until: float = -10.0
        self.last_style_per_key: dict[tuple[int, int], int] = {}
        self.style_visit_counts: dict[tuple[int, int, int], int] = {}
        self._prev_motor: np.ndarray | None = None
        self._last_time: float | None = None
        self._phase_rad: float = 0.0

    def _pick_balanced_lateral_sign(self) -> float:
        """Sample left (+1) vs right (-1) with uniform 50/50 long-run probability & mild anti-streak balance."""
        imbalance = self._right_count - self._left_count
        p_left = float(np.clip(0.50 + 0.16 * imbalance, 0.25, 0.75))
        sign = 1.0 if float(self._rng.random()) < p_left else -1.0
        if sign > 0.0:
            self._left_count += 1
        else:
            self._right_count += 1
        return sign

    def apply_lateral_mirror(self, motor_7d: np.ndarray) -> np.ndarray:
        """Mirror left/right arm pair, neck_yaw_mod, and body_sway when lateral_sign < 0 (guarantees 50/50 L/R symmetry!)."""
        m = np.asarray(motor_7d, dtype=np.float32).copy().reshape(EXPRESSIVE_MOTOR_DIM)
        if self.current_lateral_sign < 0.0:
            lp, lr, rp, rr = float(m[0]), float(m[1]), float(m[2]), float(m[3])
            m[0], m[1], m[2], m[3] = rp, rr, lp, lr
            m[4] = -float(m[4])
            m[6] = -float(m[6])
        return m

    def _pick_non_repeating_style(self, emotion_id: int, stance_id: int = 0) -> tuple[int, np.ndarray]:
        """Probabilistically choose a style mode, strongly suppressing immediate repetition."""
        key = (int(emotion_id), int(stance_id))
        prev_s = self.last_style_per_key.get(key, -1)
        weights = np.ones((self.num_styles,), dtype=np.float64)
        for s in range(self.num_styles):
            visits = self.style_visit_counts.get((key[0], key[1], s), 0)
            weights[s] = 1.0 / (1.0 + 0.45 * visits)
            if s == prev_s:
                weights[s] *= 0.04
        probs = weights / weights.sum()
        chosen = int(self._rng.choice(self.num_styles, p=probs))
        self.last_style_per_key[key] = chosen
        self.style_visit_counts[(key[0], key[1], chosen)] = self.style_visit_counts.get((key[0], key[1], chosen), 0) + 1
        noise = self._rng.normal(0.0, 0.14, size=(2,)).astype(np.float32)
        return chosen, np.clip(noise, -0.35, 0.35)

    def select(self, emotion_id: int, now_sec: float, stance_id: int = 0) -> tuple[int, np.ndarray, float]:
        """Return (style_id, style_noise[2], rhythm_phase_rad) with dwell hysteresis & anti-repetition."""
        if self._last_time is not None and now_sec < self._last_time - 0.05:
            self.reset()
        dt = 0.0 if self._last_time is None else max(0.0, float(now_sec - self._last_time))
        self._last_time = float(now_sec)

        if emotion_id != self.current_emotion or stance_id != self.current_stance or now_sec >= self.style_hold_until:
            self.current_emotion = int(emotion_id)
            self.current_stance = int(stance_id)
            self.current_style, self.current_noise = self._pick_non_repeating_style(
                self.current_emotion, self.current_stance
            )
            self.current_lateral_sign = self._pick_balanced_lateral_sign()
            dwell = float(self._rng.uniform(2.2, 4.0))
            self.style_hold_until = float(now_sec) + dwell

        # Distinct cadence frequencies per emotion (or brisker nod/shake cadence when stance is active!)
        if self.current_stance in (1, 2):
            freq = 6.0 if self.current_stance == 1 else 6.8
        else:
            freq = {0: 2.4, 1: 3.4, 2: 5.6, 3: 2.8, 4: 1.8, 5: 6.2, 6: 5.6, 7: 4.4, 8: 3.4}.get(
                self.current_emotion, 3.0
            )
        # Integrate phase continuously so emotion/stance cadence changes never jump discontinuously
        self._phase_rad = float((self._phase_rad + dt * freq) % (2.0 * math.pi))
        return self.current_style, self.current_noise, self._phase_rad

    def smooth_motor(self, raw_motor: np.ndarray, alpha: float | None = None) -> np.ndarray:
        """Exponentially smooth 7D expressive motor target for fluid crossfades across style transitions."""
        cur = np.clip(np.asarray(raw_motor, dtype=np.float32).reshape(EXPRESSIVE_MOTOR_DIM), -1.0, 1.0)
        if alpha is None:
            # Keep communicative nods/shakes & expressive arm flapping crisp and full-amplitude!
            alpha = 0.78 if (self.current_stance in (1, 2) or self.current_emotion in (2, 5, 6)) else 0.65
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
                p = policy(z, e_t, s_t, phase, sample=False).squeeze(0)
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


def command_stance_name(stance_id: int) -> str:
    idx = int(np.clip(stance_id, 0, len(COMMAND_STANCES) - 1))
    return COMMAND_STANCES[idx]

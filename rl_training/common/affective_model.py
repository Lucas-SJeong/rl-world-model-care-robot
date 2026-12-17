"""Continuous Probabilistic Affective & Activity-Confidence Engine for Mobi.

Replaces brittle rule-based (+/- constant) state updates with a unified continuous
numerical + stochastic (log-odds Bayesian evidence + Ornstein-Uhlenbeck SDE) model:
  - Social field composition: continuously integrates all nearby people weighted by
    distance decay exp(-d / 2.6), smooth trust affinity sigmoid(6*(intimacy - 0.48)),
    and unfamiliar crowd load M_stranger vs trusted attachment mass M_familiar.
  - Safe-Base Social Buffering: being close to a high-intimacy familiar person
    strongly attenuates environmental novelty and world-model surprise stress,
    yielding calm, confident behavior even in unfamiliar spaces.
  - Epistemic-uncertainty-driven stochasticity: latent log-odds for fear/caution
    and activity confidence evolve via an Ornstein-Uhlenbeck SDE whose diffusion
    scale grows with environmental/social uncertainty and calms near family.
  - Probabilistic behavioral modulation: continuous speed_scale, stochastic hesitation
    pause probability, probabilistic flee-vs-cover-eyes selection, and adaptive
    epsilon-greedy exploration rate around trusted family.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -20.0, 20.0))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return math.log(p / (1.0 - p))


def _smooth_max(a: float, b: float, beta: float = 3.5) -> float:
    m = max(a, b)
    return m + math.log(math.exp(beta * (a - m)) + math.exp(beta * (b - m))) / beta


@dataclass
class PersonCue:
    """Continuous social cue for one detected/tracked person near Mobi."""

    intimacy: float = 0.78  # [0, 1] high for family/elder, low for strangers/acquaintances
    familiarity: float = 0.88  # [0, 1] recognition familiarity
    distance_m: float = 2.0  # distance from robot (m)
    is_stranger: bool = False  # True if unidentified face / unknown ID


@dataclass
class AffectiveSnapshot:
    """Continuous probabilistic snapshot of Mobi's internal affective & confidence state."""

    caution: float  # Fear / vigilance posterior sample in [0, 1]
    activity_confidence: float  # Action confidence posterior sample in [0, 1]
    social_buffer: float  # Safe-base attachment buffer from nearby trusted people in [0, 1]
    familiar_mass: float  # Distance-weighted familiar social support mass >= 0
    stranger_mass: float  # Distance-weighted unfamiliar/stranger crowd load >= 0
    epistemic_uncertainty: float  # Combined environmental + WM + social uncertainty in [0, 1]
    fear_equilibrium: float  # Instantaneous deterministic equilibrium mean in (0, 1)
    confidence_equilibrium: float  # Instantaneous confidence equilibrium mean in (0, 1)
    hesitation_prob: float  # Continuous probability of a brief hesitation pause in [0, 1]
    cower_vs_flee_prob: float  # Continuous probability of cover_eyes_cower over flee_to_cover in [0, 1]
    explore_epsilon: float  # Adaptive epsilon-greedy probability to explore unfamiliar spaces in [0, 1]
    target_dist_m: float  # Continuous comfortable approach/observation distance (m)
    speed_scale: float  # Continuous locomotion fluidity scale in [0.35, 1.0]


class ProbabilisticAffectiveEngine:
    """Stochastic log-odds Ornstein-Uhlenbeck affective & confidence dynamics."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.eta_fear: float = _logit(0.08)
        self.eta_conf: float = _logit(0.72)
        self.last_snapshot: AffectiveSnapshot = AffectiveSnapshot(
            caution=0.08,
            activity_confidence=0.72,
            social_buffer=0.0,
            familiar_mass=0.0,
            stranger_mass=0.0,
            epistemic_uncertainty=0.15,
            fear_equilibrium=0.08,
            confidence_equilibrium=0.72,
            hesitation_prob=0.0,
            cower_vs_flee_prob=0.05,
            explore_epsilon=0.18,
            target_dist_m=0.85,
            speed_scale=0.82,
        )

    def reset(
        self,
        init_caution: float = 0.08,
        init_confidence: float = 0.72,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.eta_fear = _logit(float(np.clip(init_caution, 0.03, 0.97)))
        self.eta_conf = _logit(float(np.clip(init_confidence, 0.03, 0.97)))
        self.last_snapshot.caution = float(np.clip(init_caution, 0.0, 1.0))
        self.last_snapshot.activity_confidence = float(np.clip(init_confidence, 0.0, 1.0))

    @staticmethod
    def compute_social_field(people: Sequence[PersonCue]) -> tuple[float, float, float]:
        """Integrate nearby people continuously into (familiar_mass, stranger_mass, social_buffer).

        High-intimacy nearby people build a continuous safe-base attachment buffer B_social in [0, 1),
        while low-intimacy / unidentified people contribute smoothly increasing crowd load M_stranger.
        """
        m_fam = 0.0
        m_str = 0.0
        for p in people:
            d = max(0.25, float(p.distance_m))
            w = math.exp(-d / 2.6)
            intimacy = float(np.clip(p.intimacy, 0.0, 1.0))
            fam = float(np.clip(p.familiarity, 0.0, 1.0))
            if p.is_stranger:
                trust = _sigmoid(6.0 * (intimacy - 0.60)) * 0.35
                stranger_amp = 1.28
            else:
                trust = _sigmoid(6.0 * (intimacy - 0.48))
                stranger_amp = 1.08
            m_fam += w * trust * (0.65 * intimacy + 0.35 * fam)
            m_str += w * (1.0 - trust) * (1.0 - 0.55 * intimacy) * stranger_amp

        social_buffer = 1.0 - math.exp(-2.8 * m_fam)
        return m_fam, m_str, float(np.clip(social_buffer, 0.0, 0.98))

    def step(
        self,
        *,
        env_familiarity: float,
        wm_surprise: float,
        people: Sequence[PersonCue],
        loud_sound_energy: float = 0.0,
        lidar_clearance_m: float = 2.0,
        dt: float = 0.1,
        stochastic: bool = True,
    ) -> AffectiveSnapshot:
        """Advance latent affective & confidence distributions by `dt` seconds."""
        dt = float(np.clip(dt, 0.02, 1.0))
        env_fam = float(np.clip(env_familiarity, 0.0, 1.0))
        u_env = 1.0 - env_fam
        u_wm = float(np.clip(wm_surprise, 0.0, 1.0))
        a_sound = float(np.clip(loud_sound_energy, 0.0, 1.0))

        m_fam, m_str, social_buffer = self.compute_social_field(people)
        c_prev = _sigmoid(self.eta_fear)

        # 1) Continuous evidence terms (no hard rule-based +/- buckets!)
        # Safe-base attachment strongly buffers environmental & predictive uncertainty near trusted family
        env_stress = (1.0 - 0.74 * social_buffer) * (2.15 * u_env + 1.25 * u_wm)
        crowd_stress = 3.05 * math.log1p(1.75 * m_str) * (1.0 - 0.30 * social_buffer)
        # Noisy-OR / soft-max combination prevents unrealistic hard saturation when mild factors co-occur
        base_threat = _smooth_max(env_stress, crowd_stress, beta=3.0) + 0.14 * min(env_stress, crowd_stress)
        sound_stress = a_sound * (0.35 + 2.55 * c_prev) * (1.0 - 0.35 * social_buffer)

        eta_fear_eq = -1.85 + base_threat + sound_stress - 1.35 * social_buffer - 0.45 * env_fam
        fear_eq = _sigmoid(eta_fear_eq)

        # 2) Epistemic uncertainty scales stochastic Ornstein-Uhlenbeck diffusion
        raw_unc = float(np.clip(0.45 * u_env + 0.35 * u_wm + 0.25 * math.tanh(m_str), 0.0, 1.0))
        epistemic_unc = float(np.clip(raw_unc * (1.0 - 0.50 * social_buffer), 0.02, 1.0))

        # Asymmetric biological arousal: threat ramps faster than relaxation
        theta_fear = 3.2 if (a_sound > 0.3) else (2.1 if eta_fear_eq > self.eta_fear else 0.95)
        sigma_fear = (0.12 + 0.55 * math.sqrt(epistemic_unc)) if stochastic else 0.0
        eps_f = float(self.rng.normal(0.0, 1.0)) if stochastic else 0.0
        self.eta_fear = float(
            np.clip(
                self.eta_fear + theta_fear * (eta_fear_eq - self.eta_fear) * dt + sigma_fear * math.sqrt(dt) * eps_f,
                -5.5,
                5.5,
            )
        )
        caution = _sigmoid(self.eta_fear)

        # 3) Continuous activity confidence log-odds equilibrium + stochastic OU dynamics
        eta_conf_eq = -0.30 + 2.25 * env_fam + 2.05 * social_buffer - 2.35 * caution - 0.85 * u_wm
        conf_eq = _sigmoid(eta_conf_eq)
        theta_conf = 1.9
        sigma_conf = (0.10 + 0.42 * math.sqrt(epistemic_unc)) if stochastic else 0.0
        eps_c = float(self.rng.normal(0.0, 1.0)) if stochastic else 0.0
        self.eta_conf = float(
            np.clip(
                self.eta_conf + theta_conf * (eta_conf_eq - self.eta_conf) * dt + sigma_conf * math.sqrt(dt) * eps_c,
                -5.0,
                5.0,
            )
        )
        activity_confidence = _sigmoid(self.eta_conf)

        # 4) Continuous probabilistic behavioral modulation parameters
        # Hesitation ONLY rises in genuine tension/fear (caution >= 0.48 & low confidence);
        # in calm/confident state (caution < 0.38 or confidence >= 0.68), hesitation drops cleanly to ~0.0!
        if caution < 0.38 or activity_confidence >= 0.68:
            hesitation_prob = 0.0
        else:
            hesitation_prob = float(
                np.clip(
                    0.24 * _sigmoid(9.5 * (caution - 0.54)) * _sigmoid(8.0 * (0.56 - activity_confidence)),
                    0.0,
                    0.24,
                )
            )
        # Probability of firmly covering eyes vs bolting to cover when panicked
        cower_vs_flee_prob = _sigmoid(11.0 * (caution - 0.82) + 6.5 * (0.58 - float(lidar_clearance_m)))

        # Adaptive epsilon-greedy exploration rate: higher confidence -> more curiosity; low confidence -> stick to family
        explore_epsilon = float(
            np.clip(
                0.06 + 0.26 * activity_confidence * (1.0 - 0.65 * caution) * (0.65 + 0.35 * social_buffer),
                0.05,
                0.34,
            )
        )

        # Smooth distance & speed curves (with gentle stochastic vitality)
        speed_noise = float(self.rng.normal(0.0, 0.025)) if stochastic else 0.0
        speed_scale = float(
            np.clip(
                0.38 + 0.60 * activity_confidence * (1.0 - 0.40 * caution) + speed_noise,
                0.36,
                0.98,
            )
        )
        # Closer comfort zone beside trusted family (~0.75-0.90m), wider wariness distance near strangers (~1.60-1.95m)
        target_dist_m = float(
            np.clip(
                0.76 + 1.15 * caution * (1.0 - 0.58 * social_buffer) + 0.25 * math.tanh(m_str),
                0.55,
                2.20,
            )
        )

        snap = AffectiveSnapshot(
            caution=caution,
            activity_confidence=activity_confidence,
            social_buffer=social_buffer,
            familiar_mass=m_fam,
            stranger_mass=m_str,
            epistemic_uncertainty=epistemic_unc,
            fear_equilibrium=fear_eq,
            confidence_equilibrium=conf_eq,
            hesitation_prob=hesitation_prob,
            cower_vs_flee_prob=cower_vs_flee_prob,
            explore_epsilon=explore_epsilon,
            target_dist_m=target_dist_m,
            speed_scale=speed_scale,
        )
        self.last_snapshot = snap
        return snap


def build_people_cues_from_summary(
    *,
    num_people: int,
    primary_intimacy: float,
    primary_familiarity: float,
    primary_dist_m: float,
    is_stranger: bool,
    extra_distances: Sequence[float] | None = None,
) -> list[PersonCue]:
    """Helper converting aggregate sensor summaries into a continuous list of PersonCues."""
    n = max(0, int(num_people))
    if n == 0:
        return []
    cues = [
        PersonCue(
            intimacy=primary_intimacy,
            familiarity=primary_familiarity,
            distance_m=primary_dist_m,
            is_stranger=is_stranger,
        )
    ]
    for i in range(1, n):
        d_i = float(extra_distances[i - 1]) if (extra_distances and i - 1 < len(extra_distances)) else (
            primary_dist_m + 0.35 * i
        )
        # Additional people accompanying a stranger/visitor share their low-intimacy profile;
        # additional family members share a warm profile.
        cues.append(
            PersonCue(
                intimacy=primary_intimacy if (is_stranger or primary_intimacy < 0.5) else max(0.65, primary_intimacy - 0.1),
                familiarity=primary_familiarity if (is_stranger or primary_intimacy < 0.5) else max(0.65, primary_familiarity - 0.1),
                distance_m=d_i,
                is_stranger=is_stranger,
            )
        )
    return cues

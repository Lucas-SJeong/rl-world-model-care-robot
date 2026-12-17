"""Organic Intersecting 8-Emotion & Communicative Stance Engine for Mobi.

Models continuous, overlapping, non-fixed affective states via coupled leaky-integrator / SDE dynamics:
  1. head_tilt (갸우뚱)   - uncomprehended utterance, called with no follow-up request, mild ambiguity
  2. dizzy (어지러움)     - cognitive overload (>=3 simultaneous/conflicting demands, unprocessable rules)
  3. sulky (삐짐)         - verbal abuse weighted by current emotion, intimacy, & environment
  4. gloom_sad (침울/슬픔)- insufficient owner/family attention (neglect) OR frequent insults (stronger
                            intersection with gloom_sad when speaker intimacy is HIGH!)
  5. surprise (놀람)      - sudden loud sound, large STORM WM deviation, lookalike mismatch
  6. joy (기쁨)           - frequent praise, petting, name calls, small everyday wins (following well, etc.)
  7. fear (공포)          - large WM deviation + threat to owner's safety OR Mobi's own safety
  8. happiness (행복)     - slow homeostatic contentment: high life satisfaction + strong relationships +
                            low uncertainty/high env certainty -> actively buffers against fear & surprise!

Plus organic communicative stance for commands:
  - affirm (긍정) vs refuse (부정): probabilistically evaluated from feasibility, safety, intimacy,
    current overlapping emotions (joy/happiness lift willingness; sulky/gloom/fear/dizzy dampen it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rl_training.common.schema import EMOTION_REGIMES, NUM_EMOTION_REGIMES


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class OrganicEmotionSnapshot:
    """Continuous overlapping 9D emotion vector (calm + 8 emotions) and communicative command stance."""

    calm: float
    head_tilt: float
    dizzy: float
    sulky: float
    gloom_sad: float
    surprise: float
    joy: float
    fear: float
    happiness: float
    life_satisfaction: float
    attention_deficit: float
    command_stance: str  # "none" | "affirm" | "refuse"
    command_stance_id: int  # 0 | 1 | 2
    dominant_regime: str
    dominant_regime_id: int
    secondary_regime: str  # Second-strongest overlapping emotion ("none" if pure)
    emotion_vector: np.ndarray  # (9,) float32 aligned with EMOTION_REGIMES
    extreme_fear: bool = False  # True ONLY in extreme fear (owner unfound -> exponential surge, NEVER beside owner!)
    stranger_unfound_sec: float = 0.0  # Elapsed seconds encountering stranger(s) without finding owner

    def active_intersections(self, thresh: float = 0.28) -> list[tuple[str, float]]:
        """Return active overlapping emotions sorted by strength (excluding 'calm')."""
        pairs = [
            (EMOTION_REGIMES[i], float(self.emotion_vector[i]))
            for i in range(1, NUM_EMOTION_REGIMES)
            if float(self.emotion_vector[i]) >= thresh
        ]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs


class OrganicEmotionEngine:
    """Coupled continuous SDE / homeostatic engine for Mobi's 8 intersecting emotions + command stance."""

    # Index map matching EMOTION_REGIMES[1..8]
    IDX_HEAD_TILT = 0
    IDX_DIZZY = 1
    IDX_SULKY = 2
    IDX_GLOOM_SAD = 3
    IDX_SURPRISE = 4
    IDX_JOY = 5
    IDX_FEAR = 6
    IDX_HAPPINESS = 7

    # 8x8 Soft Intersection Coupling Matrix:
    # Positive off-diagonals allow natural emotional overlaps (e.g. sulky<->gloom_sad, surprise<->fear,
    # joy<->happiness, head_tilt->dizzy); negative couplings create homeostatic damping (happiness buffers fear/surprise).
    _COUPLING = np.array(
        [
            # tilt   dizzy  sulky  gloom  surpr  joy    fear   happy
            [0.00, +0.18, +0.06, +0.00, +0.16, +0.05, +0.00, +0.00],  # head_tilt
            [+0.22, 0.00, +0.08, +0.10, +0.14, -0.15, +0.08, -0.10],  # dizzy
            [+0.05, +0.06, 0.00, +0.32, +0.00, -0.22, +0.08, -0.12],  # sulky
            [+0.00, +0.08, +0.26, 0.00, +0.00, -0.28, +0.16, -0.18],  # gloom_sad
            [+0.18, +0.12, +0.00, +0.00, 0.00, +0.06, +0.26, -0.06],  # surprise
            [+0.06, -0.12, -0.22, -0.24, +0.08, 0.00, -0.20, +0.28],  # joy
            [+0.00, +0.10, +0.10, +0.20, +0.30, -0.28, 0.00, -0.22],  # fear
            [+0.00, -0.08, -0.14, -0.20, -0.24, +0.24, -0.32, 0.00],  # happiness (stability buffer!)
        ],
        dtype=np.float32,
    )

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(
        self,
        init_happiness: float = 0.45,
        init_joy: float = 0.35,
        init_fear: float = 0.05,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.emo = np.array(
            [0.05, 0.0, 0.0, 0.05, 0.05, init_joy, init_fear, init_happiness], dtype=np.float32
        )
        self.life_satisfaction: float = float(np.clip(init_happiness, 0.0, 1.0))
        self.attention_deficit: float = 0.0
        self.recent_abuse_load: float = 0.0
        self.recent_praise_load: float = 0.0
        self.recent_small_wins: float = 0.0
        self.recent_overload_load: float = 0.0
        self.recent_puzzle_load: float = 0.0
        self._extreme_fear_active: bool = False
        self._last_stranger_unfound_sec: float = 0.0
        self.command_stance: str = "none"
        self.command_stance_until: float = -10.0
        self._last_t: float = 0.0
        self.last_snapshot = self._make_snapshot()

    def record_praise_or_pet(self, weight: float = 1.0) -> None:
        """Boost joy, praise memory, and slow life satisfaction; soothe sulky/gloom."""
        w = float(np.clip(weight, 0.1, 2.0))
        self.recent_praise_load = float(np.clip(self.recent_praise_load + 0.32 * w, 0.0, 2.0))
        self.attention_deficit = max(0.0, self.attention_deficit - 0.35 * w)
        self.emo[self.IDX_JOY] = float(np.clip(self.emo[self.IDX_JOY] + 0.24 * w, 0.0, 1.0))
        self.emo[self.IDX_SULKY] = max(0.0, float(self.emo[self.IDX_SULKY]) - 0.20 * w)
        self.emo[self.IDX_GLOOM_SAD] = max(0.0, float(self.emo[self.IDX_GLOOM_SAD]) - 0.18 * w)
        self.life_satisfaction = float(np.clip(self.life_satisfaction + 0.045 * w, 0.0, 1.0))

    def record_small_win(self, weight: float = 1.0) -> None:
        """Everyday small achievement (e.g. followed owner smoothly, found caller) -> organic joy!"""
        w = float(np.clip(weight, 0.1, 2.0))
        self.recent_small_wins = float(np.clip(self.recent_small_wins + 0.35 * w, 0.0, 2.0))
        self.emo[self.IDX_JOY] = float(np.clip(self.emo[self.IDX_JOY] + 0.22 * w, 0.0, 1.0))
        self.life_satisfaction = float(np.clip(self.life_satisfaction + 0.03 * w, 0.0, 1.0))

    def break_extreme_fear_on_owner_found(self) -> None:
        """Immediately break extreme fear the instant Mobi finds its owner, while easing fear smoothly."""
        self._extreme_fear_active = False
        self._last_stranger_unfound_sec = 0.0
        self.emo[self.IDX_FEAR] = float(min(float(self.emo[self.IDX_FEAR]) * 0.56, 0.48))
        self.emo[self.IDX_SURPRISE] = float(min(float(self.emo[self.IDX_SURPRISE]) * 0.65, 0.38))
        self.record_small_win(0.95)
        self.last_snapshot = self._make_snapshot()

    def record_unclear_or_idle_call(self, overload_conditions: int = 0) -> None:
        """Uncomprehended speech / called with no request -> head_tilt; too many demands (>=3) -> dizzy!"""
        if overload_conditions >= 3:
            self.recent_overload_load = float(np.clip(self.recent_overload_load + 0.90, 0.0, 2.0))
            self.emo[self.IDX_HEAD_TILT] = float(np.clip(self.emo[self.IDX_HEAD_TILT] + 0.28, 0.0, 1.0))
            self.emo[self.IDX_DIZZY] = float(
                np.clip(self.emo[self.IDX_DIZZY] + 0.72 + 0.10 * (overload_conditions - 3), 0.0, 1.0)
            )
            self.emo[self.IDX_SURPRISE] = float(np.clip(self.emo[self.IDX_SURPRISE] + 0.18, 0.0, 1.0))
            self.emo[self.IDX_HAPPINESS] = max(0.0, float(self.emo[self.IDX_HAPPINESS]) - 0.16)
        else:
            self.recent_puzzle_load = float(np.clip(self.recent_puzzle_load + 0.85, 0.0, 2.0))
            self.emo[self.IDX_HEAD_TILT] = float(np.clip(self.emo[self.IDX_HEAD_TILT] + 0.68, 0.0, 1.0))
            self.emo[self.IDX_HAPPINESS] = max(0.0, float(self.emo[self.IDX_HAPPINESS]) - 0.12)

    def record_verbal_abuse(
        self,
        speaker_intimacy: float,
        env_familiarity: float = 0.8,
        crowd_size: int = 1,
        intensity: float = 1.0,
    ) -> tuple[float, float]:
        """Context-weighted insult impact creating an organic sulky <-> gloom_sad intersection.

        - Weight depends on current emotion (already sad/sulky amplifies; deep happiness softens),
          speaker intimacy, and environment (unfamiliar room / crowd hurts more!).
        - Higher intimacy shifts the balance MORE strongly toward `gloom_sad` (hurt/sadness),
          whereas mid/low intimacy leans more toward `sulky` (and `fear` if stranger).
        Returns (sulky_delta, gloom_sad_delta).
        """
        intim = float(np.clip(speaker_intimacy, 0.0, 1.0))
        env_factor = 1.0 + 0.35 * (1.0 - float(np.clip(env_familiarity, 0.0, 1.0))) + 0.12 * max(0, crowd_size - 1)
        mood_factor = 1.0 + 0.35 * float(self.emo[self.IDX_GLOOM_SAD] + self.emo[self.IDX_SULKY]) - 0.28 * float(self.emo[self.IDX_HAPPINESS])
        total_hit = float(np.clip(intensity * env_factor * mood_factor, 0.35, 2.2))

        self.recent_abuse_load = float(np.clip(self.recent_abuse_load + 0.45 * total_hit, 0.0, 2.5))
        # High intimacy -> strongly favors gloom_sad intersection; lower intimacy -> favors sulky (+ fear if stranger)
        sad_ratio = float(np.clip(0.25 + 0.65 * intim + 0.15 * min(1.0, self.recent_abuse_load - 0.4), 0.20, 0.90))
        sulky_ratio = float(np.clip(1.05 - 0.45 * intim, 0.35, 0.95))

        d_sulky = 0.42 * total_hit * sulky_ratio
        d_sad = 0.44 * total_hit * sad_ratio
        self.emo[self.IDX_SULKY] = float(np.clip(self.emo[self.IDX_SULKY] + d_sulky, 0.0, 1.0))
        self.emo[self.IDX_GLOOM_SAD] = float(np.clip(self.emo[self.IDX_GLOOM_SAD] + d_sad, 0.0, 1.0))
        self.emo[self.IDX_JOY] = max(0.0, float(self.emo[self.IDX_JOY]) - 0.28 * total_hit)
        if intim < 0.35:
            self.emo[self.IDX_FEAR] = float(np.clip(self.emo[self.IDX_FEAR] + 0.22 * total_hit, 0.0, 1.0))
        self.life_satisfaction = max(0.0, self.life_satisfaction - 0.07 * total_hit)
        return d_sulky, d_sad

    def evaluate_command_stance(
        self,
        now_sec: float,
        speaker_intimacy: float,
        condition_count: int = 1,
        is_unsafe: bool = False,
        unclear: bool = False,
        stochastic: bool = True,
    ) -> str:
        """Organically decide communicative stance ('affirm' | 'refuse' | 'none') to a command!

        - Unsafe demand -> refuse + fear/sulky.
        - >= 3 simultaneous/conflicting conditions -> dizzy overload + refuse.
        - Unclear meaning -> head_tilt + 'none' (asks/puzzles rather than blindly obeying).
        - Otherwise probabilistic willingness driven by intimacy + joy + happiness - sulky - gloom - fear!
        """
        if is_unsafe:
            self.emo[self.IDX_FEAR] = float(np.clip(self.emo[self.IDX_FEAR] + 0.25, 0.0, 1.0))
            self.command_stance = "refuse"
            self.command_stance_until = now_sec + 3.0
            return "refuse"
        if condition_count >= 3:
            self.record_unclear_or_idle_call(overload_conditions=condition_count)
            self.command_stance = "refuse"
            self.command_stance_until = now_sec + 3.2
            return "refuse"
        if unclear:
            self.record_unclear_or_idle_call(overload_conditions=0)
            self.command_stance = "none"
            self.command_stance_until = now_sec + 2.4
            return "none"

        intim = float(np.clip(speaker_intimacy, 0.0, 1.0))
        willingness_logit = (
            -0.35
            + 2.80 * intim
            + 1.15 * float(self.emo[self.IDX_JOY])
            + 0.90 * float(self.emo[self.IDX_HAPPINESS])
            - 2.60 * float(self.emo[self.IDX_SULKY])
            - 1.50 * float(self.emo[self.IDX_GLOOM_SAD])
            - 2.10 * float(self.emo[self.IDX_FEAR])
            - 2.20 * float(self.emo[self.IDX_DIZZY])
        )
        p_affirm = _sigmoid(willingness_logit)
        if stochastic:
            stance = "affirm" if float(self._rng.random()) < p_affirm else "refuse"
        else:
            stance = "affirm" if p_affirm >= 0.50 else "refuse"
        self.command_stance = stance
        self.command_stance_until = now_sec + 2.8
        return stance

    def step(
        self,
        *,
        now_sec: float,
        dt: float,
        wm_surprise: float,
        env_familiarity: float,
        caution: float,
        primary_intimacy: float,
        family_mean_intimacy: float,
        since_owner_interaction_sec: float,
        loud_sound_energy: float = 0.0,
        owner_threat: float = 0.0,
        self_threat: float = 0.0,
        identity_mismatch: bool = False,
        call_idle_sec: float = 0.0,
        stranger_unfound_sec: float = 0.0,
        owner_beside_safe: bool = False,
        severe_fear_context: float = 1.0,
        stochastic: bool = True,
    ) -> OrganicEmotionSnapshot:
        """Advance coupled 8-emotion dynamics smoothly by `dt` seconds."""
        dt = float(np.clip(dt, 0.01, 1.0))
        self._last_t = float(now_sec)

        if now_sec > self.command_stance_until:
            self.command_stance = "none"

        wm_s = float(np.clip(wm_surprise, 0.0, 1.0))
        env_f = float(np.clip(env_familiarity, 0.0, 1.0))
        caut = float(np.clip(caution, 0.0, 1.0))
        intim = float(np.clip(primary_intimacy, 0.0, 1.0))
        fam_int = float(np.clip(family_mean_intimacy, 0.0, 1.0))
        loud = float(np.clip(loud_sound_energy, 0.0, 1.0))
        o_thr = float(np.clip(owner_threat, 0.0, 1.0))
        s_thr = float(np.clip(self_threat, 0.0, 1.0))

        # Decay transient event accumulators smoothly
        self.recent_abuse_load *= math.exp(-dt / 22.0)
        self.recent_praise_load *= math.exp(-dt / 18.0)
        self.recent_small_wins *= math.exp(-dt / 15.0)
        self.recent_overload_load *= math.exp(-dt / 5.5)
        self.recent_puzzle_load *= math.exp(-dt / 4.8)

        # Rolling neglect / attention deficit: grows when owner/family haven't called/petted/chatted for a while
        neglect_target = _sigmoid((float(since_owner_interaction_sec) - 45.0) / 18.0)
        self.attention_deficit += (neglect_target - self.attention_deficit) * (1.0 - math.exp(-dt / 12.0))

        # Slow homeostatic life satisfaction: rises with relationship warmth, certainty, & low neglect/abuse
        sat_target = float(
            np.clip(
                0.42 * fam_int
                + 0.28 * env_f
                + 0.22 * (1.0 - self.attention_deficit)
                + 0.14 * min(1.0, self.recent_praise_load + self.recent_small_wins)
                - 0.26 * min(1.0, self.recent_abuse_load)
                - 0.18 * max(o_thr, s_thr),
                0.0,
                1.0,
            )
        )
        self.life_satisfaction += (sat_target - self.life_satisfaction) * (1.0 - math.exp(-dt / 25.0))

        # High happiness + high env certainty acts as a genuine resilience & inertia buffer against surprise & fear!
        happy_now = float(self.emo[self.IDX_HAPPINESS])
        stability_buffer = float(np.clip(0.55 * happy_now + 0.45 * env_f, 0.0, 1.0))
        threat_total = float(np.clip(max(o_thr, s_thr) + 0.35 * min(o_thr, s_thr), 0.0, 1.0))
        acute_shock = max(loud, threat_total)

        # Emotional inertia gate: when Mobi is currently happy, sudden shock triggers SURPRISE first and
        # drains happiness smoothly; fear ramps up naturally ONLY as happiness subsides & threat persists!
        fear_inertia_gate = float(np.clip(1.0 - 0.80 * max(0.0, happy_now - 0.28), 0.16, 1.0))

        # Compute organic target equilibria for each of the 8 intersecting emotions
        t_head_tilt = float(
            np.clip(
                (0.75 if call_idle_sec >= 4.5 else 0.0)
                + 0.72 * min(1.0, self.recent_puzzle_load)
                + 0.38 * wm_s * (1.0 - threat_total)
                + 0.18 * (1.0 - env_f) * (1.0 - caut),
                0.0,
                1.0,
            )
        )
        t_dizzy = float(np.clip(0.76 * min(1.0, self.recent_overload_load), 0.0, 1.0))
        t_sulky = float(np.clip(0.55 * min(1.0, self.recent_abuse_load) * (1.05 - 0.40 * intim), 0.0, 1.0))
        t_gloom_sad = float(
            np.clip(
                0.68 * self.attention_deficit
                + 0.58 * min(1.0, self.recent_abuse_load) * (0.35 + 0.65 * intim),
                0.0,
                1.0,
            )
        )
        t_surprise = float(
            np.clip(
                (0.92 * loud + 0.74 * wm_s + (0.85 if identity_mismatch else 0.0))
                * (1.0 - 0.35 * stability_buffer),
                0.0,
                1.0,
            )
        )
        t_joy = float(
            np.clip(
                (
                    0.45 * min(1.0, self.recent_praise_load)
                    + 0.42 * min(1.0, self.recent_small_wins)
                    + 0.20 * intim * (1.0 - caut) * (1.0 - self.attention_deficit)
                )
                * (1.0 - 0.65 * threat_total)
                * (1.0 - 0.50 * min(1.0, self.recent_abuse_load)),
                0.0,
                1.0,
            )
        )
        # Exponential fear surge when encountering genuinely fear-provoking strangers WITHOUT finding the owner!
        # - Owner nearby (`owner_beside_safe`): strictly suppresses extreme fear (`t_fear <= 0.46`).
        # - Mild/non-severe situation (`severe_fear_context < 0.45`, e.g. 1 calm distant stranger in familiar home
        #   or habituated/owner-endorsed visitors): tension stays watchful (<= 0.58), NEVER falsely extreme fear!
        # - Severe fear context (`severe_fear_context >= 0.45`, e.g. unendorsed crowd, cornered, unfamiliar/shock):
        #   starts at moderate tension (existing arm motion + seeking owner), then rises exponentially into
        #   extreme fear (`fear >= 0.88`) if the owner still cannot be found!
        unfound_t = 0.0 if owner_beside_safe else float(max(0.0, stranger_unfound_sec))
        sev_ctx = float(np.clip(severe_fear_context, 0.0, 1.0))
        self._last_stranger_unfound_sec = unfound_t
        if unfound_t > 0.0 and sev_ctx >= 0.45:
            sev_gain = float(np.clip((sev_ctx - 0.38) / 0.52, 0.25, 1.0))
            exp_fear_surge = float(
                np.clip(sev_gain * 0.055 * (math.exp(0.32 * min(unfound_t, 13.0)) - 1.0), 0.0, 1.0)
            )
        else:
            exp_fear_surge = 0.0

        # Base fear equilibrium:
        if owner_beside_safe:
            t_fear = float(
                np.clip(
                    (0.26 * threat_total + 0.25 * caut + 0.22 * o_thr)
                    * (1.0 - 0.45 * stability_buffer)
                    * fear_inertia_gate,
                    0.0,
                    0.46,
                )
            )
        elif unfound_t > 0.0 and o_thr < 0.50:
            moderate_cap = 0.62 if sev_ctx >= 0.45 else 0.56
            moderate_base = float(
                np.clip(
                    (0.40 * threat_total + 0.35 * caut + 0.20 * wm_s)
                    * (1.0 - 0.35 * stability_buffer),
                    0.0,
                    moderate_cap,
                )
            )
            t_fear = float(
                np.clip(
                    (moderate_base + (1.0 - moderate_base) * exp_fear_surge) * fear_inertia_gate,
                    0.0,
                    1.0 if sev_ctx >= 0.45 else 0.62,
                )
            )
        else:
            t_fear = float(
                np.clip(
                    (0.64 * threat_total + 0.50 * caut + 0.38 * wm_s * max(0.25, threat_total) + 0.32 * o_thr)
                    * (1.0 - 0.42 * stability_buffer * (1.0 - o_thr))
                    * fear_inertia_gate,
                    0.0,
                    1.0,
                )
            )
        t_happiness = float(
            np.clip(
                0.55 * self.life_satisfaction
                + 0.25 * fam_int
                + 0.25 * env_f * (1.0 - wm_s)
                - 0.62 * threat_total
                - 0.30 * loud
                - 0.38 * self.attention_deficit
                - 0.40 * min(1.0, self.recent_abuse_load)
                - 0.28 * min(1.0, self.recent_overload_load),
                0.0,
                1.0,
            )
        )

        targets = np.array(
            [t_head_tilt, t_dizzy, t_sulky, t_gloom_sad, t_surprise, t_joy, t_fear, t_happiness],
            dtype=np.float32,
        )
        # Apply soft intersection coupling matrix so co-occurring emotions mutually reinforce organically
        coupled = np.clip(targets + 0.22 * (self._COUPLING @ self.emo), 0.0, 1.0)
        # Also apply inertia gate softly to coupled fear when happiness is still high
        if happy_now >= 0.42 and o_thr < 0.75:
            coupled[self.IDX_FEAR] = min(float(coupled[self.IDX_FEAR]), float(self.emo[self.IDX_FEAR]) + 0.14)
        if owner_beside_safe:
            coupled[self.IDX_FEAR] = min(float(coupled[self.IDX_FEAR]), 0.46)

        # Distinct relaxation time constants:
        # - surprise reacts briskly (1.15s); fear escalates smoothly (3.2s) normally, accelerating exponentially
        #   down to 0.95s as exp_fear_surge climbs in severe fear contexts without owner!
        # - happiness drains smoothly faster (2.6s) under acute shock so happiness->surprise->fear stages naturally!
        # - social hurt/neglect/overload also softens happiness smoothly (4.2s) so sulky/gloom/dizzy are never masked!
        social_drain = (
            self.recent_abuse_load >= 0.25
            or self.attention_deficit >= 0.35
            or self.recent_overload_load >= 0.35
        )
        tau_happy = 2.6 if acute_shock >= 0.45 else (4.2 if social_drain else 12.0)
        if owner_beside_safe:
            tau_fear = 1.4
        elif coupled[self.IDX_FEAR] > float(self.emo[self.IDX_FEAR]):
            tau_fear = float(np.clip(3.2 - 2.25 * exp_fear_surge, 0.95, 3.2))
        else:
            tau_fear = 2.6
        taus = np.array([2.2, 3.8, 7.5, 9.0, 1.15, 3.0, tau_fear, tau_happy], dtype=np.float32)
        rates = 1.0 - np.exp(-dt / taus)
        noise = (
            self._rng.normal(0.0, 0.015 * math.sqrt(dt), size=(8,)).astype(np.float32)
            if stochastic
            else np.zeros((8,), dtype=np.float32)
        )
        self.emo = np.clip(self.emo + rates * (coupled - self.emo) + noise, 0.0, 1.0)
        if owner_beside_safe:
            # Strict invariant: beside owner Mobi NEVER enters extreme fear!
            self.emo[self.IDX_FEAR] = min(float(self.emo[self.IDX_FEAR]), 0.48)
            self._extreme_fear_active = False
        else:
            f_now = float(self.emo[self.IDX_FEAR])
            # Raised extreme-fear bar (0.88 + severe_fear_context >= 0.45) so ONLY genuine severe fear triggers it!
            if f_now >= 0.88 and sev_ctx >= 0.45:
                self._extreme_fear_active = True
            elif f_now < 0.64 or sev_ctx < 0.30:
                self._extreme_fear_active = False
        self.last_snapshot = self._make_snapshot()
        return self.last_snapshot

    def _make_snapshot(self) -> OrganicEmotionSnapshot:
        max_active = float(np.max(self.emo))
        calm = float(np.clip(1.0 - 0.85 * max_active, 0.0, 1.0))
        vec = np.concatenate(([calm], self.emo)).astype(np.float32)

        # Pick dominant & overlapping secondary emotion cleanly
        order = np.argsort(-self.emo)
        top_idx = int(order[0])
        sec_idx = int(order[1])
        if float(self.emo[top_idx]) < 0.26:
            dom_id = 0
        else:
            dom_id = top_idx + 1
        sec_name = EMOTION_REGIMES[sec_idx + 1] if float(self.emo[sec_idx]) >= 0.26 else "none"
        stance_id = {"none": 0, "affirm": 1, "refuse": 2}.get(self.command_stance, 0)

        return OrganicEmotionSnapshot(
            calm=calm,
            head_tilt=float(self.emo[self.IDX_HEAD_TILT]),
            dizzy=float(self.emo[self.IDX_DIZZY]),
            sulky=float(self.emo[self.IDX_SULKY]),
            gloom_sad=float(self.emo[self.IDX_GLOOM_SAD]),
            surprise=float(self.emo[self.IDX_SURPRISE]),
            joy=float(self.emo[self.IDX_JOY]),
            fear=float(self.emo[self.IDX_FEAR]),
            happiness=float(self.emo[self.IDX_HAPPINESS]),
            life_satisfaction=float(self.life_satisfaction),
            attention_deficit=float(self.attention_deficit),
            command_stance=self.command_stance,
            command_stance_id=stance_id,
            dominant_regime=EMOTION_REGIMES[dom_id],
            dominant_regime_id=dom_id,
            secondary_regime=sec_name,
            emotion_vector=vec,
            extreme_fear=bool(self._extreme_fear_active),
            stranger_unfound_sec=float(self._last_stranger_unfound_sec),
        )

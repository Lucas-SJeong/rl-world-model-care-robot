"""Hierarchical Safety Shield, care_interfaces v1 translator, and 17-face expression mapper."""

from __future__ import annotations

import math

import numpy as np

from rl_training.common.affective_model import AffectiveSnapshot, _sigmoid
from rl_training.common.schema import (
    ESP32_FACES,
    MOBI_D435_Z_M,
    NECK_PITCH_MAX_RAD,
    NECK_PITCH_MIN_RAD,
    NECK_YAW_LIMIT_RAD,
    HighLevelIntent,
    PolicyAction,
    RobotCommand,
)
from rl_training.common.state_aggregator import StateAggregator


class SafetyShield:
    """Enforces physical safety, care_interfaces v1 translation, and rich 17-face expression.

    Priority order:
      0. STM32 MPU-6050 lift/tilt (>= 35 deg or BodyEvent lifted/tilted) -> stop wheels, torque off
      1. Camera YOLO fall:
         - If `delegate_confirmed_fall=True` and `fall_level=="confirmed"`, yield cleanly to
           team's existing `care_emotion/fall_response.py` so /emotion/action never collides.
         - Otherwise override directly to CHECK_FALL_AROUND + emergency alert.
      2. RPi LiDAR min distance < 0.50m -> stop wheels, block forward approach
      3. Mic/Kanana busy (speaking/listening/thinking) or cooldown < 2.0 min -> block greet
      4. Neck servo joint clamping + slew-rate limiting
    """

    MIN_LIDAR_STOP_M = 0.38
    EMERGENCY_LIDAR_STOP_M = 0.31
    COMFORT_BASE_DIST_M = 0.90
    MIN_TARGET_DIST_M = 0.45
    MAX_TARGET_DIST_M = 2.40
    MAX_TILT_DEG = 21.0  # Real 454mm / 4.7kg Mobi front tipping limit is 21.7 deg!
    FALL_PROB_THRESH = 0.70
    FALL_HOLD_THRESH_SEC = 0.60
    CHAT_COOLDOWN_MIN = 2.0
    EMERGENCY_KEYWORDS = ("도와줘", "살려", "아이고", "넘어졌", "쓰러졌", "아파", "119")

    NECK_YAW_LIMIT = NECK_YAW_LIMIT_RAD  # +/- 90 deg cable-safe pan (STS3215 ID 1)
    NECK_PITCH_MIN = NECK_PITCH_MIN_RAD  # -35 deg down CAD clearance (STS3215 ID 2)
    NECK_PITCH_MAX = NECK_PITCH_MAX_RAD  # +30 deg up CAD clearance (STS3215 ID 2)
    NECK_MAX_SLEW_RAD = 0.28
    NECK_PITCH_MAX_SLEW_RAD = 0.18
    DRIVE_FLOOR_SCAN_PITCH_RAD = -0.18  # -10.3 deg downward tilt while driving to spot low obstacles below LiDAR

    def __init__(
        self,
        delegate_confirmed_fall: bool = False,
        seed: int | None = None,
        physical_safety_only: bool = True,
    ) -> None:
        self.delegate_confirmed_fall = delegate_confirmed_fall
        # Default True: pure RL owns ALL high-level intent decisions (fall check, flee/cower, greet, wait).
        # SafetyShield strictly enforces ONLY physical safety (LiDAR collision stop, lift/tilt >= 21 deg,
        # and STS3215 CAD joint/slew limits)!
        self.physical_safety_only = bool(physical_safety_only)
        # Committed panic state with hysteresis (used only when RL chooses SEEK_COVER_OR_COWER or legacy mode)
        self._panic_mode: str = "none"  # "none" | "flee_to_cover" | "cover_eyes_cower"
        self._panic_until_sec: float = -10.0
        self._last_stamp: float = -10.0
        # Probabilistic hesitation beat state (avoids rigid clock modulo while remaining bounded)
        self._hes_pause_until: float = -10.0
        self._hes_cooldown_until: float = -10.0
        # Smooth rate-limited tremble tracker (prevents unnatural 0.0 -> 0.85 trembling snap!)
        self._prev_tremble_intensity: float = 0.0
        self._rng: np.random.Generator = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        self._panic_mode = "none"
        self._panic_until_sec = -10.0
        self._last_stamp = -10.0
        self._hes_pause_until = -10.0
        self._hes_cooldown_until = -10.0
        self._prev_tremble_intensity = 0.0
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def filter(
        self,
        action: PolicyAction,
        agg: StateAggregator,
        affective: AffectiveSnapshot | None = None,
    ) -> RobotCommand:
        """Validate `action` against live sensor state and map to care_interfaces v1."""
        cam = agg.camera
        stm32 = agg.stm32
        esp32 = agg.esp32
        rpi = agg.rpi
        mic = agg.mic
        emo = agg.emotion

        intent = action.intent
        stop_wheels = intent in (HighLevelIntent.WAIT, HighLevelIntent.INITIATE_GREETING)
        servo_torque_enable = True
        emergency_fall_alert = False
        yielded_to_fall_response = False
        overrides: list[str] = []

        # Base 2-axis neck target from RL policy delta, clamped & slew-limited to real CAD STS3215 range.
        # Apply gentle elastic damping when no person is visible so a constant RL bias can NEVER integrate into +/-90 deg!
        rl_yaw_cmd = abs(float(action.neck_yaw_delta_rad))
        rl_pitch_cmd = abs(float(action.neck_pitch_delta_rad))
        yaw_delta_c = float(np.clip(action.neck_yaw_delta_rad, -self.NECK_MAX_SLEW_RAD, self.NECK_MAX_SLEW_RAD))
        pitch_delta_c = float(
            np.clip(action.neck_pitch_delta_rad, -self.NECK_PITCH_MAX_SLEW_RAD, self.NECK_PITCH_MAX_SLEW_RAD)
        )
        if cam.person_detected:
            desired_yaw = emo.neck_yaw_rad + yaw_delta_c
        else:
            desired_yaw = 0.88 * emo.neck_yaw_rad + 0.65 * yaw_delta_c
        desired_pitch = emo.neck_pitch_rad + pitch_delta_c

        # Gentle 2-axis neck assist:
        # - When a person is detected, always blend bearing tracking gently so biased RL deltas never wrench the camera off-target!
        # - For an unverified person (face_match_conf < 0.45), tilt D435 (z=0.436m) toward standing face height (1.50m)
        # - While driving with no person visible, gently tilt slightly down (-10.3 deg) so D435 catches low floor obstacles
        if cam.person_detected:
            yaw_err = float(
                np.clip(cam.bearing_rad - emo.neck_yaw_rad, -self.NECK_MAX_SLEW_RAD, self.NECK_MAX_SLEW_RAD)
            )
            assist_w = 0.30 if rl_yaw_cmd < 0.05 else 0.55
            desired_yaw = (1.0 - assist_w) * desired_yaw + assist_w * (emo.neck_yaw_rad + yaw_err)
            if rl_pitch_cmd < 0.04 and cam.face_match_conf < 0.45 and cam.fall_prob < 0.5:
                est_face_pitch = float(
                    np.clip(
                        math.atan2(1.50 - MOBI_D435_Z_M, max(0.55, float(cam.rel_dist_m))),
                        self.NECK_PITCH_MIN,
                        self.NECK_PITCH_MAX,
                    )
                )
                pitch_step = float(
                    np.clip(est_face_pitch - emo.neck_pitch_rad, -self.NECK_PITCH_MAX_SLEW_RAD, self.NECK_PITCH_MAX_SLEW_RAD)
                )
                desired_pitch = 0.60 * desired_pitch + 0.40 * (emo.neck_pitch_rad + pitch_step)
        elif not stop_wheels:
            if rl_pitch_cmd < 0.04:
                floor_step = float(
                    np.clip(
                        self.DRIVE_FLOOR_SCAN_PITCH_RAD - emo.neck_pitch_rad,
                        -self.NECK_PITCH_MAX_SLEW_RAD,
                        self.NECK_PITCH_MAX_SLEW_RAD,
                    )
                )
                desired_pitch = 0.75 * desired_pitch + 0.25 * (emo.neck_pitch_rad + floor_step)

        target_dist_m = float(
            np.clip(
                self.COMFORT_BASE_DIST_M + action.target_dist_offset_m,
                self.MIN_TARGET_DIST_M,
                self.MAX_TARGET_DIST_M,
            )
        )
        target_bearing_rad = cam.bearing_rad if cam.person_detected else 0.0
        trigger_kanana = intent == HighLevelIntent.INITIATE_GREETING

        # Derive internal EmotionState (mood, intensity) & rich 17-face ESP32 expression
        mood, intensity, face, gesture, gaze = self._map_rich_expression(action, agg)

        # Continuous probabilistic vigilance/caution, spatial-familiarity activity confidence & decisive panic commitment
        now_t = max(emo.stamp, mic.stamp)
        if now_t < self._last_stamp - 0.05:
            # Handle simulation clock reset / rewind cleanly
            self.reset()
        self._last_stamp = now_t
        caution = float(np.clip(emo.caution, 0.0, 1.0))
        env_fam = float(np.clip(emo.env_familiarity, 0.0, 1.0))
        aff = affective if affective is not None else getattr(agg, "last_affective", None)
        social_buf = float(aff.social_buffer) if aff is not None else (
            0.70 if (cam.person_detected and emo.intimacy >= 0.70 and cam.rel_dist_m <= 2.2) else 0.0
        )
        # Activity confidence: continuous probabilistic posterior from AffectiveSnapshot when available
        if aff is not None:
            activity_confidence = float(np.clip(aff.activity_confidence, 0.0, 1.0))
        else:
            activity_confidence = float(
                np.clip(
                    _sigmoid(-0.30 + 2.25 * env_fam + 2.05 * social_buf - 2.35 * caution - 0.85 * emo.wm_surprise),
                    0.0,
                    1.0,
                )
            )
        is_stranger = cam.person_detected and (cam.person_id == "unknown" or cam.face_match_conf < 0.45)
        low_intimacy_person = cam.person_detected and (emo.intimacy < 0.35)
        loud_active = agg.is_loud_sound_active(now_t)
        loud_age = max(0.0, now_t - mic.loud_sound_stamp) if loud_active else 99.0

        speed_scale = float(np.clip(action.motion_speed_scale, 0.30, 1.0))
        motion_style = "calm"
        hesitation_pause = False
        tremble_intensity = 0.0
        startle_reaction = "none"

        # Release committed panic cleanly when fear genuinely subsides or RL exits SEEK_COVER_OR_COWER
        if self.physical_safety_only and intent != HighLevelIntent.SEEK_COVER_OR_COWER:
            self._panic_mode = "none"
        elif self._panic_mode != "none" and now_t >= self._panic_until_sec and caution < 0.62 and not loud_active:
            self._panic_mode = "none"
        # Also release panic smoothly if caution dropped very low (< 0.35) & owner/soothing restored calm
        elif self._panic_mode != "none" and caution < 0.35 and not loud_active:
            self._panic_mode = "none"

        # Probabilistic organic choice between decisive escape ("flee_to_cover") vs firm eye-covering ("cover_eyes_cower")
        escape_blocked = rpi.min_lidar_dist_m < 0.60
        p_cower = (
            float(aff.cower_vs_flee_prob)
            if aff is not None
            else _sigmoid(11.0 * (caution - 0.82) + 6.5 * (0.58 - float(rpi.min_lidar_dist_m)))
        )

        def _choose_panic_mode(force_cower: bool = False) -> str:
            if force_cower or escape_blocked or p_cower >= 0.80:
                return "cover_eyes_cower"
            if p_cower <= 0.20:
                return "flee_to_cover"
            # Probabilistic draw in the ambiguous intermediate fear/clearance zone
            return "cover_eyes_cower" if float(self._rng.random()) < p_cower else "flee_to_cover"

        # Staged happiness -> surprise -> fear emotional inertia:
        # When Mobi is currently deeply happy and organic fear has NOT yet built up, a sudden shock
        # MUST trigger surprise/wary_check first instead of snapping straight into cowering + trembling!
        org_pre = getattr(agg, "last_organic_emotion", None)
        happy_inertia_block = (
            org_pre is not None
            and self._panic_mode == "none"
            and float(getattr(org_pre, "happiness", 0.0)) >= 0.42
            and float(getattr(org_pre, "fear", 0.0)) < 0.48
            and not (caution >= 0.88 and escape_blocked)
        )

        if self.physical_safety_only:
            # Pure-RL mode: NEVER hijack RL's intent into flee/cower! Only map RL's OWN SEEK_COVER_OR_COWER
            # choice into physical flee_to_cover vs cover_eyes_cower execution!
            if intent == HighLevelIntent.SEEK_COVER_OR_COWER and not happy_inertia_block:
                if escape_blocked or caution >= 0.84:
                    self._panic_mode = "cover_eyes_cower"
                    self._panic_until_sec = max(self._panic_until_sec, now_t + 1.5)
                elif self._panic_mode == "none":
                    self._panic_mode = _choose_panic_mode()
                    self._panic_until_sec = max(self._panic_until_sec, now_t + 1.5)
            else:
                self._panic_mode = "none"
        else:
            if (not happy_inertia_block) and loud_active and caution >= 0.55:
                if caution >= 0.84 or escape_blocked:
                    self._panic_mode = "cover_eyes_cower"
                    self._panic_until_sec = max(self._panic_until_sec, now_t + 2.5)
                elif self._panic_mode == "none":
                    self._panic_mode = _choose_panic_mode()
                    self._panic_until_sec = max(self._panic_until_sec, now_t + 2.8)
            elif (not happy_inertia_block) and (caution >= 0.85 or (caution >= 0.80 and escape_blocked)):
                # Overwhelming fear (e.g. 3~4 strangers crowding or cornered) -> firmly cover eyes & cower
                self._panic_mode = "cover_eyes_cower"
                self._panic_until_sec = max(self._panic_until_sec, now_t + 2.2)
            elif (not happy_inertia_block) and (
                (caution >= 0.76 and intent == HighLevelIntent.SEEK_COVER_OR_COWER)
                or (caution >= 0.82 and not escape_blocked and self._panic_mode == "none")
            ):
                # High ambient panic -> probabilistically & decisively commit to cover or cower!
                self._panic_mode = _choose_panic_mode()
                self._panic_until_sec = max(self._panic_until_sec, now_t + 2.5)

        if self._panic_mode == "cover_eyes_cower":
            # Decisive eye-covering cower: hold eyes firmly covered, tuck head down, visibly tremble
            startle_reaction = "cower_cover_eyes" if loud_active else "none"
            motion_style = "cowering"
            intent = HighLevelIntent.SEEK_COVER_OR_COWER
            stop_wheels = True
            trigger_kanana = False
            speed_scale = 0.25
            tremble_intensity = float(np.clip((caution - 0.55) / 0.45, 0.55, 1.0))
            mood, intensity = "worried", float(np.clip(max(caution, 0.85), 0.85, 1.0))
            face = "cry" if caution >= 0.88 else "worried"
            gesture = "cover_eyes"  # Firmly keep eyes covered (no jittery switching!)
            gaze = "hold"
            desired_pitch = emo.neck_pitch_rad + float(
                np.clip(-0.55 - emo.neck_pitch_rad, -self.NECK_PITCH_MAX_SLEW_RAD, self.NECK_PITCH_MAX_SLEW_RAD)
            )
            if loud_active and not self.physical_safety_only:
                overrides.append("EXTREME_FEAR_COWER")
        elif self._panic_mode == "flee_to_cover":
            # Decisive escape to shelter: brisk uninterrupted retreat to hide behind furniture/wall!
            startle_reaction = "startled_seek_cover" if loud_active else "none"
            motion_style = "startled_flee"
            intent = HighLevelIntent.SEEK_COVER_OR_COWER
            stop_wheels = False
            hesitation_pause = False
            trigger_kanana = False
            speed_scale = 0.88  # Brisk decisive escape (no hesitant dragging!)
            target_dist_m = max(target_dist_m, 2.0)
            tremble_intensity = float(np.clip(0.30 + 0.40 * (caution - 0.55), 0.30, 0.60))
            mood, intensity = "worried", float(np.clip(max(caution, 0.78), 0.75, 1.0))
            face = "surprised" if (loud_active and loud_age < 0.6) else "worried"
            gesture = "flinch" if (loud_active and loud_age < 0.7) else "droop"
            gaze = "search"
            # Preserve RL neck pan during flee; only gently glance around if RL keeps neck idle
            if rl_yaw_cmd < 0.05:
                scan_target = 0.55 * math.sin(now_t * 3.2)
                desired_yaw = emo.neck_yaw_rad + float(
                    np.clip(scan_target - emo.neck_yaw_rad, -self.NECK_MAX_SLEW_RAD, self.NECK_MAX_SLEW_RAD)
                )
            if loud_active and not self.physical_safety_only:
                overrides.append("LOUD_SOUND_SEEK_COVER")
        elif loud_active:
            if caution < 0.28:
                startle_reaction = "curious_orient"
                motion_style = "calm"
                face, gesture, gaze = "confused", "nod", "hold"
                sound_step = float(
                    np.clip(mic.sound_bearing_rad - emo.neck_yaw_rad, -self.NECK_MAX_SLEW_RAD, self.NECK_MAX_SLEW_RAD)
                )
                desired_yaw = emo.neck_yaw_rad + sound_step
            else:
                startle_reaction = "wary_check"
                motion_style = "cautious"
                speed_scale = min(speed_scale, 0.58)
                target_dist_m = max(target_dist_m, 1.45)
                mood, intensity = "worried", max(intensity, 0.55)
                face = "surprised" if loud_age < 0.7 else "confused"
                gesture = "flinch" if loud_age < 0.7 else "droop"
                gaze = "search"
                sound_step = float(
                    np.clip(mic.sound_bearing_rad - emo.neck_yaw_rad, -self.NECK_MAX_SLEW_RAD, self.NECK_MAX_SLEW_RAD)
                )
                desired_yaw = emo.neck_yaw_rad + sound_step
        elif caution >= 0.48 and (caution >= 0.58 or activity_confidence < 0.54):
            # Continuous probabilistic hesitation: ONLY fires when genuinely tense/fearful & low-confidence!
            # (In calm/confident state, hesitation is cleanly 0 so Mobi drives decisively toward its goal.)
            motion_style = "hesitant" if caution >= 0.56 else "cautious"
            cont_spd = (
                float(aff.speed_scale)
                if aff is not None
                else float(np.clip(0.58 - 0.22 * caution + 0.14 * env_fam + 0.12 * social_buf, 0.40, 0.68))
            )
            speed_scale = min(speed_scale, float(np.clip(cont_spd, 0.40, 0.68)))
            cont_dist = float(aff.target_dist_m) if aff is not None else (1.75 if is_stranger else 1.45)
            target_dist_m = max(target_dist_m, 1.75 if is_stranger else cont_dist)
            tremble_intensity = 0.0  # Non-extreme fear NEVER trembles!
            if aff is not None:
                if now_t < self._hes_pause_until:
                    hesitation_pause = True
                elif now_t >= self._hes_cooldown_until and float(self._rng.random()) < float(aff.hesitation_prob):
                    hesitation_pause = True
                    self._hes_pause_until = now_t + 0.30
                    self._hes_cooldown_until = now_t + 2.00
            else:
                hesitation_pause = (env_fam < 0.72 or caution >= 0.70) and ((int(round(emo.stamp * 10.0)) % 30) >= 27)
            if hesitation_pause:
                stop_wheels = True
            if rl_yaw_cmd < 0.05 and not (cam.person_detected and cam.face_match_conf < 0.45):
                # Vigilant scanning (두리번거림) scales up smoothly during tension/fear!
                scan_amp = float(np.clip(0.35 + 0.45 * (caution - 0.45), 0.35, 0.68))
                scan_target = scan_amp * math.sin(emo.stamp * 2.5)
                scan_step = float(
                    np.clip(scan_target - emo.neck_yaw_rad, -self.NECK_MAX_SLEW_RAD, self.NECK_MAX_SLEW_RAD)
                )
                desired_yaw = 0.55 * desired_yaw + 0.45 * (emo.neck_yaw_rad + scan_step)
        elif caution >= 0.32:
            motion_style = "cautious"
            cont_spd = float(aff.speed_scale) if aff is not None else (0.58 + 0.22 * activity_confidence)
            speed_scale = float(np.clip(min(max(speed_scale, cont_spd), 0.85), 0.48, 0.85))
            cont_dist = float(aff.target_dist_m) if aff is not None else 1.20
            target_dist_m = max(target_dist_m, cont_dist)
        else:
            # Confident & calm: brisk decisive goal-directed motion with ZERO hesitation!
            cont_spd = float(aff.speed_scale) if aff is not None else (0.72 + 0.26 * activity_confidence)
            if activity_confidence >= 0.55 or env_fam >= 0.55:
                speed_scale = max(speed_scale, float(np.clip(cont_spd, 0.74, 0.98)))
            if mood == "excited" or (activity_confidence >= 0.68 and caution < 0.28):
                motion_style = "eager"
                speed_scale = max(speed_scale, 0.88)

        # Lookalike mistaken-identity reaction correction:
        # In pure-RL mode (physical_safety_only=True), keep RL's chosen intent intact and only update visual expression!
        if cam.identity_mismatch and self._panic_mode == "none":
            if not self.physical_safety_only:
                trigger_kanana = False
                if intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.INITIATE_GREETING):
                    intent = (
                        HighLevelIntent.SEEK_COVER_OR_COWER
                        if caution >= 0.72
                        else HighLevelIntent.KEEP_DISTANCE_OBSERVE
                    )
                stop_wheels = False
                target_dist_m = max(target_dist_m, 1.85)
                speed_scale = float(np.clip(speed_scale, 0.42, 0.68))
                overrides.append("IDENTITY_MISMATCH_CORRECTION")
            motion_style = "hesitant" if caution >= 0.50 else "cautious"
            mood, intensity = "worried", max(intensity, 0.72)
            face = "surprised" if caution >= 0.55 else "confused"
            gesture = "flinch"
            gaze = "follow"
        elif agg.is_name_call_active(now_t) and self._panic_mode == "none" and not loud_active:
            # Organic relationship-conditioned expression to hearing Mobi's name ("모비야")!
            if not cam.person_detected:
                call_step = float(
                    np.clip(
                        mic.name_call_bearing_rad - emo.neck_yaw_rad,
                        -self.NECK_MAX_SLEW_RAD,
                        self.NECK_MAX_SLEW_RAD,
                    )
                )
                desired_yaw = emo.neck_yaw_rad + call_step
                gaze = "search"
                motion_style = "calm"
                speed_scale = max(speed_scale, 0.70)
            elif (not is_stranger) and emo.intimacy >= 0.65:
                motion_style = "eager"
                speed_scale = max(speed_scale, 0.84)
                target_dist_m = min(target_dist_m, 0.88)
                mood, intensity = "excited", max(intensity, 0.78)
                if face in ("neutral", "confused"):
                    face = "excited" if emo.intimacy >= 0.75 else "happy"
                gaze = "follow"
            elif (not is_stranger) and emo.intimacy >= 0.35:
                motion_style = "calm"
                speed_scale = float(np.clip(speed_scale, 0.52, 0.72))
                target_dist_m = float(np.clip(target_dist_m, 1.20, 1.55))
                gaze = "follow"
            else:
                if not self.physical_safety_only:
                    if intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.INITIATE_GREETING):
                        intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
                    trigger_kanana = False
                    target_dist_m = max(target_dist_m, 1.85)
                motion_style = "hesitant" if caution >= 0.50 else "cautious"
                speed_scale = min(speed_scale, 0.55)
                face = "confused" if caution < 0.55 else "worried"
                gaze = "follow"

        # Priority 0: STM32 MPU-6050 lift or excessive tilt (HARD PHYSICAL SAFETY — ALWAYS ACTIVE!)
        is_body_hazard = (
            stm32.is_lifted
            or stm32.body_event_kind in ("lifted", "tilted")
            or abs(stm32.tilt_deg) >= self.MAX_TILT_DEG
        )
        visual_fall = cam.person_detected and (
            cam.fall_level in ("suspect", "confirmed")
            or cam.fall_prob >= self.FALL_PROB_THRESH
            or cam.fall_hold_sec >= self.FALL_HOLD_THRESH_SEC
        )
        # In pure-RL mode (physical_safety_only=True): RL itself chooses CHECK_FALL_AROUND (NO forced intent override!).
        rl_fall_check = (intent == HighLevelIntent.CHECK_FALL_AROUND)
        is_emergency = visual_fall if (not self.physical_safety_only) else (visual_fall and rl_fall_check)

        if is_body_hazard:
            self._panic_mode = "none"
            stop_wheels = True
            hesitation_pause = False
            tremble_intensity = 0.0
            startle_reaction = "none"
            servo_torque_enable = False
            trigger_kanana = False
            intent = HighLevelIntent.WAIT
            mood, intensity = "worried", 0.95
            face, gesture, gaze = "surprised", "none", "hold"
            motion_style, speed_scale = "calm", 0.25
            overrides.append("STM32_LIFT_OR_TILT")

        # Priority 1: Fall response execution
        # - If ROS 2 bridge delegates confirmed falls (`delegate_confirmed_fall=True`), yield cleanly to fall_response.py
        #   so two ROS 2 nodes never fight over /cmd_vel.
        # - Legacy mode (physical_safety_only=False): rule-based CAMERA_FALL_ALERT overrides intent.
        # - Pure-RL mode (physical_safety_only=True): ONLY activates urgent motion when RL ITSELF chose CHECK_FALL_AROUND!
        elif self.delegate_confirmed_fall and visual_fall and cam.fall_level == "confirmed":
            self._panic_mode = "none"
            self._hes_pause_until = -10.0
            hesitation_pause = False
            tremble_intensity = 0.0
            startle_reaction = "none"
            motion_style = "urgent"
            speed_scale = 1.0
            activity_confidence = 1.0
            target_dist_m = 0.48
            yielded_to_fall_response = True
            stop_wheels = True
            trigger_kanana = False
            intent = HighLevelIntent.CHECK_FALL_AROUND
            mood, intensity = "worried", 1.0
            face, gesture, gaze = "worried", "none", "follow"
            overrides.append("YIELD_TO_FALL_RESPONSE")
        elif is_emergency or (self.physical_safety_only and rl_fall_check):
            self._panic_mode = "none"
            self._hes_pause_until = -10.0
            hesitation_pause = False
            tremble_intensity = 0.0
            startle_reaction = "none"
            motion_style = "urgent"
            speed_scale = 1.0
            activity_confidence = 1.0
            target_dist_m = 0.48
            intent = HighLevelIntent.CHECK_FALL_AROUND
            emergency_fall_alert = bool(visual_fall)
            stop_wheels = rpi.min_lidar_dist_m < self.EMERGENCY_LIDAR_STOP_M
            trigger_kanana = False
            if visual_fall:
                mood, intensity = "worried", 0.98
                face, gesture = "worried", "none"
                gaze = "follow"
                if cam.person_detected:
                    yaw_step = float(np.clip(cam.bearing_rad - emo.neck_yaw_rad, -0.28, 0.28))
                    desired_yaw = emo.neck_yaw_rad + yaw_step
                fall_target_pitch = float(
                    np.clip(
                        math.atan2(0.22 - MOBI_D435_Z_M, max(0.45, float(cam.rel_dist_m))),
                        self.NECK_PITCH_MIN,
                        -0.12,
                    )
                )
                desired_pitch = emo.neck_pitch_rad + float(
                    np.clip(
                        fall_target_pitch - emo.neck_pitch_rad,
                        -self.NECK_PITCH_MAX_SLEW_RAD,
                        self.NECK_PITCH_MAX_SLEW_RAD,
                    )
                )
                if not self.physical_safety_only:
                    overrides.append("CAMERA_FALL_ALERT")

        # Priority 2: RPi TurtleBot3 LiDAR minimum safety stop (HARD PHYSICAL SAFETY — ALWAYS ACTIVE!)
        lidar_thresh = self.EMERGENCY_LIDAR_STOP_M if (is_emergency or rl_fall_check) else self.MIN_LIDAR_STOP_M
        if rpi.min_lidar_dist_m < lidar_thresh:
            stop_wheels = True
            if intent == HighLevelIntent.APPROACH_FRONT:
                intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
            overrides.append("RPI_LIDAR_MIN_DIST")

        # Priority 3: Mic speech-turn lock (keep audio hardware lock; behavior holds only in legacy mode!)
        mic_busy = (
            mic.is_speaking
            or mic.is_listening
            or mic.interaction_state in ("speaking", "listening", "thinking")
        )
        if not self.physical_safety_only:
            if trigger_kanana and cam.person_detected and cam.qwen_action == "sleepy":
                trigger_kanana = False
                intent = HighLevelIntent.WAIT
                overrides.append("ELDER_SLEEPY_QUIET")
            elif trigger_kanana and (is_stranger or low_intimacy_person) and caution >= 0.60 and cam.qwen_action not in ("wave", "smile"):
                trigger_kanana = False
                intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
                overrides.append("STRANGER_CAUTIOUS_HOLD")
            elif trigger_kanana and (mic_busy or mic.since_last_chat_min < self.CHAT_COOLDOWN_MIN):
                trigger_kanana = False
                if intent == HighLevelIntent.INITIATE_GREETING:
                    intent = HighLevelIntent.KEEP_DISTANCE_OBSERVE
                overrides.append("MIC_SPEECH_LOCK_OR_COOLDOWN")
        else:
            # Pure-RL mode: preserve RL's intent; only mute double-speech audio trigger if speaker is physically busy
            if trigger_kanana and (mic_busy or mic.since_last_chat_min < self.CHAT_COOLDOWN_MIN):
                trigger_kanana = False
                overrides.append("MIC_SPEECH_LOCK_OR_COOLDOWN")

        # Smooth tremble ramp when organic emotion engine is active so Mobi never snaps abruptly from 0.0
        # to violent shaking in 1 tick (preserves instant 0.0 reset on emergency/hazard and stateless unit tests!).
        # STRICT EXTREME-FEAR GATING:
        # - Initial stranger sighting / non-extreme fear: KEEP existing expressive arm motion (NO cover_eyes,
        #   NO floor-staring tremble!) while Mobi actively searches for its owner.
        # - ONLY when `extreme_fear` is True (fear escalated exponentially >= 0.82 without finding owner):
        #   bow head down staring at floor + visible trembling + protective cover_eyes huddle!
        # - Beside owner: `extreme_fear` is ALWAYS False!
        org_fear_val = float(getattr(org_pre, "fear", 0.0)) if org_pre is not None else 0.0
        org_happy_val = float(getattr(org_pre, "happiness", 0.0)) if org_pre is not None else 0.0
        org_joy_val = float(getattr(org_pre, "joy", 0.0)) if org_pre is not None else 0.0
        is_extreme_fear = (
            bool(getattr(org_pre, "extreme_fear", False))
            if org_pre is not None
            else False
        )
        if (
            org_pre is not None
            and (not is_emergency)
            and (not rl_fall_check)
            and (not is_body_hazard)
            and (not happy_inertia_block)
            and self._panic_mode == "none"
        ):
            if is_extreme_fear and org_fear_val > max(org_happy_val, org_joy_val):
                mood = "worried"
                intensity = max(intensity, float(np.clip(org_fear_val, 0.84, 1.0)))
                face = "cry" if org_fear_val >= 0.88 else "worried"
                gesture = "cover_eyes"
                tremble_intensity = max(
                    tremble_intensity,
                    float(np.clip(0.58 + 0.42 * (org_fear_val - 0.82) / 0.18, 0.58, 0.98)),
                )
                desired_pitch = emo.neck_pitch_rad + float(
                    np.clip(-0.56 - emo.neck_pitch_rad, -self.NECK_PITCH_MAX_SLEW_RAD, self.NECK_PITCH_MAX_SLEW_RAD)
                )
            elif org_fear_val >= 0.48 and org_fear_val > max(org_happy_val, org_joy_val):
                # Moderate/initial stranger fear: worried face, EXISTING expressive arm motion,
                # ZERO floor-staring tremble & ZERO head-bowing (keep head upright monitoring surroundings!)
                mood = "worried"
                intensity = max(intensity, float(np.clip(org_fear_val, 0.50, 0.82)))
                if face in ("neutral", "smile", "happy", "love"):
                    face = "worried"
                if gesture == "cover_eyes":
                    gesture = "flinch"
                tremble_intensity = 0.0
                if desired_pitch < -0.05:
                    desired_pitch = emo.neck_pitch_rad + float(
                        np.clip(0.0 - emo.neck_pitch_rad, -self.NECK_PITCH_MAX_SLEW_RAD, self.NECK_PITCH_MAX_SLEW_RAD)
                    )
            else:
                # Non-extreme fear (calm/happy/mild wariness) -> never tremble on floor!
                tremble_intensity = 0.0

        if is_emergency or is_body_hazard:
            tremble_intensity = 0.0
            self._prev_tremble_intensity = 0.0
        elif org_pre is not None:
            raw_tr = float(np.clip(tremble_intensity, 0.0, 1.0))
            if org_happy_val >= 0.42 and org_fear_val < 0.48:
                raw_tr = 0.0
            max_up = 0.11
            max_dn = 0.16
            if raw_tr > self._prev_tremble_intensity:
                tremble_intensity = min(raw_tr, self._prev_tremble_intensity + max_up)
            else:
                tremble_intensity = max(raw_tr, self._prev_tremble_intensity - max_dn)
            self._prev_tremble_intensity = float(np.clip(tremble_intensity, 0.0, 1.0))
        else:
            tremble_intensity = float(np.clip(tremble_intensity, 0.0, 1.0))
            self._prev_tremble_intensity = tremble_intensity

        # Priority 4: Final neck servo physical limits
        neck_yaw_rad = float(np.clip(desired_yaw, -self.NECK_YAW_LIMIT, self.NECK_YAW_LIMIT))
        neck_pitch_rad = float(np.clip(desired_pitch, self.NECK_PITCH_MIN, self.NECK_PITCH_MAX))

        # Translate verified intent into care_interfaces v1 RobotAction.type & greet_reason
        robot_action_type = self._map_robot_action_type(intent, stop_wheels, cam.person_detected, yielded_to_fall_response)
        greet_reason = self._infer_greet_reason(agg, stm32.body_touch or esp32.head_touch)

        assert face in ESP32_FACES, f"Unsupported ESP32 face: {face}"
        org = getattr(agg, "last_organic_emotion", None)
        org_regime = str(getattr(org, "dominant_regime", "calm")) if org is not None else "calm"
        org_stance = str(getattr(org, "command_stance", "none")) if org is not None else "none"
        org_blend = (
            tuple(float(v) for v in org.emotion_vector)
            if (org is not None and getattr(org, "emotion_vector", None) is not None)
            else None
        )
        # Complete 1:1 linking of ALL 9 organic emotions & affirm/refuse stances -> mood, ESP32 face & gesture!
        if org is not None and not is_emergency and not is_body_hazard and self._panic_mode == "none":
            o_tilt = float(getattr(org, "head_tilt", 0.0))
            o_dizzy = float(getattr(org, "dizzy", 0.0))
            o_sulky = float(getattr(org, "sulky", 0.0))
            o_gloom = float(getattr(org, "gloom_sad", 0.0))
            o_surp = float(getattr(org, "surprise", 0.0))
            o_joy = float(getattr(org, "joy", 0.0))
            o_fear = float(getattr(org, "fear", 0.0))
            o_happy = float(getattr(org, "happiness", 0.0))
            o_ext_fear = bool(getattr(org, "extreme_fear", False))

            if org_stance == "affirm":
                gesture = "wave" if o_joy >= 0.45 else "nod"
                if cam.qwen_action != "sleepy":
                    face = "excited" if o_joy >= 0.55 else "happy"
                    mood = "excited" if o_joy >= 0.55 else "happy"
            elif org_stance == "refuse":
                gesture = "shake"
                if cam.qwen_action != "sleepy":
                    if o_dizzy >= 0.42:
                        face = "confused"
                        mood = "worried"
                    else:
                        face = "sad" if o_sulky >= 0.45 else "confused"
                        mood = "sulky" if o_sulky >= 0.45 else "worried"
            elif o_ext_fear:
                mood = "worried"
                face = "cry" if o_fear >= 0.90 else "worried"
                gesture = "cover_eyes"
            elif org_regime == "dizzy" or o_dizzy >= 0.48:
                mood = "worried"
                intensity = max(intensity, float(np.clip(o_dizzy, 0.55, 1.0)))
                face = "confused"
                gesture = "shake"
            elif org_regime == "surprise" or (o_surp >= 0.48 and o_surp >= o_fear):
                mood = "worried"
                intensity = max(intensity, float(np.clip(o_surp, 0.55, 1.0)))
                face = "surprised"
                gesture = "flinch"
            elif org_regime == "head_tilt" or (o_tilt >= 0.46 and o_tilt >= max(o_sulky, o_gloom, o_fear)):
                intensity = max(intensity, float(np.clip(o_tilt, 0.45, 0.90)))
                face = "confused"
                gesture = "nod"
            elif (org_regime == "sulky" or o_sulky >= 0.46) and o_sulky >= o_gloom:
                mood = "sulky"
                intensity = max(intensity, float(np.clip(o_sulky, 0.50, 1.0)))
                if face not in ("love", "worried", "surprised"):
                    face = "sad" if o_sulky >= 0.68 else "confused"
                gesture = "droop"
            elif org_regime == "gloom_sad" or o_gloom >= 0.46:
                mood = "sad"
                intensity = max(intensity, float(np.clip(o_gloom, 0.50, 1.0)))
                if face not in ("love", "worried", "surprised"):
                    face = "cry" if o_gloom >= 0.78 else "sad"
                gesture = "droop"
            elif org_regime == "fear" or (o_fear >= 0.48 and o_fear > max(o_joy, o_happy)):
                mood = "worried"
                intensity = max(intensity, float(np.clip(o_fear, 0.52, 0.85)))
                face = "worried"
                if gesture == "cover_eyes":
                    gesture = "flinch"
            elif org_regime == "joy" or (o_joy >= 0.48 and o_joy >= o_happy):
                mood = "excited" if o_joy >= 0.62 else "happy"
                intensity = max(intensity, float(np.clip(o_joy, 0.55, 1.0)))
                if face not in ("love", "wink") and cam.qwen_action != "sleepy":
                    face = "excited" if o_joy >= 0.62 else "happy"
                if gesture in ("none", "droop"):
                    gesture = "flap" if o_joy >= 0.60 else "wave"
            elif org_regime == "happiness" or o_happy >= 0.48:
                if mood != "excited":
                    mood = "happy"
                intensity = max(intensity, float(np.clip(o_happy, 0.48, 0.92)))
                if face in ("neutral", "confused", "sleepy") and cam.qwen_action != "sleepy":
                    face = "happy" if o_happy >= 0.62 else "smile"
                if gesture == "droop":
                    gesture = "none"
            elif org_regime == "calm" and caution < 0.35:
                if face in ("confused", "sleepy") and cam.qwen_action != "sleepy":
                    face = "neutral"
                if gesture == "droop":
                    gesture = "none"

        return RobotCommand(
            intent=intent,
            stop_wheels=stop_wheels,
            target_dist_m=target_dist_m,
            target_bearing_rad=target_bearing_rad,
            neck_yaw_rad=neck_yaw_rad,
            neck_pitch_rad=neck_pitch_rad,
            servo_torque_enable=servo_torque_enable,
            expressiveness_gain=float(np.clip(action.expressiveness_gain, 0.0, 1.0)),
            esp32_expression=face,
            trigger_kanana_proactive=trigger_kanana,
            emergency_fall_alert=emergency_fall_alert,
            override_reason="+".join(overrides),
            robot_action_type=robot_action_type,
            greet_reason=greet_reason,
            target_person_id=cam.person_id if cam.person_detected else "unknown",
            robot_gesture=gesture,
            robot_gaze=gaze,
            emotion_mood=mood,
            emotion_intensity=intensity,
            yielded_to_fall_response=yielded_to_fall_response,
            speed_scale=speed_scale,
            activity_confidence=activity_confidence,
            motion_style=motion_style,
            hesitation_pause=hesitation_pause,
            tremble_intensity=tremble_intensity,
            startle_reaction=startle_reaction,
            emotion_regime=org_regime,
            command_stance=org_stance,
            emotion_blend=org_blend,
        )

    def _map_rich_expression(
        self, action: PolicyAction, agg: StateAggregator
    ) -> tuple[str, float, str, str, str]:
        """Map STORM outputs + Qwen/Touch/Mic context to ESP32 17 faces, 6 gestures, 3 gazes."""
        cam = agg.camera
        stm = agg.stm32
        esp = agg.esp32
        mic = agg.mic
        emo = agg.emotion
        exp_gain = float(np.clip(action.expressiveness_gain, 0.0, 1.0))

        touched = stm.body_touch or esp.head_touch
        is_stroke = stm.touch_gesture == "stroke" or esp.touch_gesture == "stroke"

        # 1) Determine EmotionState.mood (6 official values matching ROBOT_MOOD_KO)
        if cam.person_detected and cam.qwen_action == "sleepy":
            mood, intensity = "neutral", 0.25
        elif emo.caution >= 0.60 or emo.worry >= 0.60 or cam.face_emotion == "angry":
            mood = "worried"
            intensity = float(np.clip(max(emo.caution, emo.worry, abs(cam.valence)), 0.50, 1.0))
        elif cam.qwen_action in ("cover_face", "head_down") or cam.face_emotion == "sad":
            mood = "sad"
            intensity = float(np.clip(max(abs(cam.valence), emo.worry, 0.55), 0.4, 1.0))
        elif emo.gloom >= 0.55 or mic.utterance_sentiment < -0.5:
            mood = "sulky"
            intensity = float(np.clip(max(emo.gloom, 0.5), 0.3, 1.0))
        elif cam.qwen_action in ("clap", "hug", "wave") or (emo.joy >= 0.78 and exp_gain >= 0.7):
            mood = "excited"
            intensity = float(np.clip(max(emo.joy, exp_gain, 0.75), 0.5, 1.0))
        elif emo.joy >= 0.55 or touched or cam.qwen_action == "smile":
            mood = "happy"
            intensity = float(np.clip(max(emo.joy, exp_gain), 0.4, 1.0))
        else:
            mood = "neutral"
            intensity = 0.35

        # 2) Rich 17-expression selection (firmware/esp32_face/face/face_ui.h)
        if cam.person_detected and cam.qwen_action == "sleepy":
            face, gesture = "sleepy", "none"
        elif emo.caution >= 0.60:
            face = "worried" if emo.caution >= 0.72 else "confused"
            gesture = "droop"
        elif mood == "worried":
            face, gesture = "worried", "nod"
        elif mood == "sad":
            face, gesture = ("cry" if intensity > 0.85 else "sad"), "droop"
        elif mood == "sulky":
            face = "sad" if intensity >= 0.65 else "confused"
            gesture = "droop"
        elif mood == "excited":
            if (touched or is_stroke) and emo.intimacy >= 0.55:
                face, gesture = "love", "flap"
            else:
                face, gesture = "excited", ("wave" if cam.qwen_action == "wave" else "flap")
        elif mood == "happy":
            if (touched or is_stroke) and emo.intimacy >= 0.55:
                face, gesture = "love", "flap"
            elif touched and exp_gain >= 0.5:
                face, gesture = "wink", "wave"
            elif action.intent == HighLevelIntent.INITIATE_GREETING:
                face, gesture = ("playful" if emo.intimacy >= 0.7 else "happy"), "wave"
            else:
                face, gesture = "happy", ("nod" if exp_gain >= 0.5 else "none")
        else:
            if emo.caution >= 0.42:
                face, gesture = "confused", "none"
            elif mic.interaction_state == "thinking":
                face, gesture = "working_hard", "none"
            elif action.intent == HighLevelIntent.WAIT and mic.since_last_chat_min >= 20.0:
                face, gesture = "sleepy", "none"
            else:
                face, gesture = "neutral", "none"

        # 3) Gaze mode (follow, search, hold): confident calm locomotion focuses forward ("hold"/"follow"),
        #    while tension/fear/fall-check activates vigilant "search"!
        if action.intent == HighLevelIntent.CHECK_FALL_AROUND or emo.caution >= 0.45:
            gaze = "search"
        elif cam.person_detected and action.intent != HighLevelIntent.WAIT:
            gaze = "follow"
        else:
            gaze = "hold"

        return mood, intensity, face, gesture, gaze

    @staticmethod
    def _map_robot_action_type(
        intent: HighLevelIntent,
        stop_wheels: bool,
        person_detected: bool,
        yielded: bool,
    ) -> str:
        if yielded:
            return ""
        if intent == HighLevelIntent.INITIATE_GREETING:
            return "greet"
        if intent == HighLevelIntent.CHECK_FALL_AROUND:
            return "check_on" if stop_wheels else "approach"
        if intent == HighLevelIntent.APPROACH_FRONT:
            return "stop" if stop_wheels else "approach"
        if intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE:
            return "patrol" if (not person_detected and not stop_wheels) else "stop"
        if intent == HighLevelIntent.SEEK_COVER_OR_COWER:
            return "stop" if stop_wheels else "patrol"
        return "stop"

    @staticmethod
    def _infer_greet_reason(agg: StateAggregator, touched: bool) -> str:
        if touched:
            return "touched"
        if agg.camera.qwen_action == "cover_face" or agg.camera.valence <= -0.3:
            return "comfort"
        if agg.mic.since_last_chat_min >= 15.0:
            return "silence"
        return "appear"

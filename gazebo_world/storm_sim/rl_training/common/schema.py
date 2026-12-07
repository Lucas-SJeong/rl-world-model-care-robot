"""Typed hardware/ROS 2 packet schemas aligned with care_interfaces v1 & esp32_face."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

# Official care_interfaces v1, care_perception/people_utils.py, robot_runtime.py & esp32_face vocabularies
QWEN_EMOTIONS = ("happy", "sad", "angry", "surprised", "neutral", "unknown")
QWEN_ACTIONS = ("smile", "cover_face", "hug", "clap", "none", "other")
QWEN_SCENE_ACTIONS = ("wave", "sleepy", "head_down")  # /perception/scene_context
ALL_QWEN_ACTIONS = QWEN_ACTIONS + QWEN_SCENE_ACTIONS  # 9 total actions
TOUCH_GESTURES = ("none", "tap", "stroke", "hold")
BODY_EVENT_KINDS = ("none", "lifted", "put_down", "tilted")
INTERACTION_STATES = ("idle", "listening", "thinking", "speaking")
EMOTION_MOODS = ("neutral", "happy", "excited", "sad", "sulky", "worried")  # Matches ROBOT_MOOD_KO
ROBOT_ACTION_TYPES = ("greet", "check_on", "approach", "patrol", "stop")
ROBOT_GESTURES = ("none", "nod", "shake", "wave", "flap", "droop", "flinch", "cover_eyes", "tremble")
ROBOT_GAZES = ("follow", "search", "hold")
MOTION_STYLES = ("cowering", "startled_flee", "hesitant", "cautious", "calm", "eager", "urgent")
ESP32_FACES = (
    "neutral",
    "happy",
    "worried",
    "sad",
    "surprised",
    "angry",
    "sleepy",
    "wink",
    "love",
    "playful",
    "silly",
    "smirk",
    "cry",
    "working_hard",
    "excited",
    "confused",
    "cool",
)

STATE_DIM = 52  # 49 core/Qwen/Touch/Utterance/Social/Familiarity/Caution + 3 acoustic startle
DEPTH_GRID_SIZE = 64
APPEARANCE_DIM = 8  # Lightweight normalized appearance signature (outfit color/brightness/build/height)
NUM_INTENTS = 6  # WAIT, APPROACH, OBSERVE, GREET, CHECK_FALL, SEEK_COVER_OR_COWER
CONT_ACTION_DIM = 5  # dist_offset, neck_yaw, neck_pitch, expressiveness, motion_speed_scale
TOTAL_ACTION_DIM = NUM_INTENTS + CONT_ACTION_DIM  # 11
NUM_EMOTION_REGIMES = 9  # calm + 8 organic emotions (continuous intersections supported!)
NUM_EXPRESSION_STYLES = 4  # Distinct RL-learned multi-modal style behaviors per emotion/stance
NUM_COMMAND_STANCES = 3  # 0=none, 1=affirm (긍정), 2=refuse (부정)
EMOTION_REGIMES = (
    "calm",
    "head_tilt",
    "dizzy",
    "sulky",
    "gloom_sad",
    "surprise",
    "joy",
    "fear",
    "happiness",
)
COMMAND_STANCES = ("none", "affirm", "refuse")

# Role-based minimum intimacy floors (owner & family never drop below their protective floor)
INTIMACY_FLOOR_OWNER = 0.45
INTIMACY_FLOOR_FAMILY = 0.28
INTIMACY_FLOOR_OTHER = 0.00

# Real Mobi CAD & Notion confirmed hardware specs (origin/feat/cad-assembly + 시스템 구성 확정본)
NECK_HALF_RANGE_RAD = 1.5707963267948966  # +/- 90 deg pan servo cable-safe range
NECK_YAW_LIMIT_RAD = 1.5707963267948966  # +/- 90 deg (STS3215 ID 1)
NECK_PITCH_MIN_RAD = -0.6108652381980153  # -35 deg down CAD clearance (STS3215 ID 2)
NECK_PITCH_MAX_RAD = 0.5235987755982988  # +30 deg up CAD clearance (STS3215 ID 2)
SHOULDER_PITCH_MIN_RAD = -1.0471975511965976  # -60 deg backward swing (STS3215 ID 3/5)
SHOULDER_PITCH_MAX_RAD = 2.0943951023931953  # +120 deg forward/up swing (STS3215 ID 3/5)
SHOULDER_ROLL_MIN_RAD = -0.13962634015954636  # -8 deg inward CAD clearance (STS3215 ID 4/6)
SHOULDER_ROLL_MAX_RAD = 1.7453292519943295  # +100 deg outward abduction/flap (STS3215 ID 4/6)

MOBI_TOTAL_HEIGHT_M = 0.454  # 453.6 mm top of 06_head_frame
MOBI_TOTAL_MASS_KG = 4.70  # 1.80 kg Waffle Pi base + 2.90 kg 4-tier upper body
MOBI_COG_X_M = -0.068  # Global CoG x (front tip 21.7 deg, rear 32.4 deg, side 35.8 deg)
MOBI_COG_Z_M = 0.171  # Global CoG height above floor
MOBI_D435_Z_M = 0.436  # RealSense D435 optical axis height above floor (above 4.3" LCD)
MOBI_D435_MIN_DEPTH_M = 0.28  # Intel RealSense D435 minimum stereo depth range
MOBI_MAX_LIN_VEL_MPS = 0.26  # TurtleBot3 Waffle Pi XM430-W210 max linear velocity
MOBI_MAX_LIN_ACCEL_MPS2 = 0.55  # Anti-tipping linear accel/decel cap (< 2.5 m/s^2 Notion spec)
# Asymmetric Waffle Pi footprint polygon (front +0.08, rear -0.21, left/right +/-0.16 m)
MOBI_FOOTPRINT_POLYGON = ((0.08, 0.16), (0.08, -0.16), (-0.21, -0.16), (-0.21, 0.16))
# 4 first-tier brass standoff angular shadow bands from LDS-02 (18.7 deg CAD + 0.8 deg safety margin)
MOBI_LIDAR_PILLAR_SHADOW_BANDS_DEG = (
    (52.7, 59.5),
    (-59.5, -52.7),
    (135.9, 141.7),
    (-141.7, -135.9),
)


class HighLevelIntent(IntEnum):
    """Discrete high-level care & self-preservation behaviors output by STORM / PPO."""

    WAIT = 0
    APPROACH_FRONT = 1
    KEEP_DISTANCE_OBSERVE = 2
    INITIATE_GREETING = 3
    CHECK_FALL_AROUND = 4
    SEEK_COVER_OR_COWER = 5


@dataclass
class CameraPerceptionPacket:
    """D435 + Qwen3-VL + YOLO11n-pose + YuNet/SFace + HSEmotion (/perception/people, /fall)."""

    stamp: float = 0.0
    person_detected: bool = False
    num_people: int = 0
    person_id: str = "unknown"
    rel_dist_m: float = 5.0
    bearing_rad: float = 0.0
    position_xyz: tuple[float, float, float] | None = None
    frame_id: str = "camera_color_optical_frame"
    face_match_conf: float = 0.0
    face_emotion: str = "unknown"
    qwen_action: str = "none"
    valence: float = 0.0
    arousal: float = 0.0
    fall_prob: float = 0.0
    fall_level: str = ""  # "", "suspect", "confirmed"
    torso_angle_deg: float = 0.0
    fall_hold_sec: float = 0.0
    emergency_suspected: bool = False  # Acoustic thud / distress cry / WM belief emergency cue
    appearance_sig: tuple[float, ...] | None = None  # Optional 8D normalized outfit/build Re-ID signature
    identity_source: str = "unverified"  # "unverified" | "appearance_inferred" | "wm_inferred" | "face_verified"
    identity_mismatch: bool = False  # True when appearance assumption clashed with actual verified face!
    mismatched_from_pid: str = ""
    depth_grid: np.ndarray = field(
        default_factory=lambda: np.ones((1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
    )


@dataclass
class Stm32BodyPacket:
    """Nucleo-F411RE (MPR121 body touch + MPU-6050 BodyEvent)."""

    stamp: float = 0.0
    body_touch: bool = False
    touch_gesture: str = "none"  # none, tap, stroke, hold
    body_event_kind: str = "none"  # none, lifted, put_down, tilted
    tilt_deg: float = 0.0
    is_lifted: bool = False


@dataclass
class Esp32FacePacket:
    """ESP32-S3 capacitive head touch (/hardware/touch part='head')."""

    stamp: float = 0.0
    head_touch: bool = False
    touch_gesture: str = "none"  # none, tap, stroke, hold


@dataclass
class RpiBasePacket:
    """TurtleBot3 Waffle Pi Raspberry Pi (/odom + LiDAR /scan + /navigation/result)."""

    stamp: float = 0.0
    lin_vel_mps: float = 0.0
    ang_vel_rps: float = 0.0
    min_lidar_dist_m: float = 5.0
    lidar_left_m: float = 5.0
    lidar_front_m: float = 5.0
    lidar_right_m: float = 5.0
    nav_state: int = 0  # 0=idle, 1=moving, 2=succeeded, 3=failed/canceled


@dataclass
class MicInteractionPacket:
    """Whisper + Kanana + Typecast (/interaction/state, /interaction/heard & mic RMS startle)."""

    stamp: float = 0.0
    interaction_state: str = "idle"  # idle, listening, thinking, speaking
    is_speaking: bool = False
    is_listening: bool = False
    since_last_chat_min: float = 60.0
    last_utterance_text: str = ""
    utterance_sentiment: float = 0.0  # -1.0 refusal/negative, 0.0 neutral, +1.0 call/positive
    utterance_stamp: float = -100.0
    ambient_noise_level: float = 0.0  # 0.0 quiet room .. 1.0 very loud bang/clap/shout
    sudden_loud_sound: bool = False
    sound_bearing_rad: float = 0.0  # direction of sudden loud sound relative to robot yaw
    loud_sound_stamp: float = -100.0
    name_call_active: bool = False  # True when robot's name ("모비야") was called with DOA bearing
    name_call_bearing_rad: float = 0.0  # ReSpeaker XVF3800 DOA bearing of caller relative to robot yaw
    name_call_stamp: float = -100.0
    caller_hint_id: str = "unknown"  # Optional speaker-ID hint if audio pipeline provides one


@dataclass
class EmotionInternalState:
    """Internal emotion, familiarity, world-model surprise & caution maintained by care_emotion."""

    stamp: float = 0.0
    joy: float = 0.5
    gloom: float = 0.1
    worry: float = 0.1
    intimacy: float = 0.5
    caution: float = 0.0  # 0=relaxed, 1=high fear/wariness (stranger or unfamiliar environment)
    env_familiarity: float = 1.0  # 0=brand-new room/area, 1=well-known living room
    wm_surprise: float = 0.0  # 0=expected observation, 1=high STORM prior/posterior KL surprise
    person_familiarity: float = 0.5  # 0=stranger, 1=familiar family/elder
    neck_yaw_rad: float = 0.0
    neck_pitch_rad: float = 0.0


@dataclass
class PolicyAction:
    """Decoded hybrid policy output before SafetyShield filtering."""

    intent: HighLevelIntent = HighLevelIntent.WAIT
    target_dist_offset_m: float = 0.0
    neck_yaw_delta_rad: float = 0.0
    neck_pitch_delta_rad: float = 0.0
    expressiveness_gain: float = 0.5
    motion_speed_scale: float = 0.7  # [0.25=hesitant/slow .. 1.0=eager/fast]


@dataclass
class RobotCommand:
    """Verified command aligned with care_interfaces v1 (RobotAction, Expression, EmotionState)."""

    intent: HighLevelIntent
    stop_wheels: bool
    target_dist_m: float
    target_bearing_rad: float
    neck_yaw_rad: float
    neck_pitch_rad: float
    servo_torque_enable: bool
    expressiveness_gain: float
    esp32_expression: str  # lowercase official face_ui.h name (17 expressions)
    trigger_kanana_proactive: bool
    emergency_fall_alert: bool
    override_reason: str = ""
    # Native care_interfaces v1 outputs
    robot_action_type: str = "stop"  # greet, check_on, approach, patrol, stop, or ""
    greet_reason: str = "appear"  # appear, comfort, touched, silence
    target_person_id: str = "unknown"
    robot_gesture: str = "none"  # none, nod, shake, wave, flap, droop
    robot_gaze: str = "hold"  # follow, search, hold
    emotion_mood: str = "neutral"  # neutral, happy, excited, sad, sulky, worried
    emotion_intensity: float = 0.5
    yielded_to_fall_response: bool = False
    # Emotion-modulated locomotion & startle/cowering expression (Nav2 / 6-DOF servos / TD-MPC2)
    speed_scale: float = 0.7
    activity_confidence: float = 0.7  # [0.0..1.0] rises in previously visited spaces (env_familiarity)
    motion_style: str = "calm"  # cowering, startled_flee, hesitant, cautious, calm, eager, urgent
    hesitation_pause: bool = False
    tremble_intensity: float = 0.0  # 0.0 calm .. 1.0 visible fearful trembling
    startle_reaction: str = "none"  # none, curious_orient, wary_check, startled_seek_cover, cower_cover_eyes
    # Style-conditioned multi-modal expressive 6-DOF motion fields (TD-MPC2 expressive actor)
    emotion_regime: str = "calm"
    expression_style_id: int = 0
    command_stance: str = "none"  # "none" | "affirm" | "refuse"
    emotion_blend: tuple[float, ...] | None = None  # Continuous 8D/9D intersecting emotion intensities
    arm_pose_rad: tuple[float, float, float, float] | None = None
    body_sway_rps: float = 0.0


def decode_raw_action(vec: np.ndarray) -> PolicyAction:
    """Convert an 11-dim normalized policy vector [-1, 1]^11 into a structured PolicyAction."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != TOTAL_ACTION_DIM:
        raise ValueError(f"Expected action vector of length {TOTAL_ACTION_DIM}, got {arr.shape[0]}")

    intent_idx = int(np.argmax(arr[:NUM_INTENTS]))
    cont = np.clip(arr[NUM_INTENTS:], -1.0, 1.0)
    return PolicyAction(
        intent=HighLevelIntent(intent_idx),
        target_dist_offset_m=float(cont[0] * 0.6),
        neck_yaw_delta_rad=float(cont[1] * 0.28),
        neck_pitch_delta_rad=float(cont[2] * 0.16),
        expressiveness_gain=float((cont[3] + 1.0) * 0.5),
        motion_speed_scale=float(0.25 + 0.375 * (cont[4] + 1.0)),
    )


def compute_penguin_arm_pose(
    gesture: str,
    expressiveness: float,
    tremble_intensity: float,
    sim_time: float,
    lin_vel: float = 0.0,
) -> tuple[float, float, float, float]:
    """Map high-level gesture & expressiveness to Mobi's 4-DOF penguin arm STS3215 targets.

    Returns (left_pitch, left_roll, right_pitch, right_roll) in radians, clamped to exact CAD limits:
      - pitch: [-60, +120] deg (+forward/up, -backward)
      - roll:  [-8, +100] deg (+outward flap, -inward tuck)
    """
    exp = float(np.clip(expressiveness, 0.0, 1.0))
    tr = float(np.clip(tremble_intensity, 0.0, 1.0))
    shiver = (0.09 * tr * float(np.sin(sim_time * 24.0))) if tr >= 0.20 else 0.0
    walk_swing = float(np.clip(lin_vel / max(1e-3, MOBI_MAX_LIN_VEL_MPS), -1.0, 1.0)) * 0.22 * float(
        np.sin(sim_time * 6.0)
    )

    if gesture == "cover_eyes":
        # Protective penguin huddle: swing both arms forward/up, tuck inward within -8 deg CAD clearance
        lp = 1.88 + shiver
        rp = 1.88 - shiver
        lr = -0.13
        rr = -0.13
    elif gesture == "wave":
        # Friendly greeting wave with right penguin arm raised high + welcoming left lift
        lp = 0.34 + 0.18 * exp + 0.16 * float(np.sin(sim_time * 5.0))
        lr = 0.36 + 0.14 * exp
        rp = 1.65 + 0.28 * exp
        rr = 0.68 + (0.48 + 0.24 * exp) * float(np.sin(sim_time * 9.5))
    elif gesture == "flap":
        # Joyful / affectionate wide symmetric penguin arm flapping
        flap_ang = 0.72 + (0.58 + 0.28 * exp) * (0.5 + 0.5 * float(np.sin(sim_time * 11.0)))
        lp = 0.65 + 0.32 * exp + 0.20 * float(np.sin(sim_time * 11.0))
        rp = 0.65 + 0.32 * exp + 0.20 * float(np.sin(sim_time * 11.0))
        lr = flap_ang
        rr = flap_ang
    elif gesture == "flinch":
        # Startled sudden wide outward/upward flinch
        lp = 0.82 + shiver
        rp = 0.82 - shiver
        lr = 1.18
        rr = 1.18
    elif gesture == "nod":
        # Affirming friendly light arm lift synchronized with head nod
        lift = 0.35 + 0.28 * exp + 0.22 * float(np.sin(sim_time * 6.5))
        lp = lift
        rp = lift
        lr = 0.38 + 0.22 * float(np.cos(sim_time * 6.5))
        rr = 0.38 + 0.22 * float(np.cos(sim_time * 6.5))
    elif gesture == "shake":
        # Refusal / disagreement: both arms folded firmly back and tucked close
        lp = -0.78
        rp = -0.78
        lr = -0.08
        rr = -0.08
    elif gesture == "droop":
        # Wary / sad / sulky: arms pulled sharply back and hanging low
        lp = -0.52 + shiver
        rp = -0.52 - shiver
        lr = -0.06
        rr = -0.06
    elif gesture == "tremble":
        lp = 0.40 + shiver * 1.6
        rp = 0.40 - shiver * 1.6
        lr = 0.14 + abs(shiver)
        rr = 0.14 + abs(shiver)
    else:
        # Calm / natural lively penguin sway with visible arm motion
        lp = 0.22 * exp + 0.14 * float(np.sin(sim_time * 3.2)) + walk_swing * 1.4 + shiver
        rp = 0.22 * exp - 0.14 * float(np.sin(sim_time * 3.2)) - walk_swing * 1.4 - shiver
        lr = 0.26 + 0.22 * exp + 0.10 * float(np.cos(sim_time * 3.2))
        rr = 0.26 + 0.22 * exp + 0.10 * float(np.cos(sim_time * 3.2))

    return (
        float(np.clip(lp, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)),
        float(np.clip(lr, SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)),
        float(np.clip(rp, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)),
        float(np.clip(rr, SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)),
    )


def classify_social_feedback(text: str) -> tuple[float, str]:
    """Classify Korean utterance into (sentiment in [-1, 1], interaction_kind).

    Distinguishes:
      - 'verbal_abuse': insults, profanity, hostile dismissal -> negative relationship feedback
      - 'mild_refusal': polite rest/quiet requests -> mild negative sentiment, no abuse penalty
      - 'warm_talk': affectionate/intimate praise or gratitude -> improves relationship intimacy
      - 'plain_chat': casual greeting/small-talk -> familiarity only, negligible intimacy gain
    """
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return 0.0, "none"
    abusive_kw = (
        "바보",
        "멍청",
        "꺼져",
        "닥쳐",
        "쓸모없",
        "짜증",
        "시끄러",
        "미친",
        "죽어",
        "개새",
        "씨발",
        "병신",
        "저리 가",
        "저리가",
        "고철",
        "망가져",
        "최악",
    )
    mild_refusal_kw = ("그만", "싫어", "됐어", "쉴게", "조용히", "가만히", "괜찮으니", "피곤", "저리")
    warm_kw = ("사랑", "고마워", "고맙", "좋아", "반가워", "재밌", "예쁘", "예뻐", "잘했", "착하", "최고", "기특", "이리와", "모비")
    plain_kw = ("안녕", "날씨", "밥", "뭐해", "시간", "몇시", "오늘")
    if any(k in cleaned for k in abusive_kw):
        return -1.0, "verbal_abuse"
    if any(k in cleaned for k in mild_refusal_kw):
        return -0.6, "mild_refusal"
    if any(k in cleaned for k in warm_kw):
        return 1.0, "warm_talk"
    if any(k in cleaned for k in plain_kw):
        return 0.15, "plain_chat"
    return 0.0, "plain_chat"


def is_name_call(text: str) -> bool:
    """Detect whether an utterance explicitly calls Mobi by name or beckons Mobi over."""
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return False
    call_kw = ("모비야", "모비", "이리와", "이리 와", "여기 와", "여기와", "mobi")
    return any(k in cleaned for k in call_kw)


def infer_person_role(person_id: str, explicit_role: str | None = None) -> str:
    """Infer relationship role ('owner' | 'family' | 'visitor' | 'stranger') for intimacy floor rules."""
    if explicit_role in ("owner", "family", "visitor", "stranger"):
        return explicit_role
    pid = (person_id or "").strip().lower()
    if pid in ("elder_01", "owner", "owner_01", "master"):
        return "owner"
    if pid.startswith("family") or pid in ("mom", "dad", "son", "daughter", "spouse"):
        return "family"
    if not pid or pid == "unknown" or pid.startswith("stranger"):
        return "stranger"
    return "visitor"


def get_intimacy_floor(role: str) -> float:
    """Return protected minimum intimacy floor: owner > family > other (0.0)."""
    if role == "owner":
        return INTIMACY_FLOOR_OWNER
    if role == "family":
        return INTIMACY_FLOOR_FAMILY
    return INTIMACY_FLOOR_OTHER


def analyze_command_utterance(text: str) -> dict[str, Any]:
    """Analyze a Korean/English utterance for command requests, clarity, and multi-condition overload.

    Returns dict:
      - is_call: bool ("모비야" name call)
      - is_command: bool (explicit actionable request like "따라와", "앉아", "노래해", "가져와")
      - condition_count: int (estimated number of simultaneous/chained requirements; >=3 -> dizzy overload!)
      - unclear: bool (gibberish / ambiguous / uninterpretable meaning -> head_tilt)
      - is_unsafe_request: bool (harmful / impossible demand -> organic refuse)
    """
    raw = (text or "").strip()
    cleaned = raw.lower()
    if not cleaned:
        return {"is_call": False, "is_command": False, "condition_count": 0, "unclear": False, "is_unsafe_request": False}

    called = is_name_call(cleaned)
    cmd_kw = (
        "따라와",
        "따라 와",
        "이리와",
        "이리 와",
        "가자",
        "찾아",
        "보여줘",
        "춤춰",
        "노래",
        "앉아",
        "돌아",
        "기다려",
        "멈춰",
        "가져와",
        "불 켜",
        "불 꺼",
        "해줘",
        "해 줘",
        "부탁",
        "follow",
        "come",
        "stop",
    )
    unsafe_kw = ("부딪혀", "떨어져", "뛰어내려", "때려", "망가뜨려", "불 질러", "위험하게")
    # Count chained connectors / multiple distinct verbs/clauses for cognitive overload detection
    clause_seps = ("그리고", "하고", "면서", "다음에", "동시에", "또", ",", "and", "then")
    sep_hits = sum(cleaned.count(s) for s in clause_seps)
    cmd_hits = sum(1 for k in cmd_kw if k in cleaned)
    condition_count = max(cmd_hits, (1 + sep_hits) if (cmd_hits > 0 and sep_hits > 0) else 0)
    if len(cleaned) >= 48 and sep_hits >= 2:
        condition_count = max(condition_count, 3)

    is_cmd = cmd_hits > 0
    is_unsafe = any(k in cleaned for k in unsafe_kw)

    # Detect uninterpretable / garbled / cryptic utterances (exclude normal known greetings/abuse/warm/commands)
    sentiment, kind = classify_social_feedback(cleaned)
    known_meaning = called or is_cmd or is_unsafe or kind in ("verbal_abuse", "mild_refusal", "warm_talk") or sentiment != 0.0
    unclear_kw = ("??", "어...", "음...", "뭐였지", "어쩌고", "저쩌고", "블라", "asdf", "ㅁㄴㅇㄹ", "흐음")
    unclear = (not known_meaning) and (
        any(k in cleaned for k in unclear_kw) or len(cleaned) <= 2 or (kind == "plain_chat" and "?" in cleaned and len(cleaned) > 12)
    )
    return {
        "is_call": called,
        "is_command": is_cmd,
        "condition_count": int(condition_count),
        "unclear": bool(unclear),
        "is_unsafe_request": bool(is_unsafe),
    }


def default_appearance_signature(person_id: str, variant: int = 0) -> tuple[float, ...]:
    """Deterministic unit-norm 8D appearance signature (outfit color/brightness/build/height).

    Used in simulation and as a reference representation compatible with real-robot Re-ID embeddings.
    """
    presets: dict[str, tuple[float, ...]] = {
        "elder_01": (0.58, 0.42, 0.24, 0.35, 0.30, 0.28, 0.25, 0.27),
        "family_01": (0.22, 0.56, 0.46, 0.31, 0.36, 0.24, 0.31, 0.22),
        "visitor_01": (0.20, 0.24, 0.62, 0.45, 0.25, 0.36, 0.22, 0.28),
        "stranger_a": (0.14, 0.22, 0.18, 0.64, 0.48, 0.32, 0.28, 0.29),
        "stranger_b": (0.64, 0.16, 0.18, 0.19, 0.42, 0.45, 0.26, 0.22),
        "stranger_c": (0.18, 0.62, 0.20, 0.22, 0.20, 0.46, 0.44, 0.25),
    }
    base = presets.get(person_id)
    if base is None:
        # Deterministic hash-derived appearance vector for any arbitrary person_id
        h = sum((i + 1) * ord(ch) for i, ch in enumerate(f"{person_id}:{variant}"))
        rng = np.random.default_rng(h % (2**31 - 1))
        vec = rng.uniform(0.1, 0.9, size=(APPEARANCE_DIM,)).astype(np.float32)
    else:
        vec = np.asarray(base, dtype=np.float32)
        if variant != 0:
            rng = np.random.default_rng((abs(variant) * 9973 + 17) % (2**31 - 1))
            vec = np.clip(vec + rng.normal(0.0, 0.04, size=(APPEARANCE_DIM,)).astype(np.float32), 0.02, 1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return tuple(float(v) for v in vec)


def make_lookalike_appearance(reference_sig: tuple[float, ...], noise_scale: float = 0.045, seed: int = 7) -> tuple[float, ...]:
    """Create a near-identical outfit/build appearance signature (cos_sim ~ 0.96..0.99) for lookalike tests."""
    ref = np.asarray(reference_sig, dtype=np.float32)
    rng = np.random.default_rng(seed)
    vec = np.clip(ref + rng.normal(0.0, noise_scale, size=ref.shape).astype(np.float32), 0.01, 1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return tuple(float(v) for v in vec)


def appearance_cosine_similarity(
    sig_a: tuple[float, ...] | np.ndarray | None,
    sig_b: tuple[float, ...] | np.ndarray | None,
) -> float:
    """Cosine similarity in [-1, 1] between two appearance signatures (returns 0.0 if missing/mismatched)."""
    if sig_a is None or sig_b is None:
        return 0.0
    a = np.asarray(sig_a, dtype=np.float32).reshape(-1)
    b = np.asarray(sig_b, dtype=np.float32).reshape(-1)
    if a.size == 0 or a.size != b.size:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def classify_utterance_sentiment(text: str) -> float:
    """Lightweight Korean sentiment/intent tagger for /interaction/heard (Utterance.msg)."""
    sentiment, _kind = classify_social_feedback(text)
    return sentiment


def camera_optical_to_polar(x_right: float, y_down: float, z_forward: float) -> tuple[float, float]:
    """Convert RealSense optical frame (x right, y down, z forward) to (dist_m, bearing_rad)."""
    if not (np.isfinite(x_right) and np.isfinite(z_forward)) or z_forward <= 0.01:
        return 5.0, 0.0
    dist_m = float(np.hypot(x_right, z_forward))
    # Robot ROS frame: +left is positive yaw, optical +x is right -> negate x
    bearing_rad = float(np.arctan2(-x_right, z_forward))
    return dist_m, bearing_rad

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
NUM_INTENTS = 6  # WAIT, APPROACH, OBSERVE, GREET, CHECK_FALL, SEEK_COVER_OR_COWER
CONT_ACTION_DIM = 5  # dist_offset, neck_yaw, neck_pitch, expressiveness, motion_speed_scale
TOTAL_ACTION_DIM = NUM_INTENTS + CONT_ACTION_DIM  # 11
NECK_HALF_RANGE_RAD = 1.5707963267948966  # +/- 90 deg (full 180-deg pan & tilt servo range)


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
        neck_pitch_delta_rad=float(cont[2] * 0.28),
        expressiveness_gain=float((cont[3] + 1.0) * 0.5),
        motion_speed_scale=float(0.25 + 0.375 * (cont[4] + 1.0)),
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

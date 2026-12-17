"""ROS 2 Jazzy Policy Node speaking native care_interfaces v1 (Qwen/Kanana/Nav2/MCU).

Follows docs/architecture.md section 4 (토픽 약속 v1):
  - Subscriptions:
      /perception/people   (PersonArray, default QoS)
      /perception/fall     (FallEvent, default QoS — VOLATILE to match realsense_fall.py)
      /hardware/touch      (Touch, default QoS)
      /hardware/body       (BodyEvent, default QoS)
      /navigation/result   (NavigationResult, default QoS)
      /interaction/state   (InteractionState, transient_local)
      /interaction/heard   (Utterance, default QoS)
  - Publications (only when shadow_mode=False and not yielded to fall_response.py):
      /emotion/state       (EmotionState, on change + 1 Hz, default QoS)
      /robot/expression    (Expression, on change, transient_local)
      /emotion/action      (RobotAction, on action change, default QoS)

Can be imported on Windows without rclpy / care_interfaces installed to test
`PolicyRuntimeAdapter` cleanly.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from rl_training.common.affective_model import PersonCue, ProbabilisticAffectiveEngine
from rl_training.common.organic_emotions import OrganicEmotionEngine
from rl_training.common.safety_shield import SafetyShield
from rl_training.common.schema import (
    DEPTH_GRID_SIZE,
    QWEN_SCENE_ACTIONS,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    MicInteractionPacket,
    RobotCommand,
    RpiBasePacket,
    Stm32BodyPacket,
    analyze_command_utterance,
    camera_optical_to_polar,
    classify_social_feedback,
    classify_utterance_sentiment,
    decode_raw_action,
    is_name_call,
    parse_gemma_scene_context,
)
from rl_training.common.state_aggregator import StateAggregator

try:  # Guard ROS 2 & care_interfaces imports so Windows unit tests run cleanly
    import rclpy
    from care_interfaces.msg import (
        BodyEvent,
        EmotionState,
        Expression,
        FallEvent,
        InteractionState,
        NavigationResult,
        Person,
        PersonArray,
        RobotAction,
        Touch,
        Utterance,
    )
    from geometry_msgs.msg import PointStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String

    try:
        from nav2_msgs.msg import SpeedLimit

        HAS_NAV2_SPEED_LIMIT = True
    except ImportError:
        SpeedLimit = None  # type: ignore[assignment]
        HAS_NAV2_SPEED_LIMIT = False

    HAS_ROS2 = True
except ImportError:  # pragma: no cover - Windows host without rclpy
    HAS_ROS2 = False
    HAS_NAV2_SPEED_LIMIT = False
    Odometry = None  # type: ignore[assignment]
    SpeedLimit = None  # type: ignore[assignment]
    Node = object  # type: ignore[misc, assignment]


class PolicyRuntimeAdapter:
    """Framework-agnostic 10 Hz inference + Shadow Mode + RLPD transition logger."""

    def __init__(
        self,
        onnx_path: Path,
        shadow_mode: bool = True,
        delegate_confirmed_fall: bool = True,
        log_dir: Path | None = None,
        providers: list[str] | None = None,
    ) -> None:
        self.aggregator = StateAggregator()
        self.shield = SafetyShield(delegate_confirmed_fall=delegate_confirmed_fall)
        self.affective = ProbabilisticAffectiveEngine()
        self.organic_emotions = OrganicEmotionEngine()
        self._latest_people_cues: list[PersonCue] = []
        self._latest_people_ids: list[str] = []
        self._last_aff_sec: float | None = None
        self._last_person_dist: dict[str, tuple[float, float]] = {}  # pid -> (dist_m, stamp)
        self._tentative_identity: tuple[str, float, float, float] | None = None  # (pid, x, y, stamp)
        self._last_mismatch_stamp: float = -100.0
        self._last_mismatch_from: str = ""
        self._latest_doa_bearing: tuple[float, float] | None = None  # (bearing_rad, stamp)
        self.shadow_mode = shadow_mode
        self.log_dir = log_dir

        avail = ort.get_available_providers()
        chosen = providers or (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(onnx_path.as_posix(), providers=chosen)
        self.input_names = {inp.name: inp.shape for inp in self.session.get_inputs()}
        state_shape = self.input_names.get("state")
        self.expected_state_dim = (
            int(state_shape[1]) if (state_shape and len(state_shape) >= 2 and isinstance(state_shape[1], int)) else None
        )
        hist_shape = self.input_names["token_history"]
        self.context_len = int(hist_shape[1])
        self.d_model = int(hist_shape[2])
        self.use_depth_cnn = "depth_grid" in self.input_names
        self.has_prior_input = "prev_prior_logits" in self.input_names
        if self.has_prior_input:
            p_shape = self.input_names["prev_prior_logits"]
            self.prev_prior_logits = np.zeros((1, int(p_shape[1]), int(p_shape[2])), dtype=np.float32)
        else:
            self.prev_prior_logits = np.zeros((1, 16, 16), dtype=np.float32)

        self.prev_action = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        self.token_history = np.zeros((1, self.context_len, self.d_model), dtype=np.float32)
        self._tick_count: int = 0
        self._last_odom_sec: float | None = None

        self._prev_obs: np.ndarray | None = None
        self._prev_raw_action: np.ndarray | None = None
        self._prev_cmd: RobotCommand | None = None
        self._last_chat_time_sec: float = -3600.0
        self._scene_context: tuple[float, str, str] | None = None  # (stamp, person_id, action)
        self._transitions: dict[str, list[np.ndarray | float]] = {
            "obs": [],
            "action": [],
            "reward_proxy": [],
            "next_obs": [],
        }

    def ingest_person_array(
        self,
        now_sec: float,
        frame_id: str,
        people: list[dict[str, Any]],
    ) -> None:
        """Convert care_interfaces/PersonArray fields into CameraPerceptionPacket."""
        prev = self.aggregator.camera
        if not people:
            self._latest_people_cues = []
            self._latest_people_ids = []
            self.aggregator.update_camera(
                CameraPerceptionPacket(
                    stamp=now_sec,
                    person_detected=False,
                    num_people=0,
                    person_id="unknown",
                    frame_id=frame_id or prev.frame_id,
                    fall_prob=prev.fall_prob,
                    fall_level=prev.fall_level,
                    fall_hold_sec=prev.fall_hold_sec,
                    depth_grid=prev.depth_grid,
                )
            )
            return

        # Select closest person (or highest confidence if depth unavailable)
        def _rank(p: dict[str, Any]) -> tuple[float, float]:
            dist, _ = camera_optical_to_polar(p.get("x", 0.0), p.get("y", 0.0), p.get("z", 5.0))
            return (dist, -float(p.get("id_confidence", 0.0)))

        primary = min(people, key=_rank)
        px, py, pz = float(primary.get("x", 0.0)), float(primary.get("y", 0.0)), float(primary.get("z", 5.0))
        dist_m, bearing_rad = camera_optical_to_polar(px, py, pz)
        pid = str(primary.get("person_id", "unknown"))
        conf = float(primary.get("id_confidence", 0.0))
        face_visible = bool(primary.get("face_visible", conf >= 0.45 or pid == "unknown"))
        raw_app = primary.get("appearance_sig") or primary.get("appearance_emb")
        app_sig = tuple(float(v) for v in raw_app) if raw_app is not None else None
        identity_source = "face_verified" if (face_visible and (pid != "unknown" or conf >= 0.45)) else "unverified"
        identity_mismatch = False
        mismatched_from = ""

        # Appearance Re-ID continuation + lookalike mismatch correction (works seamlessly if perception provides appearance_emb)
        if not face_visible and app_sig is not None:
            matched_pid, sim = self.aggregator.match_person_by_appearance(app_sig)
            if matched_pid != "unknown":
                pid = matched_pid
                conf = float(np.clip(0.55 + 0.23 * sim, 0.55, 0.78))
                identity_source = "appearance_inferred"
                self._tentative_identity = (matched_pid, px, pz, now_sec)
        elif face_visible:
            if (
                self._tentative_identity is not None
                and 0.0 <= (now_sec - self._tentative_identity[3]) <= 4.0
                and self._tentative_identity[0] != "unknown"
                and pid != self._tentative_identity[0]
            ):
                identity_mismatch = True
                mismatched_from = self._tentative_identity[0]
                self._last_mismatch_stamp = now_sec
                self._last_mismatch_from = mismatched_from
                self._tentative_identity = None
                self.aggregator.update_wm_surprise(0.95, alpha=0.65)
                self.aggregator.emotion.caution = float(
                    np.clip(self.aggregator.emotion.caution + (0.42 if pid == "unknown" else 0.22), 0.0, 1.0)
                )
            elif pid != "unknown" and conf >= 0.45:
                self._tentative_identity = None
                if app_sig is not None:
                    self.aggregator.register_person_appearance(pid, app_sig)
        if not identity_mismatch and 0.0 <= (now_sec - self._last_mismatch_stamp) <= 2.5:
            identity_mismatch = True
            mismatched_from = self._last_mismatch_from
        emo_name = str(primary.get("face_emotion", "unknown"))
        act_name = str(primary.get("action", "none"))
        # Merge recent /perception/scene_context action (wave/sleepy/head_down) if person matches
        if self._scene_context is not None:
            sc_stamp, sc_pid, sc_act = self._scene_context
            if (now_sec - sc_stamp) <= 10.0 and sc_pid == pid and sc_act in QWEN_SCENE_ACTIONS:
                act_name = sc_act
        valence = float(primary.get("valence", 0.0))
        # Estimate arousal proxy from discrete emotion & action until Person.msg adds arousal
        arousal = (
            0.08
            if act_name == "sleepy"
            else (
                0.78
                if emo_name in ("surprised", "angry") or act_name in ("clap", "wave", "cover_face")
                else (0.55 if emo_name == "happy" or act_name in ("smile", "hug") else 0.25)
            )
        )
        # Build continuous PersonCue field for ALL detected people (familiar + stranger composition)
        cues: list[PersonCue] = []
        for p_item in people:
            p_dist, _ = camera_optical_to_polar(
                float(p_item.get("x", 0.0)), float(p_item.get("y", 0.0)), float(p_item.get("z", 5.0))
            )
            p_id = str(p_item.get("person_id", "unknown"))
            p_conf = float(p_item.get("id_confidence", 0.0))
            p_int, p_f = self.aggregator.get_person_memory(p_id, face_match_conf=p_conf)
            p_stranger = p_id == "unknown" or p_conf < 0.45
            cues.append(PersonCue(intimacy=p_int, familiarity=p_f, distance_m=p_dist, is_stranger=p_stranger))
        self._latest_people_cues = cues
        self._latest_people_ids = [str(p_item.get("person_id", "unknown")) for p_item in people]

        # Update per-person intimacy & familiarity dynamically (acquaintance time & rude intrusive approach check!)
        intimacy, p_fam = self.aggregator.get_person_memory(pid, face_match_conf=conf)
        prev_rec = self._last_person_dist.get(pid)
        if prev_rec is not None:
            dt_p = max(0.02, now_sec - prev_rec[1])
            closing_mps = (prev_rec[0] - dist_m) / dt_p
            if dt_p <= 1.5 and closing_mps >= 0.55 and dist_m <= 0.72:
                intimacy, p_fam, imp = self.aggregator.record_social_interaction(
                    pid, "rude_approach", intensity=1.0, dt=dt_p
                )
                self.aggregator.emotion.caution = float(np.clip(self.aggregator.emotion.caution + imp, 0.0, 1.0))
            elif pid != "unknown" and conf >= 0.45 and dist_m <= 2.6 and dt_p <= 1.5:
                intimacy, p_fam, _ = self.aggregator.record_social_interaction(
                    pid, "calm_presence", intensity=1.0, dt=dt_p
                )
        elif pid != "unknown" and conf >= 0.45:
            intimacy, p_fam, _ = self.aggregator.record_social_interaction(
                pid, "calm_presence", intensity=1.0, dt=0.1
            )
        self._last_person_dist[pid] = (dist_m, now_sec)
        self.aggregator.emotion.intimacy = intimacy
        self.aggregator.emotion.person_familiarity = p_fam

        self.aggregator.update_camera(
            CameraPerceptionPacket(
                stamp=now_sec,
                person_detected=True,
                num_people=len(people),
                person_id=pid,
                rel_dist_m=dist_m,
                bearing_rad=bearing_rad,
                position_xyz=(px, py, pz),
                frame_id=frame_id or prev.frame_id,
                face_match_conf=conf,
                face_emotion=emo_name,
                qwen_action=act_name,
                valence=valence,
                arousal=arousal,
                fall_prob=prev.fall_prob,
                fall_level=prev.fall_level,
                fall_hold_sec=prev.fall_hold_sec,
                appearance_sig=app_sig,
                identity_source=identity_source,
                identity_mismatch=identity_mismatch,
                mismatched_from_pid=mismatched_from,
                depth_grid=prev.depth_grid,
            )
        )

    def ingest_scene_context(self, now_sec: float, payload: dict[str, Any]) -> None:
        """Ingest `/perception/scene_context` (or `/perception/gemma_context`) JSON.

        100% backward-compatible with legacy `{person_id, action, event}` AND supports full
        `gemma_scene_v2` payloads (room_type, fall_assessment, owner_visitor_rapport,
        scene_social_tone, visual_hazard_score, per-person outfit_tags & daily_memory_note).
        """
        if not isinstance(payload, dict) or not payload:
            return
        pkt = parse_gemma_scene_context(payload, now_sec=now_sec)
        vlm_res = self.aggregator.update_gemma_vlm(pkt, now_sec=now_sec)

        pid = pkt.person_id
        act = pkt.action
        cam = self.aggregator.camera

        # Filter TV screen / poster / mirror reflection false positives flagged by Gemma VLM
        if vlm_res["filtered_non_real"] and not pkt.is_real_person and cam.face_match_conf < 0.45:
            cam.person_detected = False
            cam.num_people = 0
            cam.person_id = "unknown"
            return

        if act in QWEN_SCENE_ACTIONS and pid != "unknown":
            self._scene_context = (now_sec, pid, act)
        if cam.person_detected and (cam.person_id == pid or pid == "unknown"):
            if act in QWEN_SCENE_ACTIONS or (act != "none" and cam.qwen_action in ("none", "other")):
                cam.qwen_action = act
            if act == "sleepy":
                cam.arousal = 0.08
            elif act == "wave":
                cam.arousal = 0.78
            # If Gemma matched today's memorized outfit while face is occluded/back-turned, reinforce Re-ID!
            matched_pid = str(vlm_res.get("matched_person_id", "unknown"))
            app_match = float(vlm_res.get("vlm_appearance_match", 0.0))
            if cam.person_id == "unknown" and matched_pid != "unknown" and app_match >= 0.84:
                cam.person_id = matched_pid
                cam.identity_source = "appearance_inferred"
                cam.face_match_conf = max(cam.face_match_conf, float(np.clip(app_match * 0.78, 0.50, 0.78)))
                intimacy, p_fam = self.aggregator.get_person_memory(matched_pid, face_match_conf=cam.face_match_conf)
                self.aggregator.emotion.intimacy = intimacy
                self.aggregator.emotion.person_familiarity = p_fam

        # Apply Gemma visual rapport/tension impulse smoothly to caution
        if pkt.owner_visitor_rapport >= 0.50:
            self.aggregator.emotion.caution = float(np.clip(self.aggregator.emotion.caution - 0.08, 0.0, 1.0))
        elif pkt.owner_visitor_rapport <= -0.50 or pkt.scene_social_tone <= -0.60:
            self.aggregator.emotion.caution = float(np.clip(self.aggregator.emotion.caution + 0.12, 0.0, 1.0))

    def ingest_fall_event(
        self, now_sec: float, level: str, confidence: float, person_id: str, xyz: tuple[float, float, float]
    ) -> None:
        cam = self.aggregator.camera
        cam.stamp = now_sec
        if level in ("suspect", "confirmed"):
            cam.person_detected = True
        cam.fall_level = level
        cam.fall_prob = max(float(confidence), 0.9 if level == "confirmed" else 0.75)
        cam.fall_hold_sec = 2.0 if level == "confirmed" else 0.4
        if person_id:
            cam.person_id = person_id
        cam.position_xyz = xyz

    def ingest_touch(self, now_sec: float, part: str, gesture: str) -> None:
        if part == "head":
            self.aggregator.update_esp32(Esp32FacePacket(stamp=now_sec, head_touch=True, touch_gesture=gesture))
        else:
            prev = self.aggregator.stm32
            self.aggregator.update_stm32(
                Stm32BodyPacket(
                    stamp=now_sec,
                    body_touch=True,
                    touch_gesture=gesture,
                    body_event_kind=prev.body_event_kind,
                    tilt_deg=prev.tilt_deg,
                    is_lifted=prev.is_lifted,
                )
            )
        # Boost internal joy & per-person intimacy on affectionate petting/touch; soothe caution
        emo = self.aggregator.emotion
        emo.joy = min(1.0, emo.joy + (0.15 if gesture == "stroke" else 0.08))
        pid = self.aggregator.camera.person_id
        pet_intensity = 1.0 if gesture == "stroke" else 0.45
        if pid != "unknown":
            intimacy, p_fam, imp = self.aggregator.record_social_interaction(
                pid, "petting", intensity=pet_intensity, dt=0.2
            )
            emo.intimacy = intimacy
            emo.person_familiarity = p_fam
            emo.caution = float(np.clip(emo.caution + imp, 0.0, 1.0))
        else:
            emo.intimacy = min(1.0, emo.intimacy + 0.03 * pet_intensity)
            emo.caution = max(0.0, emo.caution - 0.12)
        emo.gloom = max(0.0, emo.gloom - 0.10)

    def ingest_body_event(self, now_sec: float, kind: str) -> None:
        prev = self.aggregator.stm32
        is_lifted = True if kind == "lifted" else (False if kind == "put_down" else prev.is_lifted)
        tilt_deg = 45.0 if kind == "tilted" else (0.0 if kind == "put_down" else prev.tilt_deg)
        self.aggregator.update_stm32(
            Stm32BodyPacket(
                stamp=now_sec,
                body_touch=prev.body_touch,
                touch_gesture=prev.touch_gesture,
                body_event_kind=kind,
                tilt_deg=tilt_deg,
                is_lifted=is_lifted,
            )
        )

    def ingest_interaction_state(self, now_sec: float, state: str) -> None:
        if state == "speaking":
            self._last_chat_time_sec = now_sec
        since_min = max(0.0, (now_sec - self._last_chat_time_sec) / 60.0)
        prev = self.aggregator.mic
        self.aggregator.update_mic(
            MicInteractionPacket(
                stamp=now_sec,
                interaction_state=state,
                is_speaking=(state == "speaking"),
                is_listening=(state in ("listening", "thinking")),
                since_last_chat_min=since_min,
                last_utterance_text=prev.last_utterance_text,
                utterance_sentiment=prev.utterance_sentiment,
                utterance_stamp=prev.utterance_stamp,
            )
        )

    def ingest_audio_doa(self, now_sec: float, bearing_rad: float, noise_level: float = 0.42) -> None:
        """Record latest ReSpeaker XVF3800 Direction-of-Arrival angle for wake-word / name-call localization."""
        self._latest_doa_bearing = (float(bearing_rad), float(now_sec))
        if self.aggregator.is_name_call_active(now_sec):
            self.aggregator.mic.name_call_bearing_rad = float(bearing_rad)
            self.aggregator.mic.ambient_noise_level = float(
                np.clip(max(self.aggregator.mic.ambient_noise_level, noise_level), 0.0, 0.60)
            )

    def ingest_utterance(
        self, now_sec: float, text: str, bearing_rad: float | None = None, caller_hint_id: str = "unknown"
    ) -> None:
        self._last_chat_time_sec = now_sec
        sentiment, social_kind = classify_social_feedback(text)
        prev = self.aggregator.mic
        self.aggregator.update_mic(
            MicInteractionPacket(
                stamp=now_sec,
                interaction_state=prev.interaction_state,
                is_speaking=prev.is_speaking,
                is_listening=prev.is_listening,
                since_last_chat_min=0.0,
                last_utterance_text=text,
                utterance_sentiment=sentiment,
                utterance_stamp=now_sec,
                ambient_noise_level=prev.ambient_noise_level,
                sudden_loud_sound=prev.sudden_loud_sound,
                sound_bearing_rad=prev.sound_bearing_rad,
                loud_sound_stamp=prev.loud_sound_stamp,
                name_call_active=prev.name_call_active,
                name_call_bearing_rad=prev.name_call_bearing_rad,
                name_call_stamp=prev.name_call_stamp,
                caller_hint_id=prev.caller_hint_id,
            )
        )
        if is_name_call(text):
            call_b = bearing_rad
            if call_b is None and self._latest_doa_bearing is not None and (now_sec - self._latest_doa_bearing[1]) <= 2.5:
                call_b = self._latest_doa_bearing[0]
            if call_b is None:
                call_b = self.aggregator.camera.bearing_rad if self.aggregator.camera.person_detected else 0.0
            self.aggregator.record_name_call(
                now_sec=now_sec,
                bearing_rad=float(call_b),
                text=text,
                caller_hint_id=caller_hint_id,
            )
        emo = self.aggregator.emotion
        cmd_info = analyze_command_utterance(text)
        pid = self.aggregator.camera.person_id
        # Ambiguous-speaker attribution on verbal abuse: if multiple people & no unambiguous DOA, pick lower intimacy!
        if social_kind == "verbal_abuse" and len(self._latest_people_ids) >= 2 and bearing_rad is None:
            pid = self.aggregator.attribute_ambiguous_abuse_target(self._latest_people_ids, doa_matched_pid=None)
        sp_intimacy = 0.15 if pid == "unknown" else self.aggregator.get_person_memory(pid, face_match_conf=1.0)[0]

        if social_kind != "none":
            intimacy, p_fam, imp = self.aggregator.record_social_interaction(pid, social_kind, intensity=1.0, dt=0.2)
            if pid == self.aggregator.camera.person_id and pid != "unknown":
                emo.intimacy = intimacy
                emo.person_familiarity = p_fam
            emo.caution = float(np.clip(emo.caution + imp, 0.0, 1.0))
        if social_kind == "verbal_abuse":
            self.organic_emotions.record_verbal_abuse(
                speaker_intimacy=sp_intimacy,
                env_familiarity=emo.env_familiarity,
                crowd_size=max(1, len(self._latest_people_ids)),
            )
        elif social_kind == "warm_talk":
            self.organic_emotions.record_praise_or_pet(1.0)
        elif cmd_info["is_command"] or cmd_info["unclear"] or cmd_info["is_unsafe_request"] or cmd_info["condition_count"] >= 3:
            self.organic_emotions.evaluate_command_stance(
                now_sec=now_sec,
                speaker_intimacy=sp_intimacy,
                condition_count=int(cmd_info["condition_count"]),
                is_unsafe=bool(cmd_info["is_unsafe_request"]),
                unclear=bool(cmd_info["unclear"]),
                stochastic=True,
            )
        self.aggregator.last_organic_emotion = self.organic_emotions.last_snapshot
        if sentiment > 0.2:
            emo.joy = min(1.0, emo.joy + 0.12)
            emo.gloom = max(0.0, emo.gloom - 0.08)
        elif sentiment < -0.2:
            emo.gloom = min(1.0, emo.gloom + (0.22 if social_kind == "verbal_abuse" else 0.14))
            emo.joy = max(0.0, emo.joy - (0.18 if social_kind == "verbal_abuse" else 0.10))

    def ingest_navigation_result(self, now_sec: float, result: str) -> None:
        code = {"succeeded": 2, "failed": 3, "canceled": 3}.get(result, 0)
        prev = self.aggregator.rpi
        prev.stamp = now_sec
        prev.nav_state = code

    def ingest_odom_pose(self, now_sec: float, x: float, y: float, lin_vel: float = 0.0, ang_vel: float = 0.0) -> None:
        """Track robot pose to measure spatial room familiarity (familiar home vs novel place)."""
        dt = 0.1 if self._last_odom_sec is None else float(np.clip(now_sec - self._last_odom_sec, 0.0, 1.0))
        self._last_odom_sec = now_sec
        self.aggregator.record_spatial_pose(x, y, dt=dt)
        rpi = self.aggregator.rpi
        rpi.stamp = now_sec
        rpi.lin_vel_mps = lin_vel
        rpi.ang_vel_rps = ang_vel

    def ingest_laser_scan(
        self,
        now_sec: float,
        ranges: Any,
        angle_min: float,
        angle_increment: float,
        range_min: float = 0.12,
        range_max: float = 5.0,
    ) -> None:
        """Ingest TurtleBot3/Gazebo /scan (LaserScan) regardless of [0, 2pi] or [-pi, pi] convention.
        Updates 3-sector LiDAR safety distances AND 1x64x64 egocentric local depth_grid."""
        arr = np.asarray(ranges, dtype=np.float32)
        if arr.size == 0:
            return
        angles = angle_min + np.arange(arr.size, dtype=np.float32) * angle_increment
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        valid = np.isfinite(arr) & (arr >= range_min) & (arr <= range_max)
        if not np.any(valid):
            return
        r_v = arr[valid]
        a_v = angles[valid]

        def _sector_min(lo: float, hi: float) -> float:
            mask = (a_v >= lo) & (a_v <= hi)
            return float(np.min(r_v[mask])) if np.any(mask) else 5.0

        rpi = self.aggregator.rpi
        rpi.stamp = now_sec
        rpi.lidar_front_m = _sector_min(-0.52, 0.52)
        rpi.lidar_left_m = _sector_min(0.52, 2.35)
        rpi.lidar_right_m = _sector_min(-2.35, -0.52)
        rpi.min_lidar_dist_m = float(np.min(r_v))

        # Project LiDAR rays onto 1x64x64 egocentric local depth grid for Depth CNN policies
        grid = np.ones((1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
        xs = r_v * np.cos(a_v)
        ys = r_v * np.sin(a_v)
        mask = (xs >= 0.0) & (xs <= 4.0) & (ys >= -2.0) & (ys <= 2.0)
        if np.any(mask):
            ix = np.clip((xs[mask] / 4.0 * (DEPTH_GRID_SIZE - 1)).astype(np.int32), 0, DEPTH_GRID_SIZE - 1)
            iy = np.clip(((2.0 - ys[mask]) / 4.0 * (DEPTH_GRID_SIZE - 1)).astype(np.int32), 0, DEPTH_GRID_SIZE - 1)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    grid[0, np.clip(ix + dx, 0, DEPTH_GRID_SIZE - 1), np.clip(iy + dy, 0, DEPTH_GRID_SIZE - 1)] = 0.0
        self.aggregator.camera.depth_grid = grid

    def ingest_audio_level(self, now_sec: float, level: float, bearing_rad: float = 0.0) -> None:
        """Ingest microphone ambient RMS / sudden loud sound spike (bang/clap/shout)."""
        self.aggregator.record_loud_sound(now_sec, level=level, bearing_rad=bearing_rad)

    def _update_caution_dynamics(self, now_sec: float) -> None:
        """Continuous probabilistic affective & confidence engine (replaces fixed rule-based +/- weights)."""
        cam = self.aggregator.camera
        mic = self.aggregator.mic
        emo = self.aggregator.emotion
        emo.stamp = now_sec

        dt = 0.1 if self._last_aff_sec is None else float(np.clip(now_sec - self._last_aff_sec, 0.02, 0.5))
        self._last_aff_sec = now_sec

        # Sync affective latent state if caller explicitly reset/overrode emo.caution externally
        if abs(emo.caution - self.affective.last_snapshot.caution) > 0.25:
            self.affective.reset(init_caution=emo.caution, init_confidence=self.affective.last_snapshot.activity_confidence)

        loud_active = self.aggregator.is_loud_sound_active(now_sec)
        loud_age = max(0.0, now_sec - mic.loud_sound_stamp) if loud_active else 99.0
        loud_energy = float(mic.ambient_noise_level * math.exp(-loud_age / 1.8)) if loud_active else 0.0

        cues = self._latest_people_cues if cam.person_detected else []
        snap = self.affective.step(
            env_familiarity=emo.env_familiarity,
            wm_surprise=emo.wm_surprise,
            people=cues,
            loud_sound_energy=loud_energy,
            lidar_clearance_m=self.aggregator.rpi.min_lidar_dist_m,
            dt=dt,
            stochastic=True,
        )
        self.aggregator.last_affective = snap
        emo.caution = snap.caution

    def step(self, now_sec: float) -> RobotCommand:
        """Run one 10 Hz whiteboard snapshot -> ONNX inference -> SafetyShield cycle."""
        self._tick_count += 1
        # Keep since_last_chat_min & caution dynamics fresh continuously
        self.aggregator.mic.since_last_chat_min = max(0.0, (now_sec - self._last_chat_time_sec) / 60.0)
        self._update_caution_dynamics(now_sec)
        state_vec, depth_grid = self.aggregator.build_observation(now_sec)
        onnx_state = (
            state_vec[: self.expected_state_dim]
            if (self.expected_state_dim is not None and state_vec.shape[0] > self.expected_state_dim)
            else state_vec
        )

        feed: dict[str, np.ndarray] = {
            "state": onnx_state[None, :],
            "prev_action": self.prev_action[None, :],
            "token_history": self.token_history,
        }
        if self.has_prior_input:
            feed["prev_prior_logits"] = self.prev_prior_logits
        if self.use_depth_cnn:
            feed["depth_grid"] = depth_grid[None, :, :, :]

        outputs = self.session.run(None, feed)
        raw_action = np.asarray(outputs[0][0], dtype=np.float32)
        self.token_history = np.asarray(outputs[1], dtype=np.float32)
        if len(outputs) >= 4:
            self.prev_prior_logits = np.asarray(outputs[2], dtype=np.float32)
            raw_surprise = float(np.asarray(outputs[3]).reshape(-1)[0])
            if self._tick_count >= 2:
                self.aggregator.update_wm_surprise(raw_surprise)
        self.prev_action = raw_action

        policy_action = decode_raw_action(raw_action)
        cmd = self.shield.filter(policy_action, self.aggregator)

        if self._prev_obs is not None and self._prev_raw_action is not None:
            scored_cmd = self._prev_cmd if self._prev_cmd is not None else cmd
            self._transitions["obs"].append(self._prev_obs)
            self._transitions["action"].append(self._prev_raw_action)
            self._transitions["reward_proxy"].append(self._estimate_reward_proxy(scored_cmd, now_sec))
            self._transitions["next_obs"].append(state_vec)

        self._prev_obs = state_vec
        self._prev_raw_action = raw_action
        self._prev_cmd = cmd
        return cmd

    def _estimate_reward_proxy(self, cmd: RobotCommand, now_sec: float | None = None) -> float:
        """Anonymized numeric reward proxy for offline RLPD fine-tuning (no raw media)."""
        t_now = float(self.aggregator.emotion.stamp if now_sec is None else now_sec)
        r = 0.0
        if cmd.emergency_fall_alert:
            r += 0.5
        if "RPI_LIDAR_MIN_DIST" in cmd.override_reason:
            r -= 1.0
        head_fresh = self.aggregator.esp32.head_touch and 0.0 <= (t_now - self.aggregator.esp32.stamp) <= 1.0
        body_fresh = self.aggregator.stm32.body_touch and 0.0 <= (t_now - self.aggregator.stm32.stamp) <= 1.0
        if head_fresh or body_fresh:
            r += 0.5
        utt_fresh = 0.0 <= (t_now - self.aggregator.mic.utterance_stamp) <= self.aggregator.UTTERANCE_DECAY_SEC
        if utt_fresh:
            if self.aggregator.mic.utterance_sentiment > 0.2:
                r += 0.4
            elif self.aggregator.mic.utterance_sentiment < -0.2:
                r -= 0.4
        return r

    def flush_transitions(self, filename: str | None = None) -> Path | None:
        """Flush anonymized numeric transitions to an .npz file (no images/audio)."""
        if not self.log_dir or not self._transitions["obs"]:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        fname = filename or f"rlpd_transitions_{int(time.time())}.npz"
        out_path = self.log_dir / fname
        np.savez_compressed(
            out_path,
            obs=np.asarray(self._transitions["obs"], dtype=np.float32),
            action=np.asarray(self._transitions["action"], dtype=np.float32),
            reward_proxy=np.asarray(self._transitions["reward_proxy"], dtype=np.float32),
            next_obs=np.asarray(self._transitions["next_obs"], dtype=np.float32),
        )
        for key in self._transitions:
            self._transitions[key].clear()
        return out_path


class CarePolicyNode(Node):  # pragma: no cover - requires ROS 2 Jazzy + care_interfaces
    """ROS 2 Jazzy care_emotion policy node speaking native care_interfaces v1."""

    def __init__(self) -> None:
        if not HAS_ROS2:
            raise RuntimeError(
                "rclpy 또는 care_interfaces를 찾을 수 없습니다. ROS 2 Jazzy에서 ros2_ws를 빌드/source한 뒤 실행하세요."
            )
        super().__init__("care_rl_policy")

        self.declare_parameter("onnx_path", "models/storm_policy.onnx")
        self.declare_parameter("shadow_mode", True)
        self.declare_parameter("delegate_confirmed_fall", True)
        self.declare_parameter("rlpd_log_dir", "logs/rlpd")
        self.declare_parameter("tick_hz", 10.0)
        self.declare_parameter("scan_topic", "/scan")

        onnx_path = Path(str(self.get_parameter("onnx_path").value))
        shadow_mode = bool(self.get_parameter("shadow_mode").value)
        delegate_fall = bool(self.get_parameter("delegate_confirmed_fall").value)
        log_dir = Path(str(self.get_parameter("rlpd_log_dir").value))
        tick_hz = float(self.get_parameter("tick_hz").value)
        scan_topic = str(self.get_parameter("scan_topic").value)

        self.adapter = PolicyRuntimeAdapter(
            onnx_path=onnx_path,
            shadow_mode=shadow_mode,
            delegate_confirmed_fall=delegate_fall,
            log_dir=log_dir,
        )

        # Exact QoS per docs/architecture.md 4.2 (default depth=10; transient_local ONLY for expression & interaction/state)
        state_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.create_subscription(PersonArray, "/perception/people", self._on_people, 10)
        self.create_subscription(String, "/perception/scene_context", self._on_scene_context, 1)
        self.create_subscription(String, "/perception/gemma_context", self._on_scene_context, 1)
        self.create_subscription(FallEvent, "/perception/fall", self._on_fall, 10)
        self.create_subscription(Touch, "/hardware/touch", self._on_touch, 10)
        self.create_subscription(BodyEvent, "/hardware/body", self._on_body, 10)
        self.create_subscription(NavigationResult, "/navigation/result", self._on_nav_result, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(LaserScan, scan_topic, self._on_scan, sensor_qos)
        self.create_subscription(InteractionState, "/interaction/state", self._on_interaction, state_qos)
        self.create_subscription(Utterance, "/interaction/heard", self._on_heard, 10)
        self.create_subscription(String, "/audio/noise_event", self._on_noise_event, 10)
        self.create_subscription(String, "/audio/doa", self._on_audio_doa, 10)

        self.pub_emotion = self.create_publisher(EmotionState, "/emotion/state", 10)
        self.pub_expression = self.create_publisher(Expression, "/robot/expression", state_qos)
        self.pub_action = self.create_publisher(RobotAction, "/emotion/action", 10)
        self.pub_shadow = self.create_publisher(String, "/rl/shadow_decision", 10)
        self.pub_speed_limit = (
            self.create_publisher(SpeedLimit, "/speed_limit", 10) if HAS_NAV2_SPEED_LIMIT else None
        )

        self._last_expr_key: tuple[str, str, str, str] | None = None
        self._last_action_type: str = ""
        self._last_speed_pct: int = -1
        self._last_emotion_pub_sec: float = -10.0
        self._last_emotion_key: tuple[str, str] | None = None

        self.create_timer(1.0 / tick_hz, self._on_tick)
        self.get_logger().info(
            f"CarePolicyNode started (care_interfaces v1 | shadow_mode={shadow_mode} | "
            f"delegate_confirmed_fall={delegate_fall} | onnx={onnx_path})"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_people(self, msg: Any) -> None:
        people = [
            {
                "person_id": p.person_id or Person.UNKNOWN_ID,
                "id_confidence": float(p.id_confidence),
                "x": float(p.position.x),
                "y": float(p.position.y),
                "z": float(p.position.z),
                "face_emotion": p.face_emotion or "unknown",
                "valence": float(p.valence),
                "action": p.action or "none",
                **(
                    {"face_visible": bool(getattr(p, "face_visible"))}
                    if hasattr(p, "face_visible")
                    else {}
                ),
                **(
                    {"appearance_emb": list(getattr(p, "appearance_emb"))}
                    if hasattr(p, "appearance_emb") and len(getattr(p, "appearance_emb")) > 0
                    else {}
                ),
            }
            for p in msg.people
        ]
        self.adapter.ingest_person_array(self._now_sec(), msg.header.frame_id, people)

    def _on_scene_context(self, msg: Any) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if isinstance(payload, dict):
            self.adapter.ingest_scene_context(self._now_sec(), payload)

    def _on_fall(self, msg: Any) -> None:
        self.adapter.ingest_fall_event(
            self._now_sec(),
            level=msg.level,
            confidence=float(msg.confidence),
            person_id=msg.person_id or Person.UNKNOWN_ID,
            xyz=(float(msg.position.x), float(msg.position.y), float(msg.position.z)),
        )

    def _on_touch(self, msg: Any) -> None:
        self.adapter.ingest_touch(self._now_sec(), part=msg.part, gesture=msg.gesture)

    def _on_body(self, msg: Any) -> None:
        self.adapter.ingest_body_event(self._now_sec(), kind=msg.kind)

    def _on_interaction(self, msg: Any) -> None:
        self.adapter.ingest_interaction_state(self._now_sec(), state=msg.state)

    def _on_heard(self, msg: Any) -> None:
        self.adapter.ingest_utterance(self._now_sec(), text=msg.text)

    def _on_noise_event(self, msg: Any) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if isinstance(payload, dict) and "level" in payload:
            self.adapter.ingest_audio_level(
                self._now_sec(),
                level=float(payload.get("level", 0.0)),
                bearing_rad=float(payload.get("bearing_rad", 0.0)),
            )

    def _on_audio_doa(self, msg: Any) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if isinstance(payload, dict) and "bearing_rad" in payload:
            self.adapter.ingest_audio_doa(
                self._now_sec(),
                bearing_rad=float(payload.get("bearing_rad", 0.0)),
                noise_level=float(payload.get("level", 0.42)),
            )

    def _on_nav_result(self, msg: Any) -> None:
        self.adapter.ingest_navigation_result(self._now_sec(), result=msg.result)

    def _on_odom(self, msg: Any) -> None:
        pos = msg.pose.pose.position
        tw = msg.twist.twist
        self.adapter.ingest_odom_pose(
            self._now_sec(),
            x=float(pos.x),
            y=float(pos.y),
            lin_vel=float(tw.linear.x),
            ang_vel=float(tw.angular.z),
        )

    def _on_scan(self, msg: Any) -> None:
        self.adapter.ingest_laser_scan(
            self._now_sec(),
            ranges=msg.ranges,
            angle_min=float(msg.angle_min),
            angle_increment=float(msg.angle_increment),
            range_min=float(msg.range_min),
            range_max=float(msg.range_max),
        )

    def _on_tick(self) -> None:
        now_sec = self._now_sec()
        stamp = self.get_clock().now().to_msg()
        cmd = self.adapter.step(now_sec)
        emo = self.adapter.aggregator.emotion

        shadow = String()
        shadow.data = json.dumps(
            {
                "intent": cmd.intent.name,
                "robot_action_type": cmd.robot_action_type,
                "greet_reason": cmd.greet_reason,
                "emotion_mood": cmd.emotion_mood,
                "emotion_intensity": round(cmd.emotion_intensity, 3),
                "face": cmd.esp32_expression,
                "gesture": cmd.robot_gesture,
                "gaze": cmd.robot_gaze,
                "motion_style": cmd.motion_style,
                "speed_scale": round(cmd.speed_scale, 2),
                "activity_confidence": round(cmd.activity_confidence, 2),
                "hesitation_pause": cmd.hesitation_pause,
                "tremble_intensity": round(cmd.tremble_intensity, 2),
                "startle_reaction": cmd.startle_reaction,
                "caution": round(emo.caution, 3),
                "env_familiarity": round(emo.env_familiarity, 3),
                "wm_surprise": round(emo.wm_surprise, 3),
                "yielded_to_fall_response": cmd.yielded_to_fall_response,
                "override_reason": cmd.override_reason,
            },
            ensure_ascii=False,
        )
        self.pub_shadow.publish(shadow)

        if self.adapter.shadow_mode or cmd.yielded_to_fall_response:
            return

        # 0) Optional Nav2 /speed_limit modulation (percentage of max speed for cautious/eager style)
        if self.pub_speed_limit is not None:
            pct = int(round(np.clip(cmd.speed_scale * 100.0, 20.0, 100.0)))
            if abs(pct - self._last_speed_pct) >= 10:
                sl = SpeedLimit()
                sl.header.stamp = stamp
                sl.percentage = True
                sl.speed_limit = float(pct)
                self.pub_speed_limit.publish(sl)
                self._last_speed_pct = pct

        # 1) /emotion/state: publish on change or at 1 Hz (architecture.md 4.2)
        emo_key = (cmd.emotion_mood, cmd.target_person_id)
        if emo_key != self._last_emotion_key or (now_sec - self._last_emotion_pub_sec) >= 1.0:
            emo_msg = EmotionState()
            emo_msg.header.stamp = stamp
            emo_msg.mood = cmd.emotion_mood
            emo_msg.intensity = float(cmd.emotion_intensity)
            emo_msg.person_id = cmd.target_person_id
            emo_msg.intimacy = float(self.adapter.aggregator.emotion.intimacy)
            self.pub_emotion.publish(emo_msg)
            self._last_emotion_key = emo_key
            self._last_emotion_pub_sec = now_sec

        # 2) /robot/expression: publish on change (transient_local)
        expr_target = "" if cmd.target_person_id == "unknown" else cmd.target_person_id
        expr_key = (cmd.esp32_expression, cmd.robot_gesture, cmd.robot_gaze, expr_target)
        if expr_key != self._last_expr_key:
            expr_msg = Expression()
            expr_msg.header.stamp = stamp
            expr_msg.face = cmd.esp32_expression
            expr_msg.gesture = cmd.robot_gesture
            expr_msg.gaze = cmd.robot_gaze
            expr_msg.target_person_id = expr_target
            self.pub_expression.publish(expr_msg)
            self._last_expr_key = expr_key

        # 3) /emotion/action: publish when action type changes (avoid spamming Nav2 / Kanana)
        if cmd.robot_action_type and cmd.robot_action_type != self._last_action_type:
            act_msg = RobotAction()
            act_msg.header.stamp = stamp
            act_msg.action_id = (uuid.uuid4().int & 0xFFFFFFFF) or 1
            act_msg.type = cmd.robot_action_type
            act_msg.target_person_id = cmd.target_person_id
            cam = self.adapter.aggregator.camera
            if cmd.robot_action_type == RobotAction.APPROACH and cam.position_xyz is not None:
                pt = PointStamped()
                pt.header.stamp = stamp
                pt.header.frame_id = cam.frame_id
                pt.point.x, pt.point.y, pt.point.z = cam.position_xyz
                act_msg.target_point = pt
            self.pub_action.publish(act_msg)
            self._last_action_type = cmd.robot_action_type


def main() -> None:  # pragma: no cover
    if not HAS_ROS2:
        raise RuntimeError("rclpy / care_interfaces not found. Run in ROS 2 Jazzy workspace.")
    rclpy.init()
    node = CarePolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.adapter.flush_transitions()
        node.destroy_node()
        rclpy.shutdown()

"""Vision-Only Perceived Multi-Person & Identity Tracker (No Oracle Peeking!).

Enforces realistic robotic perception in Gazebo & 2D simulation:
  1. Presence detection ONLY when a person physically enters the robot's 3D camera frustum
     (horizontal FOV, vertical FOV with 2-axis neck yaw + pitch, range, and clear wall sight).
  2. Total perceived people count starts at 0 and increments strictly as individuals are spotted;
     it decrements when exploration confirms a person's predicted spot is now empty OR when the
     STORM World Model predicts departure / long absence.
  3. Presence != Identity: spotting a body initially registers an UNVERIFIED person (`unknown`),
     keeping caution elevated until EITHER:
       (a) the robot aims its 2-axis 180-deg neck pan/tilt (or body) to inspect the person's face, OR
       (b) the STORM World Model's continuous prediction reliably infers who that person is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from rl_training.common.affective_model import PersonCue
from rl_training.common.schema import (
    MOBI_D435_MIN_DEPTH_M,
    MOBI_D435_Z_M,
    appearance_cosine_similarity,
    default_appearance_signature,
)
from rl_training.common.state_aggregator import StateAggregator


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class ScenePersonTruth:
    """Ground-truth physical mannequin in Gazebo/2D world (used ONLY for virtual ray/frustum check)."""

    slot_key: str
    true_person_id: str  # e.g. "elder_01", "visitor_01", or "unknown"
    x: float
    y: float
    yaw: float
    is_falling: bool = False
    is_stranger: bool = False
    active: bool = True
    head_height_m: float = 1.50
    torso_height_m: float = 0.90
    appearance_sig: tuple[float, ...] | None = None  # Optional 8D normalized outfit/build Re-ID signature


@dataclass
class TrackedPerson:
    """Robot's internal belief about one visually perceived person."""

    slot_key: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    pred_x: float = 0.0
    pred_y: float = 0.0
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    currently_visible: bool = True
    body_in_fov: bool = True
    face_in_fov: bool = False
    face_verified: bool = False
    face_evidence_sec: float = 0.0
    identity_source: str = "unverified"  # "unverified" | "appearance_inferred" | "wm_inferred" | "face_verified"
    resolved_person_id: str = "unknown"
    social_mem_id: str = ""  # persistent per-person memory handle ("elder_01" or "guest_<slot>")
    face_match_conf: float = 0.15
    appearance_sig: tuple[float, ...] | None = None
    appearance_match_sim: float = 0.0
    rejected_pids: set[str] = field(default_factory=set)
    mismatched_from_pid: str = ""
    mismatch_stamp: float = -100.0
    is_falling_seen: bool = False
    empty_check_sec: float = 0.0
    wm_absent_sec: float = 0.0
    prev_dist_m: float = 5.0
    closing_speed_mps: float = 0.0
    owner_endorsed: bool = False
    owner_co_presence_sec: float = 0.0
    calm_interaction_sec: float = 0.0


@dataclass
class PerceptionSummary:
    """Aggregated non-oracle perception output for StateAggregator, AffectiveEngine & RL reward."""

    perceived_num_people: int
    visible_num_people: int
    primary: TrackedPerson | None
    primary_visible: bool
    primary_dist_m: float
    primary_bearing_rad: float
    primary_face_pitch_rad: float
    primary_face_yaw_err: float
    primary_face_pitch_err: float
    just_verified_face: bool
    just_inferred_by_wm: bool
    departed_count: int
    rude_approach_detected: bool
    just_inferred_by_appearance: bool = False
    just_mismatched_identity: bool = False
    mismatched_from_pid: str = ""
    mismatch_active: bool = False
    owner_track: TrackedPerson | None = None
    owner_visible: bool = False
    owner_dist_m: float = 9.9
    owner_pred_xy: tuple[float, float] | None = None
    unverified_track: TrackedPerson | None = None
    unverified_bearing_rad: float = 0.0
    unverified_face_pitch_rad: float = 0.0
    unendorsed_stranger_count: int = 0
    endorsed_visitor_count: int = 0
    people_map: list[dict[str, Any]] = field(default_factory=list)


class PerceivedPeopleTracker:
    """Tracks perceived people count, 3D face verification, WM identity inference & departures."""

    # Exact CAD RealSense D435 optical geometry on 06_head_frame (above 4.3" LCD, level mount)
    CAM_Z_M = MOBI_D435_Z_M  # 0.436m above floor
    CAM_MOUNT_PITCH_BIAS_RAD = 0.0  # Level D435 mount aimed by STS3215 tilt servo (-35..+30 deg)
    HFOV_HALF_RAD = math.radians(34.7)  # D435 RGB HFOV 69.4 deg
    VFOV_HALF_RAD = math.radians(29.0)  # D435 vertical FOV 58 deg half-angle
    MIN_DEPTH_RANGE_M = MOBI_D435_MIN_DEPTH_M  # 0.28m minimum stereo depth range
    MAX_DETECT_RANGE_M = 7.5  # Realistic D435 RGB (640x480) + YOLO human/fall visual detection range
    MAX_FACE_VERIFY_RANGE_M = 4.6  # Realistic D435 RGB face recognition range (up to 4.6m)
    FACE_YAW_TOL_RAD = 0.46  # ~26.4 deg within 69.4 deg HFOV
    FACE_PITCH_TOL_RAD = 0.42  # ~24.1 deg within 58 deg VFOV (still requires neck tilt at 2m level!)
    FACE_TEMPORAL_VERIFY_SEC = 0.40  # Multi-frame accumulation inside wider D435 frame
    EMPTY_SPOT_DEPART_SEC = 0.50
    WM_DEPART_UNSEEN_SEC = 3.50
    MAX_UNSEEN_TIMEOUT_SEC = 26.0
    APPEARANCE_MATCH_THRESH = 0.86
    MISMATCH_REACT_WINDOW_SEC = 2.8

    def __init__(self) -> None:
        self.tracks: dict[str, TrackedPerson] = {}
        self.appearance_memory: dict[str, np.ndarray] = {}
        self.last_wm_decoded: np.ndarray | None = None
        self.last_wm_surprise: float = 0.5
        self.last_wm_stamp: float = -100.0
        self.last_wm_world_xy: tuple[float, float] | None = None
        self.last_verified_identity: tuple[str, float, float, float] | None = None  # (pid, x, y, stamp)
        self.last_mismatch_stamp: float = -100.0
        self.last_mismatch_from_pid: str = ""

    def reset(self, clear_appearance_memory: bool = True) -> None:
        self.tracks.clear()
        if clear_appearance_memory:
            self.appearance_memory.clear()
        self.last_wm_decoded = None
        self.last_wm_surprise = 0.5
        self.last_wm_stamp = -100.0
        self.last_wm_world_xy = None
        self.last_verified_identity = None
        self.last_mismatch_stamp = -100.0
        self.last_mismatch_from_pid = ""

    def register_appearance(
        self,
        person_id: str,
        appearance_sig: tuple[float, ...] | np.ndarray | None,
        alpha: float = 0.35,
    ) -> None:
        """Store or EMA-update a verified person's outfit/build appearance signature."""
        if not person_id or person_id == "unknown" or appearance_sig is None:
            return
        vec = np.asarray(appearance_sig, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.size == 0 or norm < 1e-6:
            return
        vec = vec / norm
        prev = self.appearance_memory.get(person_id)
        if prev is None or prev.shape != vec.shape:
            self.appearance_memory[person_id] = vec.copy()
        else:
            blended = (1.0 - alpha) * prev + alpha * vec
            bn = float(np.linalg.norm(blended))
            self.appearance_memory[person_id] = (blended / bn) if bn > 1e-6 else vec.copy()

    def _try_appearance_recognition(
        self,
        track: TrackedPerson,
        appearance_sig: tuple[float, ...] | None,
        aggregator: StateAggregator,
    ) -> bool:
        """Tentatively recognize a person from outfit/build appearance when face isn't visible yet."""
        if track.face_verified or appearance_sig is None:
            return False
        best_pid = ""
        best_sim = -1.0
        # Merge local appearance memory + aggregator's persistent person appearance memory
        candidates: dict[str, np.ndarray] = dict(self.appearance_memory)
        agg_app = getattr(aggregator, "appearance_memory", None)
        if isinstance(agg_app, dict):
            for pid, sig in agg_app.items():
                if pid not in candidates and sig is not None:
                    candidates[pid] = np.asarray(sig, dtype=np.float32)

        for pid, mem_sig in candidates.items():
            if not pid or pid == "unknown" or pid in track.rejected_pids:
                continue
            sim = appearance_cosine_similarity(appearance_sig, mem_sig)
            if sim > best_sim:
                best_sim = sim
                best_pid = pid

        if best_pid and best_sim >= self.APPEARANCE_MATCH_THRESH:
            track.resolved_person_id = best_pid
            track.social_mem_id = best_pid
            track.identity_source = "appearance_inferred"
            track.appearance_match_sim = float(best_sim)
            track.face_match_conf = float(np.clip(0.58 + 0.24 * best_sim, 0.58, 0.82))
            return True
        return False

    def reinforce_owner_by_voice_doa(
        self,
        robot_x: float,
        robot_y: float,
        world_bearing_rad: float,
        caller_pid: str,
        now_sec: float,
        max_angle_err_rad: float = 0.50,
    ) -> bool:
        """Cross-modal audio-visual confirmation: a trusted voice aligned with a visible/recent track
        helps confirm who is speaking without oracle peeking."""
        if not caller_pid or caller_pid == "unknown":
            return False
        best_tr: TrackedPerson | None = None
        best_err = max_angle_err_rad
        for tr in self.tracks.values():
            if caller_pid in tr.rejected_pids:
                continue
            tx = tr.x if tr.currently_visible else tr.pred_x
            ty = tr.y if tr.currently_visible else tr.pred_y
            ang = math.atan2(ty - robot_y, tx - robot_x)
            err = abs(_wrap_angle(ang - world_bearing_rad))
            if err <= best_err:
                best_err = err
                best_tr = tr
        if best_tr is not None and not best_tr.face_verified:
            best_tr.resolved_person_id = caller_pid
            best_tr.social_mem_id = caller_pid
            if best_tr.identity_source == "unverified":
                best_tr.identity_source = "wm_inferred"
            best_tr.face_match_conf = max(best_tr.face_match_conf, 0.78)
            self.last_verified_identity = (caller_pid, best_tr.x, best_tr.y, now_sec)
            return True
        return False

    def find_known_person_along_bearing(
        self,
        robot_x: float,
        robot_y: float,
        world_bearing_rad: float,
        max_angle_err_rad: float = 0.65,
    ) -> tuple[str, float, float] | None:
        """Return (person_id, x, y) of the tracked person best aligned with an acoustic DOA ray."""
        best: tuple[str, float, float] | None = None
        best_err = max_angle_err_rad
        for tr in self.tracks.values():
            ang = math.atan2(tr.y - robot_y, tr.x - robot_x)
            err = abs(_wrap_angle(ang - world_bearing_rad))
            if err <= best_err:
                best_err = err
                best = (tr.resolved_person_id, tr.x, tr.y)
        if best is None and self.last_verified_identity is not None:
            pid, px, py, _t = self.last_verified_identity
            ang = math.atan2(py - robot_y, px - robot_x)
            if abs(_wrap_angle(ang - world_bearing_rad)) <= max_angle_err_rad:
                best = (pid, px, py)
        return best

    def update_world_model(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        decoded_state_52d: np.ndarray | None,
        wm_surprise: float,
        now_sec: float,
    ) -> None:
        """Ingest online STORM World Model decoded expectation for identity inference & departure."""
        self.last_wm_surprise = float(np.clip(wm_surprise, 0.0, 1.0))
        self.last_wm_stamp = float(now_sec)
        if decoded_state_52d is None or decoded_state_52d.size < 49:
            self.last_wm_decoded = None
            self.last_wm_world_xy = None
            return
        self.last_wm_decoded = np.asarray(decoded_state_52d, dtype=np.float32).copy()
        s_b = float(self.last_wm_decoded[2])
        c_b = float(self.last_wm_decoded[3])
        if math.hypot(s_b, c_b) >= 0.15:
            d = float(np.clip(self.last_wm_decoded[1], 0.08, 1.0)) * 5.0
            ang = robot_yaw + math.atan2(s_b, c_b)
            self.last_wm_world_xy = (robot_x + d * math.cos(ang), robot_y + d * math.sin(ang))
        else:
            self.last_wm_world_xy = None

    def _compute_frustum_angles(
        self,
        cam_x: float,
        cam_y: float,
        cam_yaw: float,
        cam_pitch: float,
        target_x: float,
        target_y: float,
        target_z: float,
    ) -> tuple[float, float, float, float]:
        """Return (dist_2d, yaw_err, pitch_err, desired_pitch_rad)."""
        dx = target_x - cam_x
        dy = target_y - cam_y
        dist = math.hypot(dx, dy)
        world_yaw = math.atan2(dy, dx)
        yaw_err = _wrap_angle(world_yaw - cam_yaw)
        desired_pitch = math.atan2(target_z - self.CAM_Z_M, max(0.15, dist))
        pitch_err = desired_pitch - cam_pitch
        return dist, yaw_err, pitch_err, desired_pitch

    def _try_wm_identity_inference(
        self, track: TrackedPerson, now_sec: float, aggregator: StateAggregator
    ) -> bool:
        """Infer identity from World Model prediction when trajectory & WM expectations align cleanly."""
        if track.face_verified:
            return False
        wm_fresh = (
            self.last_wm_decoded is not None
            and 0.0 <= (now_sec - self.last_wm_stamp) <= 1.5
            and self.last_wm_surprise <= 0.45
        )
        # 1) Match against last verified identity + STORM WM predicted world location & familiarity
        if wm_fresh and self.last_wm_decoded is not None:
            pred_det = float(np.clip(self.last_wm_decoded[0], 0.0, 1.0))
            pred_stranger = float(np.clip(self.last_wm_decoded[44], 0.0, 1.0))
            pred_fam = float(np.clip(self.last_wm_decoded[48], 0.0, 1.0))
            spatial_match = (
                self.last_wm_world_xy is not None
                and math.hypot(track.x - self.last_wm_world_xy[0], track.y - self.last_wm_world_xy[1]) <= 1.75
            )
            if pred_det >= 0.50 and spatial_match:
                if (
                    self.last_verified_identity is not None
                    and (now_sec - self.last_verified_identity[3]) <= 25.0
                ):
                    prev_pid, px, py, _pt = self.last_verified_identity
                    if prev_pid != "unknown" and math.hypot(track.x - px, track.y - py) <= 3.5:
                        if pred_stranger < 0.45 and pred_fam >= 0.45:
                            track.resolved_person_id = prev_pid
                            track.identity_source = "wm_inferred"
                            track.face_match_conf = float(np.clip(0.55 + 0.35 * (1.0 - self.last_wm_surprise), 0.55, 0.85))
                            return True
                elif pred_stranger < 0.30 and pred_fam >= 0.65 and aggregator.person_memory:
                    # Pick most familiar stored household member if WM strongly predicts familiar resident
                    best_pid = max(
                        aggregator.person_memory.keys(),
                        key=lambda k: aggregator.person_memory[k].get("familiarity", 0.0),
                    )
                    if aggregator.person_memory[best_pid].get("familiarity", 0.0) >= 0.60:
                        track.resolved_person_id = best_pid
                        track.identity_source = "wm_inferred"
                        track.face_match_conf = float(np.clip(0.52 + 0.30 * (1.0 - self.last_wm_surprise), 0.52, 0.82))
                        return True
        return False

    def step_perception(
        self,
        *,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        neck_yaw: float,
        neck_pitch: float,
        now_sec: float,
        dt: float,
        scene_people: Sequence[ScenePersonTruth],
        has_clear_sight: Callable[[float, float, float, float], bool],
        aggregator: StateAggregator,
        allow_initial_body_face_hint: bool = False,
    ) -> PerceptionSummary:
        """Update perceived people from 3D camera frustum, face check, WM inference & departures."""
        cam_x = robot_x + 0.015 * math.cos(robot_yaw)
        cam_y = robot_y + 0.015 * math.sin(robot_yaw)
        cam_yaw = _wrap_angle(robot_yaw + neck_yaw)
        cam_pitch = float(neck_pitch + self.CAM_MOUNT_PITCH_BIAS_RAD)

        just_verified_face = False
        just_inferred_by_wm = False
        just_inferred_by_appearance = False
        just_mismatched_identity = False
        mismatched_from_pid = ""
        rude_approach_detected = False
        seen_slots: set[str] = set()

        for sp in scene_people:
            if not sp.active:
                continue
            z_torso = 0.22 if sp.is_falling else sp.torso_height_m
            z_head = 0.24 if sp.is_falling else sp.head_height_m

            dist, yaw_err, torso_pitch_err, _ = self._compute_frustum_angles(
                cam_x, cam_y, cam_yaw, cam_pitch, sp.x, sp.y, z_torso
            )
            _, face_yaw_err, face_pitch_err, desired_face_pitch = self._compute_frustum_angles(
                cam_x, cam_y, cam_yaw, cam_pitch, sp.x, sp.y, z_head
            )
            clear = has_clear_sight(robot_x, robot_y, sp.x, sp.y)
            # Body is visible if either torso or legs/head fall inside vertical FOV!
            z_low = 0.20
            _, _, low_pitch_err, _ = self._compute_frustum_angles(
                cam_x, cam_y, cam_yaw, cam_pitch, sp.x, sp.y, z_low
            )
            vert_body_ok = (
                abs(torso_pitch_err) <= self.VFOV_HALF_RAD
                or abs(low_pitch_err) <= self.VFOV_HALF_RAD
                or abs(face_pitch_err) <= self.VFOV_HALF_RAD
            )
            body_visible = (
                clear
                and (0.22 <= dist <= self.MAX_DETECT_RANGE_M)
                and (abs(yaw_err) <= self.HFOV_HALF_RAD)
                and vert_body_ok
            )
            if not body_visible:
                continue

            seen_slots.add(sp.slot_key)
            # Face verification: works cleanly across D435 frame (up to 4.6m, front/3/4 profile <= 123 deg,
            # or close side-profile <= 2.0m & <= 146 deg — NEVER reads face through the back of a head at 180 deg!)
            # PLUS multi-frame temporal evidence accumulation when head stays inside wider D435 optical FOV!
            ang_person_to_robot = math.atan2(robot_y - sp.y, robot_x - sp.x)
            person_facing_err = abs(_wrap_angle(ang_person_to_robot - sp.yaw))
            face_oriented = (
                (person_facing_err <= 2.15)
                or (dist <= 2.0 and person_facing_err <= 2.55)
                or sp.is_falling
            )
            face_centered = (
                dist <= self.MAX_FACE_VERIFY_RANGE_M
                and abs(face_yaw_err) <= self.FACE_YAW_TOL_RAD
                and abs(face_pitch_err) <= self.FACE_PITCH_TOL_RAD
                and face_oriented
            )
            face_in_wider_fov = (
                dist <= (self.MAX_FACE_VERIFY_RANGE_M + 0.4)
                and abs(face_yaw_err) <= self.HFOV_HALF_RAD * 0.94
                and abs(face_pitch_err) <= self.VFOV_HALF_RAD * 0.94
                and face_oriented
            )

            tr = self.tracks.get(sp.slot_key)
            if tr is None:
                tr = TrackedPerson(
                    slot_key=sp.slot_key,
                    x=sp.x,
                    y=sp.y,
                    pred_x=sp.x,
                    pred_y=sp.y,
                    first_seen_t=now_sec,
                    last_seen_t=now_sec,
                    prev_dist_m=dist,
                    social_mem_id=f"guest_{sp.slot_key}",
                )
                self.tracks[sp.slot_key] = tr
            else:
                dt_seen = now_sec - tr.last_seen_t
                if 0.04 <= dt_seen <= 2.0:
                    vx = float(np.clip((sp.x - tr.x) / dt_seen, -1.0, 1.0))
                    vy = float(np.clip((sp.y - tr.y) / dt_seen, -1.0, 1.0))
                    tr.vx = 0.6 * tr.vx + 0.4 * vx
                    tr.vy = 0.6 * tr.vy + 0.4 * vy
                    tr.closing_speed_mps = float((tr.prev_dist_m - dist) / dt_seen)
                else:
                    tr.closing_speed_mps = 0.0
                tr.x, tr.y = sp.x, sp.y
                tr.pred_x, tr.pred_y = sp.x, sp.y
                tr.last_seen_t = now_sec
                tr.prev_dist_m = dist

            if face_in_wider_fov:
                tr.face_evidence_sec += dt
            else:
                tr.face_evidence_sec = max(0.0, tr.face_evidence_sec - 0.5 * dt)
            face_visible = face_centered or (face_in_wider_fov and tr.face_evidence_sec >= self.FACE_TEMPORAL_VERIFY_SEC)

            tr.currently_visible = True
            tr.body_in_fov = True
            tr.face_in_fov = face_visible
            tr.is_falling_seen = sp.is_falling
            tr.empty_check_sec = 0.0
            tr.wm_absent_sec = 0.0
            sp_sig = sp.appearance_sig if sp.appearance_sig is not None else default_appearance_signature(
                sp.true_person_id if (not sp.is_stranger and sp.true_person_id != "unknown") else f"stranger_{sp.slot_key}"
            )
            tr.appearance_sig = sp_sig

            # Identity resolution: (1) Direct face verification (with lookalike mismatch check!),
            # (2) Appearance Re-ID continuous recognition, OR (3) WM prediction inference!
            if face_visible or (allow_initial_body_face_hint and dist <= 2.4 and abs(yaw_err) <= 0.25):
                was_verified = tr.face_verified
                prev_source = tr.identity_source
                prev_pid = tr.resolved_person_id
                actual_pid = "unknown" if (sp.is_stranger or sp.true_person_id == "unknown") else sp.true_person_id

                # Detect lookalike / mistaken-identity mismatch when tentative assumption clashes with verified face!
                if (
                    prev_source in ("appearance_inferred", "wm_inferred")
                    and prev_pid != "unknown"
                    and actual_pid != prev_pid
                ):
                    just_mismatched_identity = True
                    mismatched_from_pid = prev_pid
                    tr.rejected_pids.add(prev_pid)
                    tr.mismatched_from_pid = prev_pid
                    tr.mismatch_stamp = now_sec
                    self.last_mismatch_stamp = now_sec
                    self.last_mismatch_from_pid = prev_pid

                tr.face_verified = True
                tr.identity_source = "face_verified"
                if actual_pid == "unknown":
                    tr.resolved_person_id = "unknown"
                    tr.social_mem_id = f"guest_{sp.slot_key}"
                    tr.face_match_conf = 0.20
                else:
                    tr.resolved_person_id = actual_pid
                    tr.social_mem_id = actual_pid
                    tr.face_match_conf = 0.94
                    self.last_verified_identity = (actual_pid, sp.x, sp.y, now_sec)
                    # Learn/update appearance signature ONLY after genuine face verification!
                    self.register_appearance(actual_pid, sp_sig)
                    if hasattr(aggregator, "register_person_appearance"):
                        aggregator.register_person_appearance(actual_pid, sp_sig)
                if not was_verified:
                    just_verified_face = True
            elif tr.identity_source == "unverified":
                # Priority: (2a) Fresh STORM WM expectation first, (2b) Appearance Re-ID continuous tracking!
                if self._try_wm_identity_inference(tr, now_sec, aggregator):
                    tr.social_mem_id = tr.resolved_person_id
                    just_inferred_by_wm = True
                elif self._try_appearance_recognition(tr, sp_sig, aggregator):
                    just_inferred_by_appearance = True

            # Detect overly intrusive / rude rapid approach into personal space (< 0.72m)
            if tr.closing_speed_mps >= 0.48 and dist <= 0.78 and not sp.is_falling:
                rude_approach_detected = True

        # Update unseen tracks & check departure via (a) empty-spot exploration or (b) World Model!
        departed_keys: list[str] = []
        wm_fresh = self.last_wm_decoded is not None and 0.0 <= (now_sec - self.last_wm_stamp) <= 1.5
        wm_pred_det = float(np.clip(self.last_wm_decoded[0], 0.0, 1.0)) if (wm_fresh and self.last_wm_decoded is not None) else 0.5

        for key, tr in self.tracks.items():
            if key in seen_slots:
                continue
            tr.currently_visible = False
            tr.body_in_fov = False
            tr.face_in_fov = False
            unseen_age = max(0.0, now_sec - tr.last_seen_t)

            # Predicted expected location of unseen person (wall-clipped kinematic extrapolation!)
            horizon = min(unseen_age, 4.5)
            cand_px = tr.x + tr.vx * horizon * 0.65
            cand_py = tr.y + tr.vy * horizon * 0.65
            if has_clear_sight(tr.x, tr.y, cand_px, cand_py):
                pred_x, pred_y = cand_px, cand_py
            else:
                pred_x, pred_y = tr.x, tr.y
            tr.pred_x, tr.pred_y = pred_x, pred_y

            # (a) Exploration negative observation: robot looks directly at predicted spot and nobody is there!
            dist_p, yaw_err_p, pitch_err_p, _ = self._compute_frustum_angles(
                cam_x, cam_y, cam_yaw, cam_pitch, pred_x, pred_y, 0.90
            )
            if (
                dist_p <= 3.8
                and abs(yaw_err_p) <= self.HFOV_HALF_RAD * 0.85
                and abs(pitch_err_p) <= self.VFOV_HALF_RAD
                and has_clear_sight(robot_x, robot_y, pred_x, pred_y)
            ):
                tr.empty_check_sec += dt
            else:
                tr.empty_check_sec = max(0.0, tr.empty_check_sec - 0.5 * dt)

            # (b) World Model departure confirmation: WM predicts absence with low surprise
            if wm_fresh and wm_pred_det < 0.22 and self.last_wm_surprise < 0.55:
                tr.wm_absent_sec += dt
            else:
                tr.wm_absent_sec = max(0.0, tr.wm_absent_sec - 0.25 * dt)

            if (
                tr.empty_check_sec >= self.EMPTY_SPOT_DEPART_SEC
                or (unseen_age >= self.WM_DEPART_UNSEEN_SEC and tr.wm_absent_sec >= 1.2)
                or unseen_age >= self.MAX_UNSEEN_TIMEOUT_SEC
            ):
                departed_keys.append(key)

        for key in departed_keys:
            self.tracks.pop(key, None)

        # Locate tracked owner (elder_01 / owner role) independently so closer strangers NEVER hide the owner!
        owner_track: TrackedPerson | None = None
        for tr in self.tracks.values():
            if tr.resolved_person_id != "unknown" and tr.identity_source in ("face_verified", "wm_inferred", "appearance_inferred"):
                role_t = aggregator.get_person_role(tr.resolved_person_id) if hasattr(aggregator, "get_person_role") else "visitor"
                if role_t == "owner" or tr.resolved_person_id == "elder_01":
                    if owner_track is None or (tr.currently_visible and not owner_track.currently_visible):
                        owner_track = tr
        owner_visible = bool(owner_track is not None and owner_track.currently_visible)
        owner_pred_xy = (
            (owner_track.x, owner_track.y)
            if owner_visible and owner_track is not None
            else ((owner_track.pred_x, owner_track.pred_y) if owner_track is not None else None)
        )
        owner_dist_m = (
            math.hypot(owner_pred_xy[0] - robot_x, owner_pred_xy[1] - robot_y)
            if owner_pred_xy is not None
            else 9.9
        )

        # Build complete situational people map (WHO is around & WHERE they are/predicted to be)
        # and count unendorsed strangers vs habituated/owner-endorsed visitors!
        visible_tracks = [t for t in self.tracks.values() if t.currently_visible]
        unverified_vis = [t for t in visible_tracks if t.identity_source == "unverified"]
        unverified_track = (
            min(unverified_vis, key=lambda t: math.hypot(t.x - robot_x, t.y - robot_y))
            if unverified_vis
            else None
        )
        unver_bearing, unver_face_pitch = 0.0, 0.0
        if unverified_track is not None:
            z_u = 0.24 if unverified_track.is_falling_seen else 1.50
            _, _, _, unver_face_pitch = self._compute_frustum_angles(
                cam_x, cam_y, cam_yaw, cam_pitch, unverified_track.x, unverified_track.y, z_u
            )
            unver_bearing = _wrap_angle(math.atan2(unverified_track.y - robot_y, unverified_track.x - robot_x) - robot_yaw)

        unendorsed_strangers = 0
        endorsed_visitors = 0
        people_map: list[dict[str, Any]] = []
        for tr in self.tracks.values():
            px_m = tr.x if tr.currently_visible else tr.pred_x
            py_m = tr.y if tr.currently_visible else tr.pred_y
            d_m = math.hypot(px_m - robot_x, py_m - robot_y)
            mem_key = tr.resolved_person_id if tr.resolved_person_id != "unknown" else tr.social_mem_id
            if mem_key and mem_key in aggregator.person_memory:
                m_int, m_fam = aggregator.get_person_memory(mem_key, face_match_conf=1.0)
            elif tr.resolved_person_id != "unknown" and tr.identity_source in ("face_verified", "wm_inferred", "appearance_inferred"):
                m_int, m_fam = aggregator.get_person_memory(tr.resolved_person_id, face_match_conf=tr.face_match_conf)
            else:
                m_int, m_fam = 0.15, 0.0
            is_owner_tr = (tr is owner_track)
            if not is_owner_tr:
                if tr.owner_endorsed or m_int >= 0.48:
                    endorsed_visitors += 1
                elif tr.resolved_person_id == "unknown" or tr.identity_source == "unverified" or m_int < 0.35:
                    unendorsed_strangers += 1
            people_map.append(
                {
                    "slot": tr.slot_key,
                    "id": tr.resolved_person_id,
                    "mem_id": mem_key,
                    "source": tr.identity_source,
                    "visible": bool(tr.currently_visible),
                    "x": round(px_m, 2),
                    "y": round(py_m, 2),
                    "dist_m": round(d_m, 2),
                    "unseen_sec": round(max(0.0, now_sec - tr.last_seen_t), 1),
                    "intimacy": round(m_int, 2),
                    "familiarity": round(m_fam, 2),
                    "owner_endorsed": bool(tr.owner_endorsed),
                    "falling": bool(tr.is_falling_seen),
                }
            )

        # Select primary perceived person:
        #   0) Visually falling person ALWAYS #1!
        #   1) Recognized owner right nearby (<= 3.2m) NEVER hidden behind a bystander stranger!
        #   2) Closest currently visible person, else most recently seen track!
        primary: TrackedPerson | None = None
        if visible_tracks:
            primary = min(
                visible_tracks,
                key=lambda t: (
                    0 if t.is_falling_seen else 1,
                    0 if (t is owner_track and math.hypot(t.x - robot_x, t.y - robot_y) <= 3.2) else 1,
                    math.hypot(t.x - robot_x, t.y - robot_y),
                ),
            )
        elif self.tracks:
            primary = max(self.tracks.values(), key=lambda t: (1 if t.is_falling_seen else 0, t.last_seen_t))

        mismatch_active = bool(0.0 <= (now_sec - self.last_mismatch_stamp) <= self.MISMATCH_REACT_WINDOW_SEC)
        if primary is not None:
            z_head_p = 0.24 if primary.is_falling_seen else 1.50
            p_dist, p_face_yaw_err, p_face_pitch_err, p_desired_pitch = self._compute_frustum_angles(
                cam_x, cam_y, cam_yaw, cam_pitch, primary.x, primary.y, z_head_p
            )
            p_bearing = _wrap_angle(math.atan2(primary.y - robot_y, primary.x - robot_x) - robot_yaw)
            return PerceptionSummary(
                perceived_num_people=len(self.tracks),
                visible_num_people=len(visible_tracks),
                primary=primary,
                primary_visible=primary.currently_visible,
                primary_dist_m=p_dist,
                primary_bearing_rad=p_bearing,
                primary_face_pitch_rad=p_desired_pitch,
                primary_face_yaw_err=p_face_yaw_err,
                primary_face_pitch_err=p_face_pitch_err,
                just_verified_face=just_verified_face,
                just_inferred_by_wm=just_inferred_by_wm,
                departed_count=len(departed_keys),
                rude_approach_detected=rude_approach_detected,
                just_inferred_by_appearance=just_inferred_by_appearance,
                just_mismatched_identity=just_mismatched_identity,
                mismatched_from_pid=mismatched_from_pid or (self.last_mismatch_from_pid if mismatch_active else ""),
                mismatch_active=mismatch_active,
                owner_track=owner_track,
                owner_visible=owner_visible,
                owner_dist_m=owner_dist_m,
                owner_pred_xy=owner_pred_xy,
                unverified_track=unverified_track,
                unverified_bearing_rad=unver_bearing,
                unverified_face_pitch_rad=unver_face_pitch,
                unendorsed_stranger_count=unendorsed_strangers,
                endorsed_visitor_count=endorsed_visitors,
                people_map=people_map,
            )

        return PerceptionSummary(
            perceived_num_people=0,
            visible_num_people=0,
            primary=None,
            primary_visible=False,
            primary_dist_m=5.0,
            primary_bearing_rad=0.0,
            primary_face_pitch_rad=0.0,
            primary_face_yaw_err=0.0,
            primary_face_pitch_err=0.0,
            just_verified_face=False,
            just_inferred_by_wm=False,
            departed_count=len(departed_keys),
            rude_approach_detected=False,
            just_inferred_by_appearance=False,
            just_mismatched_identity=just_mismatched_identity,
            mismatched_from_pid=mismatched_from_pid or (self.last_mismatch_from_pid if mismatch_active else ""),
            mismatch_active=mismatch_active,
            owner_track=None,
            owner_visible=False,
            owner_dist_m=9.9,
            owner_pred_xy=None,
            unverified_track=None,
            unverified_bearing_rad=0.0,
            unverified_face_pitch_rad=0.0,
            unendorsed_stranger_count=0,
            endorsed_visitor_count=0,
            people_map=[],
        )

    def build_social_cues(
        self,
        robot_x: float,
        robot_y: float,
        aggregator: StateAggregator,
        fallback_intimacy: float = 0.15,
        fallback_familiarity: float = 0.0,
    ) -> list[PersonCue]:
        """Build continuous PersonCues STRICTLY from visually perceived tracks (NO unseen oracle!).

        - `face_verified` / `wm_inferred` known people use their stored relationship memory.
        - `appearance_inferred` tentatively uses the matched person's memory (slightly discounted)
          so Mobi smoothly tracks known people from behind, yet immediately flips to wary stranger
          if subsequent face verification reveals a lookalike mismatch!
        - `face_verified` unknown guests who have built calm-interaction familiarity OR owner-endorsement
          use their learned local guest memory (`social_mem_id`) so wariness toward them drops naturally!
        - `unverified` people stay wary/unknown until identity is resolved.
        """
        cues: list[PersonCue] = []
        for tr in self.tracks.values():
            px = tr.x if tr.currently_visible else tr.pred_x
            py = tr.y if tr.currently_visible else tr.pred_y
            dist = math.hypot(px - robot_x, py - robot_y)
            if tr.identity_source in ("face_verified", "wm_inferred") and tr.resolved_person_id != "unknown":
                intimacy, fam = aggregator.get_person_memory(tr.resolved_person_id, face_match_conf=tr.face_match_conf)
                is_stranger = False
            elif tr.identity_source == "appearance_inferred" and tr.resolved_person_id != "unknown":
                intimacy, fam = aggregator.get_person_memory(tr.resolved_person_id, face_match_conf=tr.face_match_conf)
                intimacy *= 0.92
                fam *= 0.88
                is_stranger = False
            elif tr.identity_source == "unverified":
                # Unidentified person: keep cautious until face is checked or appearance/WM infers identity!
                intimacy, fam = min(0.20, fallback_intimacy), 0.0
                is_stranger = True
            else:
                # Verified stranger: check if repeated calm interaction or owner-endorsement lowered wariness!
                mem_entry = aggregator.person_memory.get(tr.social_mem_id) if tr.social_mem_id else None
                if isinstance(mem_entry, dict):
                    intimacy = float(mem_entry.get("intimacy", 0.15))
                    fam = float(mem_entry.get("familiarity", 0.0))
                    is_stranger = bool(intimacy < 0.45 and not tr.owner_endorsed)
                else:
                    intimacy, fam = 0.15, 0.0
                    is_stranger = True
            cues.append(
                PersonCue(
                    intimacy=intimacy,
                    familiarity=fam,
                    distance_m=dist,
                    is_stranger=is_stranger,
                )
            )
        return cues

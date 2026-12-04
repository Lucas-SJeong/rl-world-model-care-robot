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
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from rl_training.common.affective_model import PersonCue
from rl_training.common.schema import MOBI_D435_MIN_DEPTH_M, MOBI_D435_Z_M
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


@dataclass
class TrackedPerson:
    """Robot's internal belief about one visually perceived person."""

    slot_key: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    currently_visible: bool = True
    body_in_fov: bool = True
    face_in_fov: bool = False
    face_verified: bool = False
    identity_source: str = "unverified"  # "unverified" | "face_verified" | "wm_inferred"
    resolved_person_id: str = "unknown"
    face_match_conf: float = 0.15
    is_falling_seen: bool = False
    empty_check_sec: float = 0.0
    wm_absent_sec: float = 0.0
    prev_dist_m: float = 5.0
    closing_speed_mps: float = 0.0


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


class PerceivedPeopleTracker:
    """Tracks perceived people count, 3D face verification, WM identity inference & departures."""

    # Exact CAD RealSense D435 optical geometry on 06_head_frame (above 4.3" LCD, level mount)
    CAM_Z_M = MOBI_D435_Z_M  # 0.436m above floor
    CAM_MOUNT_PITCH_BIAS_RAD = 0.0  # Level D435 mount aimed by STS3215 tilt servo (-35..+30 deg)
    HFOV_HALF_RAD = math.radians(34.7)  # D435 RGB HFOV 69.4 deg
    VFOV_HALF_RAD = math.radians(29.0)  # D435 vertical FOV 58 deg half-angle
    MIN_DEPTH_RANGE_M = MOBI_D435_MIN_DEPTH_M  # 0.28m minimum stereo depth range
    MAX_DETECT_RANGE_M = 4.6
    MAX_FACE_VERIFY_RANGE_M = 3.6
    FACE_YAW_TOL_RAD = 0.36
    FACE_PITCH_TOL_RAD = 0.34
    EMPTY_SPOT_DEPART_SEC = 0.50
    WM_DEPART_UNSEEN_SEC = 3.50
    MAX_UNSEEN_TIMEOUT_SEC = 18.0

    def __init__(self) -> None:
        self.tracks: dict[str, TrackedPerson] = {}
        self.last_wm_decoded: np.ndarray | None = None
        self.last_wm_surprise: float = 0.5
        self.last_wm_stamp: float = -100.0
        self.last_wm_world_xy: tuple[float, float] | None = None
        self.last_verified_identity: tuple[str, float, float, float] | None = None  # (pid, x, y, stamp)

    def reset(self) -> None:
        self.tracks.clear()
        self.last_wm_decoded = None
        self.last_wm_surprise = 0.5
        self.last_wm_stamp = -100.0
        self.last_wm_world_xy = None
        self.last_verified_identity = None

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
            # Face verification requires aiming the camera (2-axis neck yaw + pitch!) at the person's head!
            ang_person_to_robot = math.atan2(robot_y - sp.y, robot_x - sp.x)
            person_facing_err = abs(_wrap_angle(ang_person_to_robot - sp.yaw))
            # Face readable if person roughly faces robot (< 115 deg) OR robot gets close/side-profile (< 2.2m) or fallen
            face_oriented = (person_facing_err <= 2.0) or (dist <= 2.2) or sp.is_falling
            face_visible = (
                dist <= self.MAX_FACE_VERIFY_RANGE_M
                and abs(face_yaw_err) <= self.FACE_YAW_TOL_RAD
                and abs(face_pitch_err) <= self.FACE_PITCH_TOL_RAD
                and face_oriented
            )

            tr = self.tracks.get(sp.slot_key)
            if tr is None:
                tr = TrackedPerson(
                    slot_key=sp.slot_key,
                    x=sp.x,
                    y=sp.y,
                    first_seen_t=now_sec,
                    last_seen_t=now_sec,
                    prev_dist_m=dist,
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
                tr.last_seen_t = now_sec
                tr.prev_dist_m = dist

            tr.currently_visible = True
            tr.body_in_fov = True
            tr.face_in_fov = face_visible
            tr.is_falling_seen = sp.is_falling
            tr.empty_check_sec = 0.0
            tr.wm_absent_sec = 0.0

            # Identity resolution: (1) Direct face verification, OR (2) WM prediction inference!
            if face_visible or (allow_initial_body_face_hint and dist <= 2.4 and abs(yaw_err) <= 0.25):
                was_verified = tr.face_verified
                tr.face_verified = True
                tr.identity_source = "face_verified"
                if sp.is_stranger or sp.true_person_id == "unknown":
                    tr.resolved_person_id = "unknown"
                    tr.face_match_conf = 0.20
                else:
                    tr.resolved_person_id = sp.true_person_id
                    tr.face_match_conf = 0.92
                    self.last_verified_identity = (sp.true_person_id, sp.x, sp.y, now_sec)
                if not was_verified:
                    just_verified_face = True
            elif tr.identity_source == "unverified":
                if self._try_wm_identity_inference(tr, now_sec, aggregator):
                    just_inferred_by_wm = True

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

            # Predicted expected location of unseen person
            horizon = min(unseen_age, 4.0)
            pred_x = tr.x + tr.vx * horizon * 0.65
            pred_y = tr.y + tr.vy * horizon * 0.65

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

        # Select primary perceived person (prefer currently visible closest person, else most recent)
        visible_tracks = [t for t in self.tracks.values() if t.currently_visible]
        primary: TrackedPerson | None = None
        if visible_tracks:
            primary = min(visible_tracks, key=lambda t: math.hypot(t.x - robot_x, t.y - robot_y))
        elif self.tracks:
            primary = max(self.tracks.values(), key=lambda t: t.last_seen_t)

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

        Unverified people (face not checked & not inferred by WM) are treated as wary/unknown
        so the robot never prematurely drops caution before verifying identity!
        """
        cues: list[PersonCue] = []
        for tr in self.tracks.values():
            dist = math.hypot(tr.x - robot_x, tr.y - robot_y)
            if tr.identity_source in ("face_verified", "wm_inferred") and tr.resolved_person_id != "unknown":
                intimacy, fam = aggregator.get_person_memory(tr.resolved_person_id, face_match_conf=tr.face_match_conf)
                is_stranger = False
            elif tr.identity_source == "unverified":
                # Unidentified person: keep cautious until face is checked or WM infers identity!
                intimacy, fam = min(0.20, fallback_intimacy), 0.0
                is_stranger = True
            else:
                # Verified unknown stranger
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

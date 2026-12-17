"""Multi-modal POMDP Elder Belief Tracker (Camera Memory + Mic Acoustics + STORM World Model).

Strict Option-B Realism (NO wall-hacking):
  - Never reads ground-truth elder coordinates while occluded behind a wall.
  - Fuses only onboard signals available to Mobi:
      1. Last visually observed elder position & walking velocity (kinematic trajectory extrapolation)
      2. Microphone impact sound ("thud") / distress bearing projected into candidate rooms behind walls
      3. Online STORM World Model decoded state prediction (rel_dist, bearing, fall_prob) & predicted path
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class BeliefEstimate:
    x: float
    y: float
    confidence: float
    source: str  # "visual" | "sound+wm" | "sound+memory" | "sound" | "wm+memory" | "memory" | "wm" | "none"
    fall_suspicion: float  # [0.0 .. 1.0] probability that an unseen fall happened near (x, y)


class ElderBeliefTracker:
    """Estimates elder position & expected trajectory during wall/obstacle occlusion."""

    def __init__(self, room_candidates: list[tuple[str, float, float]] | None = None) -> None:
        self.room_candidates = room_candidates or []
        self.reset()

    def reset(self) -> None:
        # 1) Visual memory + kinematic trajectory
        self.currently_visible: bool = False
        self.has_seen_elder: bool = False
        self.last_seen_x: float = 0.0
        self.last_seen_y: float = 0.0
        self.last_seen_vx: float = 0.0
        self.last_seen_vy: float = 0.0
        self.last_seen_time: float = -100.0

        # 2) Microphone acoustic localization (e.g. fall thud behind a wall)
        self.sound_target_x: float = 0.0
        self.sound_target_y: float = 0.0
        self.sound_time: float = -100.0
        self.sound_bearing_world: float = 0.0
        self.sound_level: float = 0.0
        self.acoustic_suspicion: float = 0.0
        self.searched_sound_spots: list[tuple[float, float]] = []

        # 3) Online STORM World Model decoded prediction & imagined trajectory
        self.wm_pred_x: float = 0.0
        self.wm_pred_y: float = 0.0
        self.wm_pred_conf: float = 0.0
        self.wm_pred_fall_prob: float = 0.0
        self.wm_pred_time: float = -100.0
        self.wm_pred_path: list[tuple[float, float]] = []

        # 4) Directional name-call ("모비야") DOA localization (non-emergency!)
        self.call_target_x: float = 0.0
        self.call_target_y: float = 0.0
        self.call_time: float = -100.0
        self.call_bearing_world: float = 0.0
        self.call_confidence: float = 0.0
        self.call_hint_pid: str = "unknown"

    def update_visual(self, x: float, y: float, now_sec: float, is_falling: bool = False) -> None:
        """Called ONLY when camera has unobstructed line-of-sight (`visible == True`)."""
        if self.has_seen_elder:
            dt = now_sec - self.last_seen_time
            if 0.05 <= dt <= 2.0:
                vx = float(np.clip((x - self.last_seen_x) / dt, -0.8, 0.8))
                vy = float(np.clip((y - self.last_seen_y) / dt, -0.8, 0.8))
                self.last_seen_vx = 0.65 * self.last_seen_vx + 0.35 * vx
                self.last_seen_vy = 0.65 * self.last_seen_vy + 0.35 * vy
            elif dt > 2.0:
                self.last_seen_vx *= 0.3
                self.last_seen_vy *= 0.3
        self.currently_visible = True
        self.has_seen_elder = True
        self.last_seen_x = float(x)
        self.last_seen_y = float(y)
        self.last_seen_time = float(now_sec)
        if is_falling:
            self.acoustic_suspicion = 1.0
        else:
            # Visual confirmation of healthy standing elder clears old acoustic fall alarm
            self.acoustic_suspicion *= 0.2

    def mark_occluded(self) -> None:
        self.currently_visible = False

    def predict_kinematic_pose(self, now_sec: float, planner: Any = None) -> tuple[float, float, float]:
        """Extrapolates elder's expected position along last observed walking direction."""
        if not self.has_seen_elder:
            return 0.0, 0.0, 0.0
        age = max(0.0, now_sec - self.last_seen_time)
        horizon = min(age, 5.0)
        # Damped linear extrapolation (elder stops or stays in same room after a few seconds)
        px = self.last_seen_x + self.last_seen_vx * horizon * 0.7
        py = self.last_seen_y + self.last_seen_vy * horizon * 0.7
        if planner is not None and not planner.has_clear_wall_sight(self.last_seen_x, self.last_seen_y, px, py):
            # Never extrapolate through a solid wall
            px, py = self.last_seen_x, self.last_seen_y
        conf = float(np.exp(-age / 22.0))
        return px, py, conf

    def update_from_sound(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        sound_bearing_rad: float,
        noise_level: float,
        now_sec: float,
        planner: Any = None,
        is_distress_cue: bool = False,
    ) -> tuple[float, float]:
        """Localize a sudden loud sound (e.g. fall thud behind a wall) into a candidate room target
        using ONLY robot pose, acoustic bearing, map structure, and prior visual memory."""
        world_ang = robot_yaw + sound_bearing_rad
        self.sound_bearing_world = world_ang
        self.sound_level = float(np.clip(noise_level, 0.0, 1.0))
        self.sound_time = float(now_sec)
        self.searched_sound_spots.clear()

        if noise_level >= 0.65 or is_distress_cue:
            boost = 0.85 if is_distress_cue else 0.75
            self.acoustic_suspicion = max(self.acoustic_suspicion, boost)

        # Score candidate rooms (if multi-room house) along the acoustic cone
        mem_x, mem_y, mem_conf = self.predict_kinematic_pose(now_sec, planner)
        best_pt: tuple[float, float] | None = None
        best_score = -1e9

        if self.room_candidates:
            for _rname, rx, ry in self.room_candidates:
                dist = math.hypot(rx - robot_x, ry - robot_y)
                if dist < 0.8:
                    continue
                ang_to_room = math.atan2(ry - robot_y, rx - robot_x)
                ang_err = abs((ang_to_room - world_ang + math.pi) % (2.0 * math.pi) - math.pi)
                # Acoustic alignment score (sharp preference for rooms along sound direction)
                align = math.cos(ang_err)
                if ang_err > 0.85:  # > ~49 deg off bearing
                    align -= 1.0
                # If elder isn't currently visible, prefer rooms occluded by a wall or further away
                behind_wall_bonus = 0.0
                if planner is not None and not self.currently_visible:
                    if not planner.has_clear_wall_sight(robot_x, robot_y, rx, ry):
                        behind_wall_bonus = 0.25
                # Prior memory consistency (elder likely stayed near last seen area!)
                mem_bonus = 0.0
                if mem_conf > 0.15:
                    d_mem = math.hypot(rx - mem_x, ry - mem_y)
                    mem_bonus = mem_conf * 0.45 * math.exp(-d_mem / 4.5)
                score = 2.2 * align + behind_wall_bonus + mem_bonus - 0.03 * dist
                if score > best_score:
                    best_score = score
                    best_pt = (rx, ry)

        if best_pt is None:
            # Single-room fallback: project along acoustic ray 2.5m ahead (clamped to free cell)
            est_d = 3.2 if planner is not None else 2.2
            tx = robot_x + est_d * math.cos(world_ang)
            ty = robot_y + est_d * math.sin(world_ang)
            if planner is not None:
                gx, gy = planner.world_to_grid(tx, ty)
                tx, ty = planner.grid_to_world(gx, gy)
            else:
                tx = float(np.clip(tx, -2.5, 2.5))
                ty = float(np.clip(ty, -2.5, 2.5))
            best_pt = (tx, ty)

        self.sound_target_x, self.sound_target_y = best_pt
        return best_pt

    def update_from_name_call(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        call_bearing_rad: float,
        now_sec: float,
        planner: Any = None,
        known_person_hint_xy: tuple[str, float, float] | None = None,
    ) -> tuple[float, float]:
        """Infer caller's likely room/position when Mobi hears its name ("모비야") via DOA + memory.

        Strictly non-oracle: fuses ONLY robot pose, ReSpeaker XVF3800 DOA bearing, room candidates,
        and previously observed visual/WM person memory (does NOT raise fall suspicion!).
        """
        world_ang = robot_yaw + call_bearing_rad
        self.call_bearing_world = world_ang
        self.call_time = float(now_sec)
        self.call_confidence = 0.85
        self.call_hint_pid = "unknown"

        # 1) If a recently observed/tracked person aligns closely with the DOA ray, anchor near them!
        if known_person_hint_xy is not None:
            h_pid, hx, hy = known_person_hint_xy
            ang = math.atan2(hy - robot_y, hx - robot_x)
            ang_err = abs((ang - world_ang + math.pi) % (2.0 * math.pi) - math.pi)
            if ang_err <= 0.65:
                self.call_target_x, self.call_target_y = float(hx), float(hy)
                self.call_hint_pid = str(h_pid or "unknown")
                return self.call_target_x, self.call_target_y

        # 2) Otherwise score candidate rooms along the DOA cone combined with prior kinematic memory
        mem_x, mem_y, mem_conf = self.predict_kinematic_pose(now_sec, planner)
        best_pt: tuple[float, float] | None = None
        best_score = -1e9
        if self.room_candidates:
            for _rname, rx, ry in self.room_candidates:
                dist = math.hypot(rx - robot_x, ry - robot_y)
                if dist < 0.7:
                    continue
                ang_to_room = math.atan2(ry - robot_y, rx - robot_x)
                ang_err = abs((ang_to_room - world_ang + math.pi) % (2.0 * math.pi) - math.pi)
                align = math.cos(ang_err)
                if ang_err > 0.80:
                    align -= 1.1
                mem_bonus = 0.0
                if mem_conf > 0.15:
                    d_mem = math.hypot(rx - mem_x, ry - mem_y)
                    mem_bonus = mem_conf * 0.40 * math.exp(-d_mem / 4.5)
                score = 2.3 * align + mem_bonus - 0.04 * dist
                if score > best_score:
                    best_score = score
                    best_pt = (rx, ry)

        if best_pt is None:
            est_d = 2.8 if planner is not None else 2.0
            tx = robot_x + est_d * math.cos(world_ang)
            ty = robot_y + est_d * math.sin(world_ang)
            if planner is not None:
                gx, gy = planner.world_to_grid(tx, ty)
                tx, ty = planner.grid_to_world(gx, gy)
            else:
                tx = float(np.clip(tx, -2.5, 2.5))
                ty = float(np.clip(ty, -2.5, 2.5))
            best_pt = (tx, ty)

        self.call_target_x, self.call_target_y = best_pt
        return best_pt

    def clear_name_call(self) -> None:
        self.call_confidence = 0.0
        self.call_time = -100.0

    def update_from_world_model(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        decoded_state_52d: np.ndarray | None,
        wm_surprise: float,
        now_sec: float,
        future_decoded_seq: list[np.ndarray] | None = None,
    ) -> None:
        """Ingest online STORM World Model decoded predictions (52D state & imagined future trajectory)."""
        if decoded_state_52d is None or decoded_state_52d.size < 12:
            return
        pred_det = float(np.clip(decoded_state_52d[0], 0.0, 1.0))
        pred_dist = float(np.clip(decoded_state_52d[1], 0.08, 1.0)) * 5.0
        pred_sin = float(decoded_state_52d[2])
        pred_cos = float(decoded_state_52d[3])
        pred_fall = float(np.clip(decoded_state_52d[8], 0.0, 1.0))
        vec_norm = math.hypot(pred_sin, pred_cos)
        if vec_norm < 0.15:
            return
        pred_bearing = math.atan2(pred_sin, pred_cos)
        world_ang = robot_yaw + pred_bearing
        wx = robot_x + pred_dist * math.cos(world_ang)
        wy = robot_y + pred_dist * math.sin(world_ang)

        # Confidence scales with predicted presence and inverse world-model surprise
        conf = pred_det * float(np.clip(1.0 - 0.55 * wm_surprise, 0.10, 0.90))
        self.wm_pred_x = float(wx)
        self.wm_pred_y = float(wy)
        self.wm_pred_conf = float(conf)
        self.wm_pred_fall_prob = float(pred_fall)
        self.wm_pred_time = float(now_sec)

        # Decode imagined future trajectory points (skip index 0 when it duplicates decoded_state_52d)
        path_pts: list[tuple[float, float]] = [(wx, wy)]
        if future_decoded_seq:
            start_idx = 0
            first_st = future_decoded_seq[0]
            if first_st is decoded_state_52d or (
                first_st.size >= 4 and np.allclose(first_st[:4], decoded_state_52d[:4], atol=1e-5)
            ):
                start_idx = 1
            for st in future_decoded_seq[start_idx:]:
                if st.size >= 4 and math.hypot(float(st[2]), float(st[3])) >= 0.15:
                    d_f = float(np.clip(st[1], 0.08, 1.0)) * 5.0
                    b_f = math.atan2(float(st[2]), float(st[3]))
                    path_pts.append(
                        (
                            robot_x + d_f * math.cos(robot_yaw + b_f),
                            robot_y + d_f * math.sin(robot_yaw + b_f),
                        )
                    )
        self.wm_pred_path = path_pts

    def mark_spot_searched(
        self, robot_x: float, robot_y: float, now_sec: float, planner: Any = None
    ) -> None:
        """If robot physically reaches the sound target with clear sight and still doesn't see elder,
        retire that spot and pick the next best room along the acoustic ray."""
        if self.currently_visible or self.acoustic_suspicion < 0.2:
            return
        if math.hypot(self.sound_target_x - robot_x, self.sound_target_y - robot_y) < 1.35:
            if planner is None or planner.has_clear_wall_sight(
                robot_x, robot_y, self.sound_target_x, self.sound_target_y
            ):
                self.searched_sound_spots.append((self.sound_target_x, self.sound_target_y))
                # Pick next unsearched room along the original acoustic direction
                best_next: tuple[float, float] | None = None
                best_score = -1e9
                for _rname, rx, ry in self.room_candidates:
                    if any(math.hypot(rx - sx, ry - sy) < 1.8 for sx, sy in self.searched_sound_spots):
                        continue
                    dist = math.hypot(rx - robot_x, ry - robot_y)
                    ang = math.atan2(ry - robot_y, rx - robot_x)
                    ang_err = abs((ang - self.sound_bearing_world + math.pi) % (2.0 * math.pi) - math.pi)
                    score = 1.5 * math.cos(ang_err) - 0.12 * dist
                    if score > best_score:
                        best_score = score
                        best_next = (rx, ry)
                if best_next is not None:
                    self.sound_target_x, self.sound_target_y = best_next
                else:
                    self.acoustic_suspicion *= 0.4

    def get_belief(self, now_sec: float, planner: Any = None) -> BeliefEstimate:
        """Fuse visual memory + microphone acoustics + STORM WM prediction into one belief target."""
        if self.currently_visible and self.has_seen_elder:
            return BeliefEstimate(
                x=self.last_seen_x,
                y=self.last_seen_y,
                confidence=1.0,
                source="visual",
                fall_suspicion=self.acoustic_suspicion,
            )

        mem_x, mem_y, mem_conf = self.predict_kinematic_pose(now_sec, planner)

        sound_age = now_sec - self.sound_time
        sound_active = (0.0 <= sound_age <= 35.0) and (self.acoustic_suspicion >= 0.25)
        sound_w = (self.acoustic_suspicion * math.exp(-sound_age / 25.0)) if sound_active else 0.0

        wm_age = now_sec - self.wm_pred_time
        wm_w = (self.wm_pred_conf * 0.55) if (0.0 <= wm_age <= 2.5 and self.wm_pred_conf > 0.22) else 0.0
        mem_w = mem_conf * 0.55 if mem_conf > 0.15 else 0.0

        # Use STORM's imagined future trajectory when available to predict where an exited/occluded owner went
        wm_tx, wm_ty = self.wm_pred_x, self.wm_pred_y
        if wm_w > 0.0 and len(self.wm_pred_path) >= 2:
            # Blend current decoded prediction with imagined future position (clamped if behind invalid cell)
            fx, fy = self.wm_pred_path[-1]
            cand_x = 0.45 * wm_tx + 0.55 * fx
            cand_y = 0.45 * wm_ty + 0.55 * fy
            if planner is None or planner.has_clear_wall_sight(wm_tx, wm_ty, cand_x, cand_y):
                wm_tx, wm_ty = cand_x, cand_y

        # Prioritize acoustic room target when a loud fall thud occurred behind a wall
        if sound_w > 0.20:
            # Blend sound room target gently with STORM WM prediction ONLY if WM agrees within same region
            bx, by = self.sound_target_x, self.sound_target_y
            src = "sound"
            if wm_w > 0.15 and math.hypot(wm_tx - bx, wm_ty - by) < 3.0:
                tot = sound_w + wm_w
                bx = (sound_w * bx + wm_w * wm_tx) / tot
                by = (sound_w * by + wm_w * wm_ty) / tot
                src = "sound+wm"
            elif mem_w > 0.20 and math.hypot(mem_x - bx, mem_y - by) < 3.0:
                tot = sound_w + mem_w
                bx = (sound_w * bx + mem_w * mem_x) / tot
                by = (sound_w * by + mem_w * mem_y) / tot
                src = "sound+memory"
            susp = float(np.clip(max(self.acoustic_suspicion, self.wm_pred_fall_prob), 0.0, 1.0))
            return BeliefEstimate(x=bx, y=by, confidence=min(0.95, sound_w + 0.15), source=src, fall_suspicion=susp)

        # Prioritize active non-emergency name-call DOA target when no fall alarm is active
        call_age = now_sec - self.call_time
        call_active = (0.0 <= call_age <= 18.0) and (self.call_confidence >= 0.25)
        if call_active and sound_w <= 0.20:
            bx, by = self.call_target_x, self.call_target_y
            src = "name_call"
            call_w = self.call_confidence * math.exp(-call_age / 14.0)
            if mem_w > 0.20 and math.hypot(mem_x - bx, mem_y - by) < 2.8:
                tot = call_w + mem_w
                bx = (call_w * bx + mem_w * mem_x) / tot
                by = (call_w * by + mem_w * mem_y) / tot
                src = "name_call+memory"
            return BeliefEstimate(
                x=bx,
                y=by,
                confidence=min(0.92, call_w + 0.12),
                source=src,
                fall_suspicion=float(np.clip(self.wm_pred_fall_prob, 0.0, 1.0)),
            )

        # Otherwise combine last-seen kinematic trajectory + STORM WM decoded/imagined prediction
        if mem_w > 0.05 or wm_w > 0.10:
            tot = mem_w + wm_w
            bx = (mem_w * mem_x + wm_w * wm_tx) / tot
            by = (mem_w * mem_y + wm_w * wm_ty) / tot
            src = "wm+memory" if (mem_w > 0.05 and wm_w > 0.10) else ("memory" if mem_w > 0.05 else "wm")
            susp = float(np.clip(max(self.acoustic_suspicion * 0.5, self.wm_pred_fall_prob), 0.0, 1.0))
            return BeliefEstimate(x=bx, y=by, confidence=min(0.85, tot), source=src, fall_suspicion=susp)

        return BeliefEstimate(x=0.0, y=0.0, confidence=0.0, source="none", fall_suspicion=0.0)

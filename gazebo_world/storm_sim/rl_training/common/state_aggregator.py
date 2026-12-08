"""Non-blocking Fixed-Tick Whiteboard state aggregator (60D care_interfaces v1 + Gemma VLM v2 aligned)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rl_training.common.schema import (
    ALL_QWEN_ACTIONS,
    DEPTH_GRID_SIZE,
    MOBI_MAX_LIN_VEL_MPS,
    NECK_PITCH_MAX_RAD,
    NECK_PITCH_MIN_RAD,
    NECK_YAW_LIMIT_RAD,
    STATE_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    GemmaSemanticPacket,
    MicInteractionPacket,
    RpiBasePacket,
    Stm32BodyPacket,
    appearance_cosine_similarity,
    encode_outfit_tags_to_sig,
    encode_room_type,
    get_intimacy_floor,
    infer_person_role,
    is_name_call,
)


class StateAggregator:
    """Collects asynchronous multi-rate updates and builds fixed 10 Hz 60D tensors.

    Directly ingests Gemma/Qwen VLM scene context (9-action + 8D semantic channels), HSEmotion valence,
    YOLO fall level, STM32/ESP32 Touch.gesture & BodyEvent, Whisper/Kanana state,
    per-person intimacy/familiarity & outfit/semantic memory, spatial room familiarity, and online
    STORM world-model prediction surprise (KL).
    """

    UTTERANCE_DECAY_SEC = 15.0
    LOUD_SOUND_DECAY_SEC = 3.0
    NAME_CALL_DECAY_SEC = 10.0
    GEMMA_FRESH_DECAY_SEC = 12.0
    SPATIAL_CELL_M = 0.50

    def __init__(self) -> None:
        self.camera = CameraPerceptionPacket()
        self.stm32 = Stm32BodyPacket()
        self.esp32 = Esp32FacePacket()
        self.rpi = RpiBasePacket()
        self.mic = MicInteractionPacket()
        self.emotion = EmotionInternalState()
        self.gemma = GemmaSemanticPacket()
        self._has_camera = False
        self.person_memory: dict[str, dict[str, Any]] = {}
        self.person_semantic_memory: dict[str, dict[str, Any]] = {}
        self.appearance_memory: dict[str, np.ndarray] = {}
        self.spatial_visits: dict[tuple[int, int], float] = {}
        self.last_affective: Any = None
        self.last_organic_emotion: Any = None
        self.last_owner_interaction_sec: float = 0.0

    def reset(self, now_sec: float = 0.0, clear_memory: bool = True) -> None:
        """Reset all whiteboard slots to safe defaults."""
        self.camera = CameraPerceptionPacket(stamp=now_sec)
        self.stm32 = Stm32BodyPacket(stamp=now_sec)
        self.esp32 = Esp32FacePacket(stamp=now_sec)
        self.rpi = RpiBasePacket(stamp=now_sec)
        self.mic = MicInteractionPacket(stamp=now_sec)
        self.emotion = EmotionInternalState(stamp=now_sec)
        self.gemma = GemmaSemanticPacket(stamp=-100.0)
        self._has_camera = False
        self.last_affective = None
        self.last_organic_emotion = None
        self.last_owner_interaction_sec = float(now_sec)
        if clear_memory:
            self.person_memory.clear()
            self.person_semantic_memory.clear()
            self.appearance_memory.clear()
            self.spatial_visits.clear()

    def register_person_appearance(
        self,
        person_id: str,
        appearance_sig: tuple[float, ...] | np.ndarray | None,
        alpha: float = 0.35,
    ) -> None:
        """Store or EMA-update verified person's outfit/build appearance signature for Re-ID."""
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

    def match_person_by_appearance(
        self,
        appearance_sig: tuple[float, ...] | np.ndarray | None,
        threshold: float = 0.86,
        rejected_pids: set[str] | None = None,
    ) -> tuple[str, float]:
        """Return (best_pid, cosine_sim) if appearance matches a memorized person, else ('unknown', 0.0)."""
        if appearance_sig is None:
            return "unknown", 0.0
        best_pid = "unknown"
        best_sim = 0.0
        rej = rejected_pids or set()
        for pid, mem_sig in self.appearance_memory.items():
            if not pid or pid == "unknown" or pid in rej:
                continue
            sim = appearance_cosine_similarity(appearance_sig, mem_sig)
            if sim > best_sim:
                best_sim = sim
                best_pid = pid
        if best_pid != "unknown" and best_sim >= threshold:
            return best_pid, float(best_sim)
        return "unknown", 0.0

    def seed_familiar_room(self, half_extent: float = 3.0, visit_sec: float = 10.0) -> None:
        """Mark a known home living-room footprint as familiar (env_familiarity ~ 1.0)."""
        n = int(math.ceil(half_extent / self.SPATIAL_CELL_M))
        for ix in range(-n, n + 1):
            for iy in range(-n, n + 1):
                self.spatial_visits[(ix, iy)] = visit_sec
        self.emotion.env_familiarity = 1.0

    def record_spatial_pose(self, x: float, y: float, dt: float = 0.1) -> float:
        """Accumulate residence time at 0.5m cell (+ soft 1.0m neighborhood) and return local env_familiarity in [0, 1].
        Revisiting previously explored areas yields smoothly increasing spatial familiarity & activity confidence."""
        cell = (int(round(x / self.SPATIAL_CELL_M)), int(round(y / self.SPATIAL_CELL_M)))
        inc = max(0.0, dt)
        self.spatial_visits[cell] = self.spatial_visits.get(cell, 0.0) + inc
        # Gently credit immediate 4-neighbors so walking through a room builds realistic room familiarity
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc = (cell[0] + dx, cell[1] + dy)
            self.spatial_visits[nc] = self.spatial_visits.get(nc, 0.0) + inc * 0.35
        visits = self.spatial_visits[cell]
        nbr_vals = [
            self.spatial_visits.get((cell[0] + dx, cell[1] + dy), 0.0)
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        ]
        fam = float(np.clip((visits * 0.55 + float(np.mean(nbr_vals)) * 0.45) / 2.5, 0.0, 1.0))
        self.emotion.env_familiarity = fam
        return fam

    def set_person_role(self, person_id: str, role: str) -> None:
        """Explicitly assign relationship role ('owner' | 'family' | 'visitor' | 'stranger') & enforce intimacy floor."""
        if not person_id or person_id == "unknown":
            return
        self.get_person_memory(person_id, face_match_conf=1.0)
        entry = self.person_memory[person_id]
        entry["role"] = infer_person_role(person_id, explicit_role=role)
        floor = get_intimacy_floor(str(entry["role"]))
        entry["intimacy"] = float(np.clip(max(float(entry["intimacy"]), floor), floor, 1.0))

    def get_person_role(self, person_id: str) -> str:
        entry = self.person_memory.get(person_id)
        if isinstance(entry, dict) and "role" in entry:
            return str(entry["role"])
        return infer_person_role(person_id)

    def get_family_mean_intimacy(self) -> float:
        """Mean intimacy across formed owner/family relationships (drives homeostatic happiness)."""
        vals = [
            float(e.get("intimacy", 0.5))
            for pid, e in self.person_memory.items()
            if infer_person_role(pid, e.get("role")) in ("owner", "family")
        ]
        if vals:
            return float(np.mean(vals))
        return float(np.clip(self.emotion.intimacy, 0.0, 1.0))

    def get_person_memory(self, person_id: str, face_match_conf: float = 1.0) -> tuple[float, float]:
        """Return (intimacy, familiarity) for `person_id`; enforces owner/family minimum intimacy floors."""
        if not person_id or person_id == "unknown" or face_match_conf < 0.45:
            return 0.15, 0.0
        entry = self.person_memory.get(person_id)
        if entry is None:
            role = infer_person_role(person_id)
            floor = get_intimacy_floor(role)
            init_int = max(floor, 0.78 if role == "owner" else (0.62 if role == "family" else 0.55))
            init_fam = 0.88 if role == "owner" else (0.76 if role == "family" else 0.70)
            entry = {
                "role": role,
                "intimacy": init_int,
                "familiarity": init_fam,
                "trust": 0.60,
                "interaction_sec": 0.0,
                "warm_events": 0.0,
                "negative_events": 0.0,
            }
            self.person_memory[person_id] = entry
        role = infer_person_role(person_id, entry.get("role"))
        entry["role"] = role
        floor = get_intimacy_floor(role)
        if float(entry["intimacy"]) < floor:
            entry["intimacy"] = floor
        return float(entry["intimacy"]), float(entry["familiarity"])

    def update_person_memory(
        self,
        person_id: str,
        intimacy_delta: float = 0.0,
        familiarity_delta: float = 0.0,
    ) -> tuple[float, float]:
        """Update and return per-person (intimacy, familiarity) memory while protecting owner/family floors."""
        if not person_id or person_id == "unknown":
            return 0.15, 0.0
        intimacy, familiarity = self.get_person_memory(person_id)
        entry = self.person_memory[person_id]
        floor = get_intimacy_floor(self.get_person_role(person_id))
        entry["intimacy"] = float(np.clip(intimacy + intimacy_delta, floor, 1.0))
        entry["familiarity"] = float(np.clip(familiarity + familiarity_delta, 0.0, 1.0))
        return float(entry["intimacy"]), float(entry["familiarity"])

    def attribute_ambiguous_abuse_target(
        self,
        candidate_pids: list[str],
        doa_matched_pid: str | None = None,
    ) -> str:
        """Choose which perceived person receives an intimacy-drop event on verbal abuse.

        If acoustic DOA vector cleanly identified `doa_matched_pid`, attribute to them;
        otherwise (ambiguous speaker even with sound vector), attribute to the perceived
        person with the LOWER intimacy!
        """
        if doa_matched_pid and doa_matched_pid in candidate_pids:
            return doa_matched_pid
        if not candidate_pids:
            return self.camera.person_id or "unknown"
        return min(
            candidate_pids,
            key=lambda pid: (
                0.15 if pid == "unknown" else self.get_person_memory(pid, face_match_conf=1.0)[0]
            ),
        )

    def record_social_interaction(
        self,
        person_id: str,
        kind: str,
        intensity: float = 1.0,
        dt: float = 0.1,
    ) -> tuple[float, float, float]:
        """Update per-person relationship dynamically based on qualitative social interaction.

        Returns (intimacy, familiarity, caution_impulse):
          - 'plain_chat': neutral small talk alone barely improves intimacy (slight familiarity only).
          - 'calm_presence': cumulative safe acquaintance time gradually builds familiarity and,
            once sufficient acquaintance time accrues, smoothly lowers wariness & nurtures intimacy.
          - 'owner_endorsed': triadic social referencing — seeing trusted owner calmly/warmly
            interacting near this visitor raises trust, familiarity & intimacy, lowering wariness!
          - 'petting': affectionate head/body stroking strongly improves intimacy & lowers caution.
          - 'warm_talk': warm/affectionate dialogue improves intimacy, familiarity, and trust.
          - 'verbal_abuse': insults/profanity sharply degrade intimacy/trust and spike caution.
          - 'rude_approach': aggressive/intrusive crowding or rough handling degrades intimacy & spikes caution.
        """
        scale = float(np.clip(intensity, 0.1, 2.0))
        if not person_id or person_id == "unknown":
            if kind == "verbal_abuse":
                return 0.08, 0.0, 0.28 * scale
            if kind == "rude_approach":
                return 0.08, 0.0, 0.24 * scale
            return 0.15, 0.0, 0.0

        # Local persistent stranger handles ("guest_...") start at wary stranger baseline so habituation
        # and owner-endorsement start realistically low (~0.15 intimacy, 0.05 familiarity) and rise smoothly!
        if person_id.startswith("guest_") and person_id not in self.person_memory:
            self.person_memory[person_id] = {
                "role": "visitor",
                "intimacy": 0.16,
                "familiarity": 0.05,
                "trust": 0.15,
                "interaction_sec": 0.0,
                "warm_events": 0.0,
                "negative_events": 0.0,
                "owner_endorsed_sec": 0.0,
            }

        self.get_person_memory(person_id, face_match_conf=1.0)
        entry = self.person_memory[person_id]
        entry.setdefault("trust", float(entry["intimacy"]))
        entry.setdefault("interaction_sec", 0.0)
        entry.setdefault("warm_events", 0.0)
        entry.setdefault("negative_events", 0.0)
        entry.setdefault("owner_endorsed_sec", 0.0)
        role = self.get_person_role(person_id)
        intimacy_floor = get_intimacy_floor(role)
        is_local_guest = person_id.startswith("guest_")
        if role in ("owner", "family") and kind in ("petting", "warm_talk", "plain_chat"):
            self.last_owner_interaction_sec = max(self.last_owner_interaction_sec, float(self.emotion.stamp))

        caution_impulse = 0.0
        if kind == "plain_chat":
            # Casual small-talk alone does NOT rapidly earn intimacy; only modest familiarity
            entry["interaction_sec"] += max(0.5, dt)
            entry["familiarity"] = float(np.clip(entry["familiarity"] + 0.005 * scale, 0.0, 1.0))
            entry["intimacy"] = float(np.clip(entry["intimacy"] + 0.0015 * scale, 0.0, 1.0))
        elif kind == "calm_presence":
            # Getting-to-know-you cumulative safe time improves familiarity, then nurtures trust/intimacy
            inc_t = max(0.0, float(dt))
            entry["interaction_sec"] += inc_t
            fam_rate = 0.016 if is_local_guest else 0.0035
            int_thresh = 3.5 if is_local_guest else 8.0
            int_rate = 0.011 if is_local_guest else 0.0022
            int_cap = 0.64 if is_local_guest else 1.0
            entry["familiarity"] = float(np.clip(entry["familiarity"] + fam_rate * inc_t * scale, 0.0, 1.0))
            if entry["interaction_sec"] >= int_thresh and entry["negative_events"] <= entry["warm_events"] + 1.0:
                entry["intimacy"] = float(np.clip(entry["intimacy"] + int_rate * inc_t * scale, 0.0, int_cap))
                entry["trust"] = float(np.clip(entry["trust"] + 0.012 * inc_t * scale, 0.0, 0.72))
            if is_local_guest and entry["interaction_sec"] >= 3.0:
                caution_impulse = -0.012 * inc_t * scale
        elif kind == "owner_endorsed":
            # Triadic social referencing: seeing owner calmly/warmly with this visitor steadily lowers wariness!
            inc_t = max(0.0, float(dt))
            entry["interaction_sec"] += inc_t
            entry["owner_endorsed_sec"] = float(entry.get("owner_endorsed_sec", 0.0)) + inc_t
            entry["familiarity"] = float(np.clip(entry["familiarity"] + 0.032 * inc_t * scale, 0.0, 0.90))
            entry["trust"] = float(np.clip(entry["trust"] + 0.036 * inc_t * scale, 0.0, 0.80))
            entry["intimacy"] = float(np.clip(entry["intimacy"] + 0.026 * inc_t * scale, 0.0, 0.72))
            caution_impulse = -0.028 * inc_t * scale
        elif kind == "petting":
            entry["interaction_sec"] += max(0.5, dt)
            entry["warm_events"] += 1.0
            entry["intimacy"] = float(np.clip(entry["intimacy"] + 0.065 * scale, 0.0, 1.0))
            entry["familiarity"] = float(np.clip(entry["familiarity"] + 0.045 * scale, 0.0, 1.0))
            entry["trust"] = float(np.clip(entry["trust"] + 0.055 * scale, 0.0, 1.0))
            caution_impulse = -0.14 * scale
        elif kind == "warm_talk":
            entry["interaction_sec"] += max(0.5, dt)
            entry["warm_events"] += 1.0
            entry["intimacy"] = float(np.clip(entry["intimacy"] + 0.045 * scale, 0.0, 1.0))
            entry["familiarity"] = float(np.clip(entry["familiarity"] + 0.030 * scale, 0.0, 1.0))
            entry["trust"] = float(np.clip(entry["trust"] + 0.040 * scale, 0.0, 1.0))
            caution_impulse = -0.09 * scale
        elif kind == "verbal_abuse":
            entry["negative_events"] += 1.0
            entry["intimacy"] = float(np.clip(entry["intimacy"] - 0.14 * scale, intimacy_floor, 1.0))
            entry["trust"] = float(np.clip(entry["trust"] - 0.18 * scale, 0.0, 1.0))
            entry["familiarity"] = float(np.clip(entry["familiarity"] - 0.03 * scale, 0.0, 1.0))
            caution_impulse = 0.26 * scale
        elif kind == "rude_approach":
            entry["negative_events"] += 1.0
            entry["intimacy"] = float(np.clip(entry["intimacy"] - 0.10 * scale, intimacy_floor, 1.0))
            entry["trust"] = float(np.clip(entry["trust"] - 0.14 * scale, 0.0, 1.0))
            caution_impulse = 0.22 * scale
        elif kind == "mild_refusal":
            entry["intimacy"] = float(np.clip(entry["intimacy"] - 0.015 * scale, intimacy_floor, 1.0))
            caution_impulse = 0.04 * scale

        entry["intimacy"] = float(np.clip(entry["intimacy"], intimacy_floor, 1.0))
        return float(entry["intimacy"]), float(entry["familiarity"]), float(caution_impulse)

    def update_wm_surprise(self, raw_surprise: float, alpha: float = 0.30) -> float:
        """Exponentially smooth online STORM world-model KL surprise into [0, 1]."""
        clipped = float(np.clip(raw_surprise, 0.0, 1.0))
        self.emotion.wm_surprise = float(np.clip((1.0 - alpha) * self.emotion.wm_surprise + alpha * clipped, 0.0, 1.0))
        return self.emotion.wm_surprise

    def record_loud_sound(self, now_sec: float, level: float = 0.90, bearing_rad: float = 0.0) -> None:
        """Record a sudden loud acoustic event (bang/clap/shout) from microphone RMS."""
        self.mic.stamp = now_sec
        self.mic.ambient_noise_level = float(np.clip(level, 0.0, 1.0))
        if level >= 0.65:
            self.mic.sudden_loud_sound = True
            self.mic.sound_bearing_rad = float(bearing_rad)
            self.mic.loud_sound_stamp = now_sec

    def is_loud_sound_active(self, now_sec: float) -> bool:
        """True while inside the post-bang startle/orient window (default 3.0s)."""
        return bool(
            self.mic.sudden_loud_sound and 0.0 <= (now_sec - self.mic.loud_sound_stamp) <= self.LOUD_SOUND_DECAY_SEC
        )

    def record_name_call(
        self,
        now_sec: float,
        bearing_rad: float,
        text: str = "모비야",
        caller_hint_id: str = "unknown",
        voice_level: float = 0.42,
    ) -> None:
        """Record a directional wake-word / name-call ("모비야") with XVF3800 DOA bearing."""
        self.mic.stamp = now_sec
        self.mic.last_utterance_text = text
        self.mic.utterance_sentiment = max(self.mic.utterance_sentiment, 0.85)
        self.mic.utterance_stamp = now_sec
        self.mic.since_last_chat_min = 0.0
        self.mic.name_call_active = True
        self.mic.name_call_bearing_rad = float(bearing_rad)
        self.mic.name_call_stamp = now_sec
        self.mic.caller_hint_id = str(caller_hint_id or "unknown")
        # Moderate speech loudness (< 0.65 so it NEVER triggers loud-bang panic!)
        self.mic.ambient_noise_level = float(np.clip(max(self.mic.ambient_noise_level, voice_level), 0.0, 0.60))

    def clear_name_call(self) -> None:
        """Clear active name-call flag once caller has been located and responded to."""
        self.mic.name_call_active = False

    def is_name_call_active(self, now_sec: float) -> bool:
        """True while inside the directional name-call seek/response window (default 10.0s)."""
        return bool(
            self.mic.name_call_active
            and 0.0 <= (now_sec - self.mic.name_call_stamp) <= self.NAME_CALL_DECAY_SEC
        )

    def update_camera(self, pkt: CameraPerceptionPacket) -> None:
        grid = np.asarray(pkt.depth_grid, dtype=np.float32)
        if grid.shape == (DEPTH_GRID_SIZE, DEPTH_GRID_SIZE):
            grid = grid[None, :, :]
        elif grid.shape != (1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE):
            raise ValueError(
                f"Expected depth_grid shape (1, {DEPTH_GRID_SIZE}, {DEPTH_GRID_SIZE}), got {grid.shape}"
            )
        pkt.depth_grid = np.clip(grid, 0.0, 1.0)
        self.camera = pkt
        self._has_camera = True

    def update_stm32(self, pkt: Stm32BodyPacket) -> None:
        if pkt.body_event_kind == "lifted":
            pkt.is_lifted = True
        elif pkt.body_event_kind == "put_down":
            pkt.is_lifted = False
        elif pkt.body_event_kind == "tilted" and abs(pkt.tilt_deg) < 35.0:
            pkt.tilt_deg = 40.0
        self.stm32 = pkt

    def update_esp32(self, pkt: Esp32FacePacket) -> None:
        self.esp32 = pkt

    def update_rpi(self, pkt: RpiBasePacket) -> None:
        self.rpi = pkt

    def update_mic(self, pkt: MicInteractionPacket) -> None:
        if pkt.interaction_state == "speaking":
            pkt.is_speaking = True
        elif pkt.interaction_state in ("listening", "thinking"):
            pkt.is_listening = True
        # Preserve active directional name-call metadata when callers reconstruct MicInteractionPacket without it
        if pkt.name_call_stamp < -50.0 and self.mic.name_call_active:
            pkt.name_call_active = self.mic.name_call_active
            pkt.name_call_bearing_rad = self.mic.name_call_bearing_rad
            pkt.name_call_stamp = self.mic.name_call_stamp
            pkt.caller_hint_id = self.mic.caller_hint_id
        self.mic = pkt

    def update_emotion(self, pkt: EmotionInternalState) -> None:
        self.emotion = pkt

    def update_gemma_vlm(self, pkt: GemmaSemanticPacket, now_sec: float | None = None) -> dict[str, Any]:
        """Ingest asynchronous Gemma VLM v2 semantic packet (0.5~2 Hz) and update person/outfit memory.

        Returns a summary dict with `matched_person_id`, `vlm_appearance_match`, and `filtered_non_real`.
        """
        stamp = float(pkt.stamp if now_sec is None else now_sec)
        pkt.stamp = stamp
        matched_pid = "unknown"
        best_app_match = float(np.clip(pkt.vlm_appearance_match, 0.0, 1.0))
        filtered_non_real = not bool(pkt.is_real_person)

        for card in pkt.people:
            if not card.is_real_person:
                filtered_non_real = True
                continue
            outfit_sig = encode_outfit_tags_to_sig(card.outfit_tags)
            cpid = card.person_id or "unknown"
            if cpid != "unknown":
                # Store/update durable semantic + daily outfit profile for this verified person
                sem = self.person_semantic_memory.setdefault(
                    cpid,
                    {
                        "role": infer_person_role(cpid, card.role_hint if card.role_hint != "unknown" else None),
                        "outfit_tags": {},
                        "appearance_note": "",
                        "daily_notes": [],
                        "last_room": "unknown",
                        "last_seen_sec": stamp,
                    },
                )
                if card.role_hint in ("owner", "family", "visitor", "stranger"):
                    sem["role"] = card.role_hint
                    if cpid not in self.person_memory:
                        self.set_person_role(cpid, card.role_hint)
                if card.outfit_tags:
                    sem["outfit_tags"] = dict(card.outfit_tags)
                if card.appearance_note:
                    sem["appearance_note"] = card.appearance_note
                if card.daily_memory_note:
                    notes = sem["daily_notes"]
                    if not notes or notes[-1] != card.daily_memory_note:
                        notes.append(card.daily_memory_note)
                        if len(notes) > 8:
                            del notes[:-8]
                if pkt.room_type and pkt.room_type != "unknown":
                    sem["last_room"] = pkt.room_type
                sem["last_seen_sec"] = stamp

                if outfit_sig is not None:
                    prev_sig = self.appearance_memory.get(cpid)
                    if prev_sig is not None:
                        sim = appearance_cosine_similarity(outfit_sig, prev_sig)
                        best_app_match = max(best_app_match, float(np.clip(sim, 0.0, 1.0)))
                    else:
                        best_app_match = max(best_app_match, 0.85)
                    self.register_person_appearance(cpid, outfit_sig, alpha=0.40)
                    matched_pid = cpid

                if card.social_interaction and card.social_interaction != "none":
                    self.record_social_interaction(cpid, card.social_interaction, intensity=0.85, dt=0.5)
            elif outfit_sig is not None:
                # Unverified/back-turned person: check today's remembered outfit signatures!
                m_pid, m_sim = self.match_person_by_appearance(outfit_sig, threshold=0.84)
                if m_pid != "unknown":
                    matched_pid = m_pid
                    best_app_match = max(best_app_match, float(np.clip(m_sim, 0.0, 1.0)))

        # Triadic social referencing from Gemma VLM: warm owner-visitor rapport endorses present visitors
        if pkt.owner_visitor_rapport >= 0.45:
            for card in pkt.people:
                if not card.is_real_person:
                    continue
                cpid = card.person_id or "unknown"
                role = self.get_person_role(cpid) if cpid != "unknown" else card.role_hint
                if cpid != "unknown" and role not in ("owner", "family"):
                    self.record_social_interaction(
                        cpid,
                        "owner_endorsed",
                        intensity=float(np.clip(pkt.owner_visitor_rapport, 0.5, 1.3)),
                        dt=0.6,
                    )
        elif pkt.owner_visitor_rapport <= -0.45:
            for card in pkt.people:
                if not card.is_real_person:
                    continue
                cpid = card.person_id or "unknown"
                role = self.get_person_role(cpid) if cpid != "unknown" else card.role_hint
                if cpid != "unknown" and role not in ("owner", "family"):
                    self.record_social_interaction(
                        cpid,
                        "rude_approach",
                        intensity=float(np.clip(abs(pkt.owner_visitor_rapport), 0.5, 1.2)),
                        dt=0.5,
                    )

        pkt.vlm_appearance_match = float(np.clip(best_app_match, 0.0, 1.0))
        self.gemma = pkt
        return {
            "matched_person_id": matched_pid,
            "vlm_appearance_match": pkt.vlm_appearance_match,
            "filtered_non_real": filtered_non_real,
        }

    def save_person_memory(self, path: str | Path) -> Path:
        """Persist relational & Gemma semantic/outfit memory to JSON for multi-day recall."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "person_memory": self.person_memory,
            "person_semantic_memory": self.person_semantic_memory,
            "appearance_memory": {k: [float(x) for x in v.tolist()] for k, v in self.appearance_memory.items()},
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def load_person_memory(self, path: str | Path) -> bool:
        """Restore previously saved relational & Gemma semantic/outfit memory JSON if present."""
        src = Path(path)
        if not src.is_file():
            return False
        data = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(data.get("person_memory"), dict):
            self.person_memory.update(data["person_memory"])
        if isinstance(data.get("person_semantic_memory"), dict):
            self.person_semantic_memory.update(data["person_semantic_memory"])
        if isinstance(data.get("appearance_memory"), dict):
            for k, vals in data["appearance_memory"].items():
                if isinstance(vals, list) and len(vals) > 0:
                    self.register_person_appearance(str(k), vals, alpha=1.0)
        return True

    def build_observation(self, now_sec: float) -> tuple[np.ndarray, np.ndarray]:
        """Snapshot the whiteboard at `now_sec` into (state_vec[60], depth_grid[1,64,64])."""
        cam_age = max(0.0, now_sec - self.camera.stamp) if self._has_camera else 10.0
        cam_age_norm = float(np.clip(cam_age / 10.0, 0.0, 1.0))

        # Expire transient touch flags automatically after 1.0 second
        head_active = self.esp32.head_touch and (now_sec - self.esp32.stamp) <= 1.0
        body_active = self.stm32.body_touch and (now_sec - self.stm32.stamp) <= 1.0
        head_touch = 1.0 if head_active else 0.0
        body_touch = 1.0 if body_active else 0.0

        active_gesture = "none"
        if body_active and self.stm32.touch_gesture != "none":
            active_gesture = self.stm32.touch_gesture
        elif head_active and self.esp32.touch_gesture != "none":
            active_gesture = self.esp32.touch_gesture
        is_stroke = 1.0 if active_gesture == "stroke" else 0.0
        is_tap_or_hold = 1.0 if active_gesture in ("tap", "hold") else 0.0

        # Qwen Person.action + /perception/scene_context 9-dim one-hot
        qwen_act = self.camera.qwen_action if self.camera.person_detected else "none"
        qwen_onehot = [1.0 if qwen_act == name else 0.0 for name in ALL_QWEN_ACTIONS]
        if sum(qwen_onehot) == 0.0:
            qwen_onehot[5] = 1.0  # fallback to "other"

        # /interaction/heard utterance sentiment with decay window
        utt_fresh = (now_sec - self.mic.utterance_stamp) <= self.UTTERANCE_DECAY_SEC
        name_call_active = self.is_name_call_active(now_sec)
        utt_pos = 1.0 if ((utt_fresh and self.mic.utterance_sentiment > 0.2) or name_call_active) else 0.0
        utt_neg = 1.0 if (utt_fresh and self.mic.utterance_sentiment < -0.2) else 0.0

        fall_confirmed = 1.0 if self.camera.fall_level == "confirmed" else 0.0
        is_speaking = 1.0 if (self.mic.is_speaking or self.mic.interaction_state == "speaking") else 0.0
        is_busy_listen = (
            1.0
            if (self.mic.is_listening or self.mic.interaction_state in ("listening", "thinking"))
            else 0.0
        )

        # Social context, stranger status, environmental familiarity & caution
        num_people = (
            self.camera.num_people
            if self.camera.num_people > 0
            else (1 if self.camera.person_detected else 0)
        )
        num_people_norm = float(np.clip(num_people / 4.0, 0.0, 1.0))
        is_stranger = (
            1.0
            if (
                self.camera.person_detected
                and (self.camera.person_id == "unknown" or self.camera.face_match_conf < 0.45)
            )
            else 0.0
        )

        # Acoustic startle OR gentle directional name-call context (keeps STATE_DIM=52 100% compatible!)
        # - Loud bang: obs[49] >= 0.65, obs[50] = 1.0, obs[51] = bang bearing
        # - Name call ("모비야"): obs[41] = 1.0, obs[49] ~ 0.42, obs[50] = 0.0, obs[51] = caller DOA bearing
        loud_active = self.is_loud_sound_active(now_sec)
        if loud_active:
            noise_level = float(np.clip(self.mic.ambient_noise_level, 0.0, 1.0))
            sound_bearing_norm = float(np.clip(self.mic.sound_bearing_rad / math.pi, -1.0, 1.0))
        elif name_call_active:
            noise_level = float(np.clip(max(self.mic.ambient_noise_level, 0.42), 0.0, 0.60))
            sound_bearing_norm = float(np.clip(self.mic.name_call_bearing_rad / math.pi, -1.0, 1.0))
        else:
            noise_level = float(np.clip(self.mic.ambient_noise_level * 0.25, 0.0, 1.0))
            sound_bearing_norm = 0.0

        # Gemma VLM v2 asynchronous semantic channels (obs[52..59], 12s linear freshness gate)
        gemma_age = max(0.0, now_sec - float(self.gemma.stamp)) if self.gemma.stamp > -50.0 else self.GEMMA_FRESH_DECAY_SEC
        gemma_fresh = float(np.clip(1.0 - gemma_age / self.GEMMA_FRESH_DECAY_SEC, 0.0, 1.0))
        gemma_rapport = float(np.clip(self.gemma.owner_visitor_rapport, -1.0, 1.0)) * gemma_fresh
        gemma_fall_sem = float(np.clip(self.gemma.fall_semantic_conf, 0.0, 1.0)) * gemma_fresh
        gemma_intent = float(np.clip(self.gemma.person_intent_to_robot, -1.0, 1.0)) * gemma_fresh
        gemma_app_match = float(np.clip(self.gemma.vlm_appearance_match, 0.0, 1.0)) * gemma_fresh
        gemma_tone = float(np.clip(self.gemma.scene_social_tone, -1.0, 1.0)) * gemma_fresh
        gemma_hazard = float(np.clip(self.gemma.visual_hazard_score, 0.0, 1.0)) * gemma_fresh
        gemma_room = encode_room_type(self.gemma.room_type) if gemma_fresh > 0.0 else 0.0

        obs = np.array(
            [
                # [0..5] User perception (/perception/people)
                1.0 if self.camera.person_detected else 0.0,
                float(np.clip(self.camera.rel_dist_m / 5.0, 0.0, 1.0)),
                float(math.sin(self.camera.bearing_rad)),
                float(math.cos(self.camera.bearing_rad)),
                float(np.clip(self.camera.face_match_conf, 0.0, 1.0)),
                cam_age_norm,
                # [6..11] Emotion & fall (/perception/people + /perception/fall)
                float(np.clip(self.camera.valence, -1.0, 1.0)),
                float(np.clip(self.camera.arousal, 0.0, 1.0)),
                float(np.clip(self.camera.fall_prob, 0.0, 1.0)),
                float(np.clip(self.camera.torso_angle_deg / 90.0, 0.0, 1.0)),
                float(np.clip(self.camera.fall_hold_sec / 15.0, 0.0, 1.0)),
                fall_confirmed,
                # [12..19] Robot proprioception & LiDAR (Waffle Pi 0.26m/s + CAD neck yaw +/-90, pitch -35..+30 deg)
                float(np.clip(self.rpi.lin_vel_mps / MOBI_MAX_LIN_VEL_MPS, -1.0, 1.0)),
                float(np.clip(self.rpi.ang_vel_rps / 1.82, -1.0, 1.0)),
                float(np.clip(self.rpi.min_lidar_dist_m / 5.0, 0.0, 1.0)),
                float(np.clip(self.rpi.lidar_left_m / 5.0, 0.0, 1.0)),
                float(np.clip(self.rpi.lidar_front_m / 5.0, 0.0, 1.0)),
                float(np.clip(self.rpi.lidar_right_m / 5.0, 0.0, 1.0)),
                float(np.clip(self.emotion.neck_yaw_rad / NECK_YAW_LIMIT_RAD, -1.0, 1.0)),
                float(
                    np.clip(
                        self.emotion.neck_pitch_rad / NECK_PITCH_MAX_RAD
                        if self.emotion.neck_pitch_rad >= 0.0
                        else self.emotion.neck_pitch_rad / abs(NECK_PITCH_MIN_RAD),
                        -1.0,
                        1.0,
                    )
                ),
                # [20..25] Touch & interaction lock
                head_touch,
                body_touch,
                is_speaking,
                is_busy_listen,
                float(np.clip(self.mic.since_last_chat_min / 60.0, 0.0, 1.0)),
                float(np.clip(self.rpi.nav_state / 3.0, 0.0, 1.0)),
                # [26..29] Mobi internal emotion & intimacy
                float(np.clip(self.emotion.joy, 0.0, 1.0)),
                float(np.clip(self.emotion.gloom, 0.0, 1.0)),
                float(np.clip(self.emotion.worry, 0.0, 1.0)),
                float(np.clip(self.emotion.intimacy, 0.0, 1.0)),
                # [30..38] VLM Person.action + /perception/scene_context 9-dim one-hot
                *qwen_onehot,
                # [39..40] Touch.gesture features
                is_stroke,
                is_tap_or_hold,
                # [41..42] /interaction/heard utterance context
                utt_pos,
                utt_neg,
                # [43..48] Social context, environmental familiarity, WM surprise & caution
                num_people_norm,
                is_stranger,
                float(np.clip(self.emotion.env_familiarity, 0.0, 1.0)),
                float(np.clip(self.emotion.wm_surprise, 0.0, 1.0)),
                float(np.clip(self.emotion.caution, 0.0, 1.0)),
                float(np.clip(self.emotion.person_familiarity, 0.0, 1.0)),
                # [49..51] Acoustic startle (ambient noise, sudden loud sound active, sound direction)
                noise_level,
                1.0 if loud_active else 0.0,
                sound_bearing_norm,
                # [52..59] Gemma VLM v2 semantic & person-memory channels
                gemma_fresh,
                gemma_rapport,
                gemma_fall_sem,
                gemma_intent,
                gemma_app_match,
                gemma_tone,
                gemma_hazard,
                gemma_room,
            ],
            dtype=np.float32,
        )
        assert obs.shape == (STATE_DIM,)
        return obs, self.camera.depth_grid.copy()

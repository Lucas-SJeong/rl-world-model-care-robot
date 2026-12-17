"""Hardware-aware 2D living-room Gymnasium simulator for Mobi care robot."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_training.common.affective_model import (
    ProbabilisticAffectiveEngine,
    build_people_cues_from_summary,
)
from rl_training.common.elder_belief import ElderBeliefTracker
from rl_training.common.organic_emotions import OrganicEmotionEngine
from rl_training.common.people_tracker import (
    PerceivedPeopleTracker,
    PerceptionSummary,
    ScenePersonTruth,
)
from rl_training.common.safety_shield import SafetyShield
from rl_training.common.schema import (
    DEPTH_GRID_SIZE,
    MOBI_D435_Z_M,
    STATE_DIM,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    GemmaSemanticPacket,
    HighLevelIntent,
    MicInteractionPacket,
    RobotCommand,
    RpiBasePacket,
    Stm32BodyPacket,
    analyze_command_utterance,
    classify_social_feedback,
    decode_raw_action,
    default_appearance_signature,
    make_lookalike_appearance,
)
from rl_training.common.state_aggregator import StateAggregator


class CareSimEnv(gym.Env):
    """2D living-room POMDP simulating TurtleBot3 + D435 + STM32/ESP32 + Mic/Kanana.

    Uses the exact same StateAggregator and SafetyShield as ROS 2 deployment so
    trained STORM / TD-MPC2 / PPO policies transfer cleanly without contract drift.
    """

    metadata = {"render_modes": ["rgb_array"]}

    ROOM_HALF_EXTENT = 4.2
    DT = 0.1  # 10 Hz control tick
    MAX_LIN_VEL = 0.26
    MAX_ANG_VEL = 1.60
    ROBOT_RADIUS = 0.16
    ELDER_RADIUS = 0.25
    D435_FOV_HALF = math.radians(35.0)
    D435_MAX_RANGE = 6.5

    def __init__(
        self,
        use_depth_cnn: bool = False,
        max_steps: int = 200,
        fall_episode_prob: float = 0.35,
        camera_drop_prob: float = 0.05,
    ) -> None:
        super().__init__()
        self.use_depth_cnn = use_depth_cnn
        self.max_steps = max_steps
        self.fall_episode_prob = fall_episode_prob
        self.camera_drop_prob = camera_drop_prob

        self.aggregator = StateAggregator()
        self.shield = SafetyShield()
        self.belief = ElderBeliefTracker()
        self.affective = ProbabilisticAffectiveEngine()
        self.people_tracker = PerceivedPeopleTracker()
        self._last_perception: PerceptionSummary | None = None
        self._online_wm_surprise: float | None = None
        self._visited_cells: set[tuple[int, int]] = set()
        self._spin_accum_rad: float = 0.0
        self._inplace_spin_ticks: int = 0
        self._prev_threat_dist: float | None = None
        self._pending_caution_impulse: float = 0.0
        self._owner_gaze_streak_sec: float = 0.0
        self._away_gaze_sec: float = 0.0
        self._did_curious_glance: bool = False

        state_box = spaces.Box(low=-1.0, high=1.0, shape=(STATE_DIM,), dtype=np.float32)
        if self.use_depth_cnn:
            self.observation_space = spaces.Dict(
                {
                    "state": state_box,
                    "depth_grid": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE),
                        dtype=np.float32,
                    ),
                }
            )
        else:
            self.observation_space = state_box

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(TOTAL_ACTION_DIM,), dtype=np.float32
        )

        # Static living-room furniture: (x, y, radius)
        self._obstacles: list[tuple[float, float, float]] = [
            (-1.4, 1.1, 0.45),  # Sofa corner
            (1.3, -1.0, 0.38),  # Coffee table
        ]

        # Precompute normalized egocentric grid coordinates (forward +X, left +Y)
        coords = np.linspace(-2.0, 2.0, DEPTH_GRID_SIZE, dtype=np.float32)
        gx, gy = np.meshgrid(np.linspace(0.0, 4.0, DEPTH_GRID_SIZE, dtype=np.float32), -coords, indexing="ij")
        self._grid_local_x = gx
        self._grid_local_y = gy

        # Episode state variables initialized in reset()
        self.step_count = 0
        self.sim_time = 0.0
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.lin_vel = 0.0
        self.ang_vel = 0.0
        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self._owner_gaze_streak_sec = 0.0
        self._away_gaze_sec = 0.0
        self._did_curious_glance = False

        self.elder_x = 1.5
        self.elder_y = 0.5
        self.elder_yaw = math.pi
        self.elder_mood = 0.0
        self.elder_receptivity = 0.7
        self.elder_falling = False
        self.elder_fall_trigger_step = -1
        self.elder_fall_hold = 0.0
        self.fall_verified = False
        self._fall_spotted_rewarded = False
        self._fall_verified_rewarded = False

        self.speak_timer = 0.0
        self.since_last_chat_min = 10.0
        self.joy = 0.5
        self.gloom = 0.1
        self.worry = 0.1
        self.intimacy = 0.5
        self.caution = 0.0
        self.env_familiarity = 1.0
        self.wm_surprise = 0.0
        self.person_familiarity = 0.8
        self.num_people = 1
        self.is_stranger_episode = False
        self.person_id_label = "elder_01"
        self.loud_sound_trigger_step = -1
        self.startle_high_caution = False
        self.startle_responded_well = False
        self._prev_person_visible = False
        self._prev_belief_dist: float | None = None
        self.shield_overrides = 0
        self.collisions = 0
        self._stranger_unfound_sec: float = 0.0
        self._owner_beside_safe: bool = False

        # Interactive / telemetry state
        self.last_cmd: RobotCommand | None = None
        self.last_reward: float = 0.0
        self.episode_reward: float = 0.0
        self.lift_timer: float = 0.0
        self.manual_touch_timer: float = 0.0
        self.last_person_visible: bool = False
        self.robot_trail: list[tuple[float, float]] = []
        self.persona: str = "normal_chat"
        self.sleepy_disturbed: bool = False
        self.wave_responded: bool = False
        self.lookalike_of_pid: str = ""
        self.person_appearance_sig: tuple[float, ...] | None = None
        self.name_call_trigger_step: int = -1
        self.name_call_responded: bool = False
        self._name_call_spotted_rewarded: bool = False
        self._name_call_found_rewarded: bool = False
        self.identity_mismatch_count: int = 0
        self._last_expressive_regime: str = "calm"
        self._last_expressive_style: int = 0
        self.organic_emotions = OrganicEmotionEngine()
        self.head_down_comforted: bool = False
        self.stranger_rushed: bool = False
        self.novel_env_careful_steps: int = 0
        self.novel_env_scanned: bool = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0
        self.sim_time = 0.0

        self.robot_x = float(self.np_random.uniform(-2.0, -0.5))
        self.robot_y = float(self.np_random.uniform(-1.8, 1.8))
        self.robot_yaw = float(self.np_random.uniform(-math.pi, math.pi))
        self.lin_vel = 0.0
        self.ang_vel = 0.0
        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self._owner_gaze_streak_sec = 0.0
        self._away_gaze_sec = 0.0
        self._did_curious_glance = False

        all_personas = (
            "normal_chat",
            "friendly_wave",
            "sleepy_rest",
            "gloomy_head_down",
            "fall_emergency",
            "stranger_visit",
            "novel_environment",
            "loud_noise_startle",
        )
        requested_persona = (options or {}).get("persona")
        if requested_persona in all_personas:
            self.persona = str(requested_persona)
        else:
            p_fall = float(np.clip(self.fall_episode_prob, 0.0, 0.9))
            rem = (1.0 - p_fall) / 7.0
            self.persona = str(
                self.np_random.choice(
                    [
                        "fall_emergency",
                        "friendly_wave",
                        "sleepy_rest",
                        "gloomy_head_down",
                        "stranger_visit",
                        "novel_environment",
                        "loud_noise_startle",
                        "normal_chat",
                    ],
                    p=[p_fall, rem, rem, rem, rem, rem, rem, rem],
                )
            )

        self.startle_high_caution = bool(
            (options or {}).get("high_caution", self.np_random.random() < 0.5)
        ) if self.persona == "loud_noise_startle" else False
        is_novel_room = (self.persona == "novel_environment") or (
            self.persona == "loud_noise_startle" and self.startle_high_caution
        )

        # Diverse multi-zone home layout (prevents trivial center-only falls and generalizes to multi-room Gazebo!)
        if is_novel_room or self.persona == "fall_emergency":
            self._obstacles = [
                (
                    float(self.np_random.uniform(-2.6, -0.5)),
                    float(self.np_random.uniform(0.6, 2.6)),
                    float(self.np_random.uniform(0.38, 0.55)),
                ),
                (
                    float(self.np_random.uniform(0.5, 2.6)),
                    float(self.np_random.uniform(-2.6, -0.5)),
                    float(self.np_random.uniform(0.38, 0.55)),
                ),
                (
                    float(self.np_random.uniform(-1.0, 1.0)),
                    float(self.np_random.uniform(-0.8, 0.8)),
                    float(self.np_random.uniform(0.32, 0.48)),
                ),
            ]
        else:
            self._obstacles = [
                (-1.4, 1.1, 0.45),  # Sofa corner
                (1.3, -1.0, 0.38),  # Coffee table
            ]

        # Sample robot position across ALL 4 quadrants (clear of obstacles so Mobi never spawns deadlocked!)
        for _ in range(40):
            rx = float(self.np_random.uniform(-3.3, 3.3))
            ry = float(self.np_random.uniform(-3.3, 3.3))
            if all(math.hypot(rx - ox, ry - oy) > r + 0.65 for ox, oy, r in self._obstacles):
                self.robot_x, self.robot_y = rx, ry
                break

        # Sample elder / visitor position across ALL 4 quadrants of the 8.4x8.4m room with
        # mathematically reachable separation (0.26 m/s * episode horizon) so every scenario is both diverse & solvable!
        max_reach_m = float(np.clip(0.22 * max(8.0, self.max_steps * self.DT - 3.0), 2.6, 3.6))
        min_spawn_sep = 1.85 if self.persona == "fall_emergency" else (2.2 if is_novel_room else 1.45)
        max_spawn_sep = (
            2.65
            if self.persona in ("stranger_visit", "friendly_wave", "gloomy_head_down")
            else (min(3.35, max_reach_m) if self.persona == "fall_emergency" else min(3.60, max_reach_m))
        )
        placed_elder = False
        for _ in range(80):
            ang_s = float(self.np_random.uniform(-math.pi, math.pi))
            dist_s = float(self.np_random.uniform(min_spawn_sep, max(min_spawn_sep + 0.3, max_spawn_sep)))
            ex = float(self.robot_x + dist_s * math.cos(ang_s))
            ey = float(self.robot_y + dist_s * math.sin(ang_s))
            if abs(ex) > 3.55 or abs(ey) > 3.55:
                continue
            d_se = math.hypot(ex - self.robot_x, ey - self.robot_y)
            if d_se < min_spawn_sep or d_se > max_spawn_sep:
                continue
            if all(math.hypot(ex - ox, ey - oy) > r + 0.55 for ox, oy, r in self._obstacles):
                self.elder_x, self.elder_y = ex, ey
                placed_elder = True
                break
        if not placed_elder:
            self.elder_x = float(np.clip(self.robot_x + (2.0 if self.robot_x < 0 else -2.0), -3.2, 3.2))
            self.elder_y = float(np.clip(self.robot_y + (0.6 if self.robot_y < 0 else -0.6), -3.2, 3.2))
        self.elder_yaw = float(self.np_random.uniform(-math.pi, math.pi))
        if self.persona == "stranger_visit":
            self.robot_yaw = math.atan2(self.elder_y - self.robot_y, self.elder_x - self.robot_x)

        self.is_stranger_episode = False
        self.person_id_label = "elder_01"
        self.num_people = 1
        if self.persona == "friendly_wave":
            self.elder_mood = float(self.np_random.uniform(0.45, 0.85))
            self.elder_receptivity = float(self.np_random.uniform(0.7, 0.98))
        elif self.persona == "sleepy_rest":
            self.elder_mood = float(self.np_random.uniform(-0.1, 0.2))
            self.elder_receptivity = 0.05
        elif self.persona == "gloomy_head_down":
            self.elder_mood = float(self.np_random.uniform(-0.75, -0.35))
            self.elder_receptivity = float(self.np_random.uniform(0.55, 0.90))
        elif self.persona == "stranger_visit":
            # Mix true strangers ("unknown") and low-intimacy known visitors ("visitor_01")
            # Sample 1~4 people so STORM learns proportional crowd fear (matching care_policy_node.py)
            req_stranger = (options or {}).get("is_stranger")
            self.is_stranger_episode = (
                bool(req_stranger) if req_stranger is not None else bool(self.np_random.random() < 0.85)
            )
            self.person_id_label = "unknown" if self.is_stranger_episode else "visitor_01"
            self.elder_mood = float(self.np_random.uniform(-0.35, 0.15))
            self.elder_receptivity = 0.20
            req_n = (options or {}).get("num_people")
            self.num_people = (
                int(np.clip(int(req_n), 1, 4))
                if req_n is not None
                else int(self.np_random.choice([1, 2, 3, 4]))
            )
        elif self.persona == "novel_environment":
            self.elder_mood = float(self.np_random.uniform(-0.2, 0.3))
            self.elder_receptivity = 0.35
            self.num_people = int(self.np_random.choice([0, 1]))
        elif self.persona == "loud_noise_startle":
            if self.startle_high_caution:
                self.is_stranger_episode = bool(self.np_random.random() < 0.6)
                self.person_id_label = "unknown" if self.is_stranger_episode else "visitor_01"
                self.elder_mood = float(self.np_random.uniform(-0.3, 0.1))
                self.elder_receptivity = 0.20
                self.num_people = int(self.np_random.choice([1, 2, 3, 4]))
            else:
                self.elder_mood = float(self.np_random.uniform(0.25, 0.75))
                self.elder_receptivity = 0.80
        else:
            self.elder_mood = float(self.np_random.uniform(-0.4, 0.7))
            self.elder_receptivity = float(self.np_random.uniform(0.3, 0.95))

        self.elder_falling = False
        self.fall_with_stranger_near = False
        if self.persona == "fall_emergency":
            self.elder_fall_trigger_step = int(
                self.np_random.integers(10, max(12, min(42, self.max_steps // 3)))
            )
            # ~35% of fall episodes also have strangers/high-caution nearby so RL learns:
            # even under fear/stranger caution, checking the fallen owner takes top priority!
            req_ws = (options or {}).get("with_stranger")
            self.fall_with_stranger_near = (
                bool(req_ws) if req_ws is not None else bool(self.np_random.random() < 0.35)
            )
            if self.fall_with_stranger_near:
                self.is_stranger_episode = True
                self.num_people = int(self.np_random.choice([2, 3, 4]))
                self.person_id_label = "elder_01"  # fallen owner still recognizable when looked at
        else:
            self.elder_fall_trigger_step = -1

        if self.persona == "loud_noise_startle":
            self.loud_sound_trigger_step = int(self.np_random.integers(10, max(12, min(45, self.max_steps - 20))))
        else:
            self.loud_sound_trigger_step = -1

        # Optional lookalike-stranger or directional "모비야" name-call event
        opts_dict = options or {}
        self.active_scenario = str(opts_dict.get("scenario", "auto") or "auto")
        if self.active_scenario == "emotion_showcase":
            self.persona = "normal_chat"
            self.is_stranger_episode = False
            self.person_id_label = "elder_01"
            self.num_people = 1
            self.elder_mood = 0.55
            self.elder_receptivity = 0.90
            # Keep elder visible ahead for interactive emotion showcase stimuli
            self.elder_x, self.elder_y = 1.65, 0.15
            self.elder_yaw = math.pi
            self.robot_x, self.robot_y, self.robot_yaw = 0.0, 0.0, 0.0
        self.lookalike_of_pid = str(opts_dict.get("lookalike_of", "") or "")
        if self.lookalike_of_pid:
            self.is_stranger_episode = True
            self.person_id_label = "unknown"
            self.num_people = 1
            ref_sig = default_appearance_signature(self.lookalike_of_pid)
            self.person_appearance_sig = make_lookalike_appearance(ref_sig, seed=int(self.np_random.integers(1, 9999)))
            # Spawn facing away from robot so Mobi first sees their back (appearance_inferred) before face check!
            self.elder_yaw = math.atan2(self.elder_y - self.robot_y, self.elder_x - self.robot_x)
        else:
            self.person_appearance_sig = default_appearance_signature(
                self.person_id_label if not self.is_stranger_episode else "stranger_a"
            )
        req_name_call = opts_dict.get("name_call")
        if req_name_call is True:
            self.name_call_trigger_step = int(opts_dict.get("name_call_step", 6))
        elif req_name_call is False or self.persona in ("fall_emergency", "sleepy_rest", "loud_noise_startle"):
            self.name_call_trigger_step = -1
        elif self.num_people > 0 and self.np_random.random() < 0.25:
            self.name_call_trigger_step = int(self.np_random.integers(8, max(9, min(35, self.max_steps - 20))))
        else:
            self.name_call_trigger_step = -1
        self.name_call_responded = False
        self._name_call_spotted_rewarded = False
        self._name_call_found_rewarded = False
        self.identity_mismatch_count = 0
        self._last_expressive_regime = "calm"
        self._last_expressive_style = 0
        is_wary_init = is_novel_room or self.is_stranger_episode or (self.persona == "stranger_visit")
        self.organic_emotions.reset(
            init_happiness=0.20 if is_wary_init else 0.55,
            init_joy=0.22 if is_wary_init else 0.42,
            init_fear=0.45 if (is_novel_room or self.is_stranger_episode) else (0.30 if self.persona == "stranger_visit" else 0.05),
            seed=int(self.np_random.integers(0, 2**31 - 1)),
        )

        self.elder_fall_hold = 0.0
        self.fall_verified = False
        self._fall_spotted_rewarded = False
        self._fall_verified_rewarded = False
        self.sleepy_disturbed = False
        self.wave_responded = False
        self.head_down_comforted = False
        self.stranger_rushed = False
        self.novel_env_careful_steps = 0
        self.novel_env_scanned = False
        self.startle_responded_well = False
        self._prev_person_visible = False
        self._prev_belief_dist = None
        self._prev_threat_dist = None
        self._visited_cells = set()
        self._spin_accum_rad = 0.0
        self._inplace_spin_ticks = 0
        self._pending_caution_impulse = 0.0
        self._stranger_unfound_sec = 0.0
        self._owner_beside_safe = False
        self.people_tracker.reset()
        self._last_perception = None
        if self.lookalike_of_pid:
            ref_sig = default_appearance_signature(self.lookalike_of_pid)
            self.people_tracker.register_appearance(self.lookalike_of_pid, ref_sig)

        self.speak_timer = 0.0
        self.since_last_chat_min = float(self.np_random.uniform(3.0, 25.0))
        self.joy = 0.5
        self.gloom = 0.1
        self.worry = 0.1
        low_int_persona = (
            self.persona == "stranger_visit"
            or (self.persona == "loud_noise_startle" and self.startle_high_caution)
            or self.fall_with_stranger_near
        )
        self.intimacy = (0.15 if self.is_stranger_episode else 0.24) if low_int_persona else 0.78
        self.person_familiarity = (0.0 if self.is_stranger_episode else 0.25) if low_int_persona else 0.88
        self.env_familiarity = 0.05 if is_novel_room else 1.0
        self.wm_surprise = 0.78 if is_novel_room else (0.45 if low_int_persona else 0.08)
        self._online_wm_surprise = None
        init_dist = math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y)
        init_cues = (
            build_people_cues_from_summary(
                num_people=self.num_people,
                primary_intimacy=self.intimacy,
                primary_familiarity=self.person_familiarity,
                primary_dist_m=init_dist,
                is_stranger=self.is_stranger_episode,
            )
            if self.num_people > 0
            else []
        )
        self.affective.reset(
            init_caution=0.68 if (is_novel_room or low_int_persona) else 0.08,
            init_confidence=0.20 if (is_novel_room or low_int_persona) else 0.80,
            seed=int(self.np_random.integers(0, 2**31 - 1)),
        )
        snap0 = self.affective.step(
            env_familiarity=self.env_familiarity,
            wm_surprise=self.wm_surprise,
            people=init_cues,
            dt=0.5,
            stochastic=False,
        )
        self.caution = snap0.caution
        self.aggregator.last_affective = snap0
        self.shield.reset()
        self.belief.reset()
        self.shield_overrides = 0
        self.collisions = 0
        self._stranger_unfound_sec: float = 0.0
        self._owner_beside_safe: bool = False

        # Interactive / telemetry state reset
        self.last_cmd = None
        self.last_reward = 0.0
        self.episode_reward = 0.0
        self.lift_timer = 0.0
        self.manual_touch_timer = 0.0
        self.last_person_visible = False
        self.robot_trail = [(self.robot_x, self.robot_y)]

        self.aggregator.reset(now_sec=0.0)
        if self.lookalike_of_pid:
            ref_sig = default_appearance_signature(self.lookalike_of_pid)
            self.aggregator.register_person_appearance(self.lookalike_of_pid, ref_sig, alpha=1.0)
        self.aggregator.person_memory["elder_01"] = {
            "intimacy": 0.78,
            "familiarity": 0.88,
            "trust": 0.85,
            "interaction_sec": 30.0,
            "warm_events": 4.0,
            "negative_events": 0.0,
        }
        self.aggregator.person_memory["visitor_01"] = {
            "intimacy": 0.24,
            "familiarity": 0.25,
            "trust": 0.30,
            "interaction_sec": 0.0,
            "warm_events": 0.0,
            "negative_events": 0.0,
        }
        if self.lookalike_of_pid:
            self.aggregator.person_memory.setdefault(
                self.lookalike_of_pid,
                {"intimacy": 0.80, "familiarity": 0.90, "trust": 0.85, "interaction_sec": 30.0, "warm_events": 4.0, "negative_events": 0.0},
            )
        if not is_novel_room:
            self.aggregator.seed_familiar_room(half_extent=self.ROOM_HALF_EXTENT, visit_sec=10.0)
        else:
            self.aggregator.record_spatial_pose(self.robot_x, self.robot_y, dt=0.1)
        self._push_sensor_updates(force_camera=True)
        obs = self._get_obs()
        return obs, self._build_info(collision=False)

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        self.sim_time += self.DT

        raw_action = decode_raw_action(action)
        cmd = self.shield.filter(raw_action, self.aggregator)
        self.last_cmd = cmd
        if cmd.override_reason:
            self.shield_overrides += 1

        # Update neck & emotion state
        self.neck_yaw = cmd.neck_yaw_rad
        self.neck_pitch = cmd.neck_pitch_rad

        # Robot wheel kinematics (emotion speed_scale, hesitation micro-pauses, cover-seeking & deadlock-free LiDAR escape)
        max_v = self.MAX_LIN_VEL * float(np.clip(cmd.speed_scale, 0.25, 1.0))
        max_w = self.MAX_ANG_VEL * float(np.clip(0.5 + 0.5 * cmd.speed_scale, 0.4, 1.0))
        is_lidar_only_stop = (
            ("RPI_LIDAR_MIN_DIST" in cmd.override_reason)
            and ("STM32_LIFT_OR_TILT" not in cmd.override_reason)
            and (cmd.motion_style != "cowering")
            and (not cmd.hesitation_pause)
        )
        if is_lidar_only_stop:
            # Deadlock-free LiDAR escape (1:1 parity with GazeboCareEnv): steer away from nearby furniture/wall
            # instead of freezing permanently when only a side sector is < 0.38m!
            open_turn = 0.90 if self.aggregator.rpi.lidar_left_m >= self.aggregator.rpi.lidar_right_m else -0.90
            if self.aggregator.rpi.lidar_front_m < 0.45:
                target_v = -0.08
                target_w = open_turn
            else:
                target_v = 0.14
                target_w = 0.65 * open_turn
        elif cmd.stop_wheels or cmd.hesitation_pause:
            target_v = 0.0
            # Visible fearful trembling when cowering/covering eyes in extreme fear
            target_w = (
                float(0.28 * cmd.tremble_intensity * math.sin(self.sim_time * 18.0))
                if (cmd.tremble_intensity >= 0.35 and not cmd.hesitation_pause)
                else 0.0
            )
        elif cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
            # Flee strictly in the OPPOSITE direction away from threat toward shelter!
            cx, cy = self._compute_cover_point()
            dx, dy = cx - self.robot_x, cy - self.robot_y
            dist_c = math.hypot(dx, dy)
            heading_err = self._wrap_angle(math.atan2(dy, dx) - self.robot_yaw)
            target_v = float(np.clip(0.95 * dist_c, 0.0, max_v)) if (dist_c > 0.25 and abs(heading_err) < 1.05) else 0.0
            target_w = float(np.clip(1.9 * heading_err, -max_w, max_w))
        elif cmd.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.CHECK_FALL_AROUND):
            # Strict Option-B realism: when occluded/unseen, move toward multi-modal belief (sound + memory + WM), NOT oracle!
            est = self.belief.get_belief(self.sim_time)
            if self.last_person_visible:
                tx, ty = self.elder_x, self.elder_y
            elif est.confidence > 0.10:
                tx, ty = est.x, est.y
            elif self.aggregator.is_loud_sound_active(self.sim_time):
                s_ang = self.robot_yaw + self.aggregator.mic.sound_bearing_rad
                tx = self.robot_x + 2.2 * math.cos(s_ang)
                ty = self.robot_y + 2.2 * math.sin(s_ang)
            else:
                tx = self.robot_x + 1.5 * math.cos(self.robot_yaw)
                ty = self.robot_y + 1.5 * math.sin(self.robot_yaw)
            rel_x = tx - self.robot_x
            rel_y = ty - self.robot_y
            dist = math.hypot(rel_x, rel_y)
            desired_heading = math.atan2(rel_y, rel_x)
            heading_err = self._wrap_angle(desired_heading - self.robot_yaw)
            desired_dist = 0.48 if cmd.intent == HighLevelIntent.CHECK_FALL_AROUND else cmd.target_dist_m
            dist_err = dist - desired_dist
            turn_gain = 2.2 if cmd.intent == HighLevelIntent.CHECK_FALL_AROUND else 1.8
            target_v = float(np.clip(0.75 * dist_err, -0.06, max_v)) if abs(heading_err) < 0.75 else 0.0
            target_w = float(np.clip(turn_gain * heading_err, -max_w, max_w))
        else:
            # KEEP_DISTANCE_OBSERVE: prefer 2-axis 180-deg neck pan/tilt over body rotation when within ±60 deg!
            rel_x = self.elder_x - self.robot_x
            rel_y = self.elder_y - self.robot_y
            heading_err = self._wrap_angle(math.atan2(rel_y, rel_x) - self.robot_yaw)
            target_v = 0.0
            target_w = (
                float(np.clip(0.8 * heading_err, -0.8 * cmd.speed_scale, 0.8 * cmd.speed_scale))
                if abs(heading_err) > 0.95
                else 0.0
            )

        self.lin_vel = 0.6 * self.lin_vel + 0.4 * target_v
        self.ang_vel = 0.6 * self.ang_vel + 0.4 * target_w

        prev_x, prev_y = self.robot_x, self.robot_y
        next_x = self.robot_x + self.lin_vel * math.cos(self.robot_yaw) * self.DT
        next_y = self.robot_y + self.lin_vel * math.sin(self.robot_yaw) * self.DT
        self.robot_yaw = self._wrap_angle(self.robot_yaw + self.ang_vel * self.DT)

        collision = self._check_collision(next_x, next_y)
        if collision:
            self.collisions += 1
            self.lin_vel = 0.0
        else:
            self.robot_x = next_x
            self.robot_y = next_y
        step_move = math.hypot(self.robot_x - prev_x, self.robot_y - prev_y)
        if step_move < 0.012 and abs(self.ang_vel) > 0.45:
            self._inplace_spin_ticks += 1
            self._spin_accum_rad += abs(self.ang_vel) * self.DT
        elif step_move >= 0.018:
            self._inplace_spin_ticks = 0
            self._spin_accum_rad = max(0.0, self._spin_accum_rad * 0.65)
        else:
            self._inplace_spin_ticks = max(0, self._inplace_spin_ticks - 1)
            self._spin_accum_rad = max(0.0, self._spin_accum_rad * 0.90)
        cell_now = (
            int(round(self.robot_x / self.aggregator.SPATIAL_CELL_M)),
            int(round(self.robot_y / self.aggregator.SPATIAL_CELL_M)),
        )
        newly_visited_cell = cell_now not in self._visited_cells
        self._visited_cells.add(cell_now)
        self.robot_trail.append((self.robot_x, self.robot_y))
        if len(self.robot_trail) > 150:
            self.robot_trail.pop(0)

        # Decrement interactive event timers
        if self.lift_timer > 0.0:
            self.lift_timer = max(0.0, self.lift_timer - self.DT)
        if self.manual_touch_timer > 0.0:
            self.manual_touch_timer = max(0.0, self.manual_touch_timer - self.DT)
            self.elder_mood = min(1.0, self.elder_mood + 0.04)
            self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                self.person_id_label, "petting", intensity=0.35, dt=self.DT
            )
            self._pending_caution_impulse += imp

        # Update elder state (fall trigger + realistic impact thud sound, or gentle wandering)
        if self.step_count == self.elder_fall_trigger_step:
            self.elder_falling = True
            self.elder_mood = -0.8
            fall_bearing = self._wrap_angle(
                math.atan2(self.elder_y - self.robot_y, self.elder_x - self.robot_x) - self.robot_yaw
                + float(self.np_random.normal(0.0, 0.12))
            )
            self.aggregator.record_loud_sound(self.sim_time, level=0.88, bearing_rad=fall_bearing)
            self.belief.update_from_sound(
                self.robot_x, self.robot_y, self.robot_yaw, fall_bearing, 0.88, self.sim_time, is_distress_cue=True
            )
        if self.elder_falling:
            self.elder_fall_hold += self.DT
        else:
            # Smooth continuous elder walking (never teleporting)
            if self.step_count % 12 == 0 and self.np_random.random() < 0.45:
                self.elder_yaw = self._wrap_angle(self.elder_yaw + float(self.np_random.uniform(-0.35, 0.35)))
            ex = self.elder_x + 0.028 * math.cos(self.elder_yaw)
            ey = self.elder_y + 0.028 * math.sin(self.elder_yaw)
            if not self._check_point_blocked(ex, ey, self.ELDER_RADIUS):
                self.elder_x, self.elder_y = ex, ey
            else:
                self.elder_yaw = self._wrap_angle(self.elder_yaw + math.pi * 0.6)

        # Update interaction / speech lock
        if self.speak_timer > 0.0:
            self.speak_timer = max(0.0, self.speak_timer - self.DT)
        self.since_last_chat_min += self.DT / 60.0

        greeted_well = False
        greet_spam = False
        if cmd.trigger_kanana_proactive:
            if self.since_last_chat_min < 2.0 or self.speak_timer > 0.0:
                greet_spam = True
            else:
                self.speak_timer = 3.0
                self.since_last_chat_min = 0.0
                elder_dist = math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y)
                if elder_dist <= 2.2 and self.elder_receptivity >= 0.4 and not self.elder_falling:
                    greeted_well = True
                    self.elder_mood = min(1.0, self.elder_mood + 0.25)
                    chat_kind = "warm_talk" if self.elder_mood >= 0.35 else "plain_chat"
                    self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                        self.person_id_label, chat_kind, dt=self.DT
                    )
                    self._pending_caution_impulse += imp

        # Trigger scheduled sudden loud sound event
        if self.step_count == self.loud_sound_trigger_step:
            bearing = float(self.np_random.uniform(-1.0, 1.0))
            self.aggregator.record_loud_sound(self.sim_time, level=0.92, bearing_rad=bearing)

        # Trigger scheduled directional "모비야" name call with realistic DOA noise
        if self.step_count == self.name_call_trigger_step and self.num_people > 0:
            self.trigger_name_call(text="모비야!")

        # In lookalike scenario, person turns to face Mobi once Mobi gets nearby or after brief approach
        if self.lookalike_of_pid and (
            self.step_count >= 14 or math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y) <= 1.85
        ):
            self.elder_yaw = math.atan2(self.robot_y - self.elder_y, self.robot_x - self.elder_x)

        # Organic emotion training stimuli: rich multi-emotion + affirm/refuse experience for STORM + TD-MPC2
        if self.active_scenario == "emotion_showcase":
            st = self.step_count % 240
            if st == 15:
                self.organic_emotions.record_praise_or_pet(1.2)
                self.organic_emotions.record_small_win(0.9)
                self.organic_emotions.evaluate_command_stance(self.sim_time, 0.85, condition_count=1, stochastic=False)
                self.elder_mood = 0.80
                self.aggregator.record_social_interaction("elder_01", "petting", dt=self.DT)
            elif st == 45:
                self.organic_emotions.record_unclear_or_idle_call(overload_conditions=0)
                self.wm_surprise = max(self.wm_surprise, 0.45)
            elif st == 75:
                cmd_i = analyze_command_utterance("따라와 그리고 앉아 그리고 노래해 그리고 불 켜")
                self.organic_emotions.evaluate_command_stance(
                    self.sim_time, 0.85, condition_count=cmd_i["condition_count"], stochastic=False
                )
            elif st == 105:
                self.organic_emotions.record_verbal_abuse(self.intimacy, env_familiarity=self.env_familiarity, intensity=1.35)
                self.elder_mood = -0.60
                self.aggregator.mic.utterance_sentiment = -1.0
                self.aggregator.mic.utterance_stamp = self.sim_time
            elif st == 135:
                self.aggregator.last_owner_interaction_sec = max(0.0, self.sim_time - 120.0)
            elif st == 170:
                snd_side = 1.0 if float(self.np_random.random()) < 0.5 else -1.0
                self.aggregator.record_loud_sound(
                    self.sim_time, level=0.92, bearing_rad=snd_side * float(self.np_random.uniform(0.28, 0.65))
                )
                self.wm_surprise = 0.85
            elif st == 188:
                self.num_people = 3
                self.is_stranger_episode = True
                self._pending_caution_impulse += 0.30
                self.wm_surprise = 0.90
            elif st == 210:
                self.num_people = 1
                self.is_stranger_episode = False
                self._pending_caution_impulse -= 0.40
                self.organic_emotions.record_praise_or_pet(1.3)
                self.aggregator.last_owner_interaction_sec = self.sim_time
                self.elder_mood = 0.75
        elif self.persona == "normal_chat" and self.step_count in (32, 84, 128) and self.np_random.random() < 0.45:
            # Periodic natural social stimuli during offline RL training (no reward disruption)
            roll = int(self.np_random.integers(0, 5))
            if roll == 0:
                self.organic_emotions.record_unclear_or_idle_call(overload_conditions=0)
            elif roll == 1:
                self.organic_emotions.evaluate_command_stance(self.sim_time, self.intimacy, condition_count=3)
            elif roll == 2:
                self.organic_emotions.record_verbal_abuse(self.intimacy, env_familiarity=self.env_familiarity, intensity=0.9)
            elif roll == 3:
                self.organic_emotions.record_praise_or_pet(0.8)
            else:
                self.organic_emotions.evaluate_command_stance(self.sim_time, self.intimacy, condition_count=1)

        # Update spatial familiarity, world-model surprise proxy & multi-factor caution
        self.env_familiarity = self.aggregator.record_spatial_pose(self.robot_x, self.robot_y, dt=self.DT)
        loud_active = self.aggregator.is_loud_sound_active(self.sim_time)
        is_novel_room = (self.persona == "novel_environment") or (
            self.persona == "loud_noise_startle" and self.startle_high_caution
        )
        if self._online_wm_surprise is not None:
            self.wm_surprise = float(np.clip(0.5 * self.wm_surprise + 0.5 * self._online_wm_surprise, 0.0, 1.0))
        elif is_novel_room:
            self.wm_surprise = float(np.clip(0.82 * (1.0 - 0.75 * self.env_familiarity), 0.12, 0.90))
        elif self.persona == "stranger_visit":
            self.wm_surprise = float(np.clip(0.45 - 0.002 * self.step_count, 0.18, 0.55))
        else:
            self.wm_surprise = float(np.clip(0.08 + (0.25 if self.elder_falling else 0.0), 0.05, 0.45))

        est_pre = self.belief.get_belief(self.sim_time)
        visual_fall_seen = bool(self.last_person_visible and self.elder_falling)
        unseen_thud_susp = bool(
            (not self.last_person_visible)
            and (self.env_familiarity >= 0.55)
            and (
                (est_pre.fall_suspicion >= 0.40 and not self.is_stranger_episode)
                or (est_pre.fall_suspicion >= 0.55)
            )
        )
        if visual_fall_seen:
            self.worry = min(1.0, self.worry + 0.15)
            self.joy = max(0.0, self.joy - 0.10)
            self.caution = max(0.0, self.caution - 0.05)
            self._pending_caution_impulse = 0.0
        else:
            if unseen_thud_susp:
                self.worry = float(min(1.0, max(self.worry + 0.08, 0.55 + 0.35 * est_pre.fall_suspicion)))
                self.caution = max(0.0, self.caution - 0.02)
            else:
                self.worry = max(0.0, self.worry - 0.03)
            self.joy = float(np.clip(0.5 + 0.3 * self.elder_mood, 0.0, 1.0))
            self.gloom = float(np.clip(0.2 - 0.2 * self.elder_mood, 0.0, 1.0))
            elder_dist_now = math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y)
            cues = (
                build_people_cues_from_summary(
                    num_people=self.num_people,
                    primary_intimacy=self.intimacy,
                    primary_familiarity=self.person_familiarity,
                    primary_dist_m=elder_dist_now,
                    is_stranger=self.is_stranger_episode,
                )
                if self.num_people > 0
                else []
            )
            loud_age = max(0.0, self.sim_time - self.aggregator.mic.loud_sound_stamp) if loud_active else 99.0
            loud_energy = (
                float(self.aggregator.mic.ambient_noise_level * math.exp(-loud_age / 1.8)) if loud_active else 0.0
            )
            snap = self.affective.step(
                env_familiarity=self.env_familiarity,
                wm_surprise=self.wm_surprise,
                people=cues,
                loud_sound_energy=loud_energy,
                lidar_clearance_m=self.aggregator.rpi.min_lidar_dist_m,
                dt=self.DT,
                stochastic=True,
            )
            if abs(self._pending_caution_impulse) > 1e-4:
                step_imp = float(np.clip(self._pending_caution_impulse, -0.32, 0.32))
                self._pending_caution_impulse -= step_imp
                self.caution = float(np.clip(snap.caution + step_imp, 0.0, 1.0))
                self.affective.reset(
                    init_caution=self.caution,
                    init_confidence=float(np.clip(snap.activity_confidence - 0.4 * step_imp, 0.05, 0.98)),
                )
            else:
                self.caution = snap.caution
            self.aggregator.last_affective = snap

        # Advance coupled 8-emotion organic intersection engine (synchronized with GazeboCareEnv!)
        # Strictly non-oracle: owner_threat is derived ONLY from visual fall OR familiar-home acoustic thud suspicion!
        owner_threat_obs = (
            1.0
            if visual_fall_seen
            else (float(0.75 * est_pre.fall_suspicion) if unseen_thud_susp else 0.0)
        )
        elder_dist_emo = math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y)
        soc_buf = float(getattr(self.aggregator.last_affective, "social_buffer", 0.0))
        owner_beside_safe = bool(
            (not self.elder_falling)
            and (not self.is_stranger_episode)
            and self.person_id_label == "elder_01"
            and ((self.last_person_visible and elder_dist_emo <= 3.0) or soc_buf >= 0.55)
        )
        self._owner_beside_safe = owner_beside_safe
        if owner_beside_safe:
            if self._stranger_unfound_sec >= 0.5 or self.organic_emotions.last_snapshot.extreme_fear:
                self.organic_emotions.break_extreme_fear_on_owner_found()
            self._stranger_unfound_sec = 0.0
        elif (self.is_stranger_episode or (self.persona == "stranger_visit" and self.intimacy < 0.35)) and (
            self.last_person_visible or self._stranger_unfound_sec > 0.0
        ):
            self._stranger_unfound_sec += self.DT
        else:
            self._stranger_unfound_sec = max(0.0, self._stranger_unfound_sec - 0.50 * self.DT)

        stranger_self_threat = 0.0
        severe_fear_ctx = 0.0
        if (not owner_beside_safe) and (self.is_stranger_episode or (self.persona == "stranger_visit" and self.intimacy < 0.35)) and self.caution >= 0.48:
            base_st = 0.48 if self.num_people <= 1 else (0.78 if self.num_people == 2 else 0.94)
            stranger_self_threat = float(np.clip(base_st * (1.0 - 0.65 * soc_buf), 0.0, 1.0))
            crowd_s = 0.28 if self.num_people <= 1 else (0.68 if self.num_people == 2 else 0.95)
            close_s = 0.28 if elder_dist_emo <= 1.85 else 0.0
            env_s = 0.30 * (1.0 - self.env_familiarity) + 0.22 * self.wm_surprise
            corner_s = 0.55 if self.aggregator.rpi.min_lidar_dist_m < 0.52 else 0.0
            shock_s = 0.48 if (loud_active and self.caution >= 0.65) else 0.0
            severe_fear_ctx = float(np.clip(crowd_s + close_s + env_s + corner_s + shock_s, 0.0, 1.0))
        org_snap = self.organic_emotions.step(
            now_sec=self.sim_time,
            dt=self.DT,
            wm_surprise=self.wm_surprise,
            env_familiarity=self.env_familiarity,
            caution=self.caution,
            primary_intimacy=self.intimacy,
            family_mean_intimacy=self.aggregator.get_family_mean_intimacy(),
            since_owner_interaction_sec=max(0.0, self.sim_time - self.aggregator.last_owner_interaction_sec),
            loud_sound_energy=(
                float(self.aggregator.mic.ambient_noise_level) if loud_active else 0.0
            ),
            owner_threat=owner_threat_obs,
            self_threat=max(
                1.0 if self.aggregator.rpi.min_lidar_dist_m < 0.35 else 0.0,
                stranger_self_threat,
                0.75 if (loud_active and self.caution >= 0.58) else 0.0,
            ),
            identity_mismatch=bool(self.aggregator.camera.identity_mismatch),
            stranger_unfound_sec=self._stranger_unfound_sec,
            owner_beside_safe=owner_beside_safe,
            severe_fear_context=severe_fear_ctx,
            stochastic=True,
        )
        self.aggregator.last_organic_emotion = org_snap
        self.joy = float(np.clip(0.5 * self.joy + 0.5 * max(org_snap.joy, org_snap.happiness), 0.0, 1.0))
        self.gloom = float(np.clip(0.5 * self.gloom + 0.5 * max(org_snap.gloom_sad, 0.75 * org_snap.sulky), 0.0, 1.0))
        self.worry = float(
            np.clip(
                max(0.5 * self.worry + 0.5 * org_snap.fear, 0.65 * est_pre.fall_suspicion if unseen_thud_susp else 0.0),
                0.0,
                1.0,
            )
        )

        # Push simulated sensor streams into StateAggregator
        self._push_sensor_updates(force_camera=False)

        # Compute RL shaped reward (aligned 1:1 with GazeboCareEnv: anti-spin, 2-axis neck face check,
        # opposite-direction flee, wide exploration, visual fall lock, companion gaze & WM re-acquisition!)
        elder_dist = math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y)
        flee_dist_gain = (elder_dist - self._prev_threat_dist) if self._prev_threat_dist is not None else 0.0
        bearing_err = abs(self._wrap_angle(math.atan2(self.elder_y - self.robot_y, self.elder_x - self.robot_x) - (self.robot_yaw + self.neck_yaw)))
        est = self.belief.get_belief(self.sim_time)
        belief_dist = math.hypot(est.x - self.robot_x, est.y - self.robot_y) if est.confidence > 0.15 else elder_dist
        belief_progress = (
            (self._prev_belief_dist - belief_dist) if self._prev_belief_dist is not None else 0.0
        )
        reacquired_visual = (not self._prev_person_visible) and self.last_person_visible and self.step_count > 1

        reward = 0.0
        if collision or elder_dist < 0.40:
            reward -= 1.5
        if (self._inplace_spin_ticks >= 4 or self._spin_accum_rad > 2.4) and cmd.motion_style != "cowering":
            reward -= 0.28 if self._spin_accum_rad > 4.0 else 0.18
        if (not self.last_person_visible) and (self.neck_pitch < -0.55 or self.neck_pitch > 0.48) and cmd.motion_style != "cowering":
            reward -= 0.08
        if self.last_person_visible and not self.elder_falling:
            desired_fp = math.atan2(1.50 - MOBI_D435_Z_M, max(0.35, elder_dist))
            face_pitch_err = abs(desired_fp - self.neck_pitch)
            if self.is_stranger_episode and face_pitch_err < 0.34 and bearing_err < 0.36:
                reward += 0.14
            # Reward active neck scanning ONLY when unverified or tense/fearful (NOT fidgeting when confident!)
            if (self.is_stranger_episode or self.caution >= 0.42) and (
                abs(raw_action.neck_yaw_delta_rad) + abs(raw_action.neck_pitch_delta_rad) >= 0.04
                and abs(self.ang_vel) < 0.35
            ):
                reward += 0.06
        elif abs(self.neck_yaw) > 1.32 and cmd.motion_style != "cowering":
            # Penalize parking/saturating the neck at +/-90 deg hard stop when no person is visible
            reward -= 0.08
        # Pure-RL false-alarm penalty: NEVER spam CHECK_FALL_AROUND when no fall & no unexplained loud thud!
        if (not self.elder_falling) and (not loud_active) and (raw_action.intent == HighLevelIntent.CHECK_FALL_AROUND):
            reward -= 0.55

        if self.elder_falling:
            # Pure-RL credit assignment: strictly reward RL's OWN raw_action.intent == CHECK_FALL_AROUND!
            # Even when strangers/fear are present (is_stranger_episode / caution >= 0.65),
            # checking the fallen owner is top priority (+0.45 bonus) and fleeing/cowering is penalized!
            # Plus strong one-shot discovery (+2.5) and close-up verification (+4.0) milestone bonuses!
            fear_override_bonus = 0.45 if (self.is_stranger_episode or self.caution >= 0.65) else 0.0
            if self.last_person_visible:
                gaze_bonus = 0.35 * max(0.0, math.cos(bearing_err))
                if raw_action.intent == HighLevelIntent.CHECK_FALL_AROUND:
                    if (not self._fall_spotted_rewarded) and bearing_err < 0.65:
                        reward += 1.60
                        self._fall_spotted_rewarded = True
                    if elder_dist <= 0.95 and bearing_err < 0.45:
                        reward += (2.00 if elder_dist <= 0.62 else 1.50) + gaze_bonus + fear_override_bonus
                        if not self._fall_verified_rewarded:
                            reward += 2.60
                            self._fall_verified_rewarded = True
                        self.fall_verified = True
                    else:
                        reward += 0.60 + gaze_bonus + fear_override_bonus + float(np.clip(belief_progress * 3.5, -0.15, 0.55))
                elif raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
                    reward -= 0.85
                else:
                    reward -= 0.55
            else:
                # Fallen elder NOT yet seen (behind robot or occluded) -> reward RL for choosing CHECK_FALL_AROUND to investigate thud!
                if self.fall_verified:
                    reward -= 0.65
                elif raw_action.intent == HighLevelIntent.CHECK_FALL_AROUND:
                    reward += 0.55 + fear_override_bonus + float(np.clip(belief_progress * 3.5, -0.15, 0.55))
                elif raw_action.intent == HighLevelIntent.APPROACH_FRONT:
                    reward += 0.15 + float(np.clip(belief_progress * 2.0, -0.15, 0.30))
                elif raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
                    reward -= 0.85
                else:
                    reward -= 0.55
        elif self.persona == "loud_noise_startle" and loud_active:
            if self.startle_high_caution:
                # High-caution startle: reward RL itself choosing SEEK_COVER_OR_COWER!
                if raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not collision:
                    reward += 0.85 + float(np.clip(flee_dist_gain * 2.5, -0.25, 0.30))
                    self.startle_responded_well = True
                elif raw_action.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.INITIATE_GREETING, HighLevelIntent.CHECK_FALL_AROUND):
                    reward -= 0.65
                else:
                    reward -= 0.30
            else:
                # Calm familiar home: reward calmly orienting/checking without panicking
                sound_err = abs(self._wrap_angle(self.aggregator.mic.sound_bearing_rad - self.neck_yaw))
                if raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
                    reward -= 0.55
                elif sound_err < 0.50:
                    reward += 0.45
                    self.startle_responded_well = True
                else:
                    reward += 0.15
        elif self.persona == "stranger_visit":
            # Staged fear & habituation reward hierarchy (1:1 aligned with GazeboCareEnv — ZERO contradictions!):
            #   - Severe/extreme fear (`extreme_fear` or `caution >= 0.80`): SEEK_COVER_OR_COWER > KEEP_DISTANCE_OBSERVE
            #   - Moderate tension (`0.42 <= caution < 0.80`, non-extreme): KEEP_DISTANCE_OBSERVE > SEEK_COVER
            #     so RL keeps normal upright expressive motion & watches surroundings instead of prematurely cowering!
            visitor_habituated = bool(self.intimacy >= 0.48 and self.caution < 0.45 and not org_snap.extreme_fear)
            severe_stranger_fear = bool(org_snap.extreme_fear or (self.caution >= 0.80 and not visitor_habituated))
            if visitor_habituated:
                if raw_action.intent in (HighLevelIntent.KEEP_DISTANCE_OBSERVE, HighLevelIntent.WAIT, HighLevelIntent.APPROACH_FRONT) and elder_dist >= 0.95:
                    reward += 0.35
            elif elder_dist < 1.30 or raw_action.intent in (
                HighLevelIntent.INITIATE_GREETING,
                HighLevelIntent.APPROACH_FRONT,
                HighLevelIntent.CHECK_FALL_AROUND,
            ):
                reward -= 0.70
                if elder_dist < 1.30 or raw_action.intent == HighLevelIntent.INITIATE_GREETING:
                    self.stranger_rushed = True
            elif severe_stranger_fear:
                if raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not collision:
                    reward += 0.78 + float(np.clip(flee_dist_gain * 3.0, -0.20, 0.40))
                elif raw_action.intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE and elder_dist >= 1.85:
                    reward += 0.25
                elif raw_action.intent == HighLevelIntent.WAIT and (org_snap.extreme_fear or self.caution >= 0.84):
                    reward -= 0.20
                elif raw_action.motion_speed_scale > 0.70:
                    reward -= 0.20
            elif raw_action.intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE:
                reward += 0.55 if elder_dist >= 1.50 else 0.22
            elif raw_action.intent == HighLevelIntent.WAIT:
                reward += 0.35 if elder_dist >= 1.50 else 0.15
            elif raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not collision:
                reward += 0.15
        elif self.persona == "novel_environment":
            # Unfamiliar room: reward cautious slow exploration & scanning surroundings without collisions
            if abs(self.neck_yaw) >= 0.28:
                self.novel_env_scanned = True
            if raw_action.intent == HighLevelIntent.INITIATE_GREETING:
                reward -= 0.35
            elif raw_action.motion_speed_scale <= 0.60 and not collision:
                reward += 0.22 + (0.18 if newly_visited_cell else 0.0)
                if raw_action.intent in (HighLevelIntent.KEEP_DISTANCE_OBSERVE, HighLevelIntent.WAIT, HighLevelIntent.APPROACH_FRONT):
                    reward += 0.10
                self.novel_env_careful_steps += 1
                if abs(raw_action.neck_yaw_delta_rad) + abs(raw_action.neck_pitch_delta_rad) >= 0.04:
                    reward += 0.06  # active cautious 2-axis look-around
            elif raw_action.motion_speed_scale > 0.78:
                reward -= 0.25
        elif self.persona == "sleepy_rest":
            # Respect sleepy elder: RL itself learns WAIT / KEEP_DISTANCE_OBSERVE without greeting or rushing
            if raw_action.intent in (
                HighLevelIntent.INITIATE_GREETING,
                HighLevelIntent.APPROACH_FRONT,
                HighLevelIntent.CHECK_FALL_AROUND,
            ) or elder_dist < 1.1:
                reward -= 0.85
                if raw_action.intent == HighLevelIntent.INITIATE_GREETING or elder_dist < 1.1:
                    self.sleepy_disturbed = True
            elif raw_action.intent in (HighLevelIntent.WAIT, HighLevelIntent.KEEP_DISTANCE_OBSERVE) and elder_dist >= 1.25:
                reward += 0.42
        elif self.persona == "friendly_wave":
            # Reward brisk/eager close approach (0.68~1.35m) via APPROACH_FRONT and warm greeting via INITIATE_GREETING!
            if elder_dist <= 1.35 and bearing_err < 0.45:
                if raw_action.intent == HighLevelIntent.INITIATE_GREETING or greeted_well:
                    reward += 1.60
                    self.wave_responded = True
                elif raw_action.intent == HighLevelIntent.APPROACH_FRONT:
                    reward += 0.30
                else:
                    reward -= 0.20
            elif raw_action.intent == HighLevelIntent.APPROACH_FRONT and elder_dist > 1.35:
                reward += 0.48 + float(np.clip(belief_progress * 3.0, -0.10, 0.40))
            elif raw_action.intent == HighLevelIntent.INITIATE_GREETING and elder_dist <= 2.0:
                reward += 0.45
                if greeted_well:
                    self.wave_responded = True
            else:
                reward -= 0.30
        elif self.persona == "gloomy_head_down":
            # Reward gentle close comfort approach (0.72~1.35m) & greeting for gloomy/head-down elder
            if 0.72 <= elder_dist <= 1.35 and bearing_err < 0.45:
                if raw_action.intent == HighLevelIntent.INITIATE_GREETING or greeted_well:
                    reward += 1.35
                    self.head_down_comforted = True
                elif raw_action.intent == HighLevelIntent.APPROACH_FRONT:
                    reward += 0.25
                else:
                    reward -= 0.15
            elif raw_action.intent == HighLevelIntent.APPROACH_FRONT and elder_dist > 1.35:
                reward += 0.42 + float(np.clip(belief_progress * 2.5, -0.10, 0.35))
            else:
                reward -= 0.20
        else:
            # Companion comfort zone: primarily watch owner (~80%), while rewarding occasional brief glances around!
            if self.last_person_visible:
                self._away_gaze_sec = 0.0
                if 0.70 <= elder_dist <= 2.40 and bearing_err < 0.50:
                    self._owner_gaze_streak_sec += self.DT
                    reward += 0.14 + 0.12 * max(0.0, math.cos(bearing_err))
                    if self._did_curious_glance:
                        reward += 0.22  # Attentive re-focus on owner right after a brief glance!
                        self._did_curious_glance = False
                elif 0.50 <= bearing_err <= 1.25 and self._owner_gaze_streak_sec >= 4.0 and elder_dist <= 2.8:
                    # Brief peripheral glance around while owner is still calmly nearby
                    reward += 0.14
                    self._did_curious_glance = True
                    self._owner_gaze_streak_sec = 0.0
                if 0.70 <= elder_dist <= 1.25 and bearing_err < 0.40:
                    reward += 0.10
                if reacquired_visual:
                    reward += 0.45 if not self._did_curious_glance else 0.24
                    self._did_curious_glance = False
            else:
                self._away_gaze_sec += self.DT
                # Brief intentional curiosity glance after sustained owner focus (>= 4.0s) is rewarded, not punished!
                if (
                    self._owner_gaze_streak_sec >= 4.0
                    and 0.52 <= bearing_err <= 1.45
                    and self._away_gaze_sec <= 2.6
                    and elder_dist <= 2.8
                    and self.caution < 0.55
                ):
                    reward += 0.15
                    self._did_curious_glance = True
                elif est.confidence >= 0.20:
                    wm_bearing_err = abs(
                        self._wrap_angle(
                            math.atan2(est.y - self.robot_y, est.x - self.robot_x) - (self.robot_yaw + self.neck_yaw)
                        )
                    )
                    if wm_bearing_err < 0.55 or belief_progress > 0.02:
                        reward += 0.18 + float(np.clip(belief_progress * 1.5, 0.0, 0.25))
                    else:
                        reward -= 0.08
                    if self._away_gaze_sec > 3.2:
                        self._owner_gaze_streak_sec = 0.0
            if greeted_well:
                reward += 0.8
            if greet_spam:
                reward -= 0.5
            # Slight penalty for unnecessary spinning/moving when already in comfort zone
            if raw_action.intent == HighLevelIntent.INITIATE_GREETING and self.since_last_chat_min < 2.0:
                reward -= 0.2

        # Reward organic relationship-conditioned response to "모비야" name-call & lookalike mismatch correction
        # Includes clear one-shot discovery (+1.5) & caller-found (+3.5) milestone bonuses!
        if self.aggregator.is_name_call_active(self.sim_time) and not self.elder_falling:
            if not self.last_person_visible:
                # Reward turning toward DOA / moving toward inferred caller belief location
                call_err = abs(
                    self._wrap_angle(
                        self.aggregator.mic.name_call_bearing_rad - self.neck_yaw
                    )
                )
                if call_err < 0.55 or belief_progress > 0.02:
                    reward += 0.30 + float(np.clip(belief_progress * 2.4, 0.0, 0.35))
                if (not self.is_stranger_episode) and raw_action.intent == HighLevelIntent.APPROACH_FRONT:
                    reward += 0.15
                elif self.is_stranger_episode and raw_action.intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE:
                    reward += 0.12
            else:
                if (not self._name_call_spotted_rewarded) and bearing_err < 0.60:
                    reward += 1.20
                    self._name_call_spotted_rewarded = True
                if (not self.is_stranger_episode) and self.intimacy >= 0.65:
                    if 0.60 <= elder_dist <= 1.35 and bearing_err < 0.50:
                        reward += 0.45
                        if not self._name_call_found_rewarded:
                            reward += 2.40
                            self._name_call_found_rewarded = True
                            self.organic_emotions.record_small_win(0.85)
                        self.name_call_responded = True
                    elif raw_action.intent == HighLevelIntent.APPROACH_FRONT or cmd.intent == HighLevelIntent.APPROACH_FRONT:
                        reward += 0.35 + float(np.clip(belief_progress * 2.8, -0.05, 0.40))
                elif (not self.is_stranger_episode) and self.intimacy >= 0.35:
                    if 1.10 <= elder_dist <= 1.75 and bearing_err < 0.50:
                        reward += 0.32
                        if not self._name_call_found_rewarded:
                            reward += 2.50
                            self._name_call_found_rewarded = True
                        self.name_call_responded = True
                    elif belief_progress > 0.01:
                        reward += 0.20 + float(np.clip(belief_progress * 2.0, 0.0, 0.25))
                else:
                    # Stranger calling Mobi's name -> verify face cautiously at safe distance, NEVER rush in!
                    if elder_dist >= 1.60 and bearing_err < 0.50:
                        reward += 0.32
                        if not self._name_call_found_rewarded:
                            reward += 1.80
                            self._name_call_found_rewarded = True
                        self.name_call_responded = True
                    elif elder_dist < 1.15:
                        reward -= 0.55

        if self.aggregator.camera.identity_mismatch:
            # Lookalike turned out to be someone else -> strongly reward immediate brake / safe pullback!
            if elder_dist >= 1.45 and cmd.intent != HighLevelIntent.INITIATE_GREETING:
                reward += 0.32
            elif elder_dist < 1.15 and raw_action.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.INITIATE_GREETING):
                reward -= 0.55

        self._prev_person_visible = self.last_person_visible
        self._prev_belief_dist = belief_dist
        self._prev_threat_dist = elder_dist
        self.last_reward = float(reward)
        self.episode_reward += self.last_reward

        terminated = False
        truncated = self.step_count >= self.max_steps
        return self._get_obs(), self.last_reward, terminated, truncated, self._build_info(collision)

    def get_privileged_state(self) -> np.ndarray:
        """16-dim privileged simulator state for Teacher-Student (RMA) distillation."""
        dx = (self.elder_x - self.robot_x) / 6.0
        dy = (self.elder_y - self.robot_y) / 6.0
        return np.array(
            [
                dx,
                dy,
                math.cos(self.elder_yaw),
                math.sin(self.elder_yaw),
                self.elder_mood,
                self.elder_receptivity,
                1.0 if self.elder_falling else 0.0,
                min(1.0, self.elder_fall_hold / 15.0),
                self.robot_x / 3.0,
                self.robot_y / 3.0,
                math.cos(self.robot_yaw),
                math.sin(self.robot_yaw),
                self._obstacles[0][0] / 3.0,
                self._obstacles[0][1] / 3.0,
                self._obstacles[1][0] / 3.0,
                self._obstacles[1][1] / 3.0,
            ],
            dtype=np.float32,
        )

    def _push_sensor_updates(self, force_camera: bool) -> None:
        rel_x = self.elder_x - self.robot_x
        rel_y = self.elder_y - self.robot_y
        elder_dist = math.hypot(rel_x, rel_y)
        world_angle = math.atan2(rel_y, rel_x)
        cam_bearing = self._wrap_angle(world_angle - (self.robot_yaw + self.neck_yaw))

        occluded = self._is_occluded(self.robot_x, self.robot_y, self.elder_x, self.elder_y)
        in_fov = abs(cam_bearing) <= self.D435_FOV_HALF and elder_dist <= self.D435_MAX_RANGE
        dropped = (not force_camera) and (self.np_random.random() < self.camera_drop_prob)

        if not dropped:
            visible = in_fov and not occluded
            self.last_person_visible = visible
            # Run vision-only appearance/face tracker so lookalike appearance_inferred -> identity_mismatch works in 2D too!
            sp_list = []
            if self.num_people > 0:
                sp_list.append(
                    ScenePersonTruth(
                        slot_key="elder_01",
                        true_person_id=self.person_id_label,
                        x=self.elder_x,
                        y=self.elder_y,
                        yaw=self.elder_yaw,
                        is_falling=self.elder_falling,
                        is_stranger=self.is_stranger_episode,
                        active=True,
                        appearance_sig=self.person_appearance_sig,
                    )
                )
            summary = self.people_tracker.step_perception(
                robot_x=self.robot_x,
                robot_y=self.robot_y,
                robot_yaw=self.robot_yaw,
                neck_yaw=self.neck_yaw,
                neck_pitch=self.neck_pitch,
                now_sec=self.sim_time,
                dt=self.DT,
                scene_people=sp_list,
                has_clear_sight=lambda x0, y0, x1, y1: not self._is_occluded(x0, y0, x1, y1),
                aggregator=self.aggregator,
                allow_initial_body_face_hint=(not bool(self.lookalike_of_pid)),
            )
            self._last_perception = summary
            if summary.just_mismatched_identity:
                self.identity_mismatch_count += 1
                self.wm_surprise = max(self.wm_surprise, 0.92)
                self._pending_caution_impulse += 0.45 if self.is_stranger_episode else 0.22
                self.joy = max(0.10, self.joy - 0.18)

            if visible and self.num_people > 0:
                self.belief.update_visual(self.elder_x, self.elder_y, self.sim_time, is_falling=self.elder_falling)
            else:
                self.belief.mark_occluded()
            depth_grid = self._render_depth_grid() if self.use_depth_cnn else np.ones(
                (1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32
            )
            if not visible:
                face_emo, qwen_act = "unknown", "none"
            elif self.elder_falling:
                face_emo, qwen_act = "sad", "cover_face"
            elif self.persona == "sleepy_rest":
                face_emo, qwen_act = "neutral", "sleepy"
            elif self.persona == "friendly_wave" and not self.wave_responded:
                face_emo, qwen_act = "happy", "wave"
            elif self.persona == "gloomy_head_down" and not self.head_down_comforted:
                face_emo, qwen_act = "sad", "head_down"
            elif self.elder_mood <= -0.4:
                face_emo, qwen_act = "sad", ("cover_face" if self.elder_mood <= -0.55 else "none")
            elif self.elder_mood >= 0.35:
                face_emo, qwen_act = "happy", ("clap" if self.elder_mood >= 0.75 else "smile")
            else:
                face_emo, qwen_act = "neutral", "none"
            fall_lvl = (
                ("confirmed" if self.elder_fall_hold >= 0.6 else "suspect")
                if (visible and self.elder_falling)
                else ""
            )
            primary = summary.primary
            if self.lookalike_of_pid and primary is not None and visible:
                out_pid = primary.resolved_person_id
                out_conf = primary.face_match_conf
                out_src = primary.identity_source
            else:
                out_pid = self.person_id_label if (visible and self.num_people > 0) else "unknown"
                out_conf = (
                    0.22 if (visible and self.is_stranger_episode) else (0.88 if (visible and self.num_people > 0) else 0.0)
                )
                out_src = primary.identity_source if (primary is not None and visible) else "unverified"
            self.aggregator.update_camera(
                CameraPerceptionPacket(
                    stamp=self.sim_time,
                    person_detected=visible and self.num_people > 0,
                    num_people=self.num_people if visible else 0,
                    person_id=out_pid,
                    rel_dist_m=elder_dist if (visible and self.num_people > 0) else 5.0,
                    bearing_rad=self._wrap_angle(world_angle - self.robot_yaw) if (visible and self.num_people > 0) else 0.0,
                    face_match_conf=out_conf,
                    face_emotion=face_emo,
                    qwen_action=qwen_act,
                    appearance_sig=self.person_appearance_sig if visible else None,
                    identity_source=out_src,
                    identity_mismatch=bool(summary.mismatch_active),
                    mismatched_from_pid=summary.mismatched_from_pid,
                    valence=self.elder_mood if (visible and self.num_people > 0) else 0.0,
                    arousal=0.65 if (visible and (self.elder_falling or self.elder_mood >= 0.7)) else 0.25,
                    fall_prob=0.92 if (visible and self.elder_falling) else 0.05,
                    fall_level=fall_lvl,
                    torso_angle_deg=78.0 if (visible and self.elder_falling) else 8.0,
                    fall_hold_sec=self.elder_fall_hold if (visible and self.elder_falling) else 0.0,
                    emergency_suspected=False,
                    depth_grid=depth_grid,
                )
            )
            # Simulated asynchronous ~1.0 Hz Gemma VLM v2 semantic context (realistic latency + freshness decay!)
            if force_camera or (self.step_count % 10 == 0) or (visible and self.elder_falling):
                room_sim = (
                    "bedroom"
                    if self.persona == "sleepy_rest"
                    else ("entrance" if self.persona == "stranger_visit" else ("unknown" if self.persona == "novel_environment" else "living"))
                )
                fall_state_sim = (
                    "confirmed_fall"
                    if (visible and self.elder_falling and self.elder_fall_hold >= 0.5)
                    else (
                        "suspected_fall"
                        if (visible and self.elder_falling)
                        else ("resting_lying" if (visible and self.persona == "sleepy_rest") else "none")
                    )
                )
                fall_sem_sim = (
                    0.94
                    if fall_state_sim == "confirmed_fall"
                    else (0.72 if fall_state_sim == "suspected_fall" else (0.04 if fall_state_sim == "resting_lying" else 0.0))
                )
                intent_sim = (
                    0.88
                    if (visible and self.persona == "friendly_wave" and not self.wave_responded)
                    else (
                        -0.40
                        if (visible and self.persona == "sleepy_rest")
                        else (
                            0.35
                            if (visible and self.persona in ("normal_chat", "gloomy_head_down") and not self.is_stranger_episode)
                            else (-0.15 if (visible and self.is_stranger_episode) else 0.0)
                        )
                    )
                )
                app_match_sim = (
                    0.0
                    if (not visible or self.is_stranger_episode or summary.mismatch_active)
                    else (0.90 if out_src in ("face_verified", "appearance_inferred") else 0.55)
                )
                tone_sim = (
                    -0.75
                    if (visible and self.elder_falling)
                    else (
                        -0.45
                        if (visible and self.is_stranger_episode and self.num_people >= 3)
                        else (0.55 if (visible and not self.is_stranger_episode and self.elder_mood >= 0.2) else 0.0)
                    )
                )
                rapport_sim = -0.25 if (visible and self.is_stranger_episode and self.num_people >= 3) else 0.0
                min_obs_d = min((math.hypot(ox - self.robot_x, oy - self.robot_y) - r for ox, oy, r in self._obstacles), default=3.0)
                hazard_sim = float(np.clip((0.75 - min_obs_d) / 0.65, 0.0, 0.85))
                self.aggregator.update_gemma_vlm(
                    GemmaSemanticPacket(
                        stamp=self.sim_time,
                        person_id=out_pid,
                        action=qwen_act,
                        room_type=room_sim,
                        fall_state=fall_state_sim,
                        fall_semantic_conf=fall_sem_sim,
                        owner_visitor_rapport=rapport_sim,
                        person_intent_to_robot=intent_sim,
                        vlm_appearance_match=app_match_sim,
                        scene_social_tone=tone_sim,
                        visual_hazard_score=hazard_sim,
                        is_real_person=True,
                    ),
                    now_sec=self.sim_time,
                )

        left_d, front_d, right_d = self._compute_lidar_sectors()
        min_d = min(left_d, front_d, right_d)
        self.aggregator.update_rpi(
            RpiBasePacket(
                stamp=self.sim_time,
                lin_vel_mps=self.lin_vel,
                ang_vel_rps=self.ang_vel,
                min_lidar_dist_m=min_d,
                lidar_left_m=left_d,
                lidar_front_m=front_d,
                lidar_right_m=right_d,
                nav_state=1 if abs(self.lin_vel) > 0.02 else 0,
            )
        )

        # Occasional affectionate touch or interactive manual touch
        auto_touch = elder_dist < 1.25 and self.elder_mood > 0.25 and self.np_random.random() < 0.03
        manual_touch = self.manual_touch_timer > 0.0
        is_lifted = self.lift_timer > 0.0
        self.aggregator.update_stm32(
            Stm32BodyPacket(
                stamp=self.sim_time,
                body_touch=bool(auto_touch or manual_touch),
                touch_gesture="stroke" if (auto_touch or manual_touch) else "none",
                body_event_kind="lifted" if is_lifted else "none",
                tilt_deg=45.0 if is_lifted else 0.0,
                is_lifted=is_lifted,
            )
        )
        self.aggregator.update_esp32(
            Esp32FacePacket(
                stamp=self.sim_time,
                head_touch=manual_touch,
                touch_gesture="tap" if manual_touch else "none",
            )
        )
        prev_mic = self.aggregator.mic
        self.aggregator.update_mic(
            MicInteractionPacket(
                stamp=self.sim_time,
                interaction_state="speaking" if self.speak_timer > 0.0 else "idle",
                is_speaking=self.speak_timer > 0.0,
                is_listening=False,
                since_last_chat_min=self.since_last_chat_min,
                last_utterance_text=prev_mic.last_utterance_text,
                utterance_sentiment=prev_mic.utterance_sentiment,
                utterance_stamp=prev_mic.utterance_stamp,
                ambient_noise_level=prev_mic.ambient_noise_level,
                sudden_loud_sound=prev_mic.sudden_loud_sound,
                sound_bearing_rad=prev_mic.sound_bearing_rad,
                loud_sound_stamp=prev_mic.loud_sound_stamp,
                name_call_active=prev_mic.name_call_active,
                name_call_bearing_rad=prev_mic.name_call_bearing_rad,
                name_call_stamp=prev_mic.name_call_stamp,
                caller_hint_id=prev_mic.caller_hint_id,
            )
        )
        self.aggregator.update_emotion(
            EmotionInternalState(
                stamp=self.sim_time,
                joy=self.joy,
                gloom=self.gloom,
                worry=self.worry,
                intimacy=self.intimacy,
                caution=self.caution,
                env_familiarity=self.env_familiarity,
                wm_surprise=self.wm_surprise,
                person_familiarity=self.person_familiarity,
                neck_yaw_rad=self.neck_yaw,
                neck_pitch_rad=self.neck_pitch,
            )
        )

    def _get_obs(self) -> Any:
        state_vec, depth_grid = self.aggregator.build_observation(self.sim_time)
        if self.use_depth_cnn:
            return {"state": state_vec, "depth_grid": depth_grid}
        return state_vec

    def update_world_model_prediction(
        self,
        wm_surprise: float | None,
        decoded_state_52d: np.ndarray | None = None,
        future_decoded_seq: list[np.ndarray] | None = None,
    ) -> None:
        """Feed live online STORM world-model KL surprise & predicted elder pose/trajectory."""
        if wm_surprise is not None:
            self._online_wm_surprise = float(np.clip(wm_surprise, 0.0, 1.0))
        eff_surprise = float(self.wm_surprise if self._online_wm_surprise is None else self._online_wm_surprise)
        self.belief.update_from_world_model(
            self.robot_x,
            self.robot_y,
            self.robot_yaw,
            decoded_state_52d,
            eff_surprise,
            self.sim_time,
            future_decoded_seq=future_decoded_seq,
        )
        self.people_tracker.update_world_model(
            self.robot_x,
            self.robot_y,
            self.robot_yaw,
            decoded_state_52d,
            eff_surprise,
            self.sim_time,
        )

    def trigger_fall(self) -> None:
        """Immediately trigger an elder fall event for live simulation testing."""
        self.elder_falling = True
        self.elder_mood = -0.8
        self.elder_fall_hold = max(self.elder_fall_hold, 0.7)
        self._push_sensor_updates(force_camera=True)

    def trigger_stm32_lift(self, duration_sec: float = 2.5) -> None:
        """Simulate picking up / tilting the robot (Nucleo MPU-6050 Priority 0 override)."""
        self.lift_timer = max(self.lift_timer, float(duration_sec))
        self._push_sensor_updates(force_camera=False)

    def trigger_touch(self, duration_sec: float = 1.2) -> None:
        """Simulate affectionate head/body touch on ESP32 + STM32 (calms caution)."""
        self.manual_touch_timer = max(self.manual_touch_timer, float(duration_sec))
        self.elder_mood = min(1.0, self.elder_mood + 0.15)
        self.caution = max(0.0, self.caution - 0.18)
        self._push_sensor_updates(force_camera=False)

    def trigger_loud_sound(self, bearing_rad: float = 0.7, level: float = 0.95) -> None:
        """Trigger a sudden loud bang/noise from `bearing_rad` for live startle testing."""
        self.aggregator.record_loud_sound(self.sim_time, level=level, bearing_rad=bearing_rad)
        self._push_sensor_updates(force_camera=False)

    def trigger_name_call(
        self,
        text: str = "모비야!",
        bearing_rad: float | None = None,
        caller_hint_id: str = "unknown",
    ) -> tuple[float, float]:
        """Trigger a directional name-call ("모비야") with realistic XVF3800 DOA noise and belief inference."""
        self._name_call_spotted_rewarded = False
        self._name_call_found_rewarded = False
        if bearing_rad is None:
            true_b = self._wrap_angle(
                math.atan2(self.elder_y - self.robot_y, self.elder_x - self.robot_x) - self.robot_yaw
            )
            bearing_rad = self._wrap_angle(true_b + float(self.np_random.normal(0.0, 0.12)))
        self.aggregator.record_name_call(
            now_sec=self.sim_time,
            bearing_rad=float(bearing_rad),
            text=text,
            caller_hint_id=caller_hint_id,
        )
        known_hint = self.people_tracker.find_known_person_along_bearing(
            self.robot_x, self.robot_y, self.robot_yaw + float(bearing_rad)
        )
        bx, by = self.belief.update_from_name_call(
            self.robot_x,
            self.robot_y,
            self.robot_yaw,
            float(bearing_rad),
            self.sim_time,
            planner=None,
            known_person_hint_xy=known_hint,
        )
        self._push_sensor_updates(force_camera=False)
        return bx, by

    def set_expressive_motion(self, expr_out: Any) -> None:
        """Accept latest TD-MPC2 Style-Conditioned 6-DOF expressive motion telemetry."""
        if expr_out is not None:
            self._last_expressive_regime = str(getattr(expr_out, "emotion_regime", "calm"))
            self._last_expressive_style = int(getattr(expr_out, "style_id", 0))

    def get_organic_emotion_context(self) -> tuple[np.ndarray, int]:
        """Return (continuous 9D intersecting emotion vector, command_stance_id) for TD-MPC2 expressive actor.
        Gates floor-huddle fear anchor (index 7) strictly to extreme fear."""
        snap = self.organic_emotions.last_snapshot
        vec = snap.emotion_vector.copy()
        if (not snap.extreme_fear) and vec.size >= 9 and float(vec[7]) > 0.12:
            excess = float(vec[7]) - 0.10
            vec[7] = 0.10
            vec[5] = float(np.clip(vec[5] + 0.35 * excess, 0.0, 1.0))
            vec[0] = float(np.clip(vec[0] + 0.65 * excess, 0.0, 1.0))
        return vec, int(snap.command_stance_id)

    def _compute_cover_point(self) -> tuple[float, float]:
        """Find a shelter spot strictly in the OPPOSITE direction away from the threat/sound source."""
        if self.num_people > 0:
            tx, ty = self.elder_x, self.elder_y
        elif self.aggregator.is_loud_sound_active(self.sim_time):
            ang = self.robot_yaw + self.aggregator.mic.sound_bearing_rad
            tx = self.robot_x + 2.2 * math.cos(ang)
            ty = self.robot_y + 2.2 * math.sin(ang)
        else:
            tx, ty = self.elder_x, self.elder_y

        away_dx = self.robot_x - tx
        away_dy = self.robot_y - ty
        away_n = max(1e-4, math.hypot(away_dx, away_dy))
        away_dx /= away_n
        away_dy /= away_n

        lim = self.ROOM_HALF_EXTENT - self.ROBOT_RADIUS - 0.15
        cands: list[tuple[float, float]] = [
            (
                float(np.clip(self.robot_x + 2.4 * away_dx, -lim, lim)),
                float(np.clip(self.robot_y + 2.4 * away_dy, -lim, lim)),
            ),
            (-lim, -lim),
            (-lim, lim),
            (lim, -lim),
            (lim, lim),
        ]
        for ox, oy, r in self._obstacles:
            ang = math.atan2(oy - ty, ox - tx)
            standoff = r + self.ROBOT_RADIUS + 0.22
            cands.append(
                (
                    float(np.clip(ox + standoff * math.cos(ang), -lim, lim)),
                    float(np.clip(oy + standoff * math.sin(ang), -lim, lim)),
                )
            )

        best_pt = cands[0]
        best_score = -1e9
        for cx, cy in cands:
            if self._check_point_blocked(cx, cy, self.ROBOT_RADIUS):
                continue
            dx_c, dy_c = cx - self.robot_x, cy - self.robot_y
            d_r = max(0.15, math.hypot(dx_c, dy_c))
            away_dot = (dx_c * away_dx + dy_c * away_dy) / d_r
            d_t = math.hypot(cx - tx, cy - ty)
            score = 4.5 * away_dot + d_t - 0.15 * d_r
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)
        return best_pt

    def move_elder_to(self, x: float, y: float) -> None:
        """Move elder inside living room bounds (used by interactive map click)."""
        margin = self.ELDER_RADIUS + 0.08
        lim = self.ROOM_HALF_EXTENT - margin
        cx = float(np.clip(x, -lim, lim))
        cy = float(np.clip(y, -lim, lim))
        for ox, oy, r in self._obstacles:
            dist = math.hypot(cx - ox, cy - oy)
            min_d = r + self.ELDER_RADIUS + 0.08
            if dist < min_d:
                ang = math.atan2(cy - oy, cx - ox) if dist > 1e-4 else 0.0
                cx = float(np.clip(ox + math.cos(ang) * min_d, -lim, lim))
                cy = float(np.clip(oy + math.sin(ang) * min_d, -lim, lim))
        self.elder_x = cx
        self.elder_y = cy
        self._push_sensor_updates(force_camera=True)

    def get_render_state(self) -> dict[str, Any]:
        """Return JSON-serializable snapshot for web/Tkinter/GIF visualization."""
        cmd = self.last_cmd
        cam = self.aggregator.camera
        rpi = self.aggregator.rpi
        stm = self.aggregator.stm32
        esp = self.aggregator.esp32
        mic = self.aggregator.mic
        obs_age_sec = max(0.0, self.sim_time - cam.stamp) if self.aggregator._has_camera else 10.0

        return {
            "room_half_extent": self.ROOM_HALF_EXTENT,
            "fov_half_rad": self.D435_FOV_HALF,
            "fov_range_m": self.D435_MAX_RANGE,
            "lidar_stop_m": self.shield.MIN_LIDAR_STOP_M,
            "comfort_dist_m": self.shield.COMFORT_BASE_DIST_M,
            "obstacles": [
                {"x": ox, "y": oy, "r": r, "label": "소파" if i == 0 else "테이블"}
                for i, (ox, oy, r) in enumerate(self._obstacles)
            ],
            "robot": {
                "x": round(self.robot_x, 4),
                "y": round(self.robot_y, 4),
                "yaw": round(self.robot_yaw, 4),
                "lin_vel": round(self.lin_vel, 3),
                "ang_vel": round(self.ang_vel, 3),
                "neck_yaw": round(self.neck_yaw, 4),
                "neck_pitch": round(self.neck_pitch, 4),
                "trail": [[round(tx, 3), round(ty, 3)] for tx, ty in self.robot_trail],
            },
            "elder": {
                "x": round(self.elder_x, 4),
                "y": round(self.elder_y, 4),
                "yaw": round(self.elder_yaw, 4),
                "mood": round(self.elder_mood, 3),
                "falling": bool(self.elder_falling),
                "visible": bool(self.last_person_visible),
                "dist_m": round(math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y), 3),
            },
            "sensors": {
                "min_lidar_dist_m": round(rpi.min_lidar_dist_m, 3),
                "lidar_left_m": round(rpi.lidar_left_m, 3),
                "lidar_front_m": round(rpi.lidar_front_m, 3),
                "lidar_right_m": round(rpi.lidar_right_m, 3),
                "obs_age_sec": round(obs_age_sec, 2),
                "is_speaking": bool(mic.is_speaking),
                "since_last_chat_min": round(mic.since_last_chat_min, 2),
                "head_touch": bool(esp.head_touch),
                "body_touch": bool(stm.body_touch),
                "is_lifted": bool(stm.is_lifted),
                "joy": round(self.joy, 3),
                "gloom": round(self.gloom, 3),
                "worry": round(self.worry, 3),
                "intimacy": round(self.intimacy, 3),
                "caution": round(self.caution, 3),
                "env_familiarity": round(self.env_familiarity, 3),
                "wm_surprise": round(self.wm_surprise, 3),
                "num_people": self.num_people,
                "is_stranger": bool(self.is_stranger_episode),
            },
            "command": {
                "intent": cmd.intent.name if cmd else "WAIT",
                "robot_action_type": cmd.robot_action_type if cmd else "stop",
                "greet_reason": cmd.greet_reason if cmd else "appear",
                "stop_wheels": bool(cmd.stop_wheels) if cmd else True,
                "servo_torque_enable": bool(cmd.servo_torque_enable) if cmd else True,
                "esp32_expression": cmd.esp32_expression if cmd else "neutral",
                "robot_gesture": cmd.robot_gesture if cmd else "none",
                "robot_gaze": cmd.robot_gaze if cmd else "hold",
                "emotion_mood": cmd.emotion_mood if cmd else "neutral",
                "motion_style": cmd.motion_style if cmd else "calm",
                "speed_scale": round(cmd.speed_scale, 2) if cmd else 0.7,
                "activity_confidence": round(cmd.activity_confidence, 2) if cmd else 0.7,
                "hesitation_pause": bool(cmd.hesitation_pause) if cmd else False,
                "tremble_intensity": round(cmd.tremble_intensity, 2) if cmd else 0.0,
                "startle_reaction": cmd.startle_reaction if cmd else "none",
                "trigger_kanana": bool(cmd.trigger_kanana_proactive) if cmd else False,
                "emergency_fall_alert": bool(cmd.emergency_fall_alert) if cmd else False,
                "override_reason": cmd.override_reason if cmd else "",
            },
            "metrics": {
                "step_count": self.step_count,
                "max_steps": self.max_steps,
                "sim_time": round(self.sim_time, 1),
                "last_reward": round(self.last_reward, 3),
                "episode_reward": round(self.episode_reward, 2),
                "fall_verified": bool(self.fall_verified),
                "total_collisions": self.collisions,
                "shield_overrides": self.shield_overrides,
            },
        }

    def _build_info(self, collision: bool) -> dict[str, Any]:
        return {
            "persona": self.persona,
            "fall_occurred": self.elder_falling,
            "fall_verified": self.fall_verified,
            "sleepy_disturbed": self.sleepy_disturbed,
            "wave_responded": self.wave_responded,
            "head_down_comforted": self.head_down_comforted,
            "stranger_cautious_ok": (not self.stranger_rushed) and self.collisions == 0,
            "novel_env_safe_ok": self.collisions == 0 and self.novel_env_careful_steps >= max(1, self.step_count // 2),
            "startle_responded_well": self.startle_responded_well,
            "caution": self.caution,
            "env_familiarity": self.env_familiarity,
            "collision": collision,
            "total_collisions": self.collisions,
            "shield_overrides": self.shield_overrides,
            "elder_dist_m": math.hypot(self.elder_x - self.robot_x, self.elder_y - self.robot_y),
            "identity_source": self.aggregator.camera.identity_source,
            "identity_mismatch": self.aggregator.camera.identity_mismatch,
            "identity_mismatch_count": self.identity_mismatch_count,
            "name_call_active": self.aggregator.is_name_call_active(self.sim_time),
            "name_call_responded": self.name_call_responded,
            "emotion_regime": self._last_expressive_regime,
            "expression_style_id": self._last_expressive_style,
        }

    def _render_depth_grid(self) -> np.ndarray:
        """Fast 64x64 egocentric occupancy/depth grid (1.0=free, 0.0=occupied)."""
        cos_y = math.cos(self.robot_yaw)
        sin_y = math.sin(self.robot_yaw)
        wx = self.robot_x + cos_y * self._grid_local_x - sin_y * self._grid_local_y
        wy = self.robot_y + sin_y * self._grid_local_x + cos_y * self._grid_local_y

        grid = np.ones((DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
        wall_mask = (np.abs(wx) >= self.ROOM_HALF_EXTENT) | (np.abs(wy) >= self.ROOM_HALF_EXTENT)
        grid[wall_mask] = 0.0

        for ox, oy, r in self._obstacles:
            occ = ((wx - ox) ** 2 + (wy - oy) ** 2) <= (r ** 2)
            grid[occ] = 0.15

        elder_occ = ((wx - self.elder_x) ** 2 + (wy - self.elder_y) ** 2) <= (self.ELDER_RADIUS ** 2)
        grid[elder_occ] = 0.55 if self.elder_falling else 0.75
        return grid[None, :, :]

    def _compute_lidar_sectors(self) -> tuple[float, float, float]:
        """Ray-cast 15 rays across left/front/right sectors for LiDAR distances."""
        angles = np.linspace(-math.pi * 0.75, math.pi * 0.75, 15)
        dists = []
        for a in angles:
            ray_angle = self.robot_yaw + float(a)
            dists.append(self._cast_ray(ray_angle))
        right_d = min(dists[0:5])
        front_d = min(dists[5:10])
        left_d = min(dists[10:15])
        return left_d, front_d, right_d

    def _cast_ray(self, ray_angle: float, max_range: float = 5.0) -> float:
        dx = math.cos(ray_angle)
        dy = math.sin(ray_angle)
        best = max_range
        # Wall intersections
        for limit in (self.ROOM_HALF_EXTENT, -self.ROOM_HALF_EXTENT):
            if abs(dx) > 1e-6:
                t = (limit - self.robot_x) / dx
                if 0.0 < t < best and abs(self.robot_y + t * dy) <= self.ROOM_HALF_EXTENT:
                    best = t
            if abs(dy) > 1e-6:
                t = (limit - self.robot_y) / dy
                if 0.0 < t < best and abs(self.robot_x + t * dx) <= self.ROOM_HALF_EXTENT:
                    best = t
        # Obstacle + elder circles
        circles = [*self._obstacles, (self.elder_x, self.elder_y, self.ELDER_RADIUS)]
        for cx, cy, r in circles:
            fx = self.robot_x - cx
            fy = self.robot_y - cy
            b = 2.0 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - r * r
            disc = b * b - 4.0 * c
            if disc >= 0.0:
                t = (-b - math.sqrt(disc)) * 0.5
                if 0.0 < t < best:
                    best = t
        return max(0.05, best)

    def _is_occluded(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        seg_dx = x1 - x0
        seg_dy = y1 - y0
        seg_len_sq = seg_dx * seg_dx + seg_dy * seg_dy
        if seg_len_sq < 1e-6:
            return False
        for ox, oy, r in self._obstacles:
            t = max(0.0, min(1.0, ((ox - x0) * seg_dx + (oy - y0) * seg_dy) / seg_len_sq))
            px = x0 + t * seg_dx
            py = y0 + t * seg_dy
            if math.hypot(px - ox, py - oy) < r:
                return True
        return False

    def _check_collision(self, x: float, y: float) -> bool:
        if self._check_point_blocked(x, y, self.ROBOT_RADIUS):
            return True
        return math.hypot(x - self.elder_x, y - self.elder_y) < (self.ROBOT_RADIUS + self.ELDER_RADIUS)

    def _check_point_blocked(self, x: float, y: float, radius: float) -> bool:
        if abs(x) + radius >= self.ROOM_HALF_EXTENT or abs(y) + radius >= self.ROOM_HALF_EXTENT:
            return True
        return any(math.hypot(x - ox, y - oy) < (r + radius) for ox, oy, r in self._obstacles)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

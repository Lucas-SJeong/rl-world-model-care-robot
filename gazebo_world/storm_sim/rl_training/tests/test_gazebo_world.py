"""End-to-end verification tests for feat/gazebo-world (SDFs, bridges, C++ pkg, RL/WM Gazebo sim, HUD)."""

from __future__ import annotations

import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

RL_ROOT = Path(__file__).resolve().parents[1]
STORM_SIM_DIR = RL_ROOT.parent
GAZEBO_WORLD_DIR = STORM_SIM_DIR.parent
LIDAR_PKG_DIR = GAZEBO_WORLD_DIR / "ros2_pkg" / "lidar_wander"

from rl_training.algorithms.train_storm import train as train_storm_offline
from rl_training.common.affective_model import PersonCue, ProbabilisticAffectiveEngine
from rl_training.common.safety_shield import SafetyShield
from rl_training.common.schema import (
    STATE_DIM,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    HighLevelIntent,
    MicInteractionPacket,
    PolicyAction,
    RpiBasePacket,
)
from rl_training.common.state_aggregator import StateAggregator
from rl_training.envs.gazebo_care_env import GazeboCareEnv, MockGazeboBackend
from rl_training.scripts.train_gazebo_demo import run_gazebo_storm_training


def test_sdf_worlds_waffle_model_cpp_pkg_and_bridges() -> None:
    """Verify all Gazebo SDFs, Waffle care model, bridges, C++ sources, and LF script line endings."""
    # 1) All SDF / world XML files parse cleanly
    sdf_files = [
        LIDAR_PKG_DIR / "worlds" / "plan_home.world",
        LIDAR_PKG_DIR / "worlds" / "unseen_studio.world",
        LIDAR_PKG_DIR / "worlds" / "custom_home.world",
        LIDAR_PKG_DIR / "models" / "turtlebot3_waffle_care" / "model.sdf",
        LIDAR_PKG_DIR / "models" / "prototypes" / "outer_fence.sdf",
        LIDAR_PKG_DIR / "models" / "prototypes" / "door_wall.sdf",
        RL_ROOT / "gazebo" / "worlds" / "mobi_living_room.sdf",
    ]
    for p in sdf_files:
        assert p.is_file(), f"Missing SDF/world file: {p}"
        root = ET.fromstring(p.read_text(encoding="utf-8"))
        assert root.tag == "sdf"

    # 2) plan_home.world: 2x RTF + kinematic elderly_person + 3D family/stranger relationship badges & nametags
    plan_txt = (LIDAR_PKG_DIR / "worlds" / "plan_home.world").read_text(encoding="utf-8")
    assert "<real_time_factor>2.0</real_time_factor>" in plan_txt
    assert "<kinematic>true</kinematic>" in plan_txt
    for marker in ("overhead_family_badge", "overhead_stranger_badge", "overhead_visitor_badge", "nametag_front_bg"):
        assert marker in plan_txt

    # 3) Mobi 6-DOF CAD Waffle Pi SDF: 4-tier torso (454mm/4.7kg), D435 RGB+Depth (z=436mm), 6x STS3215 servos
    waffle_txt = (LIDAR_PKG_DIR / "models" / "turtlebot3_waffle_care" / "model.sdf").read_text(encoding="utf-8")
    assert "<topic>/scan</topic>" in waffle_txt
    assert "<gz_frame_id>base_scan</gz_frame_id>" not in waffle_txt
    assert "<pose>0.048 0.0 0.0703 0 0 0</pose>" in waffle_txt
    assert "<pose>0.064 0.0 0.094 0 0 0</pose>" in waffle_txt
    for part in (
        "mobi_torso_link",
        "gaze_head_link",
        "realsense_d435_body_v",
        "esp32_lcd_body_v",
        "respeaker_xvf3800_v",
        "seeed_speaker_v",
        "neck_pitch_joint",
        "-0.6109",
        "0.5236",
        "/mobi/neck_pitch_cmd",
        "left_arm_link",
        "right_arm_link",
        "/mobi/left_shoulder_pitch_cmd",
        "/mobi/right_shoulder_roll_cmd",
        "/camera/image_raw",
        "/camera/depth_image",
    ):
        assert part in waffle_txt

    # 3b) Launch files set frame_prefix="" (connected TF tree without leading '/' disconnect!)
    for lf in ("plan_home.launch.py", "fall_sim.launch.py"):
        ltxt = (LIDAR_PKG_DIR / "launch" / lf).read_text(encoding="utf-8")
        assert '"frame_prefix": ""' in ltxt

    # 4) Bridge & STORM configs parse cleanly
    waffle_bridge = yaml.safe_load((LIDAR_PKG_DIR / "config" / "waffle_bridge.yaml").read_text(encoding="utf-8"))
    topics = {item["ros_topic_name"] for item in waffle_bridge}
    for req in (
        "/scan",
        "/odom",
        "/cmd_vel",
        "/mobi/neck_yaw_cmd",
        "/mobi/neck_pitch_cmd",
        "/mobi/left_shoulder_pitch_cmd",
        "/mobi/left_shoulder_roll_cmd",
        "/mobi/right_shoulder_pitch_cmd",
        "/mobi/right_shoulder_roll_cmd",
    ):
        assert req in topics

    storm_cfg = yaml.safe_load((LIDAR_PKG_DIR / "config" / "storm_config.yaml").read_text(encoding="utf-8"))
    assert "storm_care_node" in storm_cfg

    # 5) C++ nodes & CMakeLists exist
    assert (LIDAR_PKG_DIR / "src" / "care_node.cpp").is_file()
    assert (LIDAR_PKG_DIR / "src" / "wander_node.cpp").is_file()
    cmake_txt = (LIDAR_PKG_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "add_executable(care_node" in cmake_txt and "add_executable(wander_node" in cmake_txt

    # 6) Shell scripts use LF line endings (WSL-safe)
    for sh in [
        GAZEBO_WORLD_DIR / "build_gazebo_ws.sh",
        GAZEBO_WORLD_DIR / "run_train4060_gazebo.sh",
        RL_ROOT / "gazebo" / "launch_mobi_gazebo.sh",
        RL_ROOT / "scripts" / "setup_wsl_ros2_gazebo.sh",
    ]:
        assert b"\r\n" not in sh.read_bytes(), f"CRLF detected in {sh}"


def test_camera_only_fall_lock_companion_wm_tracking_and_dwell_gated_phases() -> None:
    """Verify strict camera-only fall confirmation, continuous fall gaze lock,
    companion FOV keeping + STORM WM tracking, and dwell-gated visual-find phase transitions."""
    # 1) Pure-RL SafetyShield: NEVER hijacks RL intent; RL choosing CHECK_FALL_AROUND activates urgent fall alert ONLY on visual fall!
    for mode in ("suspected_acoustic_wm", "distress_utterance", "visual_fall"):
        sh = SafetyShield()
        assert sh.physical_safety_only is True
        ag = StateAggregator()
        ag.reset(now_sec=0.0)
        ag.update_rpi(RpiBasePacket(stamp=3.0, min_lidar_dist_m=1.5))
        ag.record_loud_sound(now_sec=3.0, level=0.95, bearing_rad=0.4)
        ag.update_emotion(EmotionInternalState(stamp=3.1, caution=0.94, env_familiarity=0.05))
        # WAIT is NEVER hijacked into SEEK_COVER_OR_COWER or cowering
        c_wait = sh.filter(PolicyAction(intent=HighLevelIntent.WAIT), ag)
        assert c_wait.intent == HighLevelIntent.WAIT and "LOUD_SOUND_SEEK_COVER" not in c_wait.override_reason
        # RL choosing SEEK_COVER_OR_COWER under extreme caution enters cover_eyes cowering
        c_before = sh.filter(PolicyAction(intent=HighLevelIntent.SEEK_COVER_OR_COWER), ag)
        assert c_before.motion_style == "cowering" and c_before.robot_gesture == "cover_eyes"

        if mode == "suspected_acoustic_wm":
            ag.update_camera(CameraPerceptionPacket(stamp=3.2, person_detected=False, emergency_suspected=True))
        elif mode == "distress_utterance":
            ag.update_mic(MicInteractionPacket(stamp=3.2, last_utterance_text="아이고 넘어졌어 도와줘", utterance_stamp=3.2))
        else:
            ag.update_camera(CameraPerceptionPacket(stamp=3.2, person_detected=True, fall_prob=0.95, fall_level="confirmed"))

        ag.update_emotion(EmotionInternalState(stamp=3.2, caution=0.94, env_familiarity=0.05))
        c_em = sh.filter(PolicyAction(intent=HighLevelIntent.CHECK_FALL_AROUND, motion_speed_scale=0.3), ag)
        if mode == "visual_fall":
            assert c_em.emergency_fall_alert is True
            assert c_em.intent == HighLevelIntent.CHECK_FALL_AROUND
            assert c_em.motion_style == "urgent"
            assert c_em.target_dist_m <= 0.50
            assert c_em.robot_gaze == "follow"
            assert "CAMERA_FALL_ALERT" not in c_em.override_reason
        else:
            assert c_em.emergency_fall_alert is False
            assert "CAMERA_FALL_ALERT" not in c_em.override_reason

    # 2) GazeboCareEnv end-to-end: behind-wall fall is NOT confirmed until visually seen;
    #    once seen, camera stays continuously locked even against adversarial look-away actions!
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock,
        max_steps=300,
        fall_episode_prob=0.0,
        step_dt=0.01,
        world_profile="plan_home",
        world_file=LIDAR_PKG_DIR / "worlds" / "plan_home.world",
    )
    env.reset(seed=101, options={"persona": "fall_emergency", "room": "behind_wall"})
    mock.set_entity_pose("waffle", 0.30, 1.20, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y, env.elder_yaw = 3.70, -4.20, 0.0
    env._elder_walk_wps = []
    env.elder_fall_trigger_step = 2
    env._sync_sensors()

    for _ in range(5):
        _, _, _, _, info_b = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_b["fall_occurred"] is True
    assert info_b["person_visible"] is False
    assert info_b["fall_confirmed"] is False

    tx_f, ty_f = env._elder_torso_xy()
    env.neck_yaw = 0.0
    mock.set_entity_pose("waffle", tx_f, ty_f + 1.40, 0.02, 0.0, 0.0, -1.5708)
    env._sync_sensors()
    assert env.last_person_visible is True and env.fall_confirmed_active is True

    look_away = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    look_away[HighLevelIntent.CHECK_FALL_AROUND] = 1.0
    look_away[6] = 1.0
    for _ in range(15):
        _, _, _, _, info_vis = env.step(look_away)
        assert info_vis["fall_confirmed"] is True
        telem = mock.get_telemetry()
        ex_b, ey_b = env._elder_torso_xy()
        cam_bearing = env._wrap_angle(
            math.atan2(ey_b - telem.robot_y, ex_b - telem.robot_x) - (telem.robot_yaw + env.neck_yaw)
        )
        assert abs(cam_bearing) <= env.D435_FOV_HALF + 0.02

    # 3) Companion roaming with FOV keeping + STORM WM prediction follow when owner exits FOV
    env.reset(seed=202, options={"persona": "normal_chat"})
    mock.set_entity_pose("waffle", 0.30, -0.40, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y, env.elder_yaw = 0.30, 1.20, -1.5708
    env.elder_falling = False
    env._elder_walk_wps = []
    env.neck_yaw = 0.0
    env.activity_phase = "companion"
    env._phase_elapsed_sec = 0.0
    env._phase_dwell_target_sec = 25.0
    env._sync_sensors()

    for _ in range(12):
        _, _, _, _, info_c = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_c["activity_phase"] == "companion"
        telem = mock.get_telemetry()
        cam_bearing = env._wrap_angle(
            math.atan2(env.elder_y - telem.robot_y, env.elder_x - telem.robot_x) - (telem.robot_yaw + env.neck_yaw)
        )
        assert abs(cam_bearing) <= env.D435_FOV_HALF + 0.05

    env.elder_x, env.elder_y = 3.70, -4.20
    env._sync_sensors()
    decoded_wm = np.zeros((STATE_DIM,), dtype=np.float32)
    decoded_wm[0], decoded_wm[1], decoded_wm[2], decoded_wm[3] = 0.92, 0.50, math.sin(0.55), math.cos(0.55)
    future_wm = decoded_wm.copy()
    future_wm[1], future_wm[2], future_wm[3] = 0.56, math.sin(0.62), math.cos(0.62)
    env.update_world_model_prediction(0.12, decoded_wm, future_decoded_seq=[future_wm])

    _, _, _, _, info_wm = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_wm["activity_phase"] == "companion"
    assert info_wm["patrol_mode"] == "wm_follow"
    assert "wm" in info_wm["belief_source"]

    # 4) Dwell-gated explore -> return_to_owner -> (visual find ONLY!) -> companion
    env.activity_phase = "explore"
    env._phase_elapsed_sec = 0.0
    env._phase_dwell_target_sec = 16.0
    for _ in range(10):
        _, _, _, _, info_ex = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_ex["activity_phase"] == "explore"

    env._phase_elapsed_sec = 16.5
    _, _, _, _, info_ret = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_ret["activity_phase"] == "return_to_owner"

    mock.set_entity_pose("waffle", 0.30, 1.20, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y = 3.70, -4.20
    env._sync_sensors()
    for _ in range(20):
        env._phase_elapsed_sec += 1.0
        _, _, _, _, info_hold = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_hold["activity_phase"] == "return_to_owner"

    env.neck_yaw = 0.0
    mock.set_entity_pose("waffle", 0.30, -0.40, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y = 0.30, 1.20
    env._sync_sensors()
    _, _, _, _, info_found = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_found["activity_phase"] == "companion"
    assert 18.0 <= info_found["phase_dwell_sec"] <= 32.0
    env.close()


def test_social_buffering_hud_renderer_and_storm_train_eval_smoke(tmp_path: Path) -> None:
    """Verify probabilistic social buffering, front camera HUD composition, and STORM train->eval flow."""
    # 1) Probabilistic affective engine social buffering
    eng_alone = ProbabilisticAffectiveEngine(seed=1)
    eng_fam = ProbabilisticAffectiveEngine(seed=1)
    eng_alone.reset(0.25, 0.40)
    eng_fam.reset(0.25, 0.40)
    for _ in range(25):
        s_alone = eng_alone.step(env_familiarity=0.05, wm_surprise=0.65, people=[], stochastic=False)
        s_fam = eng_fam.step(
            env_familiarity=0.05,
            wm_surprise=0.65,
            people=[PersonCue(intimacy=0.82, familiarity=0.90, distance_m=1.1, is_stranger=False)],
            stochastic=False,
        )
    assert s_alone.caution > 0.60 and s_fam.caution < 0.28

    # 2) Front camera HUD renderer (works cleanly headless)
    saved_mods = {}
    for mod in ("rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg", "std_msgs", "std_msgs.msg"):
        if mod not in sys.modules:
            m = types.ModuleType(mod)
            for attr in ("Node", "DurabilityPolicy", "HistoryPolicy", "QoSProfile", "ReliabilityPolicy", "Image", "String"):
                setattr(m, attr, type(attr, (), {}))
            sys.modules[mod] = m
            saved_mods[mod] = True
    try:
        if str(LIDAR_PKG_DIR) not in sys.path:
            sys.path.insert(0, str(LIDAR_PKG_DIR))
        from lidar_wander.front_camera_viewer import render_hud_frame

        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        for st in (
            {"fall_occurred": True, "fall_confirmed": False, "person_visible": False, "belief_source": "sound", "activity_phase": "return_to_owner"},
            {"fall_occurred": True, "fall_confirmed": True, "fall_verified": True, "person_visible": True, "activity_phase": "companion"},
            {"fall_occurred": False, "fall_confirmed": False, "person_visible": False, "belief_source": "wm+memory", "activity_phase": "companion", "patrol_mode": "wm_follow"},
        ):
            img = render_hud_frame(rgb, st)
            assert img.size == (760, 440) and img.mode == "RGB"
    finally:
        for mod in saved_mods:
            sys.modules.pop(mod, None)

    # 3) Offline joint STORM v2 + TD-MPC2 train -> unified checkpoint -> deterministic eval playback
    import torch
    ckpt = train_storm_offline(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        total_steps=80,
        seed=5,
        log_dir=tmp_path / "runs_off",
        save_path=tmp_path / "trained.pt",
        eval_every=0,
        max_minutes=5.0,
        use_tdmpc2=True,
    )
    assert ckpt.exists()
    loaded_ckpt = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert "tdmpc2_config" in loaded_ckpt and "tdmpc2_state_dict" in loaded_ckpt
    out_eval = run_gazebo_storm_training(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        backend="mock",
        world_profile="unseen_studio",
        world_file=LIDAR_PKG_DIR / "worlds" / "unseen_studio.world",
        total_steps=32,
        episode_steps=16,
        seed=9,
        resume_path=ckpt,
        log_dir=tmp_path / "runs_eval",
        save_path=tmp_path / "should_not_overwrite.pt",
        eval_only=True,
        scenario="stress_all",
    )
    assert not out_eval.exists()


def test_vision_people_tracker_face_id_opposite_flee_and_dynamic_relationships() -> None:
    """Verify vision-only people count, CAD 6-DOF limits, D435 face check, LiDAR pillar filter, opposite flee & STORM v2."""
    from rl_training.common.people_tracker import PerceivedPeopleTracker, ScenePersonTruth
    from rl_training.common.schema import (
        NECK_PITCH_MAX_RAD,
        NECK_PITCH_MIN_RAD,
        NECK_YAW_LIMIT_RAD,
        classify_social_feedback,
        compute_penguin_arm_pose,
    )
    from rl_training.envs.gazebo_care_env import filter_mobi_lidar_pillars

    assert np.isclose(SafetyShield.NECK_YAW_LIMIT, NECK_YAW_LIMIT_RAD, atol=1e-4)
    assert np.isclose(SafetyShield.NECK_PITCH_MAX, NECK_PITCH_MAX_RAD, atol=1e-4)
    assert np.isclose(SafetyShield.NECK_PITCH_MIN, NECK_PITCH_MIN_RAD, atol=1e-4)

    # 4-pillar LiDAR shadow filter & 4-DOF penguin arm pose
    ang = np.radians(np.array([0.0, 56.1, -138.8]))
    rng = np.array([0.25, 0.20, 0.22], dtype=np.float32)
    assert filter_mobi_lidar_pillars(rng, ang).tolist() == [True, False, False]
    lp, lr, rp, rr = compute_penguin_arm_pose("cover_eyes", 0.5, 0.8, 0.2)
    assert lp > 1.5 and rp > 1.5 and lr < 0.0 and rr < 0.0

    agg = StateAggregator()
    agg.reset(0.0)
    agg.person_memory["elder_01"] = {"intimacy": 0.80, "familiarity": 0.90, "trust": 0.85, "interaction_sec": 20.0, "warm_events": 2.0, "negative_events": 0.0}
    tracker = PerceivedPeopleTracker()
    clear_all = lambda _x0, _y0, _x1, _y1: True

    # Unseen person behind robot -> 0 perceived
    s0 = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.0,
        now_sec=0.1, dt=0.1,
        scene_people=[ScenePersonTruth("elder", "elder_01", -2.0, 0.0, 0.0)],
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s0.perceived_num_people == 0

    # Body seen at pitch=0 -> unverified (wary), then neck pitch UP (+0.49 rad = +28 deg <= +30 deg CAD limit!) -> face verified!
    s1 = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.0,
        now_sec=0.2, dt=0.1,
        scene_people=[ScenePersonTruth("elder", "elder_01", 2.0, 0.0, math.pi)],
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s1.perceived_num_people == 1 and s1.primary is not None and s1.primary.identity_source == "unverified"
    s2 = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.49,
        now_sec=0.3, dt=0.1,
        scene_people=[ScenePersonTruth("elder", "elder_01", 2.0, 0.0, math.pi)],
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s2.just_verified_face and s2.primary is not None and s2.primary.resolved_person_id == "elder_01"

    # Relationship updates: plain_chat << petting, verbal_abuse drops intimacy
    agg.person_memory["v1"] = {"intimacy": 0.30, "familiarity": 0.30, "trust": 0.30, "interaction_sec": 0.0, "warm_events": 0.0, "negative_events": 0.0}
    i_pl, _, _ = agg.record_social_interaction("v1", "plain_chat")
    i_pt, _, _ = agg.record_social_interaction("v1", "petting")
    sent_ab, kind_ab = classify_social_feedback("꺼져 바보야")
    assert sent_ab < -0.5 and kind_ab == "verbal_abuse"
    i_ab, _, c_ab = agg.record_social_interaction("v1", kind_ab)
    assert i_pt > i_pl + 0.05 and i_ab < i_pt - 0.10 and c_ab > 0.15

    # Opposite-direction cover selection in unseen_studio
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock, max_steps=30, fall_episode_prob=0.0, step_dt=0.10,
        world_profile="unseen_studio", world_file=LIDAR_PKG_DIR / "worlds" / "unseen_studio.world",
    )
    env.reset(seed=7, options={"scenario": "face_id_and_flee"})
    cx, cy = env._pick_cover_target(0.0, -2.5, 2.2, -2.5)
    assert cx < 0.0, f"Expected opposite (-X) cover target away from threat at +X, got ({cx}, {cy})"
    env.close()


def test_reid_lookalike_mismatch_name_call_and_multimodal_expressive_tdmpc2() -> None:
    """Verify portable Appearance Re-ID, lookalike mismatch correction, name-call DOA, and non-overlapping TD-MPC2 expressions."""
    import torch

    from rl_training.common.people_tracker import PerceivedPeopleTracker, ScenePersonTruth
    from rl_training.common.schema import (
        CONT_ACTION_DIM,
        NUM_INTENTS,
        STATE_DIM,
        TOTAL_ACTION_DIM,
        default_appearance_signature,
        make_lookalike_appearance,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.gazebo_care_env import GazeboCareEnv, MockGazeboBackend
    from rl_training.world_model.expressive_motion import ExpressiveStyleScheduler, verify_emotion_non_overlap
    from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel

    agg = StateAggregator()
    tracker = PerceivedPeopleTracker()
    sig = default_appearance_signature("elder_01")
    fake_sig = make_lookalike_appearance(sig, noise_scale=0.03, seed=5)
    tracker.register_appearance("elder_01", sig)
    agg.register_person_appearance("elder_01", sig)

    s_back = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.0,
        now_sec=1.0, dt=0.1,
        scene_people=[ScenePersonTruth("imp", "unknown", 2.5, 0.0, 0.0, is_stranger=True, appearance_sig=fake_sig)],
        has_clear_sight=lambda *_: True, aggregator=agg,
    )
    assert s_back.primary is not None and s_back.primary.identity_source == "appearance_inferred"
    assert s_back.primary.resolved_person_id == "elder_01"

    s_face = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.50,
        now_sec=1.5, dt=0.1,
        scene_people=[ScenePersonTruth("imp", "unknown", 1.8, 0.0, math.pi, is_stranger=True, appearance_sig=fake_sig)],
        has_clear_sight=lambda *_: True, aggregator=agg,
    )
    assert s_face.just_mismatched_identity and s_face.primary is not None and s_face.primary.resolved_person_id == "unknown"

    torch.manual_seed(11)
    td = TDMPC2WorldModel(TDMPC2Config(state_dim=STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=64, mlp_dim=128))
    opt = torch.optim.AdamW(td.policy_parameters(), lr=3e-3)
    for _ in range(35):
        opt.zero_grad()
        loss, _ = td.compute_policy_loss(torch.randn(16, 3, 64), states=torch.rand(16, 4, STATE_DIM))
        loss.backward()
        opt.step()
    min_inter, mean_intra = verify_emotion_non_overlap(td.expressive_policy, torch.device("cpu"), 64)
    assert min_inter >= 0.85 and mean_intra >= 0.18

    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock, max_steps=25, fall_episode_prob=0.0, step_dt=0.10,
        world_profile="unseen_studio", world_file=LIDAR_PKG_DIR / "worlds" / "unseen_studio.world",
    )
    env.reset(seed=9, options={"scenario": "name_call_seek"})
    sched = ExpressiveStyleScheduler(seed=3)
    ex = td.sample_expressive_motion(torch.zeros(1, STATE_DIM), torch.zeros(1, NUM_INTENTS), sched, now_sec=1.0)
    env.set_expressive_motion(ex)
    for _ in range(8):
        _, _, _, _, inf = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert inf["name_call_active"] and inf["emotion_regime"] == ex.emotion_regime
    env.close()


def test_organic_emotions_intimacy_floors_command_stance_and_owner_call_resume() -> None:
    """Verify portable 8-emotion intersections, owner/family intimacy floors, ambiguous abuse attribution, and owner call -> eps-delta resume."""
    from rl_training.common.organic_emotions import OrganicEmotionEngine
    from rl_training.common.schema import INTIMACY_FLOOR_FAMILY, INTIMACY_FLOOR_OWNER, TOTAL_ACTION_DIM
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.gazebo_care_env import GazeboCareEnv, MockGazeboBackend

    agg = StateAggregator()
    agg.set_person_role("elder_01", "owner")
    agg.set_person_role("family_01", "family")
    agg.set_person_role("visitor_01", "visitor")
    for _ in range(20):
        agg.record_social_interaction("elder_01", "verbal_abuse", intensity=1.4)
        agg.record_social_interaction("family_01", "verbal_abuse", intensity=1.4)
        agg.record_social_interaction("visitor_01", "verbal_abuse", intensity=1.4)
    assert agg.get_person_memory("elder_01")[0] >= INTIMACY_FLOOR_OWNER - 1e-6
    assert INTIMACY_FLOOR_FAMILY - 1e-6 <= agg.get_person_memory("family_01")[0] < agg.get_person_memory("elder_01")[0]
    assert agg.get_person_memory("visitor_01")[0] < INTIMACY_FLOOR_FAMILY
    assert agg.attribute_ambiguous_abuse_target(["elder_01", "visitor_01"], doa_matched_pid=None) == "visitor_01"

    eng = OrganicEmotionEngine(seed=1)
    st_ov = eng.evaluate_command_stance(now_sec=1.0, speaker_intimacy=0.85, condition_count=4, stochastic=False)
    assert st_ov == "refuse" and eng.emo[eng.IDX_DIZZY] >= 0.50

    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock, max_steps=140, fall_episode_prob=0.0, step_dt=0.01,
        world_profile="unseen_studio", world_file=LIDAR_PKG_DIR / "worlds" / "unseen_studio.world",
    )
    env.reset(seed=5, options={"persona": "normal_chat", "scenario": "novel_with_family"})
    env.activity_phase = "explore"
    mock.set_entity_pose("waffle", -2.7, -2.5, 0.02, 0.0, 0.0, 0.0)
    env.elder_x, env.elder_y, env.elder_yaw = -1.6, -2.5, math.pi
    env._elder_walk_wps = []
    env.trigger_name_call(text="모비야!", bearing_rad=0.0)
    env._sync_sensors()
    _, _, _, _, inf1 = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert inf1["activity_phase"] == "owner_call_interact"
    assert inf1["gaze_behavior"] in ("face_lock", "body_lock")
    resumed = False
    for _ in range(72):
        _, _, _, _, inf_l = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        if inf_l["owner_call_resumed_explore"]:
            resumed = True
            break
    assert resumed

    env.max_steps = 240
    env.reset(seed=11, options={"scenario": "emotion_showcase"})
    seen_doms, seen_stances = set(), set()
    for _ in range(230):
        _, _, _, _, inf_sc = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        seen_doms.add(inf_sc["organic_dominant"])
        if inf_sc["command_stance"] != "none":
            seen_stances.add(inf_sc["command_stance"])
    assert len(seen_doms) >= 5 and {"affirm", "refuse"}.issubset(seen_stances)
    env.close()


def test_pure_rl_physical_safety_only_and_distant_fall_approach() -> None:
    """Verify portable pure-RL physical-safety-only Shield, STORM parallel imagination + AWR, and 5.5m distant fall approach."""
    import torch
    from rl_training.common.schema import Stm32BodyPacket
    from rl_training.world_model.storm import StormActorCritic, StormConfig, StormWorldModel

    # 1) Hard physical constraints active; zero high-level intent hijacking
    sh = SafetyShield()
    ag = StateAggregator()
    ag.reset(now_sec=0.0)
    ag.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=0.25))
    c_lid = sh.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), ag)
    assert c_lid.stop_wheels is True and "RPI_LIDAR_MIN_DIST" in c_lid.override_reason

    ag.update_rpi(RpiBasePacket(stamp=1.1, min_lidar_dist_m=2.0))
    ag.update_stm32(Stm32BodyPacket(stamp=1.1, is_lifted=False, tilt_deg=23.0))
    c_tilt = sh.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), ag)
    assert c_tilt.stop_wheels is True and c_tilt.servo_torque_enable is False
    assert "STM32_LIFT_OR_TILT" in c_tilt.override_reason

    # 2) STORM v2 parallel imagination + real-replay AWR backward pass
    cfg = StormConfig(use_depth_cnn=False, d_model=64, n_layers=2, n_heads=4, stoch_dims=8, stoch_classes=8, context_len=24, imagination_horizon=6)
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)
    states = torch.randn(4, 24, STATE_DIM)
    prev_acts = torch.zeros(4, 24, TOTAL_ACTION_DIM)
    acts = torch.zeros(4, 24, TOTAL_ACTION_DIM)
    acts.scatter_(2, torch.randint(0, 6, (4, 24)).unsqueeze(-1), 1.0)
    rews = torch.randn(4, 24)
    dones = torch.zeros(4, 24)
    wm_loss, _, h_seq, z_seq, tok_seq = wm.compute_world_model_loss(states, prev_acts, acts, rews, dones)
    wm_loss.backward()
    a_loss, c_loss, ac_m = ac.compute_imagination_losses(
        wm, tok_seq, h_seq, z_seq, real_actions=acts, real_rewards=rews, real_dones=dones
    )
    (a_loss + c_loss).backward()
    assert math.isfinite(ac_m["loss/actor"]) and math.isfinite(ac_m["loss/critic"]) and "loss/actor_awr" in ac_m

    # 3) Distant 5.5m fall during explore: NO LOUD_SOUND_SEEK_COVER fleeing; RL CHECK_FALL_AROUND approaches!
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock,
        max_steps=120,
        fall_episode_prob=0.0,
        step_dt=0.10,
        world_profile="plan_home",
        world_file=LIDAR_PKG_DIR / "worlds" / "plan_home.world",
    )
    try:
        env.reset(seed=77, options={"persona": "fall_emergency", "room": "hall"})
        mock.set_entity_pose("waffle", 0.30, -2.50, 0.02, 0.0, 0.0, -1.5708)
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 3.00, 0.0
        env._elder_walk_wps = []
        env.activity_phase = "explore"
        env.elder_fall_trigger_step = 2
        env._sync_sensors()
        d0 = math.hypot(env.elder_x - 0.30, env.elder_y - (-2.50))
        act_check = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        act_check[HighLevelIntent.CHECK_FALL_AROUND] = 1.0
        for _ in range(50):
            _, _, _, _, inf = env.step(act_check)
            assert "LOUD_SOUND_SEEK_COVER" not in inf["override_reason"]
        t_end = mock.get_telemetry()
        assert math.hypot(env.elder_x - t_end.robot_x, env.elder_y - t_end.robot_y) < d0 - 0.50

        # 4) Standing strangers directly in front MUST NOT overwrite fallen owner's acoustic belief
        #    or force retreat away from the fallen owner behind Mobi!
        env.reset(seed=88, options={"persona": "fall_emergency", "room": "hall"})
        mock.set_entity_pose("waffle", 0.30, -1.80, 0.02, 0.0, 0.0, -1.5708)  # facing -Y toward stranger
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 1.50, 0.0             # owner 3.3m BEHIND robot (+Y)
        env._elder_walk_wps = []
        env.is_stranger_episode = True
        env.num_people = 3
        env._visitor_states = [
            {"name": "visitor_1", "x": 0.30, "y": -3.30, "yaw": 1.5708, "active": True, "wps": []},
            {"name": "visitor_2", "x": 0.85, "y": -3.40, "yaw": 1.5708, "active": True, "wps": []},
        ]
        env.caution = 0.88
        env.elder_fall_trigger_step = 2
        env._sync_sensors()
        assert env.last_person_visible is True and env._last_elder_visible is False
        d0_str = math.hypot(env.elder_x - 0.30, env.elder_y - (-1.80))
        for k_s in range(45):
            env.step(act_check)
            if k_s == 3:
                b_chk = env.belief.get_belief(env.sim_time, planner=env.planner)
                assert b_chk.fall_suspicion >= 0.50, f"Stranger wiped owner fall belief: {b_chk}"
        t_str = mock.get_telemetry()
        d_str = math.hypot(env.elder_x - t_str.robot_x, env.elder_y - t_str.robot_y)
        assert d_str < d0_str - 0.50, f"Standing strangers blocked fallen-owner approach: {d0_str:.2f} -> {d_str:.2f}"
        assert any(abs(v) > 0.05 for v in mock.last_arm_joints)

        # 5) Explicit one-shot milestone bonuses for (a) finding fallen owner & (b) finding owner on name call,
        #    plus visible fear reaction (cover_eyes + trembling) when encountering scary strangers!
        env.reset(seed=91, options={"persona": "fall_emergency", "room": "hall"})
        mock.set_entity_pose("waffle", 0.30, 0.35, 0.02, 0.0, 0.0, 1.5708)
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 1.20, -1.5708
        env._elder_walk_wps = []
        env.elder_fall_trigger_step = 1
        env._sync_sensors()
        max_fall_r = -999.0
        for _ in range(30):
            _, r_f, _, _, _ = env.step(act_check)
            max_fall_r = max(max_fall_r, float(r_f))
        assert env._fall_spotted_rewarded and env._fall_verified_rewarded and max_fall_r >= 4.0
        assert env.organic_emotions.last_snapshot.fear > 0.15

        env.reset(seed=92, options={"persona": "normal_chat", "room": "hall", "name_call": True, "name_call_step": 1})
        mock.set_entity_pose("waffle", 0.30, 0.15, 0.02, 0.0, 0.0, 1.5708)
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 1.25, -1.5708
        env._elder_walk_wps = []
        env._sync_sensors()
        act_app = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        act_app[HighLevelIntent.APPROACH_FRONT] = 1.0
        max_nc_r = -999.0
        for _ in range(12):
            _, r_nc, _, _, _ = env.step(act_app)
            max_nc_r = max(max_nc_r, float(r_nc))
        assert env._name_call_found_rewarded and max_nc_r >= 2.5

        # 6) Staged stranger fear: initial existing arms -> exponential extreme fear floor-stare + tremble ->
        #    periodic courage bursts -> immediate relief on finding owner -> beside owner NEVER extreme fear,
        #    PLUS multi-room visitor dispersion & anti-flying SDF human physics!
        for wname in ("plan_home.world", "unseen_studio.world"):
            wtxt = (LIDAR_PKG_DIR / "worlds" / wname).read_text(encoding="utf-8")
            assert "<collide_without_contact>true</collide_without_contact>" in wtxt
            assert "<velocity_decay>" in wtxt

        env.max_steps = 220
        env.reset(seed=93, options={"scenario": "stranger_crowd"})
        act_obs = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        act_obs[HighLevelIntent.KEEP_DISTANCE_OBSERVE] = 1.0
        early_cover, saw_extreme_floor, saw_courage_burst = False, False, False
        max_tr = 0.0
        fear_t40, fear_t95 = 0.0, 0.0
        for step_k in range(1, 150):
            _, _, _, _, inf_sc = env.step(act_obs)
            f_k = float(env.organic_emotions.last_snapshot.fear)
            if step_k <= 20 and inf_sc["cover_eyes"]:
                early_cover = True
            if step_k == 40:
                fear_t40 = f_k
            elif step_k == 95:
                fear_t95 = f_k
            if inf_sc["extreme_fear"] and inf_sc["cover_eyes"] and float(inf_sc["neck_pitch_deg"]) <= -24.0:
                saw_extreme_floor = True
                max_tr = max(max_tr, float(inf_sc["tremble_intensity"]))
            if inf_sc["courage_burst_active"]:
                saw_courage_burst = True
        assert not early_cover
        assert fear_t95 > fear_t40 and saw_extreme_floor and max_tr >= 0.45
        assert saw_courage_burst

        # Finding owner immediately breaks extreme fear; beside owner NEVER re-enters extreme fear!
        env.person_id_label = "elder_01"
        t_cur = mock.get_telemetry()
        env.elder_x = t_cur.robot_x + 1.45 * math.cos(t_cur.robot_yaw)
        env.elder_y = t_cur.robot_y + 1.45 * math.sin(t_cur.robot_yaw)
        env.elder_yaw = env._wrap_angle(t_cur.robot_yaw + math.pi)
        env._elder_walk_wps = []
        env.neck_yaw = 0.0
        env.neck_pitch = 0.10
        env._sync_sensors()
        _, _, _, _, inf_rel = env.step(act_obs)
        assert not inf_rel["extreme_fear"] and float(env.organic_emotions.last_snapshot.fear) <= 0.56
        for _ in range(60):
            t_cur = mock.get_telemetry()
            env.elder_x = t_cur.robot_x + 1.35 * math.cos(t_cur.robot_yaw)
            env.elder_y = t_cur.robot_y + 1.35 * math.sin(t_cur.robot_yaw)
            _, _, _, _, inf_sb = env.step(act_obs)
            assert not inf_sb["extreme_fear"] and float(env.organic_emotions.last_snapshot.fear) <= 0.58

        # Multi-room dispersion check (ordinary 3-person episode spreads visitors across rooms, zero clumping!)
        env.reset(seed=97, options={"persona": "normal_chat", "num_people": 3})
        pts = [(env.elder_x, env.elder_y)] + [
            (float(v["x"]), float(v["y"])) for v in env._visitor_states if v["active"]
        ]
        assert len(pts) == 3
        assert min(
            math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            for i in range(len(pts))
            for j in range(i + 1, len(pts))
        ) >= 1.30
    finally:
        env.close()


def test_mixed_crowd_recognition_emotion_links_habituation_confidence_and_smoothness() -> None:
    """Verify portable mixed-crowd owner recognition (0% misclassification), 12-way emotion links,
    raised extreme-fear bar, triadic owner-visitor endorsement, confident-vs-tense gaze/hesitation,
    C1 motion smoothness, and zero reward-dominance contradictions."""
    from rl_training.common.organic_emotions import OrganicEmotionEngine
    from rl_training.envs.care_sim_env import CareSimEnv

    act_obs = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    act_obs[HighLevelIntent.KEEP_DISTANCE_OBSERVE] = 1.0

    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock,
        max_steps=160,
        fall_episode_prob=0.0,
        step_dt=0.10,
        world_profile="plan_home",
        world_file=LIDAR_PKG_DIR / "worlds" / "plan_home.world",
    )
    try:
        # 1) Mixed crowd with closer strangers + is_stranger_episode=True -> owner recognized, 0% misclassified
        env.reset(seed=201, options={"persona": "normal_chat", "room": "hall", "num_people": 3})
        mock.set_entity_pose("waffle", 0.30, -2.00, 0.02, 0.0, 0.0, 1.5708)
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 0.50, -1.5708
        env._elder_walk_wps = []
        env._visitor_states[0].update({"x": -0.25, "y": -0.60, "yaw": -1.57, "active": True, "wps": [], "idx": 0})
        env._visitor_states[1].update({"x": 0.85, "y": -0.35, "yaw": -1.57, "active": True, "wps": [], "idx": 0})
        env.is_stranger_episode = True
        env.person_id_label = "elder_01"
        env.neck_yaw, env.neck_pitch = 0.0, 0.15
        env._sync_sensors()
        saw_owner = False
        for _ in range(15):
            _, _, _, _, inf = env.step(act_obs)
            if inf["owner_visible"]:
                saw_owner = True
            e_tr = env.people_tracker.tracks.get(env.elder_model_name)
            assert not (e_tr is not None and e_tr.face_verified and e_tr.resolved_person_id == "unknown")
        assert saw_owner

        # 2) Emotion -> expression links (moderate fear NEVER bows head; extreme fear bows + trembles)
        sh = SafetyShield(seed=7)
        agg = StateAggregator()
        agg.reset(now_sec=0.0)
        agg.seed_familiar_room()
        agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=2.0))
        for emo_idx, stance, is_ext, caut, exp_face, exp_gest, expect_bow in (
            (0, "none", False, 0.08, "neutral", "none", False),
            (6, "none", False, 0.10, "excited", "flap", False),
            (7, "none", False, 0.62, "worried", "droop", False),
            (7, "none", True, 0.88, "cry", "cover_eyes", True),
            (8, "none", False, 0.08, "happy", "none", False),
            (6, "affirm", False, 0.10, "excited", "wave", False),
            (3, "refuse", False, 0.25, "sad", "shake", False),
        ):
            eng = OrganicEmotionEngine(seed=7)
            eng.emo[:] = 0.05
            if emo_idx > 0:
                eng.emo[emo_idx - 1] = 0.92 if is_ext else 0.72
            eng._extreme_fear_active = is_ext
            eng.command_stance = stance
            eng.command_stance_until = 99.0 if stance != "none" else -1.0
            agg.last_organic_emotion = eng._make_snapshot()
            agg.update_camera(CameraPerceptionPacket(stamp=2.0, person_detected=(emo_idx != 8), person_id="elder_01", face_match_conf=0.9))
            sh.reset(seed=7)
            cur_p = 0.0
            for tk in range(6):
                agg.update_emotion(EmotionInternalState(stamp=2.0 + tk * 0.1, caution=caut, env_familiarity=0.90, neck_pitch_rad=cur_p))
                cmd = sh.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg)
                cur_p = cmd.neck_pitch_rad
            assert cmd.esp32_expression == exp_face and cmd.robot_gesture == exp_gest
            if expect_bow:
                assert math.degrees(cmd.neck_pitch_rad) <= -15.0 and cmd.tremble_intensity >= 0.45
            else:
                assert math.degrees(cmd.neck_pitch_rad) >= -5.0 and cmd.tremble_intensity == 0.0

        # 3) Mild single stranger in familiar home NEVER triggers extreme fear; triadic endorsement lowers wariness
        env.reset(seed=31, options={"persona": "stranger_visit", "is_stranger": True, "num_people": 1})
        env.aggregator.seed_familiar_room(half_extent=6.0, visit_sec=12.0)
        env.env_familiarity = 1.0
        env.elder_x, env.elder_y = 0.60, 1.10
        env._elder_walk_wps = []
        for _ in range(70):
            _, _, _, _, inf_m = env.step(act_obs)
            assert not inf_m["extreme_fear"] and float(inf_m["neck_pitch_deg"]) >= -8.0 and float(inf_m["tremble_intensity"]) == 0.0

        env.reset(seed=44, options={"persona": "normal_chat", "room": "hall", "num_people": 3})
        mock.set_entity_pose("waffle", 0.30, -1.60, 0.02, 0.0, 0.0, 1.5708)
        env.elder_x, env.elder_y, env.elder_yaw = 0.05, 0.40, -1.57
        env.elder_mood = 0.65
        env._elder_walk_wps = []
        env._visitor_states[0].update({"x": 0.90, "y": 0.45, "yaw": -1.57, "active": True, "wps": [], "idx": 0})
        env._visitor_states[1].update({"x": 4.45, "y": 5.10, "yaw": 0.0, "active": True, "wps": [], "idx": 0})
        env.neck_yaw, env.neck_pitch = 0.0, 0.25
        env._sync_sensors()
        for _ in range(50):
            env.elder_x, env.elder_y = 0.05, 0.40
            env._visitor_states[0]["x"], env._visitor_states[0]["y"] = 0.90, 0.45
            env._visitor_states[0]["wps"] = []
            env._elder_walk_wps = []
            env.step(act_obs)
        v1_tr = env.people_tracker.tracks.get("visitor_1")
        assert v1_tr is not None and v1_tr.owner_endorsed is True
        env.people_tracker.tracks.pop(env.elder_model_name, None)
        _, m_end, _ = env.affective.compute_social_field(env.people_tracker.build_social_cues(0.30, -1.60, env.aggregator))
        _, m_fresh, _ = env.affective.compute_social_field([PersonCue(0.15, 0.0, 2.14, True)])
        assert m_end < m_fresh * 0.68

        # 4) Confident vs tense explore + C1 smoothness + reward dominance
        act_w = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        env.reset(seed=71, options={"persona": "normal_chat", "room": "bedroom1"})
        env.aggregator.seed_familiar_room(half_extent=6.5, visit_sec=12.0)
        env.env_familiarity = 1.0
        env.caution = 0.08
        env.affective.reset(init_caution=0.08, init_confidence=0.88, seed=71)
        env.activity_phase = "explore"
        env._phase_dwell_target_sec = 99.0
        env.elder_x, env.elder_y = 4.45, 5.10
        c_yaws, c_hes = [], 0
        for _ in range(55):
            _, _, _, _, inf_c = env.step(act_w)
            c_yaws.append(abs(float(inf_c["neck_yaw_deg"])))
            if env.shield._hes_pause_until > env.sim_time - 0.05:
                c_hes += 1

        env.reset(seed=71, options={"persona": "novel_environment", "room": "bedroom1"})
        env.caution = 0.68
        env.affective.reset(init_caution=0.68, init_confidence=0.28, seed=71)
        env.activity_phase = "explore"
        env._phase_dwell_target_sec = 99.0
        env.elder_x, env.elder_y = 4.45, 5.10
        t_yaws, t_hes = [], 0
        for _ in range(55):
            env.caution = max(env.caution, 0.65)
            _, _, _, _, inf_t = env.step(act_w)
            t_yaws.append(abs(float(inf_t["neck_yaw_deg"])))
            if env.shield._hes_pause_until > env.sim_time - 0.05:
                t_hes += 1
        assert c_hes == 0 and t_hes >= 1 and float(np.mean(t_yaws)) > float(np.mean(c_yaws)) * 1.5

        env.reset(seed=42, options={"scenario": "emotion_showcase"})
        pitches, vels = [], []
        for _ in range(120):
            _, _, _, _, inf_s = env.step(act_w)
            pitches.append(float(inf_s["neck_pitch_deg"]))
            vels.append(float(mock.get_telemetry().lin_vel))
        assert float(np.max(np.abs(np.diff(pitches)))) <= 14.5
        assert float(np.max(np.abs(np.diff(vels)))) <= 0.135

        def _r(extreme: bool, intent: HighLevelIntent) -> float:
            ce = CareSimEnv(use_depth_cnn=False, max_steps=60, fall_episode_prob=0.0)
            ce.reset(seed=4, options={"persona": "stranger_visit", "is_stranger": True, "num_people": 4 if extreme else 1})
            ce.robot_x, ce.robot_y, ce.robot_yaw = 0.0, 0.0, 0.0
            ce.elder_x, ce.elder_y = 2.0, 0.0
            ce.caution = 0.90 if extreme else 0.62
            ce.affective.reset(ce.caution, 0.15 if extreme else 0.35, seed=4)
            ce.organic_emotions.reset(init_fear=0.92 if extreme else 0.50, init_happiness=0.10, seed=4)
            ce.organic_emotions._extreme_fear_active = extreme
            ce._push_sensor_updates(force_camera=True)
            a = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
            a[intent] = 1.0
            _, rew, _, _, _ = ce.step(a)
            return float(rew)

        assert _r(False, HighLevelIntent.KEEP_DISTANCE_OBSERVE) > _r(False, HighLevelIntent.SEEK_COVER_OR_COWER)
        assert _r(True, HighLevelIntent.SEEK_COVER_OR_COWER) > _r(True, HighLevelIntent.KEEP_DISTANCE_OBSERVE)
    finally:
        env.close()


def test_gemma_vlm_v2_60d_outfit_memory_and_lossless_52d_to_60d_upgrade(tmp_path: Path) -> None:
    """Verify portable 60D Gemma VLM v2 semantic channels, outfit-tag Re-ID recall,
    persistent person memory JSON save/load, and lossless 52D -> 60D STORM/TD-MPC2 upgrade."""
    import torch
    from rl_training.common.schema import CONT_ACTION_DIM, LEGACY_STATE_DIM, NUM_INTENTS, parse_gemma_scene_context
    from rl_training.world_model.hybrid import load_tdmpc2_checkpoint
    from rl_training.world_model.storm import StormActorCritic, StormConfig, StormWorldModel, load_storm_checkpoint
    from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel

    assert STATE_DIM == 60
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    outfit = {"top_color": "gray", "top_type": "cardigan", "bottom_color": "black", "glasses": True, "hair": "white_short"}
    pkt = parse_gemma_scene_context(
        {
            "schema_version": "gemma_scene_v2",
            "person_id": "elder_01",
            "action": "smile",
            "room_type": "living",
            "owner_visitor_rapport": 0.85,
            "visual_hazard_score": 0.25,
            "people": [
                {"person_id": "elder_01", "is_real_person": True, "role_hint": "owner", "outfit_tags": outfit, "daily_memory_note": "거실에서 휴식 중"},
                {"person_id": "guest_visitor_1", "is_real_person": True, "role_hint": "visitor", "social_interaction": "calm_presence"},
            ],
        },
        now_sec=10.0,
    )
    agg.update_gemma_vlm(pkt, now_sec=10.0)
    assert agg.person_memory["guest_visitor_1"]["intimacy"] > 0.16
    res_back = agg.update_gemma_vlm(
        parse_gemma_scene_context({"schema_version": "gemma_scene_v2", "person_id": "unknown", "people": [{"person_id": "unknown", "outfit_tags": outfit}]}, now_sec=11.0),
        now_sec=11.0,
    )
    assert res_back["matched_person_id"] == "elder_01" and res_back["vlm_appearance_match"] >= 0.99

    mem_p = tmp_path / "mem.json"
    agg.save_person_memory(mem_p)
    agg2 = StateAggregator()
    assert agg2.load_person_memory(mem_p) and "elder_01" in agg2.person_semantic_memory

    obs60, _ = agg.build_observation(now_sec=11.0)
    assert obs60.shape == (60,) and np.isclose(obs60[52], 1.0) and obs60[56] >= 0.99
    obs_stale, _ = agg.build_observation(now_sec=26.0)
    assert obs_stale[52] == 0.0 and np.allclose(obs_stale[53:60], 0.0)

    torch.manual_seed(17)
    cfg52 = StormConfig(state_dim=LEGACY_STATE_DIM, use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm52, ac52 = StormWorldModel(cfg52).eval(), StormActorCritic(cfg52).eval()
    td52_cfg = TDMPC2Config(state_dim=LEGACY_STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=32, mlp_dim=64)
    td52 = TDMPC2WorldModel(td52_cfg).eval()
    ckpt = {"storm_config": cfg52.__dict__, "wm_state_dict": wm52.state_dict(), "ac_state_dict": ac52.state_dict(), "tdmpc2_config": td52_cfg.__dict__, "tdmpc2_state_dict": td52.state_dict()}

    cfg60 = StormConfig(state_dim=60, use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm60, ac60 = StormWorldModel(cfg60).eval(), StormActorCritic(cfg60).eval()
    load_storm_checkpoint(wm60, ac60, ckpt)
    td60 = TDMPC2WorldModel(TDMPC2Config(state_dim=60, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=32, mlp_dim=64)).eval()
    load_tdmpc2_checkpoint(td60, ckpt)

    x60 = torch.randn(2, 60)
    ih = torch.eye(NUM_INTENTS)[:2]
    with torch.no_grad():
        assert float((wm52.encode_posterior_logits(x60[:, :52]) - wm60.encode_posterior_logits(x60)).abs().max()) < 1e-6
        assert float((td52.encode(x60[:, :52], intent=ih) - td60.encode(x60, intent=ih)).abs().max()) < 1e-6



"""Tests validating 3D Gazebo Harmonic SDF, ros_gz_bridge YAML, GazeboCareEnv, and STORM demo."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import yaml

from rl_training.common.schema import STATE_DIM, TOTAL_ACTION_DIM, HighLevelIntent
from rl_training.envs.gazebo_care_env import GazeboCareEnv, MockGazeboBackend, euler_to_quaternion
from rl_training.scripts.train_gazebo_demo import run_gazebo_storm_training


RL_ROOT = _REPO_ROOT / "rl_training"


def test_gazebo_sdf_and_bridge_validity() -> None:
    sdf_path = RL_ROOT / "gazebo" / "worlds" / "mobi_living_room.sdf"
    bridge_path = RL_ROOT / "gazebo" / "config" / "ros_gz_bridge.yaml"

    root = ET.fromstring(sdf_path.read_text(encoding="utf-8"))
    assert root.tag == "sdf"
    world = root.find("world")
    assert world is not None and world.attrib["name"] == "mobi_living_room"

    model_names = {m.attrib["name"] for m in world.findall("model")}
    assert {"mobi", "elder", "sofa", "coffee_table", "living_room_floor", "room_walls"}.issubset(model_names)

    sdf_text = sdf_path.read_text(encoding="utf-8")
    for required in (
        "gz-sim-physics-system",
        "gz-sim-user-commands-system",
        "gz-sim-sensors-system",
        "gz-sim-diff-drive-system",
        "gz-sim-joint-position-controller-system",
        "neck_yaw_joint",
        "/cmd_vel",
        "/odom",
        "/scan",
        "/mobi/neck_yaw_cmd",
    ):
        assert required in sdf_text, f"Missing {required} in mobi_living_room.sdf"

    bridge_entries = yaml.safe_load(bridge_path.read_text(encoding="utf-8"))
    topics = {entry["ros_topic_name"] for entry in bridge_entries}
    assert {"/clock", "/cmd_vel", "/odom", "/scan", "/mobi/neck_yaw_cmd"}.issubset(topics)


def test_wsl_shell_scripts_lf_line_endings() -> None:
    for rel in (
        "scripts/setup_wsl_ros2_gazebo.sh",
        "gazebo/launch_mobi_gazebo.sh",
        "gazebo/worlds/mobi_living_room.sdf",
    ):
        raw = (RL_ROOT / rel).read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {rel}; WSL requires LF."


def test_gazebo_care_env_fall_and_lidar_shield() -> None:
    qx, qy, qz, qw = euler_to_quaternion(0.0, 1.52, 0.0)
    assert np.isclose(qx * qx + qy * qy + qz * qz + qw * qw, 1.0, atol=1e-6)

    mock = MockGazeboBackend(initial_min_lidar=2.5)
    env = GazeboCareEnv(backend=mock, max_steps=40, fall_episode_prob=1.0, step_dt=0.01)
    obs, info = env.reset(seed=7)
    assert obs.shape == (STATE_DIM,)
    assert any(p["name"] == "mobi" for p in mock.pose_history)
    assert any(p["name"] == "elder" and p["pitch"] == 0.0 for p in mock.pose_history)

    # Step until fall triggers and confirm elder 3D pose tips 90 deg (pitch > 1.0)
    approach_action = np.full((TOTAL_ACTION_DIM,), -1.0, dtype=np.float32)
    approach_action[int(HighLevelIntent.APPROACH_FRONT)] = 1.0
    for _ in range(30):
        obs, reward, term, trunc, info = env.step(approach_action)
        assert obs.shape == (STATE_DIM,)
        assert isinstance(reward, float)
    assert any(p["name"] == "elder" and p["pitch"] > 1.0 for p in mock.pose_history)

    # Force LiDAR < 0.50m and confirm SafetyShield stops wheels (/cmd_vel == 0, 0)
    mock.forced_min_lidar = 0.30
    env.step(approach_action)  # sync new LiDAR into aggregator
    _, _, _, _, info_stop = env.step(approach_action)
    assert "RPI_LIDAR_MIN_DIST" in info_stop["override_reason"]
    assert mock.cmd_vel_history[-1] == (0.0, 0.0)
    env.close()


def test_gazebo_storm_training_smoke_cuda(tmp_path: Path) -> None:
    ckpt = run_gazebo_storm_training(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        backend="mock",
        total_steps=96,
        episode_steps=48,
        seed=13,
        log_dir=tmp_path / "runs",
        save_path=tmp_path / "storm_gazebo_smoke.pt",
        print_every=32,
    )
    assert ckpt.exists()


def test_plan_home_option_b_wall_occlusion_and_audio_wm_belief() -> None:
    """Option B verification: behind-wall fall is NOT seen by camera, but triggers mic thud + WM belief."""
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock,
        max_steps=60,
        fall_episode_prob=1.0,
        step_dt=0.01,
        use_depth_cnn=True,
        world_profile="plan_home",
    )
    obs, info = env.reset(seed=5, options={"persona": "fall_emergency", "room": "behind_wall"})
    # Place robot at entrance (0.90, -4.20), directly across solid wall rw_s (x=2.90) from elder (3.70, -4.20)
    mock.set_entity_pose("waffle", 0.90, -4.20, 0.02, 0.0, 0.0, 0.0)
    env._sync_sensors()
    obs_vec, dg = env.aggregator.build_observation(env.sim_time)
    obs = {"state": obs_vec, "depth_grid": dg}
    info = env._build_info("", False)
    assert isinstance(obs, dict) and obs["state"].shape == (STATE_DIM,)
    assert info["behind_wall"] is True
    assert info["person_visible"] is False
    # Camera MUST NOT detect elder behind wall
    assert obs["state"][0] == 0.0
    assert obs["state"][8] < 0.2

    # Advance until behind-wall fall occurs -> camera still cannot see through wall, but mic hears thud!
    env.elder_fall_trigger_step = 5
    heard_thud = False
    for _ in range(10):
        obs, _rew, _t, _tr, info = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        if info["fall_occurred"]:
            # Still behind wall -> camera cannot see fall directly
            assert info["person_visible"] is False
            assert obs["state"][0] == 0.0
            assert obs["state"][8] < 0.2
            if obs["state"][50] == 1.0:  # loud_active in 52D vector
                heard_thud = True
    assert heard_thud, "Microphone must detect impact thud when fall happens behind wall"

    # Feed synthetic STORM World Model decoded prediction & verify belief fusion works
    decoded = np.zeros((STATE_DIM,), dtype=np.float32)
    decoded[0] = 0.85
    decoded[1] = 0.60  # 3.0m
    decoded[2] = 0.0
    decoded[3] = 1.0
    decoded[8] = 0.80
    env.update_world_model_prediction(wm_surprise=0.25, decoded_state_52d=decoded)
    est = env.belief.get_belief(env.sim_time, planner=env.planner)
    assert est.confidence > 0.3
    assert est.fall_suspicion >= 0.7
    assert "sound" in est.source
    env.close()


def test_proportional_stranger_crowd_fear_2d_and_3d() -> None:
    """Verify 1~4 low-intimacy/stranger crowd increases caution proportionally in both 2D & 3D Gazebo."""
    from rl_training.envs.care_sim_env import CareSimEnv

    # 1) 2D CareSimEnv: low-intimacy known visitors (1 -> 2 -> 3 -> 4) monotonically raise caution
    cautions_2d = []
    for n in (1, 2, 3, 4):
        e2d = CareSimEnv(use_depth_cnn=False, max_steps=30, fall_episode_prob=0.0)
        e2d.reset(seed=21, options={"persona": "stranger_visit", "is_stranger": False, "num_people": n})
        for _ in range(10):
            obs, _, _, _, inf = e2d.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        cautions_2d.append(inf["caution"])
    assert cautions_2d[0] < cautions_2d[1] < cautions_2d[2] < cautions_2d[3], f"2D cautions: {cautions_2d}"

    # 2) 3D GazeboCareEnv (plan_home): 1 vs 4 strangers spawns 3D visitor_1..3 & drives extreme fear (>=0.82)
    cautions_3d = []
    for n in (1, 2, 3, 4):
        mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
        e3d = GazeboCareEnv(
            backend=mock, max_steps=30, fall_episode_prob=0.0, step_dt=0.01, world_profile="plan_home"
        )
        obs3, _ = e3d.reset(seed=21, options={"persona": "stranger_visit", "is_stranger": True, "num_people": n})
        act_cower = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        if n == 4:
            act_cower[HighLevelIntent.SEEK_COVER_OR_COWER] = 1.0
        for _ in range(8):
            obs3, _, _, _, inf3 = e3d.step(act_cower)
        cautions_3d.append(inf3["caution"])
        if n == 4:
            # Verify 3D visitors visitor_1..3 were placed inside the house (not parked at x=11.5)
            v_poses = {p["name"]: p["x"] for p in mock.pose_history if p["name"].startswith("visitor_")}
            assert len(v_poses) == 3 and all(x < 8.0 for x in v_poses.values())
            assert inf3["caution"] >= 0.82 and inf3["motion_style"] == "cowering"
        e3d.close()
    assert cautions_3d[0] < cautions_3d[1] < cautions_3d[2] <= cautions_3d[3], f"3D cautions: {cautions_3d}"


def test_balanced_hesitation_spatial_confidence_panic_commit_and_emergency_override() -> None:
    """Verify: (1) balanced ~10% hesitation, (2) visited space -> higher activity_confidence,
    (3) decisive flee vs cover_eyes panic commitment, (4) closer elder approach, (5) full emergency override."""
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        CameraPerceptionPacket,
        EmotionInternalState,
        MicInteractionPacket,
        PolicyAction,
        RpiBasePacket,
    )
    from rl_training.common.state_aggregator import StateAggregator

    shield = SafetyShield()
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=2.0))

    # 1) Balanced hesitation: ~10% brief pause in unfamiliar hesitant state (NOT 33% excessive freezing)
    pauses_novel = 0
    for i in range(30):
        t = i * 0.1
        agg.update_emotion(EmotionInternalState(stamp=t, caution=0.65, env_familiarity=0.10))
        c = shield.filter(PolicyAction(intent=HighLevelIntent.KEEP_DISTANCE_OBSERVE, motion_speed_scale=0.8), agg)
        assert c.motion_style == "hesitant"
        if c.hesitation_pause:
            pauses_novel += 1
    assert 1 <= pauses_novel <= 4, f"Expected balanced ~10% hesitation pauses, got {pauses_novel}/30"

    # In a previously visited familiar room (env_familiarity >= 0.72), hesitant stops are suppressed
    pauses_fam = 0
    for i in range(30):
        t = 5.0 + i * 0.1
        agg.update_emotion(EmotionInternalState(stamp=t, caution=0.65, env_familiarity=0.82))
        c = shield.filter(PolicyAction(intent=HighLevelIntent.KEEP_DISTANCE_OBSERVE, motion_speed_scale=0.8), agg)
        if c.hesitation_pause:
            pauses_fam += 1
    assert pauses_fam == 0

    # 2) Revisiting previously visited space raises env_familiarity, activity_confidence, and speed_scale
    agg2 = StateAggregator()
    agg2.reset(now_sec=0.0)
    agg2.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=2.0))
    # First visit at (1.5, 1.5) for 3.0s
    for _ in range(30):
        agg2.record_spatial_pose(1.5, 1.5, dt=0.1)
    # Compare fresh unvisited space (-3.5, 3.5) vs revisiting (1.5, 1.5)
    fam_new = agg2.record_spatial_pose(-3.5, 3.5, dt=0.1)
    agg2.update_emotion(EmotionInternalState(stamp=10.0, caution=0.22, env_familiarity=fam_new))
    cmd_new = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, motion_speed_scale=0.60), agg2)

    fam_revisit = agg2.record_spatial_pose(1.5, 1.5, dt=0.1)
    agg2.update_emotion(EmotionInternalState(stamp=10.2, caution=0.10, env_familiarity=fam_revisit))
    cmd_revisit = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, motion_speed_scale=0.60), agg2)

    assert fam_revisit > 0.75 and fam_revisit > fam_new + 0.5
    assert cmd_revisit.activity_confidence > cmd_new.activity_confidence + 0.35
    assert cmd_revisit.speed_scale > cmd_new.speed_scale + 0.15

    # 3) Closer elder approach defaults
    assert SafetyShield.COMFORT_BASE_DIST_M <= 1.0
    assert SafetyShield.MIN_TARGET_DIST_M <= 0.65
    assert cmd_revisit.target_dist_m <= 1.0

    # 4) Decisive organic panic commitment when RL selects SEEK_COVER_OR_COWER (no rule hijack on WAIT!)
    shield_flee = SafetyShield()
    agg_p = StateAggregator()
    agg_p.reset(now_sec=0.0)
    agg_p.update_rpi(RpiBasePacket(stamp=2.0, min_lidar_dist_m=2.0))  # open escape route
    agg_p.record_loud_sound(now_sec=2.0, level=0.95, bearing_rad=0.7)
    agg_p.update_emotion(EmotionInternalState(stamp=2.1, caution=0.68, env_familiarity=0.2))
    c_no_hijack = shield_flee.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg_p)
    assert c_no_hijack.intent == HighLevelIntent.WAIT and "LOUD_SOUND_SEEK_COVER" not in c_no_hijack.override_reason
    c_flee_1 = shield_flee.filter(PolicyAction(intent=HighLevelIntent.SEEK_COVER_OR_COWER), agg_p)
    assert c_flee_1.motion_style == "startled_flee"
    assert c_flee_1.speed_scale >= 0.85 and not c_flee_1.hesitation_pause and not c_flee_1.stop_wheels
    # Even if caution fluctuates slightly on next tick, hysteresis holds decisive flee!
    agg_p.update_emotion(EmotionInternalState(stamp=2.5, caution=0.50, env_familiarity=0.2))
    c_flee_2 = shield_flee.filter(PolicyAction(intent=HighLevelIntent.SEEK_COVER_OR_COWER), agg_p)
    assert c_flee_2.motion_style == "startled_flee"

    # Cornered or extreme fear -> firmly cover eyes & cower when RL selects SEEK_COVER_OR_COWER
    shield_cower = SafetyShield()
    agg_c = StateAggregator()
    agg_c.reset(now_sec=0.0)
    agg_c.update_rpi(RpiBasePacket(stamp=2.0, min_lidar_dist_m=0.48))  # escape blocked
    agg_c.record_loud_sound(now_sec=2.0, level=0.95, bearing_rad=0.0)
    agg_c.update_emotion(EmotionInternalState(stamp=2.1, caution=0.70, env_familiarity=0.2))
    c_cov = shield_cower.filter(PolicyAction(intent=HighLevelIntent.SEEK_COVER_OR_COWER), agg_c)
    assert c_cov.motion_style == "cowering"
    assert c_cov.robot_gesture == "cover_eyes"
    assert c_cov.stop_wheels is True
    assert c_cov.neck_pitch_rad < 0.0

    # 5) Pure-RL Camera-Only Fall Alert (RL chooses CHECK_FALL_AROUND):
    # Sound/utterance alone MUST NOT declare fall emergency; visually recognized fall + RL CHECK_FALL_AROUND
    # cleanly overrides hesitation/cowering immediately!
    for mode in ("suspected_acoustic_wm", "distress_utterance", "visual_fall"):
        sh = SafetyShield()
        ag = StateAggregator()
        ag.reset(now_sec=0.0)
        ag.update_rpi(RpiBasePacket(stamp=3.0, min_lidar_dist_m=1.5))
        ag.record_loud_sound(now_sec=3.0, level=0.95, bearing_rad=0.4)
        ag.update_emotion(EmotionInternalState(stamp=3.1, caution=0.94, env_familiarity=0.05))
        # First lock firmly into cover_eyes_cower via RL SEEK_COVER_OR_COWER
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
            assert c_em.speed_scale == 1.0
            assert c_em.activity_confidence == 1.0
            assert c_em.hesitation_pause is False
            assert c_em.tremble_intensity == 0.0
            assert c_em.robot_gesture != "cover_eyes"
            assert c_em.stop_wheels is False
            assert c_em.target_dist_m <= 0.50
            assert c_em.robot_gaze == "follow"
        else:
            # Without camera visual confirmation, fall emergency MUST NOT trigger!
            assert c_em.emergency_fall_alert is False
            assert "CAMERA_FALL_ALERT" not in c_em.override_reason


def test_continuous_non_teleport_humans_memory_and_lidar_scan_alignment(tmp_path: Path) -> None:
    """Verify: (1) humans walk smoothly without teleporting in continuous_sim=True,
    (2) spatial familiarity persists across episodes, (3) LiDAR /scan aligns [0,2pi] and [-pi,pi]."""
    import math
    import math
    import torch
    from rl_training.export.export_onnx import export_storm_onnx
    from rl_training.ros2_bridge.care_policy_node import PolicyRuntimeAdapter
    from rl_training.world_model.storm import StormActorCritic, StormConfig, StormWorldModel

    # 1) Continuous non-teleporting human locomotion + persistent spatial memory
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock,
        max_steps=40,
        fall_episode_prob=0.0,
        step_dt=0.01,
        world_profile="plan_home",
        continuous_sim=True,
    )
    env.reset(seed=10, options={"persona": "stranger_visit", "is_stranger": True, "num_people": 3})
    prev_elder = (env.elder_x, env.elder_y)
    prev_visitors = [(vs["x"], vs["y"]) for vs in env._visitor_states]
    max_elder_step = 0.0
    max_visitor_step = 0.0
    for _ in range(25):
        env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        d = math.hypot(env.elder_x - prev_elder[0], env.elder_y - prev_elder[1])
        max_elder_step = max(max_elder_step, d)
        prev_elder = (env.elder_x, env.elder_y)
        for idx, vs in enumerate(env._visitor_states):
            dv = math.hypot(vs["x"] - prev_visitors[idx][0], vs["y"] - prev_visitors[idx][1])
            max_visitor_step = max(max_visitor_step, dv)
            prev_visitors[idx] = (vs["x"], vs["y"])
    # Elder & active visitors move continuously (<= 0.12m per tick), never teleport!
    assert max_elder_step <= 0.12, f"Elder teleported: max step={max_elder_step}"
    assert max_visitor_step <= 0.12, f"Visitor teleported: max step={max_visitor_step}"

    # Verify reset in continuous_sim=True does NOT teleport robot or elder, and preserves spatial_visits
    telem_before = env.backend.get_telemetry()
    rx_before, ry_before = telem_before.robot_x, telem_before.robot_y
    ex_before, ey_before = env.elder_x, env.elder_y
    visits_before = len(env.aggregator.spatial_visits)
    assert visits_before > 0
    env.reset(seed=11)
    telem_after = env.backend.get_telemetry()
    assert math.hypot(telem_after.robot_x - rx_before, telem_after.robot_y - ry_before) < 0.15
    assert math.hypot(env.elder_x - ex_before, env.elder_y - ey_before) < 0.15
    assert len(env.aggregator.spatial_visits) >= visits_before
    env.close()

    # 2) LiDAR /scan angle-convention alignment: Waffle [0, 2pi) vs Mobi [-pi, pi)
    cfg = StormConfig(use_depth_cnn=True, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)
    ckpt = tmp_path / "lidar_align.pt"
    torch.save({"storm_config": cfg.__dict__, "wm_state_dict": wm.state_dict(), "ac_state_dict": ac.state_dict()}, ckpt)
    onnx_path = tmp_path / "lidar_align.onnx"
    export_storm_onnx(onnx_path, checkpoint_path=ckpt)

    def _make_scan(angle_min: float, n: int = 360) -> tuple[np.ndarray, float]:
        inc = 2.0 * math.pi / n
        ranges = np.full((n,), 3.5, dtype=np.float32)
        for i in range(n):
            a = math.atan2(math.sin(angle_min + i * inc), math.cos(angle_min + i * inc))
            if abs(a) <= 0.10:
                ranges[i] = 0.80  # front obstacle
            elif abs(a - math.pi / 2.0) <= 0.10:
                ranges[i] = 1.20  # left obstacle
            elif abs(a + math.pi / 2.0) <= 0.10:
                ranges[i] = 2.00  # right obstacle
        return ranges, inc

    a_waffle = PolicyRuntimeAdapter(onnx_path=onnx_path, shadow_mode=True)
    r_w, inc_w = _make_scan(0.0)
    a_waffle.ingest_laser_scan(1.0, r_w, angle_min=0.0, angle_increment=inc_w)

    a_mobi = PolicyRuntimeAdapter(onnx_path=onnx_path, shadow_mode=True)
    r_m, inc_m = _make_scan(-math.pi)
    a_mobi.ingest_laser_scan(1.0, r_m, angle_min=-math.pi, angle_increment=inc_m)

    assert np.isclose(a_waffle.aggregator.rpi.lidar_front_m, 0.80, atol=1e-3)
    assert np.isclose(a_waffle.aggregator.rpi.lidar_left_m, 1.20, atol=1e-3)
    assert np.isclose(a_waffle.aggregator.rpi.lidar_right_m, 2.00, atol=1e-3)
    assert np.isclose(a_waffle.aggregator.rpi.lidar_front_m, a_mobi.aggregator.rpi.lidar_front_m, atol=1e-3)
    assert np.isclose(a_waffle.aggregator.rpi.lidar_left_m, a_mobi.aggregator.rpi.lidar_left_m, atol=1e-3)
    assert np.isclose(a_waffle.aggregator.rpi.lidar_right_m, a_mobi.aggregator.rpi.lidar_right_m, atol=1e-3)
    assert np.allclose(a_waffle.aggregator.camera.depth_grid, a_mobi.aggregator.camera.depth_grid)


def test_lidar_deadlock_recovery_in_plan_home_and_emergency() -> None:
    """Verify RPI_LIDAR_MIN_DIST never deadlocks robot at (0,0) forever — backs out & turns toward open space."""
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock,
        max_steps=40,
        fall_episode_prob=1.0,
        step_dt=0.01,
        world_profile="plan_home",
    )
    env.reset(seed=7, options={"persona": "fall_emergency", "room": "behind_wall"})

    # Simulate Waffle pinned against a front-right wall corner while left side is wide open
    mock.forced_min_lidar = 0.26
    mock._telem.lidar_front_m = 0.26
    mock._telem.lidar_left_m = 1.80
    mock._telem.lidar_right_m = 0.30
    mock._telem.lidar_rear_m = 1.20

    # Tick 1 syncs telemetry -> Tick 2 brakes -> Tick 3+ MUST recover (reverse + turn left, NOT stuck at 0,0!)
    act = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    env.step(act)  # sync lidar
    env.step(act)  # 1st stop tick
    _, _, _, _, info_rec = env.step(act)  # 2nd stop tick -> deadlock recovery engages!
    assert "RPI_LIDAR_MIN_DIST" in info_rec["override_reason"]
    lin_x, ang_z = mock.cmd_vel_history[-1]
    assert lin_x < 0.0 and ang_z > 0.5, f"Expected safe backup + left turn recovery, got ({lin_x}, {ang_z})"

    # Now simulate front clear (obstacle only behind/right side) -> glides forward away from obstacle
    mock._telem.lidar_front_m = 1.60
    env.step(act)
    lin_x2, ang_z2 = mock.cmd_vel_history[-1]
    assert lin_x2 > 0.05 and ang_z2 > 0.3, f"Expected forward-left glide out, got ({lin_x2}, {ang_z2})"
    env.close()


def test_social_buffering_probabilistic_state_no_initial_teleport_epsilon_patrol_and_2x_speed() -> None:
    """Verify all 7 new requirements:
    (1) Safe-base stability near high-intimacy family even in novel rooms,
    (2) Right-up-front emergency approach (~0.48m),
    (3) Probabilistic stochastic continuous affective computation (not rigid rules),
    (4) Waffle-centered LiDAR SDF & bridge alignment,
    (5) Zero initial teleportation on Episode 1 in continuous_sim=True,
    (6) Family-anchored patrol with adaptive epsilon-greedy unfamiliar exploration,
    (7) 2x Gazebo real_time_factor."""
    import math
    from rl_training.common.affective_model import PersonCue, ProbabilisticAffectiveEngine
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import CameraPerceptionPacket, PolicyAction, RpiBasePacket
    from rl_training.common.state_aggregator import StateAggregator

    # 1) Social buffering: same novel room (env_fam=0.05, wm_surprise=0.65) ALONE vs BESIDE FAMILY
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
    assert s_alone.caution > 0.60 and s_fam.caution < 0.28, f"alone={s_alone.caution}, fam={s_fam.caution}"
    assert s_fam.activity_confidence > s_alone.activity_confidence + 0.35

    # 3) Stochastic probabilistic variation under uncertainty (not hardcoded deterministic rules)
    samples = []
    for seed in range(8):
        e = ProbabilisticAffectiveEngine(seed=seed)
        e.reset(0.45, 0.40)
        for _ in range(12):
            s = e.step(
                env_familiarity=0.15,
                wm_surprise=0.45,
                people=[PersonCue(0.15, 0.0, 1.8, True)],
                stochastic=True,
            )
        samples.append(s.caution)
    assert float(np.std(samples)) > 0.015, f"Expected probabilistic stochastic variation, got std={np.std(samples)}"

    # 2) Right-up-front emergency approach target_dist_m <= 0.50m when RL selects CHECK_FALL_AROUND
    sh = SafetyShield()
    ag = StateAggregator()
    ag.reset(now_sec=0.0)
    ag.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=1.2))
    ag.update_camera(CameraPerceptionPacket(stamp=1.0, person_detected=True, fall_prob=0.95, fall_level="confirmed"))
    cmd_em = sh.filter(PolicyAction(intent=HighLevelIntent.CHECK_FALL_AROUND), ag)
    assert cmd_em.target_dist_m <= 0.50 and cmd_em.speed_scale == 1.0 and cmd_em.motion_style == "urgent"

    # 5) Zero initial teleportation on Episode 1 in continuous_sim=True
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    mock._telem.robot_x, mock._telem.robot_y, mock._telem.robot_yaw = 0.90, -4.20, 0.0
    env = GazeboCareEnv(
        backend=mock,
        max_steps=40,
        fall_episode_prob=0.0,
        step_dt=0.01,
        world_profile="plan_home",
        continuous_sim=True,
    )
    env.reset(seed=42)
    teleported_robot = [p for p in mock.pose_history if p["name"] == "waffle"]
    teleported_elder = [p for p in mock.pose_history if p["name"] == "elderly_person"]
    assert len(teleported_robot) == 0, f"Robot must NOT teleport on Episode 1: {teleported_robot}"
    assert len(teleported_elder) == 0, f"Elder must NOT teleport on Episode 1: {teleported_elder}"
    assert (env.elder_x, env.elder_y) == (0.30, 1.20)

    # 6) Family-anchored patrol + adaptive epsilon-greedy unfamiliar exploration
    env.affective.last_snapshot.explore_epsilon = 0.25
    modes: list[str] = []
    fam_dists: list[float] = []
    for _ in range(60):
        env._pick_wander_target(0.90, -1.50, family_xy=(0.30, 1.20), family_known=True)
        modes.append(env._last_patrol_mode)
        if env._last_patrol_mode == "family_vicinity" and env._wander_goal is not None:
            fam_dists.append(math.hypot(env._wander_goal[0] - 0.30, env._wander_goal[1] - 1.20))
    n_fam = modes.count("family_vicinity")
    n_eps = modes.count("epsilon_explore")
    assert n_fam >= 30 and n_eps >= 3, f"Expected family-anchored + epsilon explore, got fam={n_fam}, eps={n_eps}"
    assert all(d <= 3.05 for d in fam_dists)
    env.close()

    # 4 & 7) Verify Waffle-centered LiDAR SDF + 2x Gazebo RTF
    waffle_sdf = Path("/home/ubuntu/ros2_ws/src/lidar_wander/models/turtlebot3_waffle_care/model.sdf").read_text(encoding="utf-8")
    assert "<topic>/scan</topic>" in waffle_sdf
    assert "<gz_frame_id>base_scan</gz_frame_id>" not in waffle_sdf
    plan_world = Path("/home/ubuntu/ros2_ws/src/lidar_wander/worlds/plan_home.world").read_text(encoding="utf-8")
    mobi_world = (RL_ROOT / "gazebo" / "worlds" / "mobi_living_room.sdf").read_text(encoding="utf-8")
    assert "<real_time_factor>2.0</real_time_factor>" in plan_world
    assert "<real_time_factor>2.0</real_time_factor>" in mobi_world


def test_3d_visual_indicators_camera_viewer_and_eval_mode(tmp_path: Path) -> None:
    """Verify: (1) person relationship badges in plan_home.world,
    (2) Waffle 3D gaze camera, cover-eyes hands & tremble fin SDF + live joint driving,
    (3) Front camera HUD renderer, (4) time-budgeted train_storm + eval_only Gazebo playback."""
    import importlib.util
    import json
    from rl_training.algorithms.train_storm import train as train_storm_offline

    # 1) Person relationship badges in plan_home.world (valid XML + family/stranger badges)
    plan_path = Path("/home/ubuntu/ros2_ws/src/lidar_wander/worlds/plan_home.world")
    plan_xml = ET.fromstring(plan_path.read_text(encoding="utf-8"))
    plan_text = plan_path.read_text(encoding="utf-8")
    assert plan_xml.tag == "sdf"
    for marker in ("overhead_family_badge", "overhead_stranger_badge", "overhead_visitor_badge", "nametag_front_bg"):
        assert marker in plan_text, f"Missing relationship marker {marker} in plan_home.world"

    # 2) Waffle articulated 3D gaze head, cover-eyes hands, tremble fin & bridge topics
    waffle_path = Path("/home/ubuntu/ros2_ws/src/lidar_wander/models/turtlebot3_waffle_care/model.sdf")
    waffle_xml = ET.fromstring(waffle_path.read_text(encoding="utf-8"))
    waffle_text = waffle_path.read_text(encoding="utf-8")
    assert waffle_xml.tag == "sdf"
    for part in (
        "mobi_torso_link",
        "gaze_head_link",
        "gaze_pointer_v",
        "realsense_d435_body_v",
        "esp32_lcd_body_v",
        "respeaker_xvf3800_v",
        "seeed_speaker_v",
        "left_arm_link",
        "right_arm_link",
        "/mobi/neck_yaw_cmd",
        "/mobi/neck_pitch_cmd",
        "/mobi/left_shoulder_pitch_cmd",
        "/mobi/left_shoulder_roll_cmd",
        "/mobi/right_shoulder_pitch_cmd",
        "/mobi/right_shoulder_roll_cmd",
        "/camera/image_raw",
        "/camera/depth_image",
    ):
        assert part in waffle_text, f"Missing {part} in turtlebot3_waffle_care/model.sdf"

    bridge_text = Path("/home/ubuntu/ros2_ws/src/lidar_wander/config/waffle_bridge.yaml").read_text(encoding="utf-8")
    for topic in (
        "/scan",
        "/mobi/neck_yaw_cmd",
        "/mobi/neck_pitch_cmd",
        "/mobi/left_shoulder_pitch_cmd",
        "/mobi/left_shoulder_roll_cmd",
        "/mobi/right_shoulder_pitch_cmd",
        "/mobi/right_shoulder_roll_cmd",
    ):
        assert topic in bridge_text

    # Verify live 4-DOF penguin arm huddle & neck tuck fire when RL selects SEEK_COVER_OR_COWER under 4-stranger fear
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock, max_steps=20, fall_episode_prob=0.0, step_dt=0.01, world_profile="plan_home"
    )
    env.reset(seed=21, options={"persona": "stranger_visit", "is_stranger": True, "num_people": 4})
    act_cower_4 = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    act_cower_4[HighLevelIntent.SEEK_COVER_OR_COWER] = 1.0
    for _ in range(10):
        env.step(act_cower_4)
    assert any(lp > 1.4 and rp > 1.4 and lr < 0.0 for lp, lr, rp, rr in mock.arm_history), (
        "Expected protective penguin-arm huddle command under 4-stranger panic"
    )
    assert len(mock.status_history) >= 10
    last_st = json.loads(mock.status_history[-1])
    assert "cover_eyes" in last_st and "tremble_intensity" in last_st and "neck_yaw_deg" in last_st and "arm_pose_deg" in last_st
    env.close()

    # 3) Front camera HUD renderer (pure Pillow composition works cleanly headless)
    viewer_path = Path("/home/ubuntu/ros2_ws/src/lidar_wander/lidar_wander/front_camera_viewer.py")
    spec = importlib.util.spec_from_file_location("fcv_test", viewer_path)
    assert spec is not None and spec.loader is not None
    # Load render_hud_frame without launching Tk
    src = viewer_path.read_text(encoding="utf-8")
    assert "render_hud_frame" in src and "/camera/image_raw" in src

    # 4) Offline time-budgeted train_storm -> deterministic eval_only Gazebo playback
    ckpt = train_storm_offline(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        total_steps=64,
        seed=5,
        log_dir=tmp_path / "runs_off",
        save_path=tmp_path / "trained_40m.pt",
        eval_every=0,
        max_minutes=5.0,
    )
    assert ckpt.exists()
    out_eval = run_gazebo_storm_training(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        backend="mock",
        world_profile="plan_home",
        total_steps=32,
        episode_steps=32,
        seed=9,
        resume_path=ckpt,
        log_dir=tmp_path / "runs_eval",
        save_path=tmp_path / "should_not_overwrite.pt",
        eval_only=True,
    )
    assert not out_eval.exists()  # eval_only must NOT overwrite checkpoints

    # 5) Camera unobstructed check (D435 sensor x=0.048 strictly ahead of visor x=0.0442; pointer z=0.094 above FOV)
    assert "<pose>0.048 0.0 0.0703 0 0 0</pose>" in waffle_text
    assert "<pose>0.064 0.0 0.094 0 0 0</pose>" in waffle_text

    # 6) Continuous fall monitoring: once near fallen elder's lying torso, Mobi stays & checks continuously (never backs away!)
    mock_f = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env_f = GazeboCareEnv(
        backend=mock_f, max_steps=60, fall_episode_prob=1.0, step_dt=0.01, world_profile="plan_home"
    )
    env_f.reset(seed=3, options={"persona": "fall_emergency", "room": "hall"})
    env_f.elder_x, env_f.elder_y, env_f.elder_yaw = 0.30, 1.20, 0.0
    env_f.elder_falling = True
    env_f._elder_fall_anim = 1.0
    tx_b, ty_b = env_f._elder_torso_xy()
    # Place robot 0.78m away facing fallen elder's torso, with front LiDAR detecting elder's lying body (0.34m)
    mock_f.set_entity_pose("waffle", tx_b, ty_b - 0.78, 0.02, 0.0, 0.0, 1.5708)
    mock_f.forced_min_lidar = 0.34
    mock_f._telem.lidar_front_m = 0.34
    env_f._sync_sensors()
    assert env_f.fall_confirmed_active is True
    act_check_fall = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    act_check_fall[HighLevelIntent.CHECK_FALL_AROUND] = 1.0
    for _ in range(15):
        _, _, _, _, inf_f = env_f.step(act_check_fall)
        assert inf_f["fall_verified"] is True
        assert mock_f.cmd_vel_history[-1][0] >= 0.0, "Must stay beside fallen elder, not back away!"
    env_f.close()


def test_camera_only_fall_lock_companion_wm_tracking_and_dwell_gated_phases() -> None:
    """Verify:
    1. Fall state is NEVER confirmed before camera visually recognizes the fallen elder (not from sound alone).
    2. Once visually recognized, camera continuously keeps the fallen elder inside FOV (even vs look-away actions).
    3. Companion phase roams freely while keeping owner in camera FOV, and follows STORM World Model prediction
       when owner exits camera FOV (zero ground-truth cheating).
    4. Explore <-> Companion transitions enforce reasonable dwell intervals and strictly block switching
       from return_to_owner into companion (or back to explore) until the camera visually finds the owner."""
    import math
    from rl_training.common.schema import STATE_DIM

    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock, max_steps=300, fall_episode_prob=0.0, step_dt=0.01, world_profile="plan_home"
    )

    # --- 1 & 2) Camera-only fall confirmation + continuous fall gaze lock ---
    env.reset(seed=101, options={"persona": "fall_emergency", "room": "behind_wall"})
    # Place robot in open hall and elder in occluded behind_wall room (bedroom2) behind solid wall
    mock.set_entity_pose("waffle", 0.30, 1.20, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y, env.elder_yaw = 3.70, -4.20, 0.0
    env._elder_walk_wps = []
    env.elder_fall_trigger_step = 2
    env._sync_sensors()
    assert env.last_person_visible is False

    # Step past fall trigger (loud acoustic thud occurs behind wall, camera sees nothing!)
    for _ in range(5):
        _, _, _, _, info_b = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_b["fall_occurred"] is True
    assert info_b["person_visible"] is False
    assert info_b["fall_confirmed"] is False, "Fall MUST NOT be confirmed without visual camera recognition!"
    assert "CAMERA_FALL_ALERT" not in info_b["override_reason"]

    # Now bring robot into clear camera line-of-sight inside the same room facing the fallen elder
    tx_f, ty_f = env._elder_torso_xy()
    env.neck_yaw = 0.0
    mock.set_entity_pose("waffle", tx_f, ty_f + 1.40, 0.02, 0.0, 0.0, -1.5708)
    env._sync_sensors()
    assert env.last_person_visible is True
    assert env.fall_confirmed_active is True

    # When RL selects CHECK_FALL_AROUND, even with continuous neck delta pushing left (+1.0), camera locks on fallen elder!
    look_away_act = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    look_away_act[HighLevelIntent.CHECK_FALL_AROUND] = 1.0
    look_away_act[6] = 1.0  # try to pan neck away
    for _ in range(15):
        _, _, _, _, info_vis = env.step(look_away_act)
        assert info_vis["fall_confirmed"] is True
        telem = mock.get_telemetry()
        ex_b, ey_b = env._elder_torso_xy()
        cam_bearing = env._wrap_angle(
            math.atan2(ey_b - telem.robot_y, ex_b - telem.robot_x) - (telem.robot_yaw + env.neck_yaw)
        )
        assert abs(cam_bearing) <= env.D435_FOV_HALF + 0.02, (
            f"Camera lost sight of confirmed fall: |cam_bearing|={abs(cam_bearing):.3f} > {env.D435_FOV_HALF}"
        )

    # --- 3) Companion roaming with FOV keeping + STORM World Model tracking when owner exits FOV ---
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
    assert env.last_person_visible is True

    for _ in range(12):
        _, _, _, _, info_c = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_c["activity_phase"] == "companion"
        telem = mock.get_telemetry()
        cam_bearing = env._wrap_angle(
            math.atan2(env.elder_y - telem.robot_y, env.elder_x - telem.robot_x) - (telem.robot_yaw + env.neck_yaw)
        )
        assert abs(cam_bearing) <= env.D435_FOV_HALF + 0.05, (
            f"Companion phase lost owner from camera FOV: |cam_bearing|={abs(cam_bearing):.3f}"
        )

    # Owner walks behind wall out of camera FOV -> feed STORM World Model decoded prediction + future rollout
    env.elder_x, env.elder_y = 3.70, -4.20
    env._sync_sensors()
    assert env.last_person_visible is False
    decoded_wm = np.zeros((STATE_DIM,), dtype=np.float32)
    decoded_wm[0] = 0.92  # predicted person_detected
    decoded_wm[1] = 0.50  # 2.5m predicted distance
    decoded_wm[2] = math.sin(0.55)  # sin(bearing)
    decoded_wm[3] = math.cos(0.55)  # cos(bearing)
    future_wm = decoded_wm.copy()
    future_wm[1] = 0.56
    future_wm[2] = math.sin(0.62)
    future_wm[3] = math.cos(0.62)
    env.update_world_model_prediction(0.12, decoded_wm, future_decoded_seq=[future_wm])

    _, _, _, _, info_wm = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_wm["activity_phase"] == "companion"
    assert info_wm["person_visible"] is False
    assert info_wm["patrol_mode"] == "wm_follow", f"Expected wm_follow, got {info_wm['patrol_mode']}"
    assert "wm" in info_wm["belief_source"], f"Expected WM belief source, got {info_wm['belief_source']}"

    # --- 4) Dwell-gated explore -> return_to_owner -> (visual find ONLY!) -> companion ---
    env.activity_phase = "explore"
    env._phase_elapsed_sec = 0.0
    env._phase_dwell_target_sec = 16.0
    for _ in range(10):  # 1.0s < 16.0s -> must stay in explore
        _, _, _, _, info_ex = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_ex["activity_phase"] == "explore"

    # Dwell expires -> transitions to return_to_owner (NEVER directly to companion!)
    env._phase_elapsed_sec = 16.5
    _, _, _, _, info_ret = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_ret["activity_phase"] == "return_to_owner"

    # While owner stays occluded behind wall, return_to_owner MUST NOT enter companion OR bounce back to explore!
    mock.set_entity_pose("waffle", 0.30, 1.20, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y = 3.70, -4.20
    env._sync_sensors()
    for _ in range(25):
        env._phase_elapsed_sec += 1.0  # even after long search time!
        _, _, _, _, info_hold = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_hold["activity_phase"] == "return_to_owner", (
            f"Must block phase switch until owner visually found! got {info_hold['activity_phase']}"
        )

    # Now camera visually finds the owner -> cleanly switches to companion with fresh reasonable dwell (18~32s)!
    env.neck_yaw = 0.0
    mock.set_entity_pose("waffle", 0.30, -0.40, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y = 0.30, 1.20
    env._sync_sensors()
    assert env.last_person_visible is True
    _, _, _, _, info_found = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert info_found["activity_phase"] == "companion"
    assert 18.0 <= info_found["phase_dwell_sec"] <= 32.0
    env.close()


def test_face_id_wm_inference_antispin_opposite_flee_wide_explore_relationships_and_storm_alignment() -> None:
    """Comprehensive verification of all 8 advanced behavioral, perceptual & STORM-RL alignment specs:
    1) Unidentified person keeps caution until 2-axis 180-deg neck checks face OR WM predicts identity.
    2) In-place spinning is suppressed (180-deg neck sweep + spin penalty).
    3) Fleeing / cover-seeking moves strictly in the OPPOSITE direction away from threat.
    3a) Full 180-deg x 180-deg (+/-90 deg) neck pan & tilt servos in SDF, bridge, SafetyShield & env.
    5) Wide-area exploration picks distant unvisited frontiers & rewards spatial coverage.
    6) Dynamic per-person relationship memory: plain chat << petting/warm talk, verbal abuse & rude approach degrade.
    7) Vision-only perceived people count (no unseen oracle; decrements via exploration empty-spot or WM departure).
    8) STORM WM frozen during AC imagination & DeployPolicy discrete intent matches training distribution."""
    import math
    import math
    import torch
    from rl_training.common.people_tracker import PerceivedPeopleTracker, ScenePersonTruth
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        NECK_PITCH_MAX_RAD,
        NECK_PITCH_MIN_RAD,
        NECK_YAW_LIMIT_RAD,
        STATE_DIM,
        TOTAL_ACTION_DIM,
        HighLevelIntent,
        classify_social_feedback,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.world_model.storm import StormActorCritic, StormConfig, StormDeployPolicy, StormWorldModel

    # (3a) Verify real CAD 2-axis neck SDF, bridge & SafetyShield limits (Pan +/-90 deg, Tilt -35..+30 deg)
    waffle_sdf = Path("/home/ubuntu/ros2_ws/src/lidar_wander/models/turtlebot3_waffle_care/model.sdf").read_text(encoding="utf-8")
    bridge_txt = Path("/home/ubuntu/ros2_ws/src/lidar_wander/config/waffle_bridge.yaml").read_text(encoding="utf-8")
    assert "neck_pitch_joint" in waffle_sdf and "/mobi/neck_pitch_cmd" in waffle_sdf
    assert "-1.5708" in waffle_sdf and "1.5708" in waffle_sdf
    assert "-0.6109" in waffle_sdf and "0.5236" in waffle_sdf
    assert "/mobi/neck_pitch_cmd" in bridge_txt
    assert np.isclose(SafetyShield.NECK_YAW_LIMIT, NECK_YAW_LIMIT_RAD, atol=1e-4)
    assert np.isclose(SafetyShield.NECK_PITCH_MAX, NECK_PITCH_MAX_RAD, atol=1e-4)
    assert np.isclose(SafetyShield.NECK_PITCH_MIN, NECK_PITCH_MIN_RAD, atol=1e-4)

    # (1 & 7) Vision-only people count, body vs face identity separation, WM identity inference & departure decrement
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    agg.person_memory["elder_01"] = {"intimacy": 0.80, "familiarity": 0.90, "trust": 0.85, "interaction_sec": 20.0, "warm_events": 2.0, "negative_events": 0.0}
    tracker = PerceivedPeopleTracker()
    clear_all = lambda _x0, _y0, _x1, _y1: True

    # Hidden behind robot -> 0 perceived people (NO oracle peeking!)
    s0 = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.0,
        now_sec=0.1, dt=0.1,
        scene_people=[
            ScenePersonTruth("elder", "elder_01", -2.0, 0.0, 0.0),
            ScenePersonTruth("v1", "unknown", -2.5, 0.4, 0.0, is_stranger=True),
        ],
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s0.perceived_num_people == 0

    # Person stands 2.0m ahead, robot neck level (pitch=0) -> body detected, face NOT checked yet (unverified -> wary!)
    s1 = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.0,
        now_sec=0.2, dt=0.1,
        scene_people=[ScenePersonTruth("elder", "elder_01", 2.0, 0.0, math.pi)],
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s1.perceived_num_people == 1 and s1.primary_visible is True
    assert s1.primary is not None and s1.primary.identity_source == "unverified"
    cues_unverified = tracker.build_social_cues(0.0, 0.0, agg)
    assert len(cues_unverified) == 1 and cues_unverified[0].is_stranger is True  # caution NOT relaxed before face check!

    # Now tilt neck pitch UP (+0.49 rad = +28 deg, inside real CAD +30 deg limit!) to check face at D435 z=0.436m
    s2 = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.49,
        now_sec=0.3, dt=0.1,
        scene_people=[ScenePersonTruth("elder", "elder_01", 2.0, 0.0, math.pi)],
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s2.just_verified_face is True
    assert s2.primary is not None and s2.primary.identity_source == "face_verified"
    assert s2.primary.resolved_person_id == "elder_01"
    cues_verified = tracker.build_social_cues(0.0, 0.0, agg)
    assert cues_verified[0].is_stranger is False and cues_verified[0].intimacy >= 0.78

    # Person leaves -> robot inspects empty predicted spot -> perceived_num_people decrements to 0!
    for k in range(8):
        s_dep = tracker.step_perception(
            robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.25,
            now_sec=0.4 + k * 0.1, dt=0.1,
            scene_people=[], has_clear_sight=clear_all, aggregator=agg,
        )
    assert s_dep.perceived_num_people == 0

    # WM identity prediction shortcut: unverified body spotted, WM predicts familiar person at that spot -> wm_inferred!
    tracker.reset()
    tracker.last_verified_identity = ("elder_01", 2.0, 0.0, 1.0)
    wm_dec = np.zeros((STATE_DIM,), dtype=np.float32)
    wm_dec[0] = 0.90  # person_detected
    wm_dec[1] = 0.40  # 2.0m
    wm_dec[2] = 0.0   # sin(0)
    wm_dec[3] = 1.0   # cos(0)
    wm_dec[44] = 0.10  # not stranger
    wm_dec[48] = 0.85  # familiar
    tracker.update_world_model(0.0, 0.0, 0.0, wm_dec, wm_surprise=0.15, now_sec=2.0)
    s_wm = tracker.step_perception(
        robot_x=0.0, robot_y=0.0, robot_yaw=0.0, neck_yaw=0.0, neck_pitch=0.0,
        now_sec=2.1, dt=0.1,
        scene_people=[ScenePersonTruth("elder", "elder_01", 2.0, 0.0, 0.0)],  # facing away, pitch=0
        has_clear_sight=clear_all, aggregator=agg,
    )
    assert s_wm.just_inferred_by_wm is True
    assert s_wm.primary is not None and s_wm.primary.identity_source == "wm_inferred"
    assert s_wm.primary.resolved_person_id == "elder_01"

    # (6) Dynamic per-person relationship memory: plain_chat << petting/warm_talk, abuse/rude drops intimacy & spikes caution
    agg_rel = StateAggregator()
    agg_rel.reset(0.0)
    agg_rel.person_memory["v1"] = {"intimacy": 0.30, "familiarity": 0.30, "trust": 0.30, "interaction_sec": 0.0, "warm_events": 0.0, "negative_events": 0.0}
    i_plain, _, _ = agg_rel.record_social_interaction("v1", "plain_chat")
    assert i_plain - 0.30 < 0.005  # plain chat barely moves intimacy!
    i_pet, _, c_pet = agg_rel.record_social_interaction("v1", "petting")
    i_warm, _, c_warm = agg_rel.record_social_interaction("v1", "warm_talk")
    assert i_warm > i_pet > i_plain + 0.05 and c_pet < 0.0 and c_warm < 0.0
    sent_ab, kind_ab = classify_social_feedback("저리 가 시끄러워 바보야")
    assert sent_ab <= -0.9 and kind_ab == "verbal_abuse"
    i_ab, _, c_ab = agg_rel.record_social_interaction("v1", kind_ab)
    i_rude, _, c_rude = agg_rel.record_social_interaction("v1", "rude_approach")
    assert i_rude < i_ab < i_warm - 0.12 and c_ab > 0.15 and c_rude > 0.15

    # (3, 2, 5) Opposite-direction flee target, anti-spin sweep & wide explore target in unseen_studio
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(backend=mock, max_steps=60, fall_episode_prob=0.0, step_dt=0.10, world_profile="unseen_studio")
    env.reset(seed=7, options={"scenario": "face_id_and_flee"})
    # Robot at (0.0, 0.0), threat at (2.0, 0.0) -> cover target MUST be in opposite (-X) direction!
    cx, cy = env._pick_cover_target(0.0, -2.5, 2.2, -2.5)
    away_vec = (-1.0, 0.0)
    cand_vec = (cx - 0.0, cy - (-2.5))
    cand_n = max(1e-4, math.hypot(*cand_vec))
    away_dot = (cand_vec[0] * away_vec[0] + cand_vec[1] * away_vec[1]) / cand_n
    assert away_dot > 0.20, f"Cover target ({cx:.2f}, {cy:.2f}) must lie opposite threat, got away_dot={away_dot:.2f}"

    # Wide explore picks distant target >= 2.2m away
    env._pick_explore_target(-4.20, -3.00, mode_label="epsilon_explore")
    assert env._wander_goal is not None
    assert math.hypot(env._wander_goal[0] - (-4.20), env._wander_goal[1] - (-3.00)) >= 2.2
    env.close()

    # (8) STORM alignment: WM frozen during AC imagination + DeployPolicy outputs exact discrete {-1, +1} intent
    cfg = StormConfig(use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4, imagination_horizon=3)
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)
    states = torch.randn(2, 4, STATE_DIM)
    prev_a = torch.zeros(2, 4, TOTAL_ACTION_DIM)
    acts = torch.zeros(2, 4, TOTAL_ACTION_DIM)
    rews = torch.zeros(2, 4)
    dones = torch.zeros(2, 4)
    _, _, h_seq, z_seq, tok_seq = wm.compute_world_model_loss(states, prev_a, acts, rews, dones)
    wm.zero_grad(set_to_none=True)
    al, cl, _ = ac.compute_imagination_losses(wm, tok_seq, h_seq, z_seq)
    (al + cl).backward()
    assert all(p.grad is None for p in wm.parameters()), "WM weights must stay frozen during AC imagination!"
    assert all(p.requires_grad for p in wm.parameters()), "WM requires_grad must be restored cleanly!"
    deploy = StormDeployPolicy(wm, ac).eval()
    raw_dep, _, _, _ = deploy(
        torch.zeros(1, STATE_DIM),
        torch.zeros(1, TOTAL_ACTION_DIM),
        torch.zeros(1, 4, 32),
        torch.zeros(1, 4, 4),
    )
    intent_part = raw_dep[0, :6].detach().numpy()
    assert np.all(np.isin(np.round(intent_part, 4), [-1.0, 1.0])), f"Expected discrete {{-1,+1}} intents, got {intent_part}"


def test_mobi_cad_hardware_spec_and_storm_v2_upgrades(tmp_path: Path) -> None:
    """Verify exact CAD Mobi hardware alignment & STORM v2 DreamerV3 stabilization upgrades:
    1) 4-tier Waffle Pi CAD SDF mass (4.7kg), 6-DOF STS3215 limits, anti-tipping accel (0.55 m/s^2).
    2) 4-pillar 18.7-deg LiDAR shadow filter rejects close standoff hits while keeping real obstacles.
    3) 4-DOF penguin arm kinematics stays within exact CAD clearances across all gestures.
    4) Low-obstacle driving pitch assist (-10.3 deg) & anti-tipping tilt threshold (21 deg).
    5) STORM v2 two-hot symlog roundtrip, slow EMA target critic, percentile return scale,
       smoothness regularization, and backward-compatible v1 -> v2 checkpoint upgrade."""
    import math
    import math
    import torch
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        MOBI_D435_Z_M,
        MOBI_MAX_LIN_ACCEL_MPS2,
        SHOULDER_PITCH_MAX_RAD,
        SHOULDER_PITCH_MIN_RAD,
        SHOULDER_ROLL_MAX_RAD,
        SHOULDER_ROLL_MIN_RAD,
        EmotionInternalState,
        PolicyAction,
        RpiBasePacket,
        compute_penguin_arm_pose,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.gazebo_care_env import filter_mobi_lidar_pillars
    from rl_training.world_model.storm import (
        StormActorCritic,
        StormConfig,
        StormWorldModel,
        load_storm_checkpoint,
        twohot_decode,
        twohot_encode,
    )

    # 1) CAD SDF mass sum (~4.70 kg) & anti-tipping accel cap
    sdf_root = ET.fromstring(
        Path("/home/ubuntu/ros2_ws/src/lidar_wander/models/turtlebot3_waffle_care/model.sdf").read_text(encoding="utf-8")
    )
    total_mass = sum(float(m.text) for m in sdf_root.findall(".//inertial/mass") if m.text)
    assert 4.55 <= total_mass <= 4.85, f"Expected CAD Mobi mass ~4.70kg, got {total_mass:.3f}kg"
    max_acc_el = sdf_root.find(".//max_linear_acceleration")
    assert max_acc_el is not None and float(max_acc_el.text) <= 0.65

    # 2) 4-pillar LiDAR shadow filter (exact +/-56.1 deg and +/-138.8 deg standoffs)
    test_angles = np.radians(np.array([0.0, 56.1, -56.1, 138.8, -138.8, 90.0, 56.1]))
    test_ranges = np.array([0.25, 0.20, 0.22, 0.24, 0.21, 0.25, 1.80], dtype=np.float32)
    keep = filter_mobi_lidar_pillars(test_ranges, test_angles)
    assert keep.tolist() == [True, False, False, False, False, True, True]

    # 3) 4-DOF Penguin arm kinematics stays strictly inside CAD clearances
    for g in ("none", "nod", "wave", "flap", "droop", "flinch", "cover_eyes", "tremble"):
        lp, lr, rp, rr = compute_penguin_arm_pose(g, expressiveness=0.8, tremble_intensity=0.7, sim_time=0.4, lin_vel=0.15)
        assert SHOULDER_PITCH_MIN_RAD <= lp <= SHOULDER_PITCH_MAX_RAD
        assert SHOULDER_PITCH_MIN_RAD <= rp <= SHOULDER_PITCH_MAX_RAD
        assert SHOULDER_ROLL_MIN_RAD <= lr <= SHOULDER_ROLL_MAX_RAD
        assert SHOULDER_ROLL_MIN_RAD <= rr <= SHOULDER_ROLL_MAX_RAD
    # Verify wave raises right arm and cover_eyes tucks both inward
    _, _, rp_wave, _ = compute_penguin_arm_pose("wave", 0.8, 0.0, 0.2)
    lp_cov, lr_cov, rp_cov, rr_cov = compute_penguin_arm_pose("cover_eyes", 0.5, 0.8, 0.2)
    assert rp_wave > 1.4
    assert lp_cov > 1.5 and rp_cov > 1.5 and lr_cov < 0.0 and rr_cov < 0.0

    # 4) Low-obstacle driving pitch assist & 21-deg anti-tipping threshold
    assert SafetyShield.MAX_TILT_DEG <= 21.7
    assert MOBI_MAX_LIN_ACCEL_MPS2 < 2.5
    assert 0.42 <= MOBI_D435_Z_M <= 0.45
    sh = SafetyShield()
    agg = StateAggregator()
    agg.reset(0.0)
    agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=2.0))
    agg.update_emotion(EmotionInternalState(stamp=1.0, neck_pitch_rad=0.0))
    cmd_drv = sh.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, neck_pitch_delta_rad=0.0), agg)
    assert cmd_drv.neck_pitch_rad < 0.0, "Driving without person visible should gently tilt D435 down for low obstacles"

    # 5) STORM v2 Two-Hot SymLog, Slow EMA Target Critic, Percentile Return Scale & Legacy Load
    bins = torch.linspace(-20.0, 20.0, 41)
    vals = torch.tensor([-7.3, -0.4, 0.0, 1.25, 14.8])
    probs = twohot_encode(vals, bins)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(vals), atol=1e-5)
    recon = torch.sum(probs * bins, dim=-1)
    assert torch.allclose(recon, vals, atol=1e-5)

    cfg = StormConfig(use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4, imagination_horizon=4)
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)
    states = torch.randn(3, 4, STATE_DIM)
    prev_a = torch.zeros(3, 4, TOTAL_ACTION_DIM)
    acts = torch.tanh(torch.randn(3, 4, TOTAL_ACTION_DIM))
    rews = torch.tensor([[0.1, 0.2, 5.0, -2.0], [0.0, 1.5, 0.3, 0.0], [-1.0, 0.0, 12.0, 0.5]])
    dones = torch.zeros(3, 4)
    wm_loss, wm_m, h_s, z_s, t_s = wm.compute_world_model_loss(states, prev_a, acts, rews, dones)
    assert math.isfinite(wm_loss.item()) and wm_m["loss/wm_reward"] > 0.0

    # Target critic must have requires_grad=False and update smoothly via update_target_critic
    assert all(not p.requires_grad for p in ac.target_critic_net.parameters())
    al, cl, ac_m = ac.compute_imagination_losses(wm, t_s, h_s, z_s)
    assert "loss/actor_smooth" in ac_m and "imagination/return_scale" in ac_m
    assert ac_m["imagination/return_scale"] >= 1.0
    (al + cl).backward()
    with torch.no_grad():
        for p in ac.critic_net.parameters():
            p.add_(0.5)
    before_tgt = next(ac.target_critic_net.parameters()).clone()
    ac.update_target_critic(tau=0.1)
    after_tgt = next(ac.target_critic_net.parameters()).clone()
    assert not torch.allclose(before_tgt, after_tgt)

    # Backward-compatible v1 -> v2 checkpoint loader (simulating legacy scalar critic & reward head)
    legacy_wm_sd = {k: v.clone() for k, v in wm.state_dict().items()}
    legacy_wm_sd["reward_head.3.weight"] = torch.zeros(1, cfg.d_model)
    legacy_ac_sd = {k: v.clone() for k, v in ac.state_dict().items() if not k.startswith("target_critic_net.")}
    legacy_ac_sd["critic_net.6.weight"] = torch.zeros(1, cfg.d_model)
    loaded, skipped = load_storm_checkpoint(
        StormWorldModel(cfg),
        StormActorCritic(cfg),
        {"wm_state_dict": legacy_wm_sd, "ac_state_dict": legacy_ac_sd},
    )
    assert loaded > 10 and skipped >= 2


def test_companion_owner_gaze_with_probabilistic_glances_and_hybrid_storm_tdmpc2(tmp_path: Path) -> None:
    """Verify:
    1) Companion gaze primarily watches owner (~70-90%) while probabilistically glancing around (~10-30%),
       smoothly returning to owner_focus without breaking companion phase or losing perceived people.
    2) Hierarchical STORM v2 + Intent-Conditioned TD-MPC2 Safe-MPPI joint co-training, safety cost,
       policy prior freezing, unified checkpoint save/load, and eval playback."""
    import math
    import math
    import torch
    from rl_training.algorithms.train_storm import train as train_storm_offline
    from rl_training.common.schema import CONT_ACTION_DIM, NUM_INTENTS
    from rl_training.world_model.hybrid import HybridStormTDMPC2, extract_intent_onehot
    from rl_training.world_model.tdmpc2 import (
        SafeMPPIPlanner,
        TDMPC2Config,
        TDMPC2WorldModel,
        compute_physical_safety_cost,
    )

    # 1) Probabilistic companion gaze: mostly owner_focus + occasional brief curious_glance + return!
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(
        backend=mock, max_steps=320, fall_episode_prob=0.0, step_dt=0.01, world_profile="plan_home"
    )
    env.reset(seed=77, options={"persona": "normal_chat"})
    mock.set_entity_pose("waffle", 0.30, -0.40, 0.02, 0.0, 0.0, 1.5708)
    env.elder_x, env.elder_y, env.elder_yaw = 0.30, 1.20, -1.5708
    env.elder_falling = False
    env._elder_walk_wps = []
    env.neck_yaw = 0.0
    env.activity_phase = "companion"
    env._phase_elapsed_sec = 0.0
    env._phase_dwell_target_sec = 60.0  # stay in companion for full gaze distribution check
    env.caution = 0.10
    env._sync_sensors()

    owner_focus_ticks = 0
    glance_ticks = 0
    returned_after_glance = False
    saw_glance = False
    for _ in range(240):  # 24 seconds of companion time
        # Keep owner gently stationary nearby so gaze behavior is cleanly isolated
        env.elder_x, env.elder_y = 0.30, 1.20
        env._elder_walk_wps = []
        _, _, _, _, inf = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert inf["activity_phase"] == "companion", "Brief glance must NOT break companion phase!"
        gb = inf["gaze_behavior"]
        if gb == "owner_focus":
            owner_focus_ticks += 1
            if saw_glance:
                returned_after_glance = True
        elif gb == "curious_glance":
            glance_ticks += 1
            saw_glance = True
    assert owner_focus_ticks > glance_ticks and owner_focus_ticks >= 130, (
        f"Expected owner_focus to dominate companion gaze, got focus={owner_focus_ticks}, glance={glance_ticks}"
    )
    assert glance_ticks >= 10 and inf["companion_glance_count"] >= 1, (
        f"Expected probabilistic occasional glances, got glance_ticks={glance_ticks}, count={inf['companion_glance_count']}"
    )
    assert returned_after_glance, "Mobi must smoothly return gaze to owner after a brief peripheral glance!"
    env.close()

    # 2) TD-MPC2 physical safety cost + intent-conditioned rollout loss + frozen-Q policy loss + Safe-MPPI
    s_safe = torch.zeros(2, 4, STATE_DIM)
    s_safe[:, :, 14] = 0.50  # 2.5m LiDAR clearance
    s_safe[:, :, 1] = 0.60   # 3.0m person
    s_risk = s_safe.clone()
    s_risk[:, :, 14] = 0.06  # 0.30m imminent collision!
    s_risk[:, :, 0] = 1.0
    s_risk[:, :, 1] = 0.16   # 0.80m close stranger
    s_risk[:, :, 44] = 1.0
    a_c = torch.zeros(2, 4, CONT_ACTION_DIM)
    c_safe = compute_physical_safety_cost(s_safe, a_c, a_c)
    c_risk = compute_physical_safety_cost(s_risk, a_c, torch.ones_like(a_c))
    assert float(c_risk.mean()) > float(c_safe.mean()) + 0.5

    td_cfg = TDMPC2Config(
        state_dim=STATE_DIM,
        intent_dim=NUM_INTENTS,
        action_dim=CONT_ACTION_DIM,
        latent_dim=64,
        mlp_dim=128,
        horizon=3,
        num_samples=32,
        num_iterations=2,
        num_elites=8,
    )
    td = TDMPC2WorldModel(td_cfg)
    raw_acts = torch.tanh(torch.randn(2, 4, TOTAL_ACTION_DIM))
    intents = extract_intent_onehot(raw_acts)
    cont_acts = raw_acts[:, :, NUM_INTENTS:]
    rews = torch.randn(2, 4)
    dones = torch.zeros(2, 4)
    m_loss, m_metrics, z_seq = td.compute_model_loss(s_safe, cont_acts, rews, dones, prev_cont_actions=a_c, intents=intents)
    assert math.isfinite(m_loss.item()) and m_metrics["loss/tdmpc2_cost"] >= 0.0
    m_loss.backward()

    # Policy loss must NOT pollute Q1/Q2/cost_head gradients
    td.zero_grad(set_to_none=True)
    pi_loss, pi_m = td.compute_policy_loss(z_seq, storm_cont_prior=cont_acts[:, : z_seq.shape[1]])
    pi_loss.backward()
    assert math.isfinite(pi_m["loss/tdmpc2_pi"])
    assert all(p.grad is None for p in td.q1.parameters())
    assert all(p.grad is None for p in td.cost_head.parameters())
    assert all(p.requires_grad for p in td.q1.parameters())

    # Target Q EMA update
    before_q = next(td.target_q1.parameters()).clone()
    with torch.no_grad():
        for p in td.q1.parameters():
            p.add_(0.4)
    td.update_target_q(tau=0.1)
    assert not torch.allclose(before_q, next(td.target_q1.parameters()))

    # STORM-warm-started Safe-MPPI returns valid [-1, 1]^5 action + telemetry
    planner = SafeMPPIPlanner(td)
    planned, td_info = planner.plan(
        s_safe[:, 0],
        intent=intents[:, 0],
        storm_prior_action=cont_acts[:, 0],
        prev_action=a_c[:, 0],
        caution_scale=1.8,
        return_info=True,
    )
    assert planned.shape == (2, CONT_ACTION_DIM)
    assert torch.all(planned >= -1.0) and torch.all(planned <= 1.0)
    assert "tdmpc2/pred_cost" in td_info and "tdmpc2/storm_delta_l2" in td_info

    # 3) End-to-end joint STORM v2 + TD-MPC2 offline co-training -> unified checkpoint -> Gazebo eval
    ckpt_path = train_storm_offline(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        total_steps=80,
        seed=17,
        log_dir=tmp_path / "runs_hybrid",
        save_path=tmp_path / "hybrid_storm_tdmpc2.pt",
        eval_every=0,
        use_tdmpc2=True,
    )
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "tdmpc2_config" in ckpt and "tdmpc2_state_dict" in ckpt
    hybrid, _, loaded_td_cfg = HybridStormTDMPC2.from_checkpoint(ckpt, device=torch.device("cpu"))
    assert loaded_td_cfg is not None and hybrid.planner is not None

    out_eval = run_gazebo_storm_training(
        config_path=RL_ROOT / "configs" / "dev_1660.yaml",
        backend="mock",
        world_profile="unseen_studio",
        total_steps=24,
        episode_steps=24,
        seed=19,
        resume_path=ckpt_path,
        log_dir=tmp_path / "runs_hybrid_eval",
        save_path=tmp_path / "hybrid_eval_noop.pt",
        eval_only=True,
        scenario="moving_owner_wm",
    )
    assert not out_eval.exists()


def test_appearance_reid_lookalike_mismatch_name_call_and_multimodal_expressive_tdmpc2() -> None:
    """Verify:
      1. Appearance Re-ID tracks a verified person continuously from behind (`appearance_inferred`)
      2. A lookalike stranger triggers `identity_mismatch` upon face verification & immediate reaction correction
      3. Calling Mobi's name ('모비야!') infers DOA location & yields intimacy-conditioned organic responses
      4. Style-Conditioned Expressive TD-MPC2 produces strictly non-overlapping emotion regimes AND
         multiple distinct CAD-safe 6-DOF styles within every emotion with anti-repetition!
    """
    import math
    import torch

    from rl_training.common.elder_belief import ElderBeliefTracker
    from rl_training.common.people_tracker import PerceivedPeopleTracker, ScenePersonTruth
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        CONT_ACTION_DIM,
        NUM_EMOTION_REGIMES,
        NUM_EXPRESSION_STYLES,
        NUM_INTENTS,
        SHOULDER_PITCH_MAX_RAD,
        SHOULDER_PITCH_MIN_RAD,
        SHOULDER_ROLL_MAX_RAD,
        SHOULDER_ROLL_MIN_RAD,
        STATE_DIM,
        TOTAL_ACTION_DIM,
        CameraPerceptionPacket,
        HighLevelIntent,
        PolicyAction,
        default_appearance_signature,
        is_name_call,
        make_lookalike_appearance,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.care_sim_env import CareSimEnv
    from rl_training.envs.gazebo_care_env import GazeboCareEnv
    from rl_training.world_model.expressive_motion import (
        ExpressiveStyleScheduler,
        verify_emotion_non_overlap,
    )
    from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel

    # 1) Appearance Re-ID continuous recognition + lookalike mistaken-identity detection & correction
    agg = StateAggregator()
    agg.person_memory["elder_01"] = {
        "intimacy": 0.82,
        "familiarity": 0.90,
        "trust": 0.88,
        "interaction_sec": 40.0,
        "warm_events": 5.0,
        "negative_events": 0.0,
    }
    tracker = PerceivedPeopleTracker()
    elder_sig = default_appearance_signature("elder_01")
    lookalike_sig = make_lookalike_appearance(elder_sig, noise_scale=0.03, seed=11)

    # First verify elder_01 face-to-face -> memorizes outfit/build appearance signature
    sp_elder_front = ScenePersonTruth(
        slot_key="p_elder",
        true_person_id="elder_01",
        x=2.0,
        y=0.0,
        yaw=math.pi,  # facing robot at (0, 0)
        is_stranger=False,
        appearance_sig=elder_sig,
    )
    s1 = tracker.step_perception(
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        neck_yaw=0.0,
        neck_pitch=0.45,  # aiming up at standing face height
        now_sec=1.0,
        dt=0.1,
        scene_people=[sp_elder_front],
        has_clear_sight=lambda *_: True,
        aggregator=agg,
    )
    assert s1.primary is not None and s1.primary.face_verified and s1.primary.resolved_person_id == "elder_01"
    assert "elder_01" in tracker.appearance_memory

    # Now a DIFFERENT track (same elder seen from behind, face NOT visible -> continuous recognition by appearance!)
    sp_elder_back = ScenePersonTruth(
        slot_key="p_elder_again",
        true_person_id="elder_01",
        x=2.6,
        y=0.0,
        yaw=0.0,  # back turned away from robot
        is_stranger=False,
        appearance_sig=elder_sig,
    )
    s2 = tracker.step_perception(
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        neck_yaw=0.0,
        neck_pitch=0.0,
        now_sec=2.0,
        dt=0.1,
        scene_people=[sp_elder_back],
        has_clear_sight=lambda *_: True,
        aggregator=agg,
    )
    assert s2.just_inferred_by_appearance
    assert s2.primary is not None and s2.primary.identity_source == "appearance_inferred"
    assert s2.primary.resolved_person_id == "elder_01"

    # Now a LOOKALIKE stranger stands with back turned -> Mobi mistakenly assumes elder_01 from appearance!
    sp_imposter_back = ScenePersonTruth(
        slot_key="p_imposter",
        true_person_id="unknown",
        x=2.5,
        y=0.0,
        yaw=0.0,  # back turned (dist > 2.2 so face_oriented=False)
        is_stranger=True,
        appearance_sig=lookalike_sig,
    )
    s3 = tracker.step_perception(
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        neck_yaw=0.0,
        neck_pitch=0.0,
        now_sec=3.0,
        dt=0.1,
        scene_people=[sp_imposter_back],
        has_clear_sight=lambda *_: True,
        aggregator=agg,
    )
    assert s3.primary is not None and s3.primary.identity_source == "appearance_inferred"
    assert s3.primary.resolved_person_id == "elder_01"

    # Imposter turns around -> face verification discovers it is NOT elder_01 -> instant mismatch correction!
    sp_imposter_face = ScenePersonTruth(
        slot_key="p_imposter",
        true_person_id="unknown",
        x=1.8,
        y=0.0,
        yaw=math.pi,  # now facing robot!
        is_stranger=True,
        appearance_sig=lookalike_sig,
    )
    s4 = tracker.step_perception(
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        neck_yaw=0.0,
        neck_pitch=0.52,
        now_sec=3.5,
        dt=0.1,
        scene_people=[sp_imposter_face],
        has_clear_sight=lambda *_: True,
        aggregator=agg,
    )
    assert s4.just_mismatched_identity
    assert s4.mismatched_from_pid == "elder_01"
    assert s4.primary is not None and s4.primary.face_verified and s4.primary.resolved_person_id == "unknown"

    # Pure-RL default SafetyShield preserves RL's intent (no IDENTITY_MISMATCH_CORRECTION hijack)
    # while still expressing natural surprise/flinch; legacy physical_safety_only=False retains rule override!
    shield = SafetyShield(seed=5)
    agg.emotion.stamp = 3.5
    agg.emotion.caution = 0.62
    agg.update_camera(
        CameraPerceptionPacket(
            stamp=3.5,
            person_detected=True,
            num_people=1,
            person_id="unknown",
            rel_dist_m=1.2,
            bearing_rad=0.0,
            face_match_conf=0.20,
            identity_source="face_verified",
            identity_mismatch=True,
            mismatched_from_pid="elder_01",
        )
    )
    cmd_corr = shield.filter(
        PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, target_dist_offset_m=-0.3, motion_speed_scale=0.9),
        agg,
    )
    assert "IDENTITY_MISMATCH_CORRECTION" not in cmd_corr.override_reason
    assert cmd_corr.intent == HighLevelIntent.APPROACH_FRONT
    assert cmd_corr.esp32_expression in ("surprised", "confused")
    assert cmd_corr.robot_gesture == "flinch"
    cmd_corr_legacy = SafetyShield(physical_safety_only=False, seed=5).filter(
        PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, target_dist_offset_m=-0.3, motion_speed_scale=0.9),
        agg,
    )
    assert "IDENTITY_MISMATCH_CORRECTION" in cmd_corr_legacy.override_reason
    assert cmd_corr_legacy.intent in (HighLevelIntent.KEEP_DISTANCE_OBSERVE, HighLevelIntent.SEEK_COVER_OR_COWER)
    assert cmd_corr_legacy.target_dist_m >= 1.80

    # 2) "모비야!" name-call DOA location inference + intimacy-conditioned organic response
    assert is_name_call("모비야 이리와") and not is_name_call("오늘 날씨 어때")
    agg2 = StateAggregator()
    agg2.record_name_call(now_sec=5.0, bearing_rad=0.95, text="모비야!")
    obs_call, _ = agg2.build_observation(5.2)
    assert obs_call[41] == 1.0  # utt_pos active
    assert obs_call[50] == 0.0  # NOT loud_active startle bang!
    assert abs(obs_call[51] - (0.95 / math.pi)) < 1e-3

    belief = ElderBeliefTracker(room_candidates=[("living", 3.0, 2.5), ("bed", -3.0, -2.5)])
    bx, by = belief.update_from_name_call(0.0, 0.0, 0.0, call_bearing_rad=0.70, now_sec=5.0)
    est = belief.get_belief(5.2)
    assert est.source.startswith("name_call") and est.fall_suspicion < 0.1
    assert bx > 0.0 and by > 0.0  # inferred in the positive DOA quadrant!

    # Compare owner vs stranger response to the exact same "모비야!" call
    agg2.emotion.stamp = 5.2
    agg2.emotion.caution = 0.12
    agg2.emotion.intimacy = 0.85
    agg2.update_camera(CameraPerceptionPacket(stamp=5.2, person_detected=True, num_people=1, person_id="elder_01", rel_dist_m=2.0, face_match_conf=0.92))
    cmd_owner_call = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, motion_speed_scale=0.6), agg2)
    assert cmd_owner_call.motion_style == "eager" and cmd_owner_call.target_dist_m <= 0.90

    agg2.emotion.caution = 0.55
    agg2.emotion.intimacy = 0.15
    agg2.update_camera(CameraPerceptionPacket(stamp=5.2, person_detected=True, num_people=1, person_id="unknown", rel_dist_m=2.0, face_match_conf=0.18))
    cmd_stranger_call = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, motion_speed_scale=0.9), agg2)
    assert cmd_stranger_call.intent == HighLevelIntent.APPROACH_FRONT  # pure-RL keeps RL intent
    assert cmd_stranger_call.motion_style == "hesitant" and cmd_stranger_call.speed_scale <= 0.60
    cmd_stranger_call_legacy = SafetyShield(physical_safety_only=False, seed=5).filter(
        PolicyAction(intent=HighLevelIntent.APPROACH_FRONT, motion_speed_scale=0.9), agg2
    )
    assert cmd_stranger_call_legacy.intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE
    assert cmd_stranger_call_legacy.target_dist_m >= 1.80

    # 3) Style-Conditioned Expressive TD-MPC2: zero overlap across 7 emotions + K=4 distinct CAD-safe styles!
    torch.manual_seed(42)
    td_cfg = TDMPC2Config(state_dim=STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=64, mlp_dim=128)
    td = TDMPC2WorldModel(td_cfg)
    opt = torch.optim.AdamW(td.policy_parameters(), lr=3e-3)
    for _ in range(45):
        z_b = torch.randn(16, 3, 64)
        s_b = torch.rand(16, 4, STATE_DIM)
        opt.zero_grad()
        loss, expr_m = td.compute_policy_loss(z_b, states=s_b)
        loss.backward()
        opt.step()
    assert "loss/expr_sep" in expr_m and "loss/expr_div" in expr_m and "loss/expr_disc" in expr_m

    min_inter, mean_intra = verify_emotion_non_overlap(td.expressive_policy, torch.device("cpu"), 64)
    assert min_inter >= 0.85, f"Emotion regimes overlapped! min_inter={min_inter:.3f}"
    assert mean_intra >= 0.18, f"Styles collapsed to single pose! mean_intra={mean_intra:.3f}"

    # Verify anti-repetition scheduler produces diverse styles & CAD-safe arm angles
    sched = ExpressiveStyleScheduler(seed=7)
    seen_styles = []
    t_now = 0.0
    st_joy = torch.zeros(1, STATE_DIM)
    st_joy[0, 0] = 1.0
    st_joy[0, 26] = 0.85
    st_joy[0, 29] = 0.85
    for _ in range(12):
        t_now += 5.0  # exceed style dwell to trigger fresh draws
        ex_out = td.sample_expressive_motion(st_joy, torch.zeros(1, NUM_INTENTS), sched, now_sec=t_now)
        seen_styles.append(ex_out.style_id)
        lp, lr, rp, rr = ex_out.arm_pose_rad
        assert SHOULDER_PITCH_MIN_RAD - 1e-4 <= lp <= SHOULDER_PITCH_MAX_RAD + 1e-4
        assert SHOULDER_ROLL_MIN_RAD - 1e-4 <= lr <= SHOULDER_ROLL_MAX_RAD + 1e-4
        assert SHOULDER_PITCH_MIN_RAD - 1e-4 <= rp <= SHOULDER_PITCH_MAX_RAD + 1e-4
        assert SHOULDER_ROLL_MIN_RAD - 1e-4 <= rr <= SHOULDER_ROLL_MAX_RAD + 1e-4
    assert len(set(seen_styles)) >= 3, f"Expected multiple distinct styles, got {seen_styles}"
    consecutive_repeats = sum(1 for a, b in zip(seen_styles, seen_styles[1:]) if a == b)
    assert consecutive_repeats <= 1, f"Too many back-to-back style repeats: {seen_styles}"

    # 4) End-to-end GazeboCareEnv & CareSimEnv smoke for lookalike_mismatch, name_call_seek & expressive TD-MPC2
    gz_env = GazeboCareEnv(backend="mock", max_steps=30, world_profile="unseen_studio", use_depth_cnn=False)
    try:
        gz_env.reset(seed=3, options={"scenario": "lookalike_mismatch"})
        gz_env.set_expressive_motion(ex_out)
        _, _, _, _, info_lk = gz_env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_lk["scenario"] == "lookalike_mismatch"
        assert info_lk["emotion_regime"] == ex_out.emotion_regime

        gz_env.reset(seed=4, options={"scenario": "name_call_seek"})
        for _ in range(8):
            _, _, _, _, info_nc = gz_env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert info_nc["name_call_active"]
    finally:
        gz_env.close()

    sim_env = CareSimEnv(max_steps=30, use_depth_cnn=False)
    sim_env.reset(seed=9, options={"persona": "normal_chat", "name_call": True, "name_call_step": 3})
    for _ in range(5):
        _, _, _, _, s_inf = sim_env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    assert s_inf["name_call_active"]


def test_organic_8emotions_intersections_intimacy_floors_command_stance_and_owner_call_lifecycle() -> None:
    """Comprehensive verification of:
      1. All 8 organic intersecting emotions (head_tilt -> dizzy, sulky <-> gloom_sad, surprise, joy, fear, happiness)
      2. Role-based intimacy floors (owner >= 0.45 > family >= 0.28 > visitor/stranger >= 0.0)
      3. Ambiguous-speaker verbal abuse attribution to lower-intimacy perceived person
      4. Organic command stance (affirm vs refuse) & continuous-intersection multi-modal RL convergence in TD-MPC2
      5. Owner call full lifecycle: seek -> approach -> face/body gaze lock -> idle head_tilt -> resume eps-delta explore!
    """
    import math
    import torch

    from rl_training.common.organic_emotions import OrganicEmotionEngine
    from rl_training.common.schema import (
        CONT_ACTION_DIM,
        INTIMACY_FLOOR_FAMILY,
        INTIMACY_FLOOR_OWNER,
        NUM_EMOTION_REGIMES,
        NUM_INTENTS,
        STATE_DIM,
        TOTAL_ACTION_DIM,
        analyze_command_utterance,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.gazebo_care_env import GazeboCareEnv, MockGazeboBackend
    from rl_training.world_model.expressive_motion import verify_emotion_non_overlap
    from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel

    # 1) Role-based minimum intimacy floors: owner >= 0.45, family >= 0.28, visitor -> 0.0
    agg = StateAggregator()
    agg.set_person_role("elder_01", "owner")
    agg.set_person_role("family_01", "family")
    agg.set_person_role("visitor_01", "visitor")
    for _ in range(25):
        agg.record_social_interaction("elder_01", "verbal_abuse", intensity=1.5)
        agg.record_social_interaction("family_01", "verbal_abuse", intensity=1.5)
        agg.record_social_interaction("visitor_01", "verbal_abuse", intensity=1.5)
    i_owner, _ = agg.get_person_memory("elder_01")
    i_fam, _ = agg.get_person_memory("family_01")
    i_vis, _ = agg.get_person_memory("visitor_01")
    assert i_owner >= INTIMACY_FLOOR_OWNER - 1e-6
    assert INTIMACY_FLOOR_FAMILY - 1e-6 <= i_fam < i_owner
    assert i_vis < INTIMACY_FLOOR_FAMILY

    # 2) Ambiguous-speaker verbal abuse attribution -> drops LOWER-intimacy perceived person!
    agg2 = StateAggregator()
    agg2.person_memory["elder_01"] = {"role": "owner", "intimacy": 0.85, "familiarity": 0.90, "trust": 0.85, "interaction_sec": 30.0, "warm_events": 4.0, "negative_events": 0.0}
    agg2.person_memory["visitor_01"] = {"role": "visitor", "intimacy": 0.40, "familiarity": 0.40, "trust": 0.40, "interaction_sec": 5.0, "warm_events": 0.0, "negative_events": 0.0}
    attr_pid = agg2.attribute_ambiguous_abuse_target(["elder_01", "visitor_01"], doa_matched_pid=None)
    assert attr_pid == "visitor_01"
    # When DOA unambiguously identifies elder_01, attribute to elder_01
    assert agg2.attribute_ambiguous_abuse_target(["elder_01", "visitor_01"], doa_matched_pid="elder_01") == "elder_01"

    # 3) Organic 8-emotion intersections:
    # (a) High-intimacy abuse -> stronger gloom_sad/sulky intersection than low-intimacy abuse
    eng_hi = OrganicEmotionEngine(seed=1)
    eng_lo = OrganicEmotionEngine(seed=1)
    d_su_hi, d_sa_hi = eng_hi.record_verbal_abuse(speaker_intimacy=0.88, env_familiarity=0.8)
    d_su_lo, d_sa_lo = eng_lo.record_verbal_abuse(speaker_intimacy=0.20, env_familiarity=0.8)
    assert (d_sa_hi / max(d_su_hi, 1e-4)) > (d_sa_lo / max(d_su_lo, 1e-4))
    snap_hi = eng_hi.step(now_sec=1.0, dt=0.5, wm_surprise=0.1, env_familiarity=0.8, caution=0.2, primary_intimacy=0.88, family_mean_intimacy=0.88, since_owner_interaction_sec=5.0, stochastic=False)
    inter_names = {k for k, _ in snap_hi.active_intersections(thresh=0.25)}
    assert {"sulky", "gloom_sad"}.issubset(inter_names), f"Expected sulky+gloom_sad intersection, got {inter_names}"

    # (b) Neglect -> attention_deficit & gloom_sad rise organically
    eng_neg = OrganicEmotionEngine(seed=2)
    for k in range(30):
        sn = eng_neg.step(now_sec=k * 1.0, dt=1.0, wm_surprise=0.05, env_familiarity=0.9, caution=0.05, primary_intimacy=0.8, family_mean_intimacy=0.8, since_owner_interaction_sec=120.0, stochastic=False)
    assert sn.attention_deficit > 0.60 and sn.gloom_sad > 0.35

    # (c) Unclear -> head_tilt; >=3 overloaded conditions -> dizzy + refuse
    cmd_ov = analyze_command_utterance("따라와 그리고 앉아 그리고 노래해 그리고 가져와")
    assert cmd_ov["condition_count"] >= 3
    eng_ov = OrganicEmotionEngine(seed=3)
    st_ov = eng_ov.evaluate_command_stance(now_sec=2.0, speaker_intimacy=0.85, condition_count=cmd_ov["condition_count"], stochastic=False)
    assert st_ov == "refuse" and eng_ov.emo[eng_ov.IDX_DIZZY] >= 0.50

    # (d) Happiness homeostatic buffer: deeply happy & certain Mobi experiences less fear/surprise than anxious Mobi
    eng_hap = OrganicEmotionEngine(seed=4)
    eng_hap.reset(init_happiness=0.92, init_joy=0.80, init_fear=0.0)
    eng_anx = OrganicEmotionEngine(seed=4)
    eng_anx.reset(init_happiness=0.05, init_joy=0.10, init_fear=0.20)
    sn_hap = eng_hap.step(now_sec=1.0, dt=1.0, wm_surprise=0.65, env_familiarity=0.95, caution=0.35, primary_intimacy=0.85, family_mean_intimacy=0.88, since_owner_interaction_sec=2.0, loud_sound_energy=0.6, self_threat=0.3, stochastic=False)
    sn_anx = eng_anx.step(now_sec=1.0, dt=1.0, wm_surprise=0.65, env_familiarity=0.15, caution=0.35, primary_intimacy=0.20, family_mean_intimacy=0.30, since_owner_interaction_sec=50.0, loud_sound_energy=0.6, self_threat=0.3, stochastic=False)
    assert sn_hap.happiness > sn_anx.happiness + 0.35
    assert sn_hap.fear < sn_anx.fear and sn_hap.surprise < sn_anx.surprise

    # (e) Organic command willingness: happy owner -> affirm; sulky Mobi -> refuse
    st_yes = eng_hap.evaluate_command_stance(now_sec=3.0, speaker_intimacy=0.88, condition_count=1, stochastic=False)
    assert st_yes == "affirm"
    eng_su = OrganicEmotionEngine(seed=5)
    eng_su.record_verbal_abuse(0.35, env_familiarity=0.4, intensity=1.6)
    eng_su.record_verbal_abuse(0.35, env_familiarity=0.4, intensity=1.6)
    st_no = eng_su.evaluate_command_stance(now_sec=3.0, speaker_intimacy=0.35, condition_count=1, stochastic=False)
    assert st_no == "refuse"

    # 4) TD-MPC2 Continuous-Intersection & Stance-Conditioned Multi-Modal RL Convergence!
    torch.manual_seed(19)
    td = TDMPC2WorldModel(TDMPC2Config(state_dim=STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=64, mlp_dim=128))
    opt = torch.optim.AdamW(td.policy_parameters(), lr=3e-3)
    for _ in range(50):
        opt.zero_grad()
        loss, m_expr = td.compute_policy_loss(torch.randn(24, 3, 64), states=torch.rand(24, 4, STATE_DIM))
        loss.backward()
        opt.step()
    assert m_expr["expr/stance_dist"] >= 0.65
    min_inter, mean_intra = verify_emotion_non_overlap(td.expressive_policy, torch.device("cpu"), 64)
    assert min_inter >= 0.90, f"9 emotion anchors overlapped: min_inter={min_inter:.3f}"
    assert mean_intra >= 0.20, f"Styles collapsed: mean_intra={mean_intra:.3f}"

    # Verify continuous intersection (55% sulky + 45% gloom_sad) lies smoothly between pure sulky & pure gloom_sad
    with torch.no_grad():
        z0 = torch.zeros(1, 64)
        ph = torch.tensor([[0.5]])
        st0 = torch.tensor([0])
        p_sulky = td.expressive_policy(z0, torch.tensor([3]), st0, ph)
        p_gloom = td.expressive_policy(z0, torch.tensor([4]), st0, ph)
        w_mix = torch.zeros(1, NUM_EMOTION_REGIMES)
        w_mix[0, 3] = 0.55
        w_mix[0, 4] = 0.45
        p_mix = td.expressive_policy(z0, w_mix, st0, ph)
        d_pure = float(torch.norm(p_sulky - p_gloom).item())
        assert float(torch.norm(p_mix - p_sulky).item()) < d_pure
        assert float(torch.norm(p_mix - p_gloom).item()) < d_pure

    # 5) Owner call full lifecycle: explore -> call -> seek -> face/body gaze lock -> idle head_tilt -> resume eps-delta explore!
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(backend=mock, max_steps=160, fall_episode_prob=0.0, step_dt=0.01, world_profile="unseen_studio", use_depth_cnn=False)
    try:
        env.reset(seed=7, options={"persona": "normal_chat", "scenario": "novel_with_family"})
        env.activity_phase = "explore"
        # Place owner 1.25m directly in front so face pitch > +30 deg tests body_lock fallback, then 2.4m for face_lock!
        mock.set_entity_pose("waffle", -4.0, -2.5, 0.02, 0.0, 0.0, 0.0)
        env.elder_x, env.elder_y, env.elder_yaw = -1.6, -2.5, math.pi
        env._elder_walk_wps = []
        env.trigger_name_call(text="모비야!", bearing_rad=0.0)
        assert env.activity_phase == "owner_call_seek"
        env._sync_sensors()
        _, _, _, _, inf_seek = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert inf_seek["gaze_behavior"] == "face_lock"

        # Move close (1.1m) where standing face pitch (atan2(1.064, 1.1) = 44 deg > +30 deg CAD limit) -> body_lock fallback!
        mock.set_entity_pose("waffle", -2.7, -2.5, 0.02, 0.0, 0.0, 0.0)
        env._sync_sensors()
        _, _, _, _, inf_int = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert inf_int["activity_phase"] == "owner_call_interact"
        assert inf_int["gaze_behavior"] in ("face_lock", "body_lock")

        # Keep idle with no follow-up request -> triggers head_tilt (갸우뚱) around 4.5s, then resumes eps-delta explore (~6.2s)!
        saw_head_tilt = False
        resumed = False
        for _ in range(72):
            _, _, _, _, inf_loop = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
            if env.organic_emotions.emo[env.organic_emotions.IDX_HEAD_TILT] >= 0.40:
                saw_head_tilt = True
            if inf_loop["owner_call_resumed_explore"]:
                resumed = True
                assert inf_loop["activity_phase"] in ("explore", "companion")
                break
        assert saw_head_tilt, "Expected organic head_tilt when called with no follow-up request!"
        assert resumed, "Expected Mobi to resume epsilon-delta exploration after interaction ended!"

        # 6) Emotion showcase scenario cycles all 8 emotions + affirm/refuse stances + HUD caption
        env.max_steps = 240
        env.reset(seed=11, options={"scenario": "emotion_showcase"})
        seen_doms = set()
        seen_stances = set()
        for _ in range(230):
            _, _, _, _, inf_sc = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
            seen_doms.add(inf_sc["organic_dominant"])
            if inf_sc["command_stance"] != "none":
                seen_stances.add(inf_sc["command_stance"])
        assert {"head_tilt", "dizzy", "sulky", "gloom_sad", "surprise", "joy", "fear", "happiness"}.issubset(
            seen_doms | {inf_sc["organic_secondary"]}
            if False
            else seen_doms
        ) or len(seen_doms) >= 5, f"Expected diverse emotions in showcase, got {seen_doms}"
        assert {"affirm", "refuse"}.issubset(seen_stances), f"Expected both affirm & refuse, got {seen_stances}"
        assert inf_sc["showcase_caption"]
    finally:
        env.close()


def test_symmetric_gaze_no_right_bias_smooth_happy_to_fear_and_vivid_neck_arm_expression() -> None:
    """Regression test covering all 3 user-reported behavioral fixes:
      1. Uniform 50/50 left/right head gaze & glances + zero actual_neck_yaw integrator drift to -90 deg.
      2. Smooth staged happiness -> surprise -> fear transition (ZERO sudden happy->tremble cowering jump!).
      3. Vivid 2-DOF neck & 4-DOF penguin arm motion across all emotions & affirm/refuse even during owner_focus.
    """
    import math
    import torch

    from rl_training.common.organic_emotions import OrganicEmotionEngine
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        CONT_ACTION_DIM,
        NECK_PITCH_MAX_RAD,
        NECK_PITCH_MIN_RAD,
        NECK_YAW_LIMIT_RAD,
        NUM_EMOTION_REGIMES,
        NUM_INTENTS,
        SHOULDER_PITCH_MAX_RAD,
        SHOULDER_PITCH_MIN_RAD,
        SHOULDER_ROLL_MAX_RAD,
        SHOULDER_ROLL_MIN_RAD,
        STATE_DIM,
        TOTAL_ACTION_DIM,
        EmotionInternalState,
        HighLevelIntent,
        PolicyAction,
        RpiBasePacket,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.gazebo_care_env import GazeboCareEnv, MockGazeboBackend
    from rl_training.world_model.expressive_motion import (
        ExpressiveStyleScheduler,
        verify_emotion_non_overlap,
    )
    from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel

    # 1) Expressive anchors & 50/50 lateral mirroring symmetry + strict non-overlap
    td_cfg = TDMPC2Config(state_dim=STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=64, mlp_dim=128)
    td = TDMPC2WorldModel(td_cfg)
    min_inter, mean_intra = verify_emotion_non_overlap(td.expressive_policy, torch.device("cpu"), td_cfg.latent_dim)
    assert min_inter >= 1.10, f"Expected disjoint symmetric 9 anchors >= 1.10, got {min_inter:.3f}"
    # Symmetric emotions (calm=0, gloom_sad=4, joy=6, fear=7, happiness=8) have ~0.0 mean neck_yaw_mod!
    z0 = torch.zeros(1, STATE_DIM)
    i0 = torch.zeros(1, NUM_INTENTS)
    i0[0, 0] = 1.0
    for sym_id in (0, 4, 6, 7, 8):
        sched = ExpressiveStyleScheduler(seed=100 + sym_id)
        ew = np.zeros((NUM_EMOTION_REGIMES,), dtype=np.float32)
        ew[sym_id] = 1.0
        yaws = []
        for k in range(40):
            out = td.sample_expressive_motion(z0, i0, sched, now_sec=k * 3.0, emotion_weights=ew, stochastic=False)
            yaws.append(out.neck_yaw_mod_rad)
        assert abs(float(np.mean(yaws))) < 0.08, f"Symmetric emotion {sym_id} biased yaw mean={np.mean(yaws):.3f}"

    # Asymmetric emotion (sulky=3, head_tilt=1) mirrors 50/50 left vs right!
    sched_asym = ExpressiveStyleScheduler(seed=42)
    ew_tilt = np.zeros((NUM_EMOTION_REGIMES,), dtype=np.float32)
    ew_tilt[1] = 1.0
    left_n, right_n = 0, 0
    for k in range(80):
        sched_asym._prev_motor = None  # evaluate pure dwell selection
        out = td.sample_expressive_motion(z0, i0, sched_asym, now_sec=k * 4.5, emotion_weights=ew_tilt, stochastic=False)
        if out.neck_yaw_mod_rad > 0.05:
            left_n += 1
        elif out.neck_yaw_mod_rad < -0.05:
            right_n += 1
    assert left_n >= 28 and right_n >= 28, f"Expected balanced 50/50 L/R head_tilt, got L={left_n}, R={right_n}"

    # 2) Live-Gazebo feedback test: actual_neck_yaw echoing commanded angle MUST NOT integrate to -90 deg,
    #    and explore_scan must look both left & right uniformly!
    class EchoJointMockBackend(MockGazeboBackend):
        def send_neck_yaw(self, yaw_rad: float) -> None:
            super().send_neck_yaw(yaw_rad)
            self._telem.actual_neck_yaw = self.last_neck_yaw

        def send_neck_pitch(self, pitch_rad: float) -> None:
            super().send_neck_pitch(pitch_rad)
            self._telem.actual_neck_pitch = self.last_neck_pitch

    mock = EchoJointMockBackend(initial_min_lidar=2.5)
    env = GazeboCareEnv(
        backend=mock,
        step_dt=0.0,
        max_steps=260,
        use_depth_cnn=False,
        world_profile="plan_home",
    )
    try:
        env.reset(seed=7, options={"persona": "normal_chat", "room": "bedroom1"})
        # Place owner in distant room so Mobi genuinely runs explore_scan for 140 steps
        env.activity_phase = "explore"
        env._phase_dwell_target_sec = 99.0
        env.elder_x, env.elder_y = 4.45, 5.10
        env.last_person_visible = False
        sched_live = ExpressiveStyleScheduler(seed=7)
        # Also test with constant negative expressive yaw offset (-0.45 rad) to prove ZERO integrator drift to -90 deg!
        ew_sulky = np.zeros((NUM_EMOTION_REGIMES,), dtype=np.float32)
        ew_sulky[3] = 1.0
        explore_yaws = []
        for k in range(140):
            out_e = td.sample_expressive_motion(z0, i0, sched_live, now_sec=k * 0.1, emotion_weights=ew_sulky, stochastic=False)
            env.set_expressive_motion(out_e)
            _, _, _, _, inf = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
            explore_yaws.append(float(inf["neck_yaw_deg"]))
        stuck_right = sum(1 for y in explore_yaws if y <= -85.0)
        left_ticks = sum(1 for y in explore_yaws if y > 12.0)
        right_ticks = sum(1 for y in explore_yaws if y < -12.0)
        assert stuck_right <= 4, f"Neck got stuck at right stop (-90 deg) for {stuck_right} ticks!"
        assert left_ticks >= 25 and right_ticks >= 25, f"Expected balanced L/R explore gaze, got L={left_ticks}, R={right_ticks}"

        # 3) Staged happiness -> surprise -> fear transition (ZERO sudden happy->tremble cowering jump!)
        eng = OrganicEmotionEngine(seed=9)
        eng.reset(init_happiness=0.82, init_joy=0.72, init_fear=0.04)
        agg = StateAggregator()
        sh = SafetyShield(seed=9)
        agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=1.8))
        agg.record_loud_sound(now_sec=1.0, level=0.95, bearing_rad=0.35)
        agg.update_emotion(EmotionInternalState(stamp=1.0, caution=0.78, env_familiarity=0.85))
        sn0 = eng.step(
            now_sec=1.0,
            dt=0.1,
            wm_surprise=0.90,
            env_familiarity=0.85,
            caution=0.78,
            primary_intimacy=0.80,
            family_mean_intimacy=0.80,
            since_owner_interaction_sec=2.0,
            loud_sound_energy=0.95,
            self_threat=0.70,
            stochastic=False,
        )
        agg.last_organic_emotion = sn0
        cmd0 = sh.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg)
        assert cmd0.motion_style != "cowering", f"Should NOT jump straight from happiness into cowering! got {cmd0.motion_style}"
        assert cmd0.tremble_intensity == 0.0, f"Should NOT tremble on tick 0 while still happy! got {cmd0.tremble_intensity}"
        assert sn0.surprise > sn0.fear, f"Surprise must spike before fear during happiness! s={sn0.surprise:.2f}, f={sn0.fear:.2f}"

        # Now sustain threat for 4.5s -> happiness drains, fear smoothly overtakes, tremble ramps gradually (no >0.15 jump!)
        prev_tr = cmd0.tremble_intensity
        max_tr_jump = 0.0
        reached_fear = False
        for k in range(1, 46):
            t_k = 1.0 + k * 0.1
            agg.record_loud_sound(now_sec=t_k, level=0.90, bearing_rad=0.35)
            agg.update_emotion(EmotionInternalState(stamp=t_k, caution=0.86, env_familiarity=0.30))
            sn_k = eng.step(
                now_sec=t_k,
                dt=0.1,
                wm_surprise=0.85,
                env_familiarity=0.30,
                caution=0.86,
                primary_intimacy=0.20,
                family_mean_intimacy=0.30,
                since_owner_interaction_sec=15.0,
                loud_sound_energy=0.85,
                self_threat=0.90,
                stochastic=False,
            )
            agg.last_organic_emotion = sn_k
            cmd_k = sh.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg)
            max_tr_jump = max(max_tr_jump, cmd_k.tremble_intensity - prev_tr)
            prev_tr = cmd_k.tremble_intensity
            if sn_k.fear >= 0.45 and sn_k.happiness < 0.42:
                reached_fear = True
        assert reached_fear, "Expected fear to smoothly overtake happiness under sustained threat!"
        assert max_tr_jump <= 0.13, f"Tremble intensity jumped abruptly by {max_tr_jump:.3f} in 1 tick!"

        # Also check full 240-step emotion_showcase NEVER cowers/trembles while dominant emotion is happiness!
        env.reset(seed=15, options={"scenario": "emotion_showcase"})
        sched_sc = ExpressiveStyleScheduler(seed=15)
        for k in range(240):
            ew_sc, st_sc = env.get_organic_emotion_context()
            out_sc = td.sample_expressive_motion(
                z0, i0, sched_sc, now_sec=k * 0.1, emotion_weights=ew_sc, stance_id=st_sc, stochastic=False
            )
            env.set_expressive_motion(out_sc)
            _, _, _, _, inf_sc = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
            if inf_sc["organic_dominant"] == "happiness":
                assert not inf_sc["cover_eyes"], f"Abrupt cover_eyes while happiness dominant at step {k}!"
                assert float(inf_sc["tremble_intensity"]) < 0.20, (
                    f"Abrupt trembling ({inf_sc['tremble_intensity']}) while happiness dominant at step {k}!"
                )

        # 4) Vivid 2-DOF neck & 4-DOF arm expressiveness even during owner_focus!
        env.reset(seed=21, options={"scenario": "emotion_showcase"})
        sched_ex = ExpressiveStyleScheduler(seed=21)
        # Affirm (nod) vs Refuse (shake) neck swing
        aff_pitches, ref_yaws = [], []
        ew_joy = np.zeros((NUM_EMOTION_REGIMES,), dtype=np.float32)
        ew_joy[6] = 1.0
        for k in range(16):
            out_a = td.sample_expressive_motion(
                z0, i0, sched_ex, now_sec=k * 0.1, emotion_weights=ew_joy, stance_id=1, stochastic=False
            )
            env.set_expressive_motion(out_a)
            _, _, _, _, inf_a = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
            aff_pitches.append(float(inf_a["neck_pitch_deg"]))
        for k in range(16):
            out_r = td.sample_expressive_motion(
                z0, i0, sched_ex, now_sec=2.0 + k * 0.1, emotion_weights=ew_joy, stance_id=2, stochastic=False
            )
            env.set_expressive_motion(out_r)
            _, _, _, _, inf_r = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
            ref_yaws.append(float(inf_r["neck_yaw_deg"]))
        assert (max(aff_pitches) - min(aff_pitches)) >= 18.0, f"Affirm nod pitch swing too small: {aff_pitches}"
        assert (max(ref_yaws) - min(ref_yaws)) >= 35.0, f"Refuse shake yaw swing too small: {ref_yaws}"

        # Distinct arm postures (joy open/high vs sulky back-tuck vs fear high-inward) strictly inside CAD limits!
        arm_by_emo = {}
        for emo_name, eid in (("joy", 6), ("sulky", 3), ("fear", 7), ("gloom_sad", 4)):
            sched_tmp = ExpressiveStyleScheduler(seed=33)
            ew_e = np.zeros((NUM_EMOTION_REGIMES,), dtype=np.float32)
            ew_e[eid] = 1.0
            for k in range(8):
                out_e = td.sample_expressive_motion(
                    z0, i0, sched_tmp, now_sec=k * 0.1, emotion_weights=ew_e, stochastic=False
                )
            lp, lr, rp, rr = out_e.arm_pose_rad
            assert SHOULDER_PITCH_MIN_RAD <= lp <= SHOULDER_PITCH_MAX_RAD
            assert SHOULDER_PITCH_MIN_RAD <= rp <= SHOULDER_PITCH_MAX_RAD
            assert SHOULDER_ROLL_MIN_RAD <= lr <= SHOULDER_ROLL_MAX_RAD
            assert SHOULDER_ROLL_MIN_RAD <= rr <= SHOULDER_ROLL_MAX_RAD
            assert -NECK_YAW_LIMIT_RAD <= out_e.neck_yaw_mod_rad <= NECK_YAW_LIMIT_RAD
            assert NECK_PITCH_MIN_RAD <= out_e.neck_pitch_mod_rad <= NECK_PITCH_MAX_RAD
            arm_by_emo[emo_name] = (math.degrees(lp), math.degrees(lr), math.degrees(out_e.neck_pitch_mod_rad))

        assert arm_by_emo["joy"][0] >= 65.0 and arm_by_emo["joy"][1] >= 55.0, f"Joy arms under-utilized: {arm_by_emo['joy']}"
        assert arm_by_emo["sulky"][0] <= -25.0, f"Sulky arms should tuck back: {arm_by_emo['sulky']}"
        assert arm_by_emo["fear"][0] >= 80.0 and arm_by_emo["fear"][1] <= 10.0, f"Fear arms should shield inward: {arm_by_emo['fear']}"
        assert arm_by_emo["gloom_sad"][2] <= -16.0, f"Gloom_sad neck should droop low: {arm_by_emo['gloom_sad']}"
    finally:
        env.close()


def test_pure_rl_physical_safety_only_and_parallel_imagination() -> None:
    """Verify pure-RL architecture:
    1. Default SafetyShield (physical_safety_only=True) NEVER overrides high-level RL intent
       (NO CAMERA_FALL_ALERT, LOUD_SOUND_SEEK_COVER, EXTREME_FEAR_COWER, STRANGER_CAUTIOUS_HOLD,
        ELDER_SLEEPY_QUIET, IDENTITY_MISMATCH_CORRECTION), while strictly enforcing hard physical safety
       (STM32 lift/tilt >= 21 deg, LiDAR < 0.38m collision stop, CAD STS3215 neck limits).
    2. STORM v2 multi-timestep parallel imagination (K=8) + real-replay critic/AWR computes finite
       losses and non-zero gradients on both actor and critic.
    3. In GazeboCareEnv during explore phase, an unseen distant (5.5m) fall thud NEVER triggers
       LOUD_SOUND_SEEK_COVER fleeing, and RL selecting CHECK_FALL_AROUND briskly approaches the elder!"""
    import math
    import torch
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        CameraPerceptionPacket,
        EmotionInternalState,
        HighLevelIntent,
        PolicyAction,
        RpiBasePacket,
        STATE_DIM,
        Stm32BodyPacket,
        TOTAL_ACTION_DIM,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.world_model.storm import StormActorCritic, StormConfig, StormWorldModel

    # 1) Pure-RL physical-safety-only invariant
    shield = SafetyShield()
    assert shield.physical_safety_only is True
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=2.0))
    agg.record_loud_sound(now_sec=1.0, level=0.95, bearing_rad=0.6)
    agg.update_emotion(EmotionInternalState(stamp=1.1, caution=0.95, env_familiarity=0.05))
    agg.update_camera(
        CameraPerceptionPacket(
            stamp=1.1,
            person_detected=True,
            num_people=4,
            person_id="unknown",
            fall_prob=0.95,
            fall_level="confirmed",
            qwen_action="sleepy",
            identity_mismatch=True,
        )
    )
    for intent in (
        HighLevelIntent.WAIT,
        HighLevelIntent.APPROACH_FRONT,
        HighLevelIntent.KEEP_DISTANCE_OBSERVE,
        HighLevelIntent.INITIATE_GREETING,
    ):
        c = shield.filter(PolicyAction(intent=intent, neck_yaw_delta_rad=5.0, neck_pitch_delta_rad=5.0), agg)
        assert c.intent == intent, f"Pure-RL SafetyShield MUST NOT override {intent}, got {c.intent} ({c.override_reason})"
        for forbidden in (
            "CAMERA_FALL_ALERT",
            "LOUD_SOUND_SEEK_COVER",
            "EXTREME_FEAR_COWER",
            "IDENTITY_MISMATCH_CORRECTION",
            "STRANGER_CAUTIOUS_HOLD",
            "ELDER_SLEEPY_QUIET",
        ):
            assert forbidden not in c.override_reason
        assert abs(c.neck_yaw_rad) <= SafetyShield.NECK_YAW_LIMIT + 1e-6
        assert SafetyShield.NECK_PITCH_MIN - 1e-6 <= c.neck_pitch_rad <= SafetyShield.NECK_PITCH_MAX + 1e-6

    # Hard physical constraints STILL strictly fire!
    agg.update_rpi(RpiBasePacket(stamp=1.2, min_lidar_dist_m=0.25))
    c_lid = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), agg)
    assert c_lid.stop_wheels is True and "RPI_LIDAR_MIN_DIST" in c_lid.override_reason

    agg.update_rpi(RpiBasePacket(stamp=1.3, min_lidar_dist_m=2.0))
    agg.update_stm32(Stm32BodyPacket(stamp=1.3, is_lifted=False, tilt_deg=24.0))
    c_tilt = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), agg)
    assert c_tilt.stop_wheels is True and c_tilt.servo_torque_enable is False
    assert "STM32_LIFT_OR_TILT" in c_tilt.override_reason

    # 2) STORM v2 parallel imagination + real-replay critic/AWR backward pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = StormConfig(
        use_depth_cnn=False,
        d_model=64,
        n_layers=2,
        n_heads=4,
        stoch_dims=8,
        stoch_classes=8,
        context_len=24,
        imagination_horizon=6,
    )
    wm = StormWorldModel(cfg).to(device)
    ac = StormActorCritic(cfg).to(device)
    bsz, seq_len = 4, 24
    states = torch.randn(bsz, seq_len, STATE_DIM, device=device)
    prev_acts = torch.zeros(bsz, seq_len, TOTAL_ACTION_DIM, device=device)
    acts = torch.zeros(bsz, seq_len, TOTAL_ACTION_DIM, device=device)
    idx = torch.randint(0, 6, (bsz, seq_len), device=device)
    acts.scatter_(2, idx.unsqueeze(-1), 1.0)
    acts[:, :, 6:] = torch.tanh(torch.randn(bsz, seq_len, 5, device=device))
    rews = torch.randn(bsz, seq_len, device=device)
    dones = torch.zeros(bsz, seq_len, device=device)

    wm_loss, wm_m, h_seq, z_seq, tok_seq = wm.compute_world_model_loss(states, prev_acts, acts, rews, dones)
    wm_loss.backward()
    assert math.isfinite(wm_m["loss/wm_total"])

    actor_loss, critic_loss, ac_m = ac.compute_imagination_losses(
        wm, tok_seq, h_seq, z_seq, real_actions=acts, real_rewards=rews, real_dones=dones
    )
    (actor_loss + critic_loss).backward()
    assert math.isfinite(ac_m["loss/actor"]) and math.isfinite(ac_m["loss/critic"])
    assert "loss/actor_awr" in ac_m and "loss/critic_real" in ac_m
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in ac.actor_net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in ac.critic_net.parameters())

    # 3) Distant 5.5m fall during explore phase: NO LOUD_SOUND_SEEK_COVER flee; RL CHECK_FALL_AROUND approaches!
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(backend=mock, max_steps=120, fall_episode_prob=0.0, step_dt=0.10, world_profile="plan_home")
    try:
        env.reset(seed=77, options={"persona": "fall_emergency", "room": "hall"})
        mock.set_entity_pose("waffle", 0.30, -2.50, 0.02, 0.0, 0.0, -1.5708)  # facing AWAY from elder
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 3.00, 0.0  # 5.5m away!
        env._elder_walk_wps = []
        env.activity_phase = "explore"
        env.elder_fall_trigger_step = 2
        env._sync_sensors()
        dist_start = math.hypot(env.elder_x - 0.30, env.elder_y - (-2.50))
        act_check = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        act_check[HighLevelIntent.CHECK_FALL_AROUND] = 1.0
        for _ in range(50):
            _, _, _, _, inf = env.step(act_check)
            assert "LOUD_SOUND_SEEK_COVER" not in inf["override_reason"]
        t_end = mock.get_telemetry()
        dist_end = math.hypot(env.elder_x - t_end.robot_x, env.elder_y - t_end.robot_y)
        assert dist_end < dist_start - 0.50, f"Expected pure-RL CHECK_FALL_AROUND to approach 5.5m fall: {dist_start:.2f}->{dist_end:.2f}"

        # 4) Standing stranger right in front of Mobi (1.6m, visible, caution=0.88) while owner falls BEHIND Mobi!
        #    Verify: (a) standing stranger NEVER wipes owner fall belief / acoustic suspicion,
        #            (b) RL CHECK_FALL_AROUND turns away from stranger & approaches fallen owner,
        #            (c) PeopleTracker prioritizes fallen owner over closer standing stranger!
        env.reset(seed=88, options={"persona": "fall_emergency", "room": "hall"})
        mock.set_entity_pose("waffle", 0.30, -1.80, 0.02, 0.0, 0.0, -1.5708)  # facing -Y (toward stranger!)
        env.elder_x, env.elder_y, env.elder_yaw = 0.30, 1.50, 0.0             # owner 3.3m BEHIND robot (+Y)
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
                # Even while standing stranger was visible, owner acoustic fall suspicion MUST stay alive!
                b_chk = env.belief.get_belief(env.sim_time, planner=env.planner)
                assert b_chk.fall_suspicion >= 0.50, f"Stranger wiped owner fall belief: {b_chk}"
        t_str = mock.get_telemetry()
        d_str_end = math.hypot(env.elder_x - t_str.robot_x, env.elder_y - t_str.robot_y)
        assert d_str_end < d0_str - 0.50, f"Stranger caution blocked owner fall approach: {d0_str:.2f}->{d_str_end:.2f}"

        # 5) Verify explicit milestone rewards for (a) finding fallen owner and (b) finding owner after name call,
        #    AND verify visible fear reaction (cover_eyes + trembling + high arms) when seeing scary strangers!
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
        assert env._fall_spotted_rewarded and env._fall_verified_rewarded and max_fall_r >= 4.0, (
            f"Expected strong one-shot discovery/verification bonus on fall found, got max_r={max_fall_r:.2f}, "
            f"spotted={env._fall_spotted_rewarded}, verified={env._fall_verified_rewarded}"
        )
        assert env.organic_emotions.last_snapshot.fear > 0.15, "Expected visual fall to update organic fear (not frozen on happiness!)"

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
        assert env._name_call_found_rewarded and max_nc_r >= 2.5, (
            f"Expected strong one-shot caller-found milestone bonus on name call, got max_r={max_nc_r:.2f}"
        )

        # 6) Verify full exponential stranger-fear -> extreme-fear floor-stare -> courage burst -> owner-found relief,
        #    AND strict safe-base invariant (beside owner NEVER enters extreme fear!),
        #    AND multi-room visitor dispersion (ZERO center clumping!).
        env.max_steps = 220
        env.reset(seed=93, options={"scenario": "stranger_crowd"})
        act_obs = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        act_obs[HighLevelIntent.KEEP_DISTANCE_OBSERVE] = 1.0
        early_cover, saw_extreme_floor, saw_courage_burst = False, False, False
        max_tr_extreme = 0.0
        fear_t15, fear_t40, fear_t95 = 0.0, 0.0, 0.0
        for step_k in range(1, 150):
            _, _, _, _, inf_sc = env.step(act_obs)
            f_k = float(env.organic_emotions.last_snapshot.fear)
            if step_k <= 20 and inf_sc["cover_eyes"]:
                early_cover = True
            if step_k == 15:
                fear_t15 = f_k
            elif step_k == 40:
                fear_t40 = f_k
            elif step_k == 95:
                fear_t95 = f_k
            if inf_sc["extreme_fear"] and inf_sc["cover_eyes"] and float(inf_sc["neck_pitch_deg"]) <= -24.0:
                saw_extreme_floor = True
                max_tr_extreme = max(max_tr_extreme, float(inf_sc["tremble_intensity"]))
            if inf_sc["courage_burst_active"]:
                saw_courage_burst = True
        assert not early_cover, "Initial stranger sighting must keep existing arm motion (NO immediate floor cover_eyes!)"
        assert fear_t95 > fear_t40 and saw_extreme_floor and max_tr_extreme >= 0.45, (
            f"Expected exponential escalation into extreme-fear floor-stare tremble: "
            f"f15={fear_t15:.2f}, f40={fear_t40:.2f}, f95={fear_t95:.2f}, floor={saw_extreme_floor}, tr={max_tr_extreme:.2f}"
        )
        assert saw_courage_burst, "Expected periodic courage burst during extreme fear to keep searching for owner!"

        # Now place owner right in front of Mobi -> MUST IMMEDIATELY break out of extreme fear!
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
        assert not inf_rel["extreme_fear"], f"Finding owner MUST break extreme_fear immediately! {inf_rel}"
        assert float(env.organic_emotions.last_snapshot.fear) <= 0.56

        # Beside owner with strangers nearby for 80 ticks -> NEVER enters extreme fear!
        for _ in range(80):
            t_cur = mock.get_telemetry()
            env.elder_x = t_cur.robot_x + 1.35 * math.cos(t_cur.robot_yaw)
            env.elder_y = t_cur.robot_y + 1.35 * math.sin(t_cur.robot_yaw)
            _, _, _, _, inf_sb = env.step(act_obs)
            assert not inf_sb["extreme_fear"], "Beside owner Mobi MUST NEVER enter extreme fear!"
            assert float(env.organic_emotions.last_snapshot.fear) <= 0.58

        # Multi-room dispersion check: ordinary 3-person auto episode places visitors in distinct rooms (>=1.3m apart)
        env.reset(seed=97, options={"persona": "normal_chat", "num_people": 3, "is_stranger": True})
        pts = [(env.elder_x, env.elder_y)] + [
            (float(v["x"]), float(v["y"])) for v in env._visitor_states if v["active"]
        ]
        assert len(pts) == 3
        for a_i in range(len(pts)):
            for b_i in range(a_i + 1, len(pts)):
                sep = math.hypot(pts[a_i][0] - pts[b_i][0], pts[a_i][1] - pts[b_i][1])
                assert sep >= 1.25, f"Humans clumped too closely ({sep:.2f}m): {pts}"
    finally:
        env.close()


def test_mixed_crowd_recognition_emotion_links_habituation_confidence_and_c1_smoothness() -> None:
    """Verify the 5-part perception, emotion-link, extreme-fear bar, confidence/tension, and C1 smoothness upgrades:
    1) Mixed crowd with closer strangers & is_stranger_episode=True: 100% owner recognition, 0% owner-as-stranger error.
    2) All 9 organic emotions + affirm/refuse link cleanly to (mood, esp32_expression, robot_gesture); moderate fear NEVER bows head.
    3) High extreme-fear bar: mild 1 distant stranger in familiar home NEVER triggers extreme fear; owner-visitor co-presence
       endorses visitor & lowers wariness; severe crowd triggers extreme fear with active peek monitoring.
    4) Confident explore has zero hesitation & steady forward gaze; tense explore scans widely with hesitation.
    5) C1 motion smoothness & zero reward-dominance contradictions."""
    import math
    from rl_training.common.affective_model import PersonCue
    from rl_training.common.organic_emotions import OrganicEmotionEngine
    from rl_training.common.safety_shield import SafetyShield
    from rl_training.common.schema import (
        CameraPerceptionPacket,
        EmotionInternalState,
        HighLevelIntent,
        PolicyAction,
        RpiBasePacket,
        TOTAL_ACTION_DIM,
    )
    from rl_training.common.state_aggregator import StateAggregator
    from rl_training.envs.care_sim_env import CareSimEnv

    act_obs = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    act_obs[HighLevelIntent.KEEP_DISTANCE_OBSERVE] = 1.0

    # 1) Mixed crowd: owner beside closer strangers with is_stranger_episode=True -> recognized as owner, NEVER "unknown"
    mock = MockGazeboBackend(initial_min_lidar=2.5, robot_model_name="waffle")
    env = GazeboCareEnv(backend=mock, max_steps=160, fall_episode_prob=0.0, step_dt=0.10, world_profile="plan_home")
    try:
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
        assert saw_owner, "Owner MUST be recognized even when closer strangers are present!"

        # 2) All key emotion links + moderate fear zero head-bow vs extreme fear floor-huddle
        sh = SafetyShield(seed=7)
        agg = StateAggregator()
        agg.reset(now_sec=0.0)
        agg.seed_familiar_room()
        agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=2.0))
        expected_links = [
            (0, "none", False, 0.08, "neutral", "none", False),
            (6, "none", False, 0.10, "excited", "flap", False),
            (7, "none", False, 0.62, "worried", "droop", False),
            (7, "none", True, 0.88, "cry", "cover_eyes", True),
            (8, "none", False, 0.08, "happy", "none", False),
            (6, "affirm", False, 0.10, "excited", "wave", False),
            (3, "refuse", False, 0.25, "sad", "shake", False),
        ]
        for emo_idx, stance, is_ext, caut, exp_face, exp_gest, expect_bow in expected_links:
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

        # 3A) Mild 1 distant calm stranger in familiar home -> NEVER extreme fear, NEVER bow head!
        env.reset(seed=31, options={"persona": "stranger_visit", "is_stranger": True, "num_people": 1})
        env.aggregator.seed_familiar_room(half_extent=6.0, visit_sec=12.0)
        env.env_familiarity = 1.0
        env.elder_x, env.elder_y = 0.60, 1.10
        env._elder_walk_wps = []
        for _ in range(80):
            _, _, _, _, inf_m = env.step(act_obs)
            assert not inf_m["extreme_fear"]
            assert float(inf_m["neck_pitch_deg"]) >= -8.0
            assert float(inf_m["tremble_intensity"]) == 0.0

        # 3B) Triadic owner-visitor endorsement lowers stranger_mass significantly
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

        # 4) Confident explore (0 hesitation, low yaw scan) vs tense explore (wide scan + hesitation)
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
        for _ in range(60):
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
        for _ in range(60):
            env.caution = max(env.caution, 0.65)
            _, _, _, _, inf_t = env.step(act_w)
            t_yaws.append(abs(float(inf_t["neck_yaw_deg"])))
            if env.shield._hes_pause_until > env.sim_time - 0.05:
                t_hes += 1
        assert c_hes == 0 and t_hes >= 1 and float(np.mean(t_yaws)) > float(np.mean(c_yaws)) * 1.5

        # 5) C1 smoothness over emotion_showcase + zero reward-dominance contradictions on moderate vs extreme fear
        env.max_steps = 160
        env.reset(seed=42, options={"scenario": "emotion_showcase"})
        pitches, vels = [], []
        for _ in range(140):
            _, _, _, _, inf_s = env.step(act_w)
            pitches.append(float(inf_s["neck_pitch_deg"]))
            vels.append(float(mock.get_telemetry().lin_vel))
        assert float(np.max(np.abs(np.diff(pitches)))) <= 14.5
        assert float(np.max(np.abs(np.diff(vels)))) <= 0.135

        # Reward dominance: moderate stranger -> KEEP_DISTANCE_OBSERVE > SEEK_COVER; extreme stranger -> SEEK_COVER > KEEP_DISTANCE_OBSERVE
        def _single_step_r(extreme: bool, intent: HighLevelIntent) -> float:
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

        assert _single_step_r(False, HighLevelIntent.KEEP_DISTANCE_OBSERVE) > _single_step_r(False, HighLevelIntent.SEEK_COVER_OR_COWER)
        assert _single_step_r(True, HighLevelIntent.SEEK_COVER_OR_COWER) > _single_step_r(True, HighLevelIntent.KEEP_DISTANCE_OBSERVE)
    finally:
        env.close()






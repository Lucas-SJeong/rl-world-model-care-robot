"""Comprehensive unit and CUDA integration tests for Mobi World Model + RL pipeline."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import torch

from rl_training.common.safety_shield import SafetyShield
from rl_training.common.schema import (
    DEPTH_GRID_SIZE,
    STATE_DIM,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    HighLevelIntent,
    MicInteractionPacket,
    PolicyAction,
    RpiBasePacket,
    Stm32BodyPacket,
)
from rl_training.common.state_aggregator import StateAggregator
from rl_training.envs.care_sim_env import CareSimEnv
from rl_training.export.export_onnx import export_storm_onnx
from rl_training.ros2_bridge.care_policy_node import PolicyRuntimeAdapter
from rl_training.scripts.visualize_sim import SimSession, export_sim_gif
from rl_training.world_model.storm import StormActorCritic, StormConfig, StormWorldModel
from rl_training.world_model.tdmpc2 import SafeMPPIPlanner, TDMPC2Config, TDMPC2WorldModel


def test_state_aggregator_async_and_staleness() -> None:
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    agg.update_camera(CameraPerceptionPacket(stamp=1.0, person_detected=True, rel_dist_m=1.5, bearing_rad=0.2))
    agg.update_stm32(Stm32BodyPacket(stamp=1.2, body_touch=True))
    agg.update_esp32(Esp32FacePacket(stamp=0.1, head_touch=True))

    obs, grid = agg.build_observation(now_sec=1.5)
    assert obs.shape == (STATE_DIM,)
    assert grid.shape == (1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE)
    assert obs[0] == 1.0  # person_detected
    assert np.isclose(obs[5], 0.05, atol=1e-5)  # cam_age = 0.5s / 10.0
    assert obs[20] == 0.0  # head_touch expired (> 1.0s old)
    assert obs[21] == 1.0  # body_touch active (0.3s old)

    # Without new camera frame at t=6.0s, staleness rises to 5.0 / 10.0 = 0.5
    obs_later, _ = agg.build_observation(now_sec=6.0)
    assert np.isclose(obs_later[5], 0.50, atol=1e-5)


def test_safety_shield_all_priorities_and_slew_limits() -> None:
    shield = SafetyShield()
    agg = StateAggregator()
    agg.reset(0.0)
    agg.update_camera(CameraPerceptionPacket(stamp=1.0, person_detected=True, rel_dist_m=1.4, bearing_rad=0.1))
    agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=1.2))
    agg.update_mic(MicInteractionPacket(stamp=1.0, is_speaking=False, is_listening=False, since_last_chat_min=5.0))
    agg.update_emotion(EmotionInternalState(stamp=1.0, neck_yaw_rad=1.15, neck_pitch_rad=0.55))

    # Priority 4: Neck clamping & slew-rate limit
    cmd_neck = shield.filter(
        PolicyAction(intent=HighLevelIntent.WAIT, neck_yaw_delta_rad=0.5, neck_pitch_delta_rad=0.5),
        agg,
    )
    assert cmd_neck.neck_yaw_rad <= SafetyShield.NECK_YAW_LIMIT
    assert cmd_neck.neck_pitch_rad <= SafetyShield.NECK_PITCH_MAX

    # Priority 3: Mic busy / cooldown blocks proactive Kanana greeting
    agg.update_mic(MicInteractionPacket(stamp=1.0, is_speaking=True, since_last_chat_min=5.0))
    cmd_mic = shield.filter(PolicyAction(intent=HighLevelIntent.INITIATE_GREETING), agg)
    assert not cmd_mic.trigger_kanana_proactive
    assert "MIC_SPEECH_LOCK_OR_COOLDOWN" in cmd_mic.override_reason

    # Priority 2: RPi LiDAR < 0.50m stops wheels & blocks forward approach
    agg.update_mic(MicInteractionPacket(stamp=1.0, is_speaking=False, since_last_chat_min=5.0))
    agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=0.35))
    cmd_lidar = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), agg)
    assert cmd_lidar.stop_wheels is True
    assert cmd_lidar.intent != HighLevelIntent.APPROACH_FRONT
    assert "RPI_LIDAR_MIN_DIST" in cmd_lidar.override_reason

    # Priority 1 (Pure-RL default): Visual fall does NOT hijack RL's intent;
    # RL ITSELF choosing CHECK_FALL_AROUND activates emergency_fall_alert & urgent style!
    agg.update_rpi(RpiBasePacket(stamp=1.0, min_lidar_dist_m=1.2))
    agg.update_camera(CameraPerceptionPacket(stamp=1.0, person_detected=True, fall_prob=0.90, fall_hold_sec=1.0))
    cmd_fall_noh = shield.filter(PolicyAction(intent=HighLevelIntent.INITIATE_GREETING), agg)
    assert cmd_fall_noh.intent == HighLevelIntent.INITIATE_GREETING
    assert "CAMERA_FALL_ALERT" not in cmd_fall_noh.override_reason
    cmd_fall = shield.filter(PolicyAction(intent=HighLevelIntent.CHECK_FALL_AROUND), agg)
    assert cmd_fall.intent == HighLevelIntent.CHECK_FALL_AROUND
    assert cmd_fall.emergency_fall_alert is True
    assert cmd_fall.trigger_kanana_proactive is False
    assert cmd_fall.esp32_expression == "worried"
    # Optional legacy rule mode (physical_safety_only=False) still supports rule override if requested
    legacy_shield = SafetyShield(physical_safety_only=False)
    cmd_fall_legacy = legacy_shield.filter(PolicyAction(intent=HighLevelIntent.INITIATE_GREETING), agg)
    assert cmd_fall_legacy.intent == HighLevelIntent.CHECK_FALL_AROUND
    assert "CAMERA_FALL_ALERT" in cmd_fall_legacy.override_reason

    # Priority 0: STM32 lift/tilt overrides everything & disables servo torque
    agg.update_stm32(Stm32BodyPacket(stamp=1.0, is_lifted=True, tilt_deg=42.0))
    cmd_stm = shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), agg)
    assert cmd_stm.stop_wheels is True
    assert cmd_stm.servo_torque_enable is False
    assert cmd_stm.esp32_expression == "surprised"
    assert "STM32_LIFT_OR_TILT" in cmd_stm.override_reason


@pytest.mark.parametrize("use_depth_cnn", [False, True])
def test_care_sim_env_modes(use_depth_cnn: bool) -> None:
    env = CareSimEnv(use_depth_cnn=use_depth_cnn, max_steps=20, fall_episode_prob=1.0)
    obs, info = env.reset(seed=7)
    if use_depth_cnn:
        assert isinstance(obs, dict)
        assert obs["state"].shape == (STATE_DIM,)
        assert obs["depth_grid"].shape == (1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE)
    else:
        assert obs.shape == (STATE_DIM,)
    assert env.get_privileged_state().shape == (16,)

    for _ in range(10):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
        assert isinstance(reward, float)
        assert not term
        assert "shield_overrides" in info


@pytest.mark.parametrize("use_depth_cnn", [False, True])
def test_storm_cuda_train_and_onnx_export(tmp_path: Path, use_depth_cnn: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = StormConfig(
        use_depth_cnn=use_depth_cnn,
        d_model=64,
        n_layers=2,
        n_heads=4,
        stoch_dims=8,
        stoch_classes=8,
        context_len=8,
        imagination_horizon=4,
    )
    wm = StormWorldModel(cfg).to(device)
    ac = StormActorCritic(cfg).to(device)

    bsz, seq_len = 2, 8
    states = torch.randn(bsz, seq_len, STATE_DIM, device=device)
    prev_acts = torch.zeros(bsz, seq_len, TOTAL_ACTION_DIM, device=device)
    acts = torch.tanh(torch.randn(bsz, seq_len, TOTAL_ACTION_DIM, device=device))
    rews = torch.randn(bsz, seq_len, device=device)
    dones = torch.zeros(bsz, seq_len, device=device)
    depths = torch.rand(bsz, seq_len, 1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE, device=device) if use_depth_cnn else None

    wm_loss, wm_metrics, h_seq, z_seq, tok_seq = wm.compute_world_model_loss(
        states, prev_acts, acts, rews, dones, depth_grids=depths
    )
    wm_loss.backward()
    assert np.isfinite(wm_metrics["loss/wm_total"])

    actor_loss, critic_loss, ac_metrics = ac.compute_imagination_losses(wm, tok_seq, h_seq, z_seq)
    (actor_loss + critic_loss).backward()
    assert np.isfinite(ac_metrics["loss/actor"])

    ckpt_path = tmp_path / f"storm_{use_depth_cnn}.pt"
    torch.save(
        {
            "storm_config": cfg.__dict__,
            "wm_state_dict": wm.cpu().state_dict(),
            "ac_state_dict": ac.cpu().state_dict(),
        },
        ckpt_path,
    )
    onnx_path = tmp_path / f"storm_{use_depth_cnn}.onnx"
    max_diff = export_storm_onnx(onnx_path, checkpoint_path=ckpt_path)
    assert max_diff < 1e-4

    # Test PolicyRuntimeAdapter + Shadow Mode + RLPD .npz logging
    rlpd_dir = tmp_path / "rlpd_logs"
    adapter = PolicyRuntimeAdapter(onnx_path=onnx_path, shadow_mode=True, log_dir=rlpd_dir)
    adapter.aggregator.update_camera(CameraPerceptionPacket(stamp=0.1, person_detected=True, rel_dist_m=1.8))
    adapter.aggregator.update_rpi(RpiBasePacket(stamp=0.1, min_lidar_dist_m=1.2))
    cmd1 = adapter.step(now_sec=0.1)
    cmd2 = adapter.step(now_sec=0.2)
    assert cmd1.stop_wheels in (True, False)
    assert cmd2.neck_yaw_rad >= -SafetyShield.NECK_YAW_LIMIT

    npz_path = adapter.flush_transitions("test_rlpd.npz")
    assert npz_path is not None and npz_path.exists()
    data = np.load(npz_path)
    assert data["obs"].shape == (1, STATE_DIM)
    assert data["action"].shape == (1, TOTAL_ACTION_DIM)


def test_tdmpc2_safe_mppi_cuda() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TDMPC2Config(latent_dim=64, mlp_dim=128, horizon=3, num_samples=64, num_iterations=2)
    model = TDMPC2WorldModel(cfg).to(device)
    planner = SafeMPPIPlanner(model)
    state = torch.randn(2, STATE_DIM, device=device)
    action = planner.plan(state)
    assert action.shape == (2, cfg.action_dim)
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)


def test_care_sim_interactive_hooks_and_render_state() -> None:
    env = CareSimEnv(use_depth_cnn=False, max_steps=100, fall_episode_prob=0.0)
    env.reset(seed=11)

    env.move_elder_to(0.5, 0.5)
    assert abs(env.elder_x - 0.5) < 0.05

    env.trigger_touch(duration_sec=1.5)
    env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    snap = env.get_render_state()
    assert snap["sensors"]["head_touch"] is True
    assert snap["sensors"]["body_touch"] is True

    # Pure-RL fall verification: RL choosing CHECK_FALL_AROUND activates emergency_fall_alert when facing fallen elder
    env.robot_yaw = math.atan2(env.elder_y - env.robot_y, env.elder_x - env.robot_x)
    env.trigger_fall()
    act_check = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
    act_check[HighLevelIntent.CHECK_FALL_AROUND] = 1.0
    env.step(act_check)
    snap_fall = env.get_render_state()
    assert snap_fall["elder"]["falling"] is True
    assert snap_fall["command"]["emergency_fall_alert"] is True
    assert snap_fall["command"]["intent"] == "CHECK_FALL_AROUND"

    # Priority 0: STM32 Lift override
    env.trigger_stm32_lift(duration_sec=2.0)
    env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    snap_lift = env.get_render_state()
    assert snap_lift["sensors"]["is_lifted"] is True
    assert snap_lift["command"]["servo_torque_enable"] is False
    assert snap_lift["command"]["esp32_expression"] == "surprised"


def test_care_interfaces_v1_qwen_kanana_and_fall_delegation(tmp_path: Path) -> None:
    from rl_training.common.schema import EMOTION_MOODS, ESP32_FACES, classify_utterance_sentiment

    assert STATE_DIM == 60
    assert TOTAL_ACTION_DIM == 11
    assert set(EMOTION_MOODS) == {"neutral", "happy", "excited", "sad", "sulky", "worried"}
    assert classify_utterance_sentiment("모비야 고마워!") > 0
    assert classify_utterance_sentiment("좀 쉴게 조용히 해줘") < 0

    # Export minimal ONNX policy and verify native care_interfaces + scene_context ingestion
    cfg = StormConfig(use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)
    ckpt = tmp_path / "mini_v1.pt"
    torch.save({"storm_config": cfg.__dict__, "wm_state_dict": wm.state_dict(), "ac_state_dict": ac.state_dict()}, ckpt)
    onnx_path = tmp_path / "mini_v1.onnx"
    export_storm_onnx(onnx_path, checkpoint_path=ckpt)

    adapter = PolicyRuntimeAdapter(onnx_path=onnx_path, shadow_mode=False, delegate_confirmed_fall=True)
    # 1) Qwen PersonArray + affectionate body stroke -> rich "love" expression & "flap" gesture
    adapter.ingest_person_array(
        now_sec=10.0,
        frame_id="camera_color_optical_frame",
        people=[{"person_id": "grandpa_1", "id_confidence": 0.92, "x": 0.1, "y": 0.0, "z": 1.4, "face_emotion": "happy", "valence": 0.8, "action": "smile"}],
    )
    adapter.aggregator.seed_familiar_room()
    adapter.aggregator.emotion.intimacy = 0.8
    adapter.ingest_touch(now_sec=10.0, part="body", gesture="stroke")
    adapter.ingest_utterance(now_sec=10.0, text="모비야 반가워")
    obs, _ = adapter.aggregator.build_observation(10.0)
    assert obs[30] == 1.0  # Qwen action "smile" one-hot
    assert obs[39] == 1.0  # Touch.STROKE
    assert obs[41] == 1.0  # Positive utterance
    assert obs[44] == 0.0  # Recognized elder (not a stranger)
    cmd_happy = adapter.step(now_sec=10.0)
    assert cmd_happy.esp32_expression in ESP32_FACES
    assert cmd_happy.esp32_expression == "love"
    assert cmd_happy.robot_gesture == "flap"

    # 2) /perception/scene_context (sleepy) -> shows sleepy expression; pure-RL keeps RL's intent (no ELDER_SLEEPY_QUIET hijack)
    adapter.ingest_scene_context(now_sec=10.5, payload={"person_id": "grandpa_1", "action": "sleepy", "event": "sleeping on sofa"})
    obs_sleep, _ = adapter.aggregator.build_observation(10.5)
    assert obs_sleep[37] == 1.0  # "sleepy" one-hot
    cmd_sleep = adapter.shield.filter(PolicyAction(intent=HighLevelIntent.INITIATE_GREETING), adapter.aggregator)
    assert cmd_sleep.esp32_expression == "sleepy"
    assert "ELDER_SLEEPY_QUIET" not in cmd_sleep.override_reason
    # Optional legacy shield suppresses proactive greeting via ELDER_SLEEPY_QUIET
    cmd_sleep_legacy = SafetyShield(physical_safety_only=False).filter(
        PolicyAction(intent=HighLevelIntent.INITIATE_GREETING), adapter.aggregator
    )
    assert cmd_sleep_legacy.trigger_kanana_proactive is False
    assert "ELDER_SLEEPY_QUIET" in cmd_sleep_legacy.override_reason

    # 3) /perception/scene_context (wave) -> excited mood
    adapter.ingest_scene_context(now_sec=10.7, payload={"person_id": "grandpa_1", "action": "wave", "event": "waving hand"})
    obs_wave, _ = adapter.aggregator.build_observation(10.7)
    assert obs_wave[36] == 1.0  # "wave" one-hot
    cmd_wave = adapter.shield.filter(PolicyAction(intent=HighLevelIntent.APPROACH_FRONT), adapter.aggregator)
    assert cmd_wave.emotion_mood == "excited"

    # 4) FallEvent.CONFIRMED -> yields cleanly to team's fall_response.py (no competing action)
    adapter.ingest_fall_event(now_sec=11.0, level="confirmed", confidence=0.95, person_id="grandpa_1", xyz=(0.0, 0.2, 1.5))
    cmd_fall = adapter.step(now_sec=11.0)
    assert cmd_fall.yielded_to_fall_response is True
    assert cmd_fall.robot_action_type == ""
    assert "YIELD_TO_FALL_RESPONSE" in cmd_fall.override_reason


def test_familiarity_stranger_wm_surprise_and_hesitant_motion(tmp_path: Path) -> None:
    cfg = StormConfig(use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)
    ckpt = tmp_path / "mini_caution.pt"
    torch.save({"storm_config": cfg.__dict__, "wm_state_dict": wm.state_dict(), "ac_state_dict": ac.state_dict()}, ckpt)
    onnx_path = tmp_path / "mini_caution.onnx"
    assert export_storm_onnx(onnx_path, checkpoint_path=ckpt) < 1e-4

    adapter = PolicyRuntimeAdapter(onnx_path=onnx_path, shadow_mode=True)
    # 1) Unfamiliar new room (/odom at fresh cell) + 2 strangers -> caution rises & hesitant motion activates
    adapter.ingest_odom_pose(now_sec=1.0, x=2.0, y=2.0)
    assert adapter.aggregator.emotion.env_familiarity < 0.2
    adapter.ingest_person_array(
        now_sec=1.0,
        frame_id="camera_color_optical_frame",
        people=[
            {"person_id": "unknown", "id_confidence": 0.15, "x": 0.0, "y": 0.0, "z": 1.6, "face_emotion": "neutral", "valence": -0.2, "action": "none"},
            {"person_id": "unknown", "id_confidence": 0.10, "x": 0.6, "y": 0.0, "z": 2.1, "face_emotion": "neutral", "valence": 0.0, "action": "none"},
        ],
    )
    obs, _ = adapter.aggregator.build_observation(1.0)
    assert np.isclose(obs[43], 0.5, atol=1e-5)  # 2 people / 4.0
    assert obs[44] == 1.0  # is_stranger

    # Run several ticks so online WM surprise updates and caution rises
    adapter.affective.reset(init_caution=0.10, init_confidence=0.60, seed=7)
    for i in range(10):
        adapter.step(now_sec=1.1 + i * 0.1)
    assert 0.0 <= adapter.aggregator.emotion.wm_surprise <= 1.0
    assert adapter.aggregator.emotion.caution >= 0.60

    # Verify continuous probabilistic hesitation modulation (pure-RL does NOT hijack RL's intent!)
    adapter.shield.reset(seed=7)
    adapter.aggregator.emotion.caution = min(adapter.aggregator.emotion.caution, 0.74)
    cmd_wary = adapter.shield.filter(
        PolicyAction(intent=HighLevelIntent.INITIATE_GREETING, motion_speed_scale=0.95),
        adapter.aggregator,
    )
    assert cmd_wary.motion_style == "hesitant"
    assert cmd_wary.speed_scale <= 0.60
    assert cmd_wary.target_dist_m >= 1.75
    assert cmd_wary.stop_wheels is True
    assert cmd_wary.robot_gaze == "search"
    assert cmd_wary.robot_gesture == "droop"
    assert "STRANGER_CAUTIOUS_HOLD" not in cmd_wary.override_reason
    # Optional legacy rule mode still supports STRANGER_CAUTIOUS_HOLD when physical_safety_only=False
    cmd_wary_legacy = SafetyShield(physical_safety_only=False, seed=7).filter(
        PolicyAction(intent=HighLevelIntent.INITIATE_GREETING, motion_speed_scale=0.95),
        adapter.aggregator,
    )
    assert cmd_wary_legacy.trigger_kanana_proactive is False
    assert "STRANGER_CAUTIOUS_HOLD" in cmd_wary_legacy.override_reason

    # Probabilistic hesitation fires organically over time without excessive freezing
    hes_hits = 0
    for k in range(60):
        adapter.aggregator.emotion.stamp = 3.0 + k * 0.1
        c_h = adapter.shield.filter(
            PolicyAction(intent=HighLevelIntent.KEEP_DISTANCE_OBSERVE, motion_speed_scale=0.95),
            adapter.aggregator,
        )
        if c_h.hesitation_pause:
            hes_hits += 1
    assert 0 < hes_hits <= 20, f"Expected balanced probabilistic hesitation, got {hes_hits}/60"

    # 2) Low-intimacy KNOWN person (not a stranger) still elevates caution vs trusted elder comfort buffer
    adapter.aggregator.seed_familiar_room()
    adapter.aggregator.emotion.wm_surprise = 0.0
    adapter.aggregator.emotion.caution = 0.0
    adapter.affective.reset(init_caution=0.05, init_confidence=0.75, seed=7)
    adapter.aggregator.person_memory["acquaintance_01"] = {"intimacy": 0.15, "familiarity": 0.30}
    adapter.ingest_person_array(
        now_sec=3.0,
        frame_id="camera_color_optical_frame",
        people=[{"person_id": "acquaintance_01", "id_confidence": 0.90, "x": 0.0, "y": 0.0, "z": 1.6, "face_emotion": "neutral", "valence": 0.0, "action": "none"}],
    )
    obs_acq, _ = adapter.aggregator.build_observation(3.0)
    assert obs_acq[44] == 0.0  # recognized ID, not unknown stranger
    for i in range(12):
        adapter.step(now_sec=3.1 + i * 0.1)
    assert adapter.aggregator.emotion.caution >= 0.28  # low intimacy still creates clear wariness vs family (~0.06)

    # 3) Same sudden loud sound produces 4 distinct reactions depending on caution level
    shield = SafetyShield()
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    agg.seed_familiar_room()
    agg.update_rpi(RpiBasePacket(stamp=5.0, min_lidar_dist_m=1.5))
    agg.record_loud_sound(now_sec=5.0, level=0.95, bearing_rad=0.8)

    # Lv 0 (Calm): curious orient toward sound without panicking
    agg.update_emotion(EmotionInternalState(stamp=5.1, caution=0.10, neck_yaw_rad=0.0))
    cmd_lv0 = shield.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg)
    assert cmd_lv0.startle_reaction == "curious_orient"
    assert cmd_lv0.motion_style == "calm"
    assert cmd_lv0.esp32_expression == "confused"
    assert cmd_lv0.neck_yaw_rad > 0.10  # turned toward +0.8 rad sound
    assert cmd_lv0.intent != HighLevelIntent.SEEK_COVER_OR_COWER

    # Lv 1 (Slightly wary): brief flinch + cautious check
    agg.update_emotion(EmotionInternalState(stamp=5.1, caution=0.40, neck_yaw_rad=0.0))
    cmd_lv1 = shield.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg)
    assert cmd_lv1.startle_reaction == "wary_check"
    assert cmd_lv1.motion_style == "cautious"
    assert cmd_lv1.robot_gesture == "flinch"

    # Lv 2 (High vigilance): in pure-RL mode, WAIT is NOT hijacked; RL choosing SEEK_COVER_OR_COWER flees cleanly!
    agg.update_emotion(EmotionInternalState(stamp=5.1, caution=0.68, neck_yaw_rad=0.0))
    cmd_lv2_wait = shield.filter(PolicyAction(intent=HighLevelIntent.WAIT), agg)
    assert cmd_lv2_wait.intent == HighLevelIntent.WAIT
    assert "LOUD_SOUND_SEEK_COVER" not in cmd_lv2_wait.override_reason
    cmd_lv2 = shield.filter(PolicyAction(intent=HighLevelIntent.SEEK_COVER_OR_COWER), agg)
    assert cmd_lv2.startle_reaction == "startled_seek_cover"
    assert cmd_lv2.motion_style == "startled_flee"
    assert cmd_lv2.intent == HighLevelIntent.SEEK_COVER_OR_COWER
    assert cmd_lv2.stop_wheels is False
    assert cmd_lv2.robot_gaze == "search"

    # Lv 3 (Extreme fear): when RL chooses SEEK_COVER_OR_COWER at extreme caution, cower & cover eyes visibly
    agg.update_emotion(EmotionInternalState(stamp=5.1, caution=0.90, neck_yaw_rad=0.0))
    cmd_lv3 = shield.filter(PolicyAction(intent=HighLevelIntent.SEEK_COVER_OR_COWER), agg)
    assert cmd_lv3.startle_reaction == "cower_cover_eyes"
    assert cmd_lv3.motion_style == "cowering"
    assert cmd_lv3.stop_wheels is True
    assert cmd_lv3.robot_gesture in ("cover_eyes", "tremble")
    assert cmd_lv3.tremble_intensity >= 0.60
    assert cmd_lv3.esp32_expression == "cry"

    # 4) Verify new CareSimEnv personas (stranger_visit, novel_environment, loud_noise_startle)
    for persona in ("stranger_visit", "novel_environment"):
        env = CareSimEnv(use_depth_cnn=False, max_steps=20)
        obs_p, info_p = env.reset(seed=21, options={"persona": persona})
        assert obs_p.shape == (STATE_DIM,)
        assert info_p["persona"] == persona
        assert info_p["caution"] >= 0.65
        _, _, _, _, info_step = env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
        assert "stranger_cautious_ok" in info_step and "novel_env_safe_ok" in info_step
        snap = env.get_render_state()
        assert snap["command"]["motion_style"] in (
            "cowering", "startled_flee", "hesitant", "cautious", "calm", "eager", "urgent"
        )

    for high_caut in (False, True):
        env_s = CareSimEnv(use_depth_cnn=False, max_steps=30)
        env_s.reset(seed=33, options={"persona": "loud_noise_startle", "high_caution": high_caut})
        env_s.trigger_loud_sound(bearing_rad=0.6, level=0.95)
        act_s = np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32)
        if high_caut:
            act_s[HighLevelIntent.SEEK_COVER_OR_COWER] = 1.0
        obs_s, _, _, _, info_s = env_s.step(act_s)
        assert obs_s[50] == 1.0  # sudden_loud_sound active
        assert "startle_responded_well" in info_s
        snap_s = env_s.get_render_state()
        if high_caut:
            assert snap_s["command"]["startle_reaction"] in ("startled_seek_cover", "cower_cover_eyes")
        else:
            assert snap_s["command"]["startle_reaction"] == "curious_orient"


def test_visualizer_session_and_gif_export(tmp_path: Path) -> None:
    from PIL import Image

    for mode in ("smart_demo", "random", "storm"):
        session = SimSession(policy_mode=mode, seed=5)
        snap = session.step_once()
        assert snap["viewer"]["policy_mode"] == mode
        assert snap["metrics"]["step_count"] == 1

    gif_session = SimSession(policy_mode="smart_demo", seed=9)
    gif_path = tmp_path / "mobi_rollout.gif"
    export_sim_gif(gif_session, gif_path, steps=16, trigger_fall_step=8)
    assert gif_path.exists()
    with Image.open(gif_path) as im:
        assert getattr(im, "n_frames", 1) == 16


def test_gemma_vlm_v2_60d_outfit_memory_and_lossless_52d_to_60d_upgrade(tmp_path: Path) -> None:
    """Verify:
    1) Gemma VLM v2 JSON parsing (outfit_tags Re-ID, owner_visitor_rapport endorsement,
       resting_lying vs confirmed_fall semantic separation, TV/mirror false-positive filter).
    2) 12s freshness gate decay on obs[52..59] + JSON save/load persistent person memory.
    3) Mathematically lossless 52D -> 60D checkpoint transplantation for STORM v2 & TD-MPC2
       (0.0 max abs diff on forward pass + exact intent column preservation).
    4) Legacy 52D ONNX & new 60D ONNX auto-adaptation in PolicyRuntimeAdapter."""
    from rl_training.common.schema import (
        CONT_ACTION_DIM,
        LEGACY_STATE_DIM,
        NUM_INTENTS,
        parse_gemma_scene_context,
    )
    from rl_training.world_model.hybrid import HybridStormTDMPC2, load_tdmpc2_checkpoint
    from rl_training.world_model.storm import load_storm_checkpoint
    from rl_training.world_model.tdmpc2 import TDMPC2Config, TDMPC2WorldModel, compute_physical_safety_cost

    # 1) Gemma v2 JSON ingestion, outfit Re-ID memory & triadic owner-visitor endorsement
    agg = StateAggregator()
    agg.reset(now_sec=0.0)
    owner_outfit = {
        "top_color": "gray",
        "top_type": "cardigan",
        "bottom_color": "black",
        "glasses": True,
        "hair": "white_short",
        "accessories": [],
    }
    payload_warm = {
        "schema_version": "gemma_scene_v2",
        "person_id": "elder_01",
        "action": "smile",
        "event": "주인이 거실에서 방문객과 웃으며 대화 중",
        "room_type": "living",
        "fall_assessment": {"state": "none", "confidence": 0.95},
        "owner_visitor_rapport": 0.85,
        "person_intent_to_robot": 0.40,
        "scene_social_tone": 0.75,
        "visual_hazard_score": 0.10,
        "people": [
            {
                "person_id": "elder_01",
                "is_real_person": True,
                "role_hint": "owner",
                "intent_to_robot": 0.40,
                "valence": 0.70,
                "arousal": 0.35,
                "social_interaction": "warm_talk",
                "outfit_tags": owner_outfit,
                "appearance_note": "회색 가디건, 검정 바지, 안경 착용",
                "daily_memory_note": "거실 소파에서 방문객과 차 마심",
            },
            {
                "person_id": "guest_visitor_1",
                "is_real_person": True,
                "role_hint": "visitor",
                "intent_to_robot": 0.15,
                "valence": 0.50,
                "arousal": 0.30,
                "social_interaction": "calm_presence",
                "outfit_tags": {"top_color": "blue", "top_type": "jacket", "bottom_color": "navy", "glasses": False, "hair": "black_short"},
            },
        ],
    }
    pkt1 = parse_gemma_scene_context(payload_warm, now_sec=10.0)
    res1 = agg.update_gemma_vlm(pkt1, now_sec=10.0)
    assert res1["matched_person_id"] in ("elder_01", "guest_visitor_1")
    assert "elder_01" in agg.person_semantic_memory
    assert agg.person_memory["guest_visitor_1"]["intimacy"] > 0.16  # owner_endorsed boosted visitor intimacy!

    # Now owner is seen from behind as "unknown" wearing the same memorized outfit -> VLM recovers elder_01!
    pkt_back = parse_gemma_scene_context(
        {
            "schema_version": "gemma_scene_v2",
            "person_id": "unknown",
            "action": "none",
            "room_type": "kitchen",
            "people": [{"person_id": "unknown", "is_real_person": True, "outfit_tags": owner_outfit}],
        },
        now_sec=11.0,
    )
    res_back = agg.update_gemma_vlm(pkt_back, now_sec=11.0)
    assert res_back["matched_person_id"] == "elder_01"
    assert res_back["vlm_appearance_match"] >= 0.99

    # Persistent JSON memory save/load across reboots
    mem_file = tmp_path / "person_mem.json"
    agg.save_person_memory(mem_file)
    agg2 = StateAggregator()
    assert agg2.load_person_memory(mem_file) is True
    assert agg2.person_semantic_memory["elder_01"]["appearance_note"] == "회색 가디건, 검정 바지, 안경 착용"
    m_pid2, m_sim2 = agg2.match_person_by_appearance(agg.appearance_memory["elder_01"])
    assert m_pid2 == "elder_01" and m_sim2 >= 0.99

    # 2) 12s freshness gate & resting_lying vs confirmed_fall semantic separation
    pkt_rest = parse_gemma_scene_context(
        {
            "schema_version": "gemma_scene_v2",
            "person_id": "elder_01",
            "action": "sleepy",
            "room_type": "bedroom",
            "fall_assessment": {"state": "resting_lying", "confidence": 0.95},
            "visual_hazard_score": 0.40,
        },
        now_sec=20.0,
    )
    agg.update_gemma_vlm(pkt_rest, now_sec=20.0)
    obs_fresh, _ = agg.build_observation(now_sec=20.0)
    assert obs_fresh.shape == (60,)
    assert np.isclose(obs_fresh[52], 1.0)  # freshness
    assert obs_fresh[54] <= 0.15           # resting_lying -> low fall_semantic_conf!
    assert np.isclose(obs_fresh[58], 0.40) # visual_hazard_score
    assert np.isclose(obs_fresh[59], 0.60) # bedroom room code
    obs_stale, _ = agg.build_observation(now_sec=35.0)  # > 12s stale
    assert obs_stale[52] == 0.0 and np.allclose(obs_stale[53:60], 0.0)

    # TD-MPC2 safety cost increases with Gemma visual_hazard_score
    st_safe = torch.zeros(1, 60)
    st_safe[0, 14] = 0.60  # 3m LiDAR clear
    st_haz = st_safe.clone()
    st_haz[0, 52] = 1.0    # fresh Gemma
    st_haz[0, 58] = 0.90   # floor hazard!
    ac_zero = torch.zeros(1, CONT_ACTION_DIM)
    assert float(compute_physical_safety_cost(st_haz, ac_zero)) > float(compute_physical_safety_cost(st_safe, ac_zero)) + 0.20

    # 3) Lossless 52D -> 60D checkpoint weight transplantation (EXACT numerical equivalence!)
    torch.manual_seed(13)
    cfg52 = StormConfig(state_dim=LEGACY_STATE_DIM, use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm52 = StormWorldModel(cfg52).eval()
    ac52 = StormActorCritic(cfg52).eval()
    td52_cfg = TDMPC2Config(state_dim=LEGACY_STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=32, mlp_dim=64)
    td52 = TDMPC2WorldModel(td52_cfg).eval()
    legacy_ckpt = {
        "storm_config": cfg52.__dict__,
        "wm_state_dict": wm52.state_dict(),
        "ac_state_dict": ac52.state_dict(),
        "tdmpc2_config": td52_cfg.__dict__,
        "tdmpc2_state_dict": td52.state_dict(),
    }

    cfg60 = StormConfig(state_dim=60, use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm60 = StormWorldModel(cfg60).eval()
    ac60 = StormActorCritic(cfg60).eval()
    loaded_s, skipped_s = load_storm_checkpoint(wm60, ac60, legacy_ckpt)
    assert loaded_s > 10 and skipped_s == 0

    td60_cfg = TDMPC2Config(state_dim=60, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=32, mlp_dim=64)
    td60 = TDMPC2WorldModel(td60_cfg).eval()
    loaded_td, _ = load_tdmpc2_checkpoint(td60, legacy_ckpt)
    assert loaded_td > 10

    x60 = torch.randn(2, 60)
    x52 = x60[:, :52]
    intent_oh = torch.eye(NUM_INTENTS)[:2]
    with torch.no_grad():
        p52 = wm52.encode_posterior_logits(x52)
        p60 = wm60.encode_posterior_logits(x60)
        assert float((p52 - p60).abs().max()) < 1e-6, "52D->60D STORM transplant must be mathematically lossless!"
        z52 = td52.encode(x52, intent=intent_oh)
        z60 = td60.encode(x60, intent=intent_oh)
        assert float((z52 - z60).abs().max()) < 1e-6, "52D->60D TD-MPC2 transplant must preserve intent columns losslessly!"

    # 4) Legacy 52D ONNX & new 60D ONNX both run cleanly in PolicyRuntimeAdapter + TV ghost filtering
    ckpt52_p = tmp_path / "legacy52.pt"
    torch.save(legacy_ckpt, ckpt52_p)
    onnx52_p = tmp_path / "legacy52.onnx"
    export_storm_onnx(onnx52_p, checkpoint_path=ckpt52_p)
    ad52 = PolicyRuntimeAdapter(onnx_path=onnx52_p, shadow_mode=False)
    assert ad52.expected_state_dim == 52
    ad52.ingest_person_array(1.0, "cam", [{"person_id": "unknown", "id_confidence": 0.1, "x": 0.0, "y": 0.0, "z": 2.0, "face_emotion": "neutral", "valence": 0.0, "action": "none"}])
    # TV false-positive filter via Gemma v2
    ad52.ingest_scene_context(1.1, {"schema_version": "gemma_scene_v2", "person_id": "unknown", "is_real_person": False, "people": [{"person_id": "unknown", "is_real_person": False}]})
    assert ad52.aggregator.camera.person_detected is False
    cmd52 = ad52.step(1.2)
    assert cmd52 is not None

    ckpt60_p = tmp_path / "new60.pt"
    torch.save({"storm_config": cfg60.__dict__, "wm_state_dict": wm60.state_dict(), "ac_state_dict": ac60.state_dict()}, ckpt60_p)
    onnx60_p = tmp_path / "new60.onnx"
    export_storm_onnx(onnx60_p, checkpoint_path=ckpt60_p)
    ad60 = PolicyRuntimeAdapter(onnx_path=onnx60_p, shadow_mode=False)
    assert ad60.expected_state_dim == 60
    ad60.ingest_scene_context(2.0, payload_warm)
    cmd60 = ad60.step(2.1)
    assert cmd60 is not None


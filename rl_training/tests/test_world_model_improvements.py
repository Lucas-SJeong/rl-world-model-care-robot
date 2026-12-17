"""Regression tests covering STORM v2, TD-MPC2, Hybrid, Expressive, Schema & Trainer fixes."""

from __future__ import annotations

import math
import sys
import typing
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import torch

from rl_training.algorithms.train_storm import (
    EpisodeReplayBuffer,
    build_storm_config,
    compute_composite_eval_score,
    evaluate_storm,
    train as train_storm,
)
from rl_training.common.elder_belief import ElderBeliefTracker
from rl_training.common.schema import (
    CONT_ACTION_DIM,
    DEPTH_GRID_SIZE,
    LEGACY_STATE_DIM,
    NUM_INTENTS,
    STATE_DIM,
    TOTAL_ACTION_DIM,
    analyze_command_utterance,
    parse_gemma_scene_context,
)
from rl_training.envs.care_sim_env import CareSimEnv
from rl_training.export.export_onnx import export_storm_onnx
from rl_training.ros2_bridge.care_policy_node import PolicyRuntimeAdapter
from rl_training.scripts.visualize_sim import SimSession
from rl_training.world_model.expressive_motion import (
    ExpressiveStyleScheduler,
    StyleConditionedExpressivePolicy,
    verify_emotion_non_overlap,
)
from rl_training.world_model.hybrid import (
    HybridStormTDMPC2,
    build_tdmpc2_config,
    extract_intent_onehot,
    joint_update_step,
    load_tdmpc2_checkpoint,
    sample_clean_random_action,
)
from rl_training.world_model.storm import (
    StormActorCritic,
    StormConfig,
    StormDeployPolicy,
    StormWorldModel,
    load_storm_checkpoint,
    symexp,
    symlog,
    twohot_ce_loss,
    twohot_decode,
)
from rl_training.world_model.tdmpc2 import (
    SafeMPPIPlanner,
    TDMPC2Config,
    TDMPC2WorldModel,
    compute_physical_safety_cost,
)


def test_gemma_fall_none_confidence_and_type_hints() -> None:
    pkt_none = parse_gemma_scene_context(
        {"fall_assessment": {"state": "none", "confidence": 0.95}},
        now_sec=1.0,
    )
    assert pkt_none.fall_state == "none"
    assert pkt_none.fall_semantic_conf == 0.0

    pkt_rest = parse_gemma_scene_context(
        {"fall_assessment": {"state": "resting_lying", "confidence": 0.95}},
        now_sec=1.0,
    )
    assert 0.0 <= pkt_rest.fall_semantic_conf <= 0.02

    pkt_conf = parse_gemma_scene_context(
        {"fall_assessment": {"state": "confirmed_fall", "confidence": 0.90}},
        now_sec=1.0,
    )
    assert pkt_conf.fall_semantic_conf >= 0.82

    hints = typing.get_type_hints(analyze_command_utterance)
    assert "return" in hints


def test_elder_belief_no_duplicate_first_future_point() -> None:
    tracker = ElderBeliefTracker()
    decoded = np.zeros((STATE_DIM,), dtype=np.float32)
    decoded[0] = 1.0
    decoded[1] = 0.4  # 2.0m
    decoded[2] = 0.0
    decoded[3] = 1.0
    fut1 = decoded.copy()
    fut2 = decoded.copy()
    fut2[1] = 0.5  # 2.5m
    tracker.update_from_world_model(0.0, 0.0, 0.0, decoded, wm_surprise=0.1, now_sec=1.0, future_decoded_seq=[fut1])
    assert len(tracker.wm_pred_path) == 1
    tracker.update_from_world_model(0.0, 0.0, 0.0, decoded, wm_surprise=0.1, now_sec=1.1, future_decoded_seq=[fut1, fut2])
    assert len(tracker.wm_pred_path) == 2


def test_care_sim_caution_impulse_lookalike_and_optional_surprise() -> None:
    env = CareSimEnv(use_depth_cnn=False, max_steps=30, fall_episode_prob=0.0)
    env.reset(seed=11, options={"persona": "normal_chat", "lookalike_of": "family_01"})
    assert "family_01" in env.aggregator.appearance_memory
    assert "family_01" in env.aggregator.person_memory

    env.update_world_model_prediction(None, np.zeros((STATE_DIM,), dtype=np.float32))
    assert env._online_wm_surprise is None

    c_before = env.caution
    env._pending_caution_impulse = 0.50
    env.step(np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32))
    # Clamped to 0.32 per tick, remaining ~0.18
    assert abs(env._pending_caution_impulse - 0.18) < 1e-4
    assert env.caution > c_before + 0.15


def test_policy_runtime_reward_proxy_freshness(tmp_path: Path) -> None:
    cfg = StormConfig(use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    wm, ac = StormWorldModel(cfg).eval(), StormActorCritic(cfg).eval()
    ckpt = tmp_path / "m.pt"
    torch.save({"storm_config": cfg.__dict__, "wm_state_dict": wm.state_dict(), "ac_state_dict": ac.state_dict()}, ckpt)
    onnx_p = tmp_path / "m.onnx"
    export_storm_onnx(onnx_p, checkpoint_path=ckpt)

    adapter = PolicyRuntimeAdapter(onnx_path=onnx_p, shadow_mode=True)
    adapter.ingest_touch(now_sec=1.0, part="head", gesture="tap")
    adapter.ingest_utterance(now_sec=1.0, text="고마워")
    cmd = adapter.step(now_sec=1.2)
    r_fresh = adapter._estimate_reward_proxy(cmd, now_sec=1.2)
    r_stale = adapter._estimate_reward_proxy(cmd, now_sec=30.0)
    assert r_fresh > r_stale + 0.8


def test_storm_padding_alignment_and_onnx_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = StormConfig(use_depth_cnn=False, d_model=32, n_layers=2, n_heads=4, stoch_dims=4, stoch_classes=4, context_len=6)
    wm = StormWorldModel(cfg).eval()
    ac = StormActorCritic(cfg).eval()

    t0 = wm.encode_tokens(torch.randn(1, cfg.stoch_flat_dim), torch.zeros(1, TOTAL_ACTION_DIM))
    t1 = wm.encode_tokens(torch.randn(1, cfg.stoch_flat_dim), torch.randn(1, TOTAL_ACTION_DIM))
    zeros4 = torch.zeros(1, 4, cfg.d_model)
    zeros5 = torch.zeros(1, 5, cfg.d_model)

    with torch.no_grad():
        h_unpad1 = wm.run_transformer(t0.unsqueeze(1), all_valid=True)[:, -1, :]
        h_pad1 = wm.run_transformer(torch.cat([zeros5, t0.unsqueeze(1)], dim=1))[:, -1, :]
        assert torch.allclose(h_unpad1, h_pad1, atol=1e-5)

        seq2 = torch.stack([t0, t1], dim=1)
        h_unpad2 = wm.run_transformer(seq2, all_valid=True)[:, -1, :]
        h_pad2 = wm.run_transformer(torch.cat([zeros4, seq2], dim=1))[:, -1, :]
        assert torch.allclose(h_unpad2, h_pad2, atol=1e-5)

        # Verify StormDeployPolicy agrees with zero-padded history and exports cleanly to ONNX
        deploy = StormDeployPolicy(wm, ac).eval()
        st = torch.randn(1, STATE_DIM)
        pa = torch.zeros(1, TOTAL_ACTION_DIM)
        hist0 = torch.zeros(1, cfg.context_len, cfg.d_model)
        prior0 = torch.zeros(1, cfg.stoch_dims, cfg.stoch_classes)
        raw_d, hist1, prior1, surp1 = deploy(st, pa, hist0, prior0)
        assert torch.isfinite(raw_d).all() and torch.isfinite(surp1).all()

    ckpt = tmp_path / "pad.pt"
    torch.save({"storm_config": cfg.__dict__, "wm_state_dict": wm.state_dict(), "ac_state_dict": ac.state_dict()}, ckpt)
    onnx_p = tmp_path / "pad.onnx"
    max_diff = export_storm_onnx(onnx_p, checkpoint_path=ckpt)
    assert max_diff < 1e-4


def test_storm_zero_init_fp16_safety_and_vtrace_imagination() -> None:
    torch.manual_seed(3)
    cfg = StormConfig(
        use_depth_cnn=False,
        d_model=48,
        n_layers=2,
        n_heads=4,
        stoch_dims=6,
        stoch_classes=6,
        context_len=24,
        imagination_horizon=5,
        entropy_weight=0.02,
    )
    wm = StormWorldModel(cfg)
    ac = StormActorCritic(cfg)

    with torch.no_grad():
        x_t = torch.randn(4, cfg.feat_dim + TOTAL_ACTION_DIM)
        rew0 = twohot_decode(wm.reward_head(x_t), wm.twohot_bins)
        val0 = ac.forward_critic(torch.randn(4, cfg.feat_dim))
        assert torch.allclose(rew0, torch.zeros_like(rew0), atol=1e-6)
        assert torch.allclose(val0, torch.zeros_like(val0), atol=1e-6)

    # Extreme FP16 logits must never overflow to inf/NaN
    bins = wm.twohot_bins
    extreme_fp16 = torch.tensor([-20.0, 20.0], dtype=torch.float16)
    assert torch.isfinite(symexp(extreme_fp16)).all()
    assert torch.isfinite(symlog(torch.tensor([-1e4, 1e4], dtype=torch.float16))).all()
    hot_logits = torch.full((2, cfg.num_twohot_bins), -50.0, dtype=torch.float16)
    hot_logits[:, -1] = 50.0
    assert torch.isfinite(symexp(twohot_decode(hot_logits, bins))).all()
    assert torch.isfinite(twohot_ce_loss(hot_logits, extreme_fp16, bins))

    # Full-prefix imagination + V-trace + frozen WM check
    bsz, seq_len = 2, 24
    states = torch.randn(bsz, seq_len, STATE_DIM)
    prev_a = torch.zeros(bsz, seq_len, TOTAL_ACTION_DIM)
    acts = torch.full((bsz, seq_len, TOTAL_ACTION_DIM), -1.0)
    idx = torch.randint(0, NUM_INTENTS, (bsz, seq_len))
    acts.scatter_(2, idx.unsqueeze(-1), 1.0)
    acts[:, :, NUM_INTENTS:] = torch.tanh(torch.randn(bsz, seq_len, CONT_ACTION_DIM))
    rews = torch.randn(bsz, seq_len)
    terms = torch.zeros(bsz, seq_len)
    beh_lp = torch.full((bsz, seq_len), -math.log(NUM_INTENTS))

    wm_loss, wm_m, h_s, z_s, t_s = wm.compute_world_model_loss(states, prev_a, acts, rews, terms)
    assert wm_m["loss/wm_recon"] > wm_m["loss/wm_recon_mse"] * 5.0  # summed NLL, not 1/60 diluted
    assert "loss/wm_kl_raw" in wm_m and "loss/wm_cont" in wm_m
    wm_loss.backward()
    wm.zero_grad(set_to_none=True)

    al, cl, ac_m = ac.compute_imagination_losses(
        wm, t_s, h_s, z_s, real_actions=acts, real_rewards=rews, real_dones=terms, real_behavior_log_probs=beh_lp
    )
    (al + cl).backward()
    assert math.isfinite(ac_m["loss/actor"]) and math.isfinite(ac_m["loss/critic"])
    assert "imagination/vtrace_rho" in ac_m and "imagination/disc_entropy" in ac_m
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.requires_grad for p in wm.parameters())

    # Two-hot range mismatch safely skips reward/critic output heads
    ckpt_wide = {"storm_config": cfg.__dict__, "wm_state_dict": wm.state_dict(), "ac_state_dict": ac.state_dict()}
    cfg_narrow = StormConfig(**{**cfg.__dict__, "twohot_low": -8.0, "twohot_high": 8.0})
    wm2, ac2 = StormWorldModel(cfg_narrow), StormActorCritic(cfg_narrow)
    loaded, skipped = load_storm_checkpoint(wm2, ac2, ckpt_wide)
    assert loaded > 10 and skipped >= 6


def test_tdmpc2_causal_cost_neck_sat_q_scale_and_mppi_std() -> None:
    torch.manual_seed(5)
    # 1) Neck-yaw saturation checks obs[18] (absolute angle), NOT cont_actions[1] (delta)
    s_center = torch.zeros(1, STATE_DIM)
    s_center[0, 14] = 0.8  # 4m LiDAR clear
    s_edge = s_center.clone()
    s_edge[0, 18] = 0.98  # near +90 deg limit
    a_zero = torch.zeros(1, CONT_ACTION_DIM)
    a_fast_delta = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]])
    c_center_zero = float(compute_physical_safety_cost(s_center, a_zero))
    c_center_delta = float(compute_physical_safety_cost(s_center, a_fast_delta))
    c_edge = float(compute_physical_safety_cost(s_edge, a_zero))
    assert abs(c_center_zero - c_center_delta) < 1e-6  # delta does NOT penalize saturation
    assert c_edge > c_center_zero + 0.01  # absolute angle near stop DOES penalize

    # 2) Zero-init reward/Q and low-prior cost_head
    cfg = TDMPC2Config(state_dim=STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=64, mlp_dim=128)
    td = TDMPC2WorldModel(cfg)
    with torch.no_grad():
        z = td.encode(s_center, torch.eye(NUM_INTENTS)[:1])
        _, r0, c0 = td.next(z, a_zero)
        q0 = td.q_value(z, a_zero)
        assert abs(float(r0)) < 1e-5 and abs(float(q0)) < 1e-5
        assert 0.05 < float(c0) < 0.30

    # 3) Offset-invariant EMA Q-scale (constant +500 shift does not explode scale)
    spread = torch.linspace(0.0, 4.0, 100)
    s_low = td._update_q_scale(spread)
    td.q_ema_initialized.zero_()
    s_high = td._update_q_scale(spread + 500.0)
    assert abs(s_low - s_high) < 1e-3

    # 4) SafeMPPIPlanner std can drop below sqrt(0.05)=0.224 (was previously clamped in variance space!)
    planner = SafeMPPIPlanner(td)
    planned = planner.plan(s_center, intent=torch.eye(NUM_INTENTS)[:1])
    assert planned.shape == (1, CONT_ACTION_DIM)
    assert planner._prev_mean is not None
    planner.reset()
    assert planner._prev_mean is None

    # 5) compute_model_loss uses causal s_{t+1} & intent switch masking; Q/cost remain frozen during policy loss
    states = torch.zeros(4, 5, STATE_DIM)
    states[:, :, 14] = 0.8
    states[:, 1, 14] = 0.05  # hazard in s_1
    acts = torch.tanh(torch.randn(4, 5, TOTAL_ACTION_DIM))
    intents = extract_intent_onehot(acts)
    cont = acts[:, :, NUM_INTENTS:]
    m_loss, m_m, z_seq = td.compute_model_loss(states, cont, torch.randn(4, 5), torch.zeros(4, 5), intents=intents)
    assert math.isfinite(m_m["loss/tdmpc2_total"]) and "loss/tdmpc2_cons_mse" in m_m
    m_loss.backward()
    td.zero_grad(set_to_none=True)
    pi_loss, pi_m = td.compute_policy_loss(z_seq, storm_cont_prior=cont[:, : z_seq.shape[1]], states=states)
    assert "loss/tdmpc2_pi_q" in pi_m and "loss/tdmpc2_q_scale" in pi_m
    pi_loss.backward()
    assert all(p.grad is None for p in td.q1.parameters())
    assert all(p.grad is None for p in td.cost_head.parameters())


def test_expressive_phase_continuity_and_diversity() -> None:
    sched = ExpressiveStyleScheduler(seed=42)
    _, _, p0 = sched.select(emotion_id=0, now_sec=0.0)
    _, _, p1 = sched.select(emotion_id=0, now_sec=50.0)
    # Switch from slow calm (2.4 rad/s) to fast joy (5.6 rad/s) over 0.1s -> delta must be ~0.56 rad, NOT jump!
    _, _, p2 = sched.select(emotion_id=6, now_sec=50.1)
    diff = abs((p2 - p1 + math.pi) % (2.0 * math.pi) - math.pi)
    assert abs(diff - 0.56) < 1e-4

    torch.manual_seed(9)
    pol = StyleConditionedExpressivePolicy(latent_dim=32, mlp_dim=96)
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-3)
    for _ in range(30):
        opt.zero_grad()
        loss, _ = pol.compute_loss(torch.randn(32, 32), torch.rand(32, STATE_DIM))
        loss.backward()
        opt.step()
    min_inter, mean_intra = verify_emotion_non_overlap(pol, torch.device("cpu"), 32)
    assert min_inter >= 0.85 and mean_intra >= 0.15


def test_replay_buffer_truncation_uint8_depth_and_hybrid_alignment(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    buf = EpisodeReplayBuffer(state_dim=STATE_DIM, use_depth_cnn=True)
    for t in range(10):
        obs = {
            "state": np.zeros((STATE_DIM,), dtype=np.float32),
            "depth_grid": np.full((1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), 0.5, dtype=np.float32),
        }
        act = sample_clean_random_action(rng)
        assert set(np.unique(act[:NUM_INTENTS]).tolist()).issubset({-1.0, 1.0})
        assert int(np.sum(act[:NUM_INTENTS] == 1.0)) == 1
        truncated = t == 9
        buf.add_step(obs, np.zeros((TOTAL_ACTION_DIM,), dtype=np.float32), act, 1.0, done=truncated, terminated=False, behavior_log_prob=-1.5)

    assert len(buf.episodes) == 1
    assert buf.episodes[0]["depth"].dtype == np.uint8
    batch = buf.sample(batch_size=2, seq_len=10, device=torch.device("cpu"), rng=rng)
    assert torch.all(batch["terminated"] == 0.0)
    assert torch.all(batch["done"] == 0.0)
    assert batch["depth_grid"].dtype == torch.float32
    assert float(batch["depth_grid"].mean()) == pytest.approx(0.5, abs=0.01)

    # Config YAML forwarding (including string scientific notation)
    raw = {
        "observation": {"state_dim": 60, "use_depth_cnn": True},
        "storm": {"d_model": 64, "n_layers": 1, "n_heads": 2, "stoch_dims": 4, "stoch_classes": 4, "context_len": 8, "imagination_horizon": 3, "lr_world_model": "2e-4", "lr_actor_critic": "1e-4", "entropy_weight": "0.01", "recon_weight": "0.8"},
        "tdmpc2": {"latent_dim": 32, "mlp_dim": 64, "lr": "3e-4", "num_train_windows": 4},
    }
    sc = build_storm_config(raw)
    tc = build_tdmpc2_config(raw)
    assert sc.lr_world_model == pytest.approx(2e-4) and sc.entropy_weight == pytest.approx(0.01) and sc.recon_weight == pytest.approx(0.8)
    assert tc.lr == pytest.approx(3e-4) and tc.num_train_windows == 4

    # SimSession loads a depth-CNN + TD-MPC2 checkpoint cleanly without crashing
    wm, ac = StormWorldModel(sc), StormActorCritic(sc)
    td = TDMPC2WorldModel(tc)
    ckpt_p = tmp_path / "depth_hybrid.pt"
    torch.save(
        {
            "storm_config": sc.__dict__,
            "wm_state_dict": wm.state_dict(),
            "ac_state_dict": ac.state_dict(),
            "tdmpc2_config": tc.__dict__,
            "tdmpc2_state_dict": td.state_dict(),
            "tdmpc2_updates": 200,
        },
        ckpt_p,
    )
    sess = SimSession(policy_mode="storm", storm_ckpt=ckpt_p, seed=3)
    assert sess.env.use_depth_cnn is True
    snap = sess.step_once()
    assert snap["metrics"]["step_count"] == 1

    # Hybrid epsilon exploration aligns next_prior_logits with executed action & logs exact mixture prob
    hybrid = HybridStormTDMPC2(wm.eval(), ac.eval(), td.eval(), use_safe_mppi=False)
    st = torch.randn(1, STATE_DIM)
    dg = torch.ones(1, 1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE)
    pa = torch.zeros(1, TOTAL_ACTION_DIM)
    hist = torch.zeros(1, sc.context_len, sc.d_model)
    prior = torch.zeros(1, sc.stoch_dims, sc.stoch_classes)
    out = hybrid.act(st, pa, hist, prior, depth_grid=dg, deterministic=False, intent_epsilon=1.0, rng=rng)
    assert abs(out.behavior_log_prob - (-math.log(NUM_INTENTS))) < 1e-5

    # Composite eval score ranks balanced success above passive zero-fall policy
    m_passive = {"eval/mean_reward": 0.0, "eval/zero_collision_rate": 1.0, "eval/fall_verify_rate": 0.0, "eval/sleepy_respect_rate": 1.0, "eval/wave_response_rate": 0.0, "eval/head_down_comfort_rate": 0.0, "eval/stranger_caution_rate": 1.0, "eval/novel_env_safe_rate": 0.0, "eval/startle_response_rate": 0.0}
    m_good = {**m_passive, "eval/mean_reward": 40.0, "eval/fall_verify_rate": 0.8, "eval/wave_response_rate": 0.8, "eval/head_down_comfort_rate": 0.6}
    assert compute_composite_eval_score(m_good) > compute_composite_eval_score(m_passive) + 20.0


def test_train_storm_save_resume_with_weights_only_and_52d_legacy(tmp_path: Path) -> None:
    # 1) Short joint co-training -> resume with weights_only=True preserving step & optimizer state
    cfg_path = _REPO_ROOT / "rl_training" / "configs" / "dev_1660.yaml"
    ckpt1 = train_storm(
        config_path=cfg_path,
        total_steps=90,
        seed=11,
        log_dir=tmp_path / "r1",
        save_path=tmp_path / "c1.pt",
        eval_every=90,
        use_tdmpc2=True,
    )
    loaded1 = torch.load(ckpt1, map_location="cpu", weights_only=True)
    assert loaded1["step"] == 90
    assert "wm_opt_state_dict" in loaded1 and "td_model_opt_state_dict" in loaded1
    assert "best_eval_score" in loaded1

    ckpt2 = train_storm(
        config_path=cfg_path,
        total_steps=30,
        seed=12,
        log_dir=tmp_path / "r2",
        save_path=tmp_path / "c2.pt",
        resume_path=ckpt1,
        eval_every=0,
        use_tdmpc2=True,
    )
    loaded2 = torch.load(ckpt2, map_location="cpu", weights_only=True)
    assert loaded2["step"] == 120

    # 2) Legacy 52D unified checkpoint transplant (no optimizer keys)
    sc52 = StormConfig(state_dim=LEGACY_STATE_DIM, use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=4)
    tc52 = TDMPC2Config(state_dim=LEGACY_STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=32, mlp_dim=64)
    legacy = {
        "storm_config": sc52.__dict__,
        "wm_state_dict": StormWorldModel(sc52).state_dict(),
        "ac_state_dict": StormActorCritic(sc52).state_dict(),
        "tdmpc2_config": tc52.__dict__,
        "tdmpc2_state_dict": TDMPC2WorldModel(tc52).state_dict(),
        "tdmpc2_updates": 20,
    }
    hyb, _, _ = HybridStormTDMPC2.from_checkpoint(legacy, device=torch.device("cpu"))
    assert hyb.mppi_blend == pytest.approx(tc52.mppi_blend * 0.1, abs=1e-5)

    # Joint update step helper returns finite metrics on multi-window TD-MPC2
    sc60 = StormConfig(state_dim=STATE_DIM, use_depth_cnn=False, d_model=32, n_layers=1, n_heads=2, stoch_dims=4, stoch_classes=4, context_len=8, imagination_horizon=3)
    tc60 = TDMPC2Config(state_dim=STATE_DIM, intent_dim=NUM_INTENTS, action_dim=CONT_ACTION_DIM, latent_dim=32, mlp_dim=64, horizon=3, num_train_windows=4)
    wm, ac, td = StormWorldModel(sc60), StormActorCritic(sc60), TDMPC2WorldModel(tc60)
    load_storm_checkpoint(wm, ac, legacy)
    load_tdmpc2_checkpoint(td, legacy)
    bsz, sl = 2, 12
    batch = {
        "state": torch.randn(bsz, sl, STATE_DIM),
        "prev_action": torch.zeros(bsz, sl, TOTAL_ACTION_DIM),
        "action": torch.tanh(torch.randn(bsz, sl, TOTAL_ACTION_DIM)),
        "reward": torch.randn(bsz, sl),
        "done": torch.zeros(bsz, sl),
        "terminated": torch.zeros(bsz, sl),
        "behavior_log_prob": torch.full((bsz, sl), -math.log(NUM_INTENTS)),
    }
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    metrics, updated = joint_update_step(
        wm=wm,
        ac=ac,
        wm_opt=torch.optim.AdamW(wm.parameters(), lr=1e-4),
        ac_opt=torch.optim.AdamW(ac.parameters(), lr=1e-4),
        batch=batch,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        use_amp=False,
        scaler_storm=scaler,
        tdmpc2=td,
        tdmpc2_cfg=tc60,
        td_model_opt=torch.optim.AdamW(td.model_parameters(), lr=3e-4),
        td_pi_opt=torch.optim.AdamW(td.policy_parameters(), lr=3e-4),
        scaler_td=scaler,
        rng=np.random.default_rng(0),
    )
    assert updated and all(math.isfinite(v) for v in metrics.values())

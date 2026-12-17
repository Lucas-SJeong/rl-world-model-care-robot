# Mobi

World-model and reinforcement-learning stack for an expressive domestic care robot built on ROS 2 Jazzy, Jetson Orin Nano, TurtleBot3 Waffle Pi, STM32, and ESP32-S3.

English · [한국어](./README.ko.md) · Mirrored from [carebot-team/care-robot](https://github.com/carebot-team/care-robot) (all branches preserved)  
**My role:** World Model & RL Lead — active codebase in [`rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) on [`feat/care_rl-world-model`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./cad/concept/img/B_iso.png" alt="Mobi exterior shell concept" width="100%" /><br />
      <sub><b>Exterior Shell Concept</b> — rounded enclosure &amp; face visor</sub>
    </td>
    <td width="50%" align="center">
      <img src="./cad/concept/img/0_now.png" alt="Mobi translucent OpenSCAD assembly" width="100%" /><br />
      <sub><b>OpenSCAD Assembly</b> — 4-tier stack, D435, LiDAR &amp; 6-axis servos</sub>
    </td>
  </tr>
</table>

---

## Architecture

Sensors run at mismatched rates (RealSense D435 vision, touch/IMU MCUs, 2D LiDAR, microphone/LLM). Rather than blocking on the slowest stream, [`StateAggregator`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/state_aggregator.py) fuses incoming messages into a lock-free 10 Hz whiteboard with per-sensor freshness (`obs_age`). Training code lives in `rl_training/` separately from `ros2_ws/` so PyTorch dependencies stay off the edge `colcon` workspace.

```text
  RealSense D435 · 2D LiDAR · STM32 (Touch/IMU) · ESP32-S3 · Mic / VLM / LLM
                                   │
                                   ▼
                  StateAggregator (10 Hz, lock-free)
             60D POMDP (52D core + 8D Gemma VLM v2) + 64×64 grid
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
           STORM v2 World Model           TD-MPC2 + Safe-MPPI*
           Causal Transformer             Intent-cond. SimNorm dynamics
           32×32 latents, H=12–15         Causal next-state safety cost
           Two-hot symlog + V-trace       H=4–5, N=128–512 + 6-DOF expr.
           KL surprise → caution          (jointly co-trained w/ STORM)
                    └──────────────┬──────────────┘
                                   ▼
            SafetyShield (physical_safety_only=True default)
          lifted/tilt >=21° · LiDAR <0.38m · dialogue · CAD clamps
                                   │
                                   ▼
        ROS 2 care_interfaces v1 → /emotion/action · /robot/expression
```
<sub>* <code>HybridStormTDMPC2</code> jointly co-trains and runs STORM v2 + TD-MPC2 Safe-MPPI + the 6-DOF expressive actor in PyTorch during 2D/Gazebo training and evaluation. The Jetson Orin ROS 2 bridge (<code>care_policy_node.py</code>) currently deploys the decoder-free STORM ONNX Runtime policy only.</sub>

## World Model & Reinforcement Learning

### STORM v2 — High-Level Policy & Online Surprise
[`world_model/storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/storm.py) · [`algorithms/train_storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_storm.py)

- **Backbone & numerical stability:** Pre-Norm Causal Transformer (`d_model=512`, 4 layers, 8 heads, `context=64`; `d_model=256` dev config) over `32×32` discrete stochastic latents, optional `1×64×64` egocentric depth/occupancy CNN, Gaussian-NLL ($\tfrac{1}{2}\sum_i w_i (\hat{s}_i - s_i)^2$) salience-weighted 60D reconstruction, and DreamerV3 41-bin **two-hot `symlog`** reward/value heads (zero-initialized outputs; `symexp`, two-hot CE, KL, and softmax computed in FP32 to prevent `fp16`/`bf16` overflow).
- **ONNX-safe attention & padding alignment:** Explicit `matmul` + additive causal masking with automatic **left-aligned zero-padding masking** (`_prepare_transformer_inputs`), so zero-initialized episode prefixes ($[0, \dots, 0, t_0]$) receive `pos_emb[0]` and match training/imagination parity without changing static ONNX inputs.
- **Full-context imagination & V-trace RL:** Runs $K = 8$ stratified parallel imagination rollouts ($H = 10\text{–}15$, $\gamma = 0.99$, $\lambda = 0.95$) preserving full aligned causal prefixes (`min(context_len, seq_len)`), cumulative continue discounting ($\prod_{j \lt t} \gamma \cdot \mathrm{cont}_j$), slow EMA target critic regularization, and DreamerV3 **EMA 5–95% return scaling** over 1% unimix discrete intents + Jacobian-corrected squashed Gaussian continuous actions. Grounded with **V-trace** off-policy correction (using logged exact behavior discrete log-probs) and `pos_frac`-scaled AWR on real replay transitions (`terminated` strictly separated from time-limit `truncated`).
- **Real-time KL surprise:** `StormDeployPolicy` strips the decoder while retaining `prior_head`, outputting the 11D action alongside posterior-vs-prior KL divergence (`wm_surprise`) to drive novelty/caution. During training/eval, warmup ($\lbrace -1, +1 \rbrace$ one-hot intents) and $\varepsilon$-greedy exploration execute *before* `next_prior_logits` prediction, and tick-0 zero-prior spikes are skipped.

### TD-MPC2, Safe-MPPI & 6-DOF Expressive Motion
[`world_model/tdmpc2.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/tdmpc2.py) · [`world_model/hybrid.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/hybrid.py) · [`world_model/expressive_motion.py`](https://github.com/Lucas-SJeong/rl-world-model/blob/feat/care_rl-world-model/rl_training/world_model/expressive_motion.py)

- **Joint co-training (`HybridStormTDMPC2`):** Shared [`joint_update_step`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/hybrid.py) trains STORM v2 and intent-conditioned TD-MPC2 simultaneously from the same replay batch using separate `GradScaler`s and **multi-window slicing** (`num_train_windows = 6` windows per sequence).
- **SimNorm dynamics & causal safety cost:** Decoder-free SimNorm(8) latent dynamics (per-simplex consistency scaling with intent-switch masking), two-hot twin-Q with TD3 target policy smoothing, and an offset-invariant **EMA 5–95% Q-scale** policy prior anchored softly to STORM's continuous mean. `cost_head` predicts strictly **causal next-state ($s_{t+1}$)** safety risk (LiDAR proximity, stranger crowding with Gemma rapport relief and fall-urgency attenuation, visual hazard score, and absolute $\lvert \mathrm{obs}[18] \rvert$ neck-yaw saturation), while unobserved action jerk is penalized explicitly inside MPPI rather than double-counted.
- **Constraint-Aware Safe-MPPI:** Warm-started by STORM's continuous prior, TD-MPC2's $\pi(z)$, and the shifted previous-tick plan mean ($H = 4$, $N = 128$ on 4060; $H = 5$, $N = 512$ on 4070s), featuring caution-adaptive safety weights, terminal safety-cost evaluation, scale-normalized elite softmax, and proper `std`-space clamping ($[0.05, 0.80]$). Maturity-gated blending (`mppi_blend = 0.80`) is respected consistently in training and evaluation.
- **Expressive 6-DOF actor:** `StyleConditionedExpressivePolicy` blends 9 disjoint organic emotion anchors (driven by `OrganicEmotionEngine` & `ProbabilisticAffectiveEngine`), 3 communicative stances (`none`, `affirm`, `refuse`), and $K = 4$ styles with a DIAYN discriminator, 50/50 L/R lateral mirroring, and continuous integrated phase ($\phi \leftarrow (\phi + \Delta t \cdot \omega) \bmod 2\pi$) to avoid cadence jumps.

### State, Action & Safety Shield
[`common/schema.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/schema.py) · [`common/safety_shield.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/safety_shield.py) · [`common/elder_belief.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/elder_belief.py)

- **60D POMDP state:** 52D core (9 VLM user actions & 6 facial emotions, STM32/ESP32 tactile & IMU events, per-person/spatial familiarity, online `wm_surprise`, vigilance `caution`, acoustic startle & name-call DOA) + **8D Gemma VLM v2** channels (`obs[52..59]`: 12 s freshness gate, `owner_visitor_rapport`, `fall_semantic_conf`, `person_intent_to_robot`, `vlm_appearance_match`, `scene_social_tone`, `visual_hazard_score`, `room_semantic_code`), with TV/mirror ghost filtering and **lossless `52D → 60D` checkpoint transplantation**.
- **11D hybrid action:** 6 discrete intents (`WAIT`, `APPROACH_FRONT`, `KEEP_DISTANCE_OBSERVE`, `INITIATE_GREETING`, `CHECK_FALL_AROUND`, `SEEK_COVER_OR_COWER`) + 5 continuous parameters (`dist_offset`, `neck_yaw_delta`, `neck_pitch_delta`, `expressiveness`, `motion_speed_scale`), mapped to 17 ESP32 LVGL expressions, 6 moods, and 9 gestures.
- **Pure-RL SafetyShield (`physical_safety_only=True` default):** Keeps high-level intent selection under the RL policy while enforcing hard physical limits (legacy behavioral overrides remain available via `physical_safety_only=False`).

| Priority | Trigger | Deterministic Behavior |
| :---: | :--- | :--- |
| **P0** | STM32 `lifted` or `tilted >= 21°` *(21.7° CAD tip margin)* | Immediate wheel stop, servo torque release, `surprised` face |
| **P1** | `FallEvent.CONFIRMED` *(when `delegate_confirmed_fall=True`)* | Hand off control cleanly to deterministic `fall_response.py` |
| **P2** | LiDAR `< 0.38 m` *(emergency `< 0.31 m`)* | Hard forward block and wheel stop; caution scales motion style/speed |
| **P3** | Active dialogue or `< 2 min` cooldown | Lock out proactive greetings |
| **P4** | STS3215 CAD joint limits & slew rate | Clamp neck (`yaw ±90° / ±1.57 rad`, `pitch -35°..+30° / -0.61..+0.52 rad`) |

### Sim-to-Real, Export & Verification
- **Shared-contract simulators:** 2D living-room Gymnasium env ([`care_sim_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/care_sim_env.py), 8 evaluation personas + `emotion_showcase`, Web/Tk/GIF viewer supporting `use_depth_cnn=True` & TD-MPC2 checkpoints) and 3D Gazebo Harmonic env ([`gazebo_care_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/gazebo_care_env.py)) sharing `StateAggregator`, `SafetyShield`, and non-oracle `ElderBeliefTracker`.
- **Replay, resume & checkpointing:** `EpisodeReplayBuffer` stores `64×64` depth grids quantized as `uint8` (~4× lower RAM, ~2.0 GB vs ~7.9 GB for 3,000 episodes). Checkpoints save `step`, `best_eval_score`, and optimizer states (`weights_only=True` compatible) for seamless `--resume`, selecting `*_best.pt` via `eval/composite_score` (60% mean 7-task success, 20% zero-collision rate, 20% $\tanh(\bar{r}/100)$ for mean reward $\bar{r}$, scaled by 100).
- **ONNX & ROS 2 bridge:** [`export_onnx.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/export/export_onnx.py) exports static opset-17 ONNX verified to $\lt 10^{-4}$ parity against PyTorch (measured $\approx 2.1 \times 10^{-6}$ vector / $\approx 7.2 \times 10^{-7}$ Depth CNN). [`care_policy_node.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/ros2_bridge/care_policy_node.py) supports Shadow Mode and anonymized RLPD `.npz` logging with freshness-checked reward proxies.
- **Baselines & tests:** SB3 PPO baseline ([`train_ppo.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_ppo.py)) and **42 `pytest` items** ([`tests/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training/tests)): 27 self-contained tests (`test_pipeline.py`, `test_world_model_improvements.py`, and mock Gazebo tests) plus 15 multi-room Gazebo tests requiring the `lidar_wander` world assets from `feat/gazebo-world`.

---

## Hardware & CAD

Mechanical assembly is written parametrically in OpenSCAD ([`cad/assembly.scad`](./cad/assembly.scad), 18 printable parts in [`cad/README.md`](./cad/README.md)) on top of a 4-tier TurtleBot3 Waffle Plate stack (**454 mm** tall, **4.7 kg** total / 2.9 kg upper body, **21.7°** forward tip margin, **0** part interferences, **35° down / 30° up** neck pitch clearance).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./cad/img/arm_pose.png" alt="Mobi articulated arm kinematics and internal stack" width="100%" /><br />
      <sub><b>Internal Stack &amp; Arms</b> — pitch 40°, abduction 60°</sub>
    </td>
    <td width="50%" align="center">
      <img src="./cad/img/assembly_side.png" alt="Mobi side orthographic section" width="100%" /><br />
      <sub><b>Side Section</b> — 4-tier electronics stack (454 mm · 4.7 kg)</sub>
    </td>
  </tr>
</table>

| Node | Hardware | Responsibilities |
| :--- | :--- | :--- |
| **Training & LLM PC** | RTX 4070 Super 12GB (also 4060 / 1660) | BF16 STORM v2 × TD-MPC2 co-training, real-time Gemma VLM / Qwen3-VL & Kanana LLM |
| **On-Board Compute** | NVIDIA Jetson Orin Nano 8GB (Ubuntu 24.04, ROS 2 Jazzy) | STORM ONNX Runtime policy (`~0.3 GB`), YOLO11n-pose, YuNet/SFace, HSEmotion, STT/TTS, Nav2 |
| **Mobile Base** | TurtleBot3 Waffle Pi (Raspberry Pi + 2D LiDAR) | Differential drive, `/scan`, `/odom` |
| **MCUs & Actuators** | ESP32-S3 · STM32 Nucleo-F411RE · 6× STS3215 · RealSense D435 | 4.3" LVGL face & head touch (ESP32), body touch & MPU-6050 IMU (STM32), 2-axis neck & dual 2-axis arms |

---

## Repository Layout

| Path / Branch | Contents |
| :--- | :--- |
| [`feat/care_rl-world-model` → `rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) | **World Model & RL stack:** STORM v2, TD-MPC2, `HybridStormTDMPC2`, 6-DOF expressive actor, PPO, `StateAggregator`, `SafetyShield`, `ElderBeliefTracker`, 2D/Gazebo envs, ONNX export, ROS 2 bridge ([`MODEL_SPEC.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/MODEL_SPEC.md)) |
| [`cad/`](./cad/) | Parametric OpenSCAD assembly, 18 printable brackets/enclosures, shell concepts |
| [`ros2_ws/src/`](./ros2_ws/src/) | ROS 2 Jazzy packages (`care_interfaces`, `care_bringup`, `care_emotion`, `care_interaction`, `care_hardware`) |
| [`AI/`](./AI/) | Edge vision, TensorRT fall detection, Whisper STT, Kanana/Qwen runtime & dashboard |
| [`firmware/`](./firmware/) | `esp32_face` (LVGL UI + PC simulator) and `nucleo_body` STM32 firmware |
| [`docs/architecture.md`](./docs/architecture.md) | System-wide `care_interfaces` v1 topic contract & wiring spec |
| [`feat/gazebo-world`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/gazebo-world) | 3D Gazebo house worlds, Waffle SDF, and C++ controllers |

## Quick Start

```bash
git checkout feat/care_rl-world-model

# Verify GPU / ONNX Runtime
python rl_training/scripts/check_env.py

# Launch 2D living-room simulator (http://127.0.0.1:8095)
python rl_training/scripts/visualize_sim.py --mode web --port 8095

# Train STORM v2 × TD-MPC2 jointly (BF16; use train_4060.yaml on 8GB GPUs) and export ONNX
python rl_training/algorithms/train_storm.py \
  --config rl_training/configs/train_4070s.yaml \
  --total-steps 200000 --eval-every 10000 --auto-export-onnx \
  --log-dir rl_training/runs/storm_4070s \
  --save-path rl_training/checkpoints/storm_4070s.pt

# Run 8-scenario evaluation scorecard & self-contained unit/regression tests
python rl_training/scripts/eval_storm.py \
  --checkpoint rl_training/checkpoints/storm_4070s_best.pt --episodes-per-persona 5
pytest rl_training/tests/test_pipeline.py rl_training/tests/test_world_model_improvements.py -v
```

Full multi-GPU configs and WSL2 ROS 2 Jazzy + Gazebo setup: [`rl_training/README.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/README.md).

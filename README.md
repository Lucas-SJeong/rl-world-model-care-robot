# Mobi

World-model and reinforcement-learning stack for an expressive domestic care robot built on **ROS 2 Jazzy**, **Jetson Orin Nano**, **TurtleBot3 Waffle Pi**, **STM32**, and **ESP32-S3**.

English · [한국어](./README.ko.md) · Mirrored from [carebot-team/care-robot](https://github.com/carebot-team/care-robot) *(all branches preserved)*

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

> [!NOTE]
> **My Role — World Model &amp; RL Lead:** Active development lives in [`rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) on branch [`feat/care_rl-world-model`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model).  
> During 2D/Gazebo training and evaluation, `HybridStormTDMPC2` runs **STORM + TD-MPC2 Safe-MPPI + the 6-DOF expressive actor** jointly in PyTorch. The Jetson Orin ROS 2 bridge (`care_policy_node.py`) currently deploys the **decoder-free STORM ONNX Runtime policy only**.

<p align="center">
  <a href="#1-system-architecture">Architecture</a> ·
  <a href="#2-world-model--reinforcement-learning">World Model &amp; RL</a> ·
  <a href="#3-state-action--safety-shield">State &amp; Safety</a> ·
  <a href="#4-hardware--cad">Hardware &amp; CAD</a> ·
  <a href="#5-repository-layout">Layout</a> ·
  <a href="#6-quick-start">Quick Start</a>
</p>

| Control Rate | State Space | Action Space | RL Stack | Edge Target |
| :---: | :---: | :---: | :---: | :---: |
| **10 Hz** *(async)* | **60D** POMDP + `64×64` grid | **11D** hybrid + **6-DOF** motion | **STORM × TD-MPC2** | **Jetson Orin Nano 8GB** |

---

## 1. System Architecture

Sensors operate at mismatched rates (RealSense D435, 2D LiDAR, touch/IMU MCUs, microphone, and VLM/LLM). Rather than blocking on the slowest stream, [`StateAggregator`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/state_aggregator.py) fuses incoming messages into a **lock-free 10 Hz whiteboard** with per-sensor freshness (`obs_age`). Training code sits inside `rl_training/` separately from `ros2_ws/` so PyTorch stays off the edge `colcon` workspace.

```mermaid
flowchart TB
    SENS["Sensors & Perception<br/>RealSense D435 · 2D LiDAR · STM32 (Touch/IMU) · ESP32-S3 · Mic / VLM / LLM"]
    AGG["StateAggregator (10 Hz, lock-free)<br/>60D POMDP (52D core + 8D Gemma VLM) + 64×64 depth grid"]

    subgraph HYBRID["HybridStormTDMPC2 (PyTorch joint training & eval)"]
        direction LR
        STORM["STORM World Model<br/>Causal Transformer (32×32 latents)<br/>Imagination AC + V-trace · KL surprise"]
        TDMPC["TD-MPC2 + Safe-MPPI<br/>Intent-cond. SimNorm(8) dynamics<br/>Causal next-state safety cost · 6-DOF actor"]
    end

    SHIELD["SafetyShield (physical_safety_only=True default)<br/>Lifted / tilt ≥ 21° · LiDAR &lt; 0.38 m · Dialogue lock · CAD clamps"]
    ROS["ROS 2 care_interfaces v1<br/>/emotion/action · /robot/expression · /emotion/state"]

    SENS --> AGG
    AGG --> STORM
    AGG --> TDMPC
    STORM -.->|"intent / prior"| TDMPC
    STORM -->|"Orin ONNX Runtime"| SHIELD
    TDMPC -->|"PyTorch eval"| SHIELD
    SHIELD --> ROS
```

---

## 2. World Model &amp; Reinforcement Learning

| Module | Source | Role | Core Design |
| :--- | :--- | :--- | :--- |
| **STORM** | [`world_model/storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/storm.py) | High-level world model, policy &amp; online surprise | Pre-Norm Causal Transformer, `32×32` discrete latents, two-hot `symlog`, V-trace |
| **TD-MPC2** | [`world_model/tdmpc2.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/tdmpc2.py) | Continuous dynamics, Q-value &amp; safety cost | Intent-conditioned `SimNorm(8)`, two-hot twin-Q, causal next-state cost head |
| **Safe-MPPI** | [`world_model/tdmpc2.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/tdmpc2.py) | Constraint-aware continuous control | Warm-started from STORM, TD-MPC2 $\pi(z)$, and shifted prior plan (`mppi_blend = 0.80`) |
| **Expressive Actor** | [`world_model/expressive_motion.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/expressive_motion.py) | 6-DOF neck &amp; arm body language | 9 emotion anchors, 3 stances, $K = 4$ DIAYN styles, L/R mirroring |
| **Hybrid Trainer** | [`world_model/hybrid.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/hybrid.py) | Joint co-training &amp; rollout coordination | Shared `joint_update_step`, separate `GradScaler`s, 6-window TD-MPC2 slicing |
| **ElderBeliefTracker** | [`common/elder_belief.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/elder_belief.py) | Non-oracle person location belief | Fuses vision memory, acoustic DOA, and STORM prior rollouts |

### STORM — High-Level Policy &amp; Online Surprise
- **Backbone:** Pre-Norm Causal Transformer (`d_model = 512`, 4 layers, 8 heads, `context = 64`) over `32×32` discrete stochastic latents, optional `1×64×64` egocentric depth/occupancy CNN, salience-weighted 60D reconstruction, and 41-bin **two-hot `symlog`** reward/value heads (FP32 head/loss math).
- **ONNX-safe causal attention:** Explicit `matmul` + additive causal masking with left-aligned zero-padding masks so episode prefixes map cleanly to `pos_emb[0]` with static ONNX shapes.
- **Imagination &amp; off-policy grounding:** Runs $K = 8$ parallel imagination rollouts ($H = 10\text{–}15$, $\gamma = 0.99$, $\lambda = 0.95$) with full causal prefixes, slow EMA target critic regularization, and EMA 5–95% return scaling, paired with **V-trace** and AWR on real replay transitions (`terminated` separated from `truncated`).
- **Real-time KL surprise:** `StormDeployPolicy` strips the observation decoder while keeping `prior_head`, outputting the 11D action and posterior-vs-prior KL divergence (`wm_surprise`) to drive novelty and caution.

### TD-MPC2, Safe-MPPI &amp; 6-DOF Expressive Motion
- **Dynamics &amp; safety cost:** Decoder-free `SimNorm(8)` latent dynamics with intent-switch masking and TD3-smoothed twin-Q. `cost_head` predicts **causal next-state ($s_{t+1}$)** risk across LiDAR proximity, stranger crowding (modulated by rapport and fall urgency), visual hazards, and neck-yaw saturation ($\lvert \mathrm{obs}[18] \rvert$); action jerk is penalized inside MPPI.
- **Safe-MPPI planning:** Caution-adaptive safety weights, terminal safety cost, scale-normalized elite softmax, and `std`-space clamping ($[0.05, 0.80]$), with maturity-gated blending (`mppi_blend = 0.80`).
- **Expressive 6-DOF actor:** `StyleConditionedExpressivePolicy` blends 9 organic emotion anchors, 3 communicative stances (`none`, `affirm`, `refuse`), and $K = 4$ styles regularized by a DIAYN discriminator with continuous integrated phase.

### Sim-to-Real, Export &amp; Verification
- **Shared-contract simulators:** 2D living-room Gymnasium env ([`care_sim_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/care_sim_env.py), 8 evaluation personas + Web/Tk/GIF viewer) and 3D Gazebo Harmonic env ([`gazebo_care_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/gazebo_care_env.py)) sharing `StateAggregator`, `SafetyShield`, and `ElderBeliefTracker`.
- **Replay &amp; checkpointing:** `EpisodeReplayBuffer` stores `64×64` depth grids as quantized `uint8`. Checkpoints persist `step`, `best_eval_score`, and optimizer states (`weights_only=True`), selecting `*_best.pt` by composite evaluation score; `52D → 60D` checkpoint loading is supported.
- **ONNX &amp; ROS 2 bridge:** [`export_onnx.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/export/export_onnx.py) exports static opset-17 STORM ONNX verified to $\lt 10^{-4}$ max-abs parity against PyTorch. [`care_policy_node.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/ros2_bridge/care_policy_node.py) adds Shadow Mode and anonymized RLPD `.npz` logging.
- **Baselines &amp; tests:** SB3 PPO baseline ([`train_ppo.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_ppo.py)) and **42 `pytest` items** ([`tests/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training/tests)): 27 self-contained tests plus 15 multi-room Gazebo tests using `lidar_wander` assets from `feat/gazebo-world`.

| Config | Target GPU | Precision / Batch | STORM Backbone | Safe-MPPI ($H$, $N$) |
| :--- | :--- | :---: | :---: | :---: |
| `dev_1660.yaml` | GTX 1660 6GB | `fp16` / 8 | `d_model=256`, `16×16`, `ctx=32`, vector | `H = 3`, `N = 64` |
| `train_4060.yaml` | RTX 4060 8GB | `bf16` / 16 | `d_model=512`, `32×32`, `ctx=64`, +Depth CNN | `H = 4`, `N = 128` |
| `train_4070s.yaml` | RTX 4070 Super 12GB | `bf16` / 32 | `d_model=512`, `32×32`, `ctx=64`, +Depth CNN | `H = 5`, `N = 512` |

<details>
<summary><b>Mathematical &amp; Training Details</b></summary>

- **Salience-weighted reconstruction:** Gaussian-NLL scale $\tfrac{1}{2}\sum_i w_i (\hat{s}_i - s_i)^2$ over the 60D state vector, with zero-initialized two-hot reward/value heads.
- **Left-aligned prefix &amp; warmup:** `_prepare_transformer_inputs` aligns zero-padded prefixes $[0, \dots, 0, t_0]$ to `pos_emb[0]`. Warmup ($\lbrace -1, +1 \rbrace$ one-hot intents) and $\varepsilon$-greedy exploration run before `next_prior_logits` prediction; tick-0 prior surprise is skipped.
- **Imagination weighting:** Cumulative continue discount $\prod_{j \lt t} \gamma \cdot \mathrm{cont}_j$, 1% unimix discrete intents, and Jacobian-corrected squashed Gaussian continuous actions, with `pos_frac`-scaled AWR on real replay transitions.
- **Expressive phase integration:** Continuous angular update $\phi \leftarrow (\phi + \Delta t \cdot \omega) \bmod 2\pi$ to keep cadence smooth across emotion transitions.
- **Composite checkpoint score (`eval/composite_score`):** $`S = 100 \bigl(0.60\,\bar{s}_{\text{task}} + 0.20\,r_{\text{no-col}} + 0.20\,\tanh(\bar{r}/100)\bigr)`$, where $`\bar{s}_{\text{task}}`$ is mean 7-task success, $`r_{\text{no-col}}`$ is zero-collision rate, and $\bar{r}$ is mean episode reward.

</details>

---

## 3. State, Action &amp; Safety Shield

- **60D POMDP State:** 52D core (user actions, facial emotions, STM32/ESP32 touch &amp; IMU, per-person/spatial familiarity, `wm_surprise`, `caution`, acoustic startle &amp; name-call DOA) + **8D Gemma VLM** channels (`obs[52..59]`) with a 12 s freshness gate and TV/mirror ghost filtering.
- **11D Hybrid Action:** **6 discrete intents** + **5 continuous motion parameters**, mapped to **17** ESP32 LVGL expressions, **6** moods, and **9** gestures.

<details>
<summary><b>Exact State Channels (8D VLM) &amp; 11D Action Dimensions</b></summary>

- **Gemma VLM (`obs[52..59]`):** freshness gate (`12 s` linear decay), `owner_visitor_rapport`, `fall_semantic_conf`, `person_intent_to_robot`, `vlm_appearance_match`, `scene_social_tone`, `visual_hazard_score`, `room_semantic_code`.
- **Discrete intents (6):** `WAIT`, `APPROACH_FRONT`, `KEEP_DISTANCE_OBSERVE`, `INITIATE_GREETING`, `CHECK_FALL_AROUND`, `SEEK_COVER_OR_COWER`.
- **Continuous parameters (5):** `dist_offset`, `neck_yaw_delta`, `neck_pitch_delta`, `expressiveness`, `motion_speed_scale`.

</details>

[`SafetyShield`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/safety_shield.py) defaults to `physical_safety_only=True`, leaving high-level intent selection to the RL policy while enforcing hard physical limits *(legacy behavioral overrides remain selectable via `physical_safety_only=False`)*:

| Priority | Trigger | Deterministic Behavior |
| :---: | :--- | :--- |
| **P0** | STM32 `lifted` or `tilted >= 21°` *(21.7° CAD tip margin)* | Immediate wheel stop, servo torque release, `surprised` face |
| **P1** | `FallEvent.CONFIRMED` *(when `delegate_confirmed_fall=True`)* | Hand off control to deterministic `fall_response.py` |
| **P2** | LiDAR `< 0.38 m` *(emergency `< 0.31 m`)* | Hard forward block and wheel stop; caution scales speed/style |
| **P3** | Active dialogue or `< 2 min` cooldown | Lock out proactive greetings |
| **P4** | STS3215 CAD joint limits &amp; slew rate | Clamp neck (`yaw ±90° / ±1.57 rad`, `pitch -35°..+30° / -0.61..+0.52 rad`) |

---

## 4. Hardware &amp; CAD

Parametric OpenSCAD assembly ([`cad/assembly.scad`](./cad/assembly.scad), 18 printable parts in [`cad/README.md`](./cad/README.md)) on a 4-tier TurtleBot3 Waffle Plate stack: **454 mm** tall, **4.7 kg** total (2.9 kg upper body), **21.7°** forward tip margin, **0** part interferences, and **35° down / 30° up** neck pitch clearance.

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
| **Training &amp; LLM PC** | RTX 4070 Super 12GB *(also 4060 / 1660)* | BF16 STORM × TD-MPC2 co-training, Gemma VLM / Qwen3-VL &amp; Kanana LLM |
| **On-Board Compute** | NVIDIA Jetson Orin Nano 8GB *(Ubuntu 24.04, ROS 2 Jazzy)* | STORM ONNX Runtime policy (`~0.3 GB`), YOLO11n-pose, YuNet/SFace, HSEmotion, STT/TTS, Nav2 |
| **Mobile Base** | TurtleBot3 Waffle Pi *(Raspberry Pi + 2D LiDAR)* | Differential drive, `/scan`, `/odom` |
| **MCUs &amp; Actuators** | ESP32-S3 · STM32 Nucleo-F411RE · 6× STS3215 · RealSense D435 | 4.3" LVGL face &amp; head touch (ESP32), body touch &amp; MPU-6050 IMU (STM32), 2-axis neck &amp; dual 2-axis arms |

---

## 5. Repository Layout

| Path / Branch | Contents |
| :--- | :--- |
| [`feat/care_rl-world-model` → `rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) | **World Model &amp; RL stack:** STORM, TD-MPC2, `HybridStormTDMPC2`, 6-DOF expressive actor, PPO, `StateAggregator`, `SafetyShield`, `ElderBeliefTracker`, 2D/Gazebo envs, ONNX export, ROS 2 bridge ([`MODEL_SPEC.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/MODEL_SPEC.md)) |
| [`cad/`](./cad/) | Parametric OpenSCAD assembly, 18 printable brackets/enclosures, shell concepts |
| [`ros2_ws/src/`](./ros2_ws/src/) | ROS 2 Jazzy packages (`care_interfaces`, `care_bringup`, `care_emotion`, `care_interaction`, `care_hardware`) |
| [`AI/`](./AI/) | Edge vision, TensorRT fall detection, Whisper STT, Kanana/Qwen runtime &amp; dashboard |
| [`firmware/`](./firmware/) | `esp32_face` (LVGL UI + PC simulator) and `nucleo_body` STM32 firmware |
| [`docs/architecture.md`](./docs/architecture.md) | System-wide `care_interfaces` v1 topic contract &amp; wiring spec |
| [`feat/gazebo-world`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/gazebo-world) | 3D Gazebo house worlds, Waffle SDF, and C++ controllers |

---

## 6. Quick Start

```bash
git checkout feat/care_rl-world-model

# Verify GPU & ONNX Runtime
python rl_training/scripts/check_env.py

# Launch 2D living-room simulator (http://127.0.0.1:8095)
python rl_training/scripts/visualize_sim.py --mode web --port 8095

# Train STORM × TD-MPC2 jointly (BF16; use train_4060.yaml on 8GB GPUs) and export ONNX
python rl_training/algorithms/train_storm.py \
  --config rl_training/configs/train_4070s.yaml \
  --total-steps 200000 --eval-every 10000 --auto-export-onnx \
  --log-dir rl_training/runs/storm_4070s \
  --save-path rl_training/checkpoints/storm_4070s.pt

# Evaluate 8-scenario scorecard & run self-contained tests
python rl_training/scripts/eval_storm.py \
  --checkpoint rl_training/checkpoints/storm_4070s_best.pt --episodes-per-persona 5
pytest rl_training/tests/test_pipeline.py rl_training/tests/test_world_model_improvements.py -v
```

Full multi-GPU setup and WSL2 ROS 2 Jazzy + Gazebo instructions: [`rl_training/README.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/README.md).

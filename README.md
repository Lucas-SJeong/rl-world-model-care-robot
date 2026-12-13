# Mobi — World Model & RL-Driven Embodied Care Robot

> **Language:** **English** | [한국어](./README.ko.md)  
> **Mirrored from:** [`carebot-team/care-robot`](https://github.com/carebot-team/care-robot) (all upstream branches preserved)  
> **My Role:** **World Model & Reinforcement Learning Lead** — active codebase in [`rl_training/` (`feat/care_rl-world-model`)](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training)

**Mobi** is an emotion-expressive embodied care robot built on **ROS 2 Jazzy**, **NVIDIA Jetson Orin Nano**, **TurtleBot3 Waffle Pi**, **ESP32-S3**, and **STM32 Nucleo-F411RE**. Rather than relying on static scripts, Mobi remembers an older adult's context, familiarity, and environment through a **Causal Transformer World Model (STORM)** and **Implicit-Dynamics Safe Planning (TD-MPC2)**—autonomously deciding when to approach, comfort, stay quiet, verify a fall, or react cautiously to unfamiliar people and sudden acoustic hazards.

---

## 1. My Core Contribution: World Model & Reinforcement Learning (`rl_training/`)

All World Model, Reinforcement Learning, simulation, ONNX export, and ROS 2 policy bridge modules are implemented on the [`feat/care_rl-world-model`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) branch (independently separated from `ros2_ws/` so heavy PyTorch training dependencies never pollute edge `colcon build`).

### Closed-Loop World Model, RL & Safety Architecture

```mermaid
flowchart TB
    subgraph SENSORS["Asynchronous Multimodal Sensors & Perception"]
        CAM["RealSense D435 + Vision<br/>Qwen3-VL · YOLO11n-pose · YuNet/SFace · HSEmotion"]
        MCU["STM32 Body (Touch/IMU) &<br/>ESP32-S3 Head Touch"]
        BASE["TurtleBot3 RPi Base<br/>2D LiDAR (/scan) · Odometry (/odom)"]
        MIC["USB Mic & Kanana LLM<br/>Interaction State · Utterances · Loud Noise"]
    end

    AGG["10 Hz Lock-Free StateAggregator<br/>52D Normalized POMDP State + Optional 64×64 Depth Grid<br/>Person Familiarity · Spatial Familiarity · WM Surprise · Vigilance"]

    subgraph WMRL["World Model + Reinforcement Learning Core (PyTorch → ONNX/TRT)"]
        STORM["STORM World Model + Imagination Actor-Critic<br/>Pre-Norm Causal Transformer + 32×32 Discrete Latents<br/>Latent Imagination (H=15) + Real-Time KL Surprise"]
        TDMPC["TD-MPC2 Continuous Control<br/>SimNorm Latent Dynamics + Constraint-Aware Safe-MPPI (H=5)"]
    end

    SHIELD["Deterministic 5-Tier SafetyShield (Priority 0–4)<br/>P0 Lifted/Tilted ≥35° · P1 Fall Delegation · P2 LiDAR <0.50m<br/>P3 Active Dialogue/Sleepy Lockout · P4 Servo Clamp & 4-Level Startle"]

    OUT["ROS 2 care_interfaces v1 Outputs<br/>/emotion/action · /robot/expression (17 Faces, 9 Gestures) · /emotion/state"]

    CAM --> AGG
    MCU --> AGG
    BASE --> AGG
    MIC --> AGG
    AGG -->|"52D State (+ 64×64 Depth)"| STORM
    AGG --> TDMPC
    STORM -->|"11D Action + KL Surprise (wm_surprise)"| SHIELD
    STORM -.->|"Caution / Motion Style"| TDMPC
    TDMPC -->|"Safe Continuous Velocity & Neck Targets"| SHIELD
    SHIELD --> OUT
```

---

## 2. Technical Deep Dive — World Model & RL Stack

### 2.1 STORM: Stochastic Transformer World Model + Imagination Actor-Critic
- **Source:** [`world_model/storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/storm.py) · [`algorithms/train_storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_storm.py)
- **Architecture:** Pre-Norm Causal Transformer (`d_model=512`, `4 layers`, `8 heads`, `context_len=64` on RTX 4070 Super; lightweight `d_model=256` dev config for GTX 1660) with discrete categorical stochastic latents (`32 × 32`), optional `1×64×64` egocentric depth/occupancy CNN encoder (`DepthGridEncoder`), and DreamerV3-style `symlog`/`symexp` reward and value compression.
- **ONNX-Safe Causal Attention:** Implemented explicit `matmul` + additive causal masking (`CausalSelfAttention`) to ensure clean static-shape ONNX/TensorRT export without dynamic FlashAttention export incompatibilities.
- **Latent Imagination RL:** Alternates between world-model representation/dynamics training and **Imagination Actor-Critic** optimization over `H = 15` imagined latent rollouts ($\gamma = 0.99$, $\lambda = 0.95$) without querying the environment during policy updates.
- **Real-Time World Model Surprise (`wm_surprise`):** At deployment, `StormDeployPolicy` strips the observation decoder while retaining `prior_head`, outputting both the 11D action and real-time **KL divergence surprise** between posterior and prior latents (`< 10 ms`, `< 150 MB` on Jetson Orin Nano). This online surprise feeds directly into Mobi's spatial novelty & vigilance state.

### 2.2 TD-MPC2: Implicit Latent Dynamics & Constraint-Aware Safe-MPPI
- **Source:** [`world_model/tdmpc2.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/tdmpc2.py)
- **Role:** Decoder-free SimNorm implicit latent dynamics model paired with **Constraint-Aware Safe-MPPI** (`horizon=5`, `num_samples=512`, `safety_cost_weight=10.0`) for smooth continuous social approach and 6-axis servo control.
- **Behavioral Coupling:** Incorporates STORM's caution level and motion styles (`cowering`, `startled_flee`, `hesitant`, `cautious`, `calm`, `eager`, `urgent`) directly into trajectory cost evaluation while penalizing collision and minimum-standoff violations.

### 2.3 52D Multimodal POMDP State & 11D Hybrid Action Space
- **Source:** [`common/schema.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/schema.py) · [`common/state_aggregator.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/state_aggregator.py)
- **Asynchronous 10 Hz Whiteboard (No All-Stop):** Because D435 vision, touch MCUs, LiDAR, and Kanana LLM run at different frequencies, `StateAggregator` fuses all sensors asynchronously with freshness tracking (`obs_age`) into a normalized **52D state vector** capturing:
  - Qwen3-VL 9 user actions (`smile`, `cover_face`, `hug`, `clap`, `wave`, `sleepy`, `head_down`, `none`, `other`) & 6 facial emotions
  - Tactile events (STM32 body `tap`/`stroke`/`hold`, ESP32 head touch) & IMU posture (`lifted`/`tilted`)
  - Persistent per-person familiarity memory, spatial familiarity from `/odom`, real-time `wm_surprise`, multi-factor vigilance (`caution`), and 3D acoustic startle signals
- **11D Hybrid Action Space:**
  - **6 Discrete High-Level Intents:** `WAIT`, `APPROACH_FRONT`, `KEEP_DISTANCE_OBSERVE`, `INITIATE_GREETING`, `CHECK_FALL_AROUND`, `SEEK_COVER_OR_COWER`
  - **5 Continuous Parameters:** `dist_offset`, `neck_yaw`, `neck_pitch`, `expressiveness`, `motion_speed_scale`
  - Drives **17 ESP32 LVGL facial expressions**, **6 moods**, **9 body gestures** (including `flinch`, `cover_eyes`, `tremble`), and **3 gaze modes**.

### 2.4 Deterministic 5-Tier `SafetyShield` & 4-Level Acoustic Startle
- **Source:** [`common/safety_shield.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/safety_shield.py)
- Wraps every learned policy output with hard deterministic overrides so RL exploration or out-of-distribution states never compromise physical safety:
  - **Priority 0 (Body Safety):** STM32 `lifted` / `tilted >= 35°` → immediate wheel halt, servo torque release, `surprised` face
  - **Priority 1 (Fall Response):** Auto-delegates `FallEvent.CONFIRMED` to deterministic `fall_response.py`
  - **Priority 2 (Proximity & Vigilance):** LiDAR `< 0.50 m` → hard forward block & stop; high caution (`>= 0.6`) enforces hesitant speed scaling and `>= 1.75 m` standoff
  - **Priority 3 (Social Etiquette):** Suppresses proactive greetings during active dialogue (`speaking`/`listening`/`thinking`), `< 2 min` cooldown, or `sleepy` state
  - **Priority 4 (Actuator Limits & Startle):** Neck servo clamping (`yaw ±1.22 rad`, `pitch -0.44..0.61 rad`), slew-rate limiting, and 4-level vigilance-conditioned loud-sound reactions (`curious_orient` → `hesitate` → `seek_cover` → `cover_eyes + tremble`)

### 2.5 Sim-to-Real Pipeline, Edge ONNX Export & ROS 2 Bridge
- **Shared-Contract Simulators:**
  - [`envs/care_sim_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/care_sim_env.py): High-throughput 2D living-room POMDP Gymnasium environment (7 behavioral personas) sharing the exact `StateAggregator` and `SafetyShield` used in ROS 2 deployment, paired with a real-time Web/Tk/GIF viewer ([`scripts/visualize_sim.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/scripts/visualize_sim.py)) and an **8-scenario evaluation scorecard** ([`scripts/eval_storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/scripts/eval_storm.py): zero-collision, fall verification, sleepy respect, wave response, head-down comfort, stranger caution, novel-environment safety, loud-noise startle).
  - [`envs/gazebo_care_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/gazebo_care_env.py) & [`gazebo/worlds/mobi_living_room.sdf`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/gazebo/worlds/mobi_living_room.sdf): 3D Gazebo Harmonic living-room world + ROS 2 Jazzy bridge for live 3D simulation training.
- **Edge Deployment & Online Adaptation:**
  - [`export/export_onnx.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/export/export_onnx.py): Exports decoder-free `StormDeployPolicy` to static ONNX (opset 17) and verifies PyTorch ↔ ONNX Runtime numerical parity (`max_abs_diff < 1e-4`).
  - [`ros2_bridge/care_policy_node.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/ros2_bridge/care_policy_node.py): ROS 2 Jazzy deployment node aligned with `care_interfaces` v1, supporting **Shadow Mode** validation and anonymized **RLPD transition logging** (`(obs[52], action[11], reward_proxy, next_obs[52])` `.npz`) for future offline-to-online fine-tuning.
  - [`algorithms/train_ppo.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_ppo.py): Stable-Baselines3 PPO baseline for reward and observation-space benchmarking, plus **15 automated `pytest` tests** ([`tests/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training/tests)).

---

## 3. System Hardware & Compute Split

| Compute Node | Hardware | Responsibilities |
| :--- | :--- | :--- |
| **Training & LLM Server** | External GPU PC (`RTX 4070 Super 12GB` / `4060` / `1660`) | Full `bfloat16` STORM & TD-MPC2 training (`train_4070s.yaml`), real-time `Qwen3-VL-4B` + `Kanana` LLM inference |
| **On-Board Robot Brain** | `NVIDIA Jetson Orin Nano 8GB` (Ubuntu 24.04, JetPack 7.2.1, ROS 2 Jazzy) | Decoder-free **STORM + TD-MPC2 ONNX/TRT** (`~0.3 GB`), `YOLO11n-pose` + `YuNet/SFace` + `HSEmotion`, STT/TTS, SLAM & Nav2 |
| **Mobile Base** | `TurtleBot3 Waffle Pi` (Raspberry Pi + 2D LiDAR) | Differential drive base, `/scan` LiDAR, `/odom` odometry via `turtlebot3_bringup` |
| **Embedded MCUs & Actuators** | `ESP32-S3` · `STM32 Nucleo-F411RE` · `6× STS3215 Servos` · `RealSense D435` | LVGL 17-expression face display & head touch (ESP32), body touch & MPU-6050 IMU (STM32), 2-axis neck & dual 2-axis arms |

---

## 4. Repository Branches & Structure

| Branch / Path | Focus |
| :--- | :--- |
| **[`feat/care_rl-world-model` → `rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training)** | **My primary codebase:** STORM, TD-MPC2, PPO, 52D `StateAggregator`, `SafetyShield`, `CareSimEnv`, 3D Gazebo env, ONNX export, ROS 2 bridge, 15 `pytest` tests ([`MODEL_SPEC.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/MODEL_SPEC.md)) |
| [`ros2_ws/src/`](./ros2_ws/src/) | ROS 2 Jazzy packages (`care_interfaces`, `care_bringup`, `care_emotion`, `care_interaction`, `care_hardware`) |
| [`AI/`](./AI/) | Vision, fall detection (TensorRT), face/emotion recognition, Whisper STT, Kanana/Qwen runtime & web dashboard |
| [`firmware/`](./firmware/) | `esp32_face` (LVGL UI + PC simulator) and `nucleo_body` STM32 firmware |
| [`cad/`](./cad/) | Parametric OpenSCAD mechanical assemblies and 3D-printable parts |
| [`docs/architecture.md`](./docs/architecture.md) | System-wide ROS 2 topic contract (`care_interfaces` v1) and hardware interconnect spec |
| [`feat/gazebo-world`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/gazebo-world) | Team Gazebo house worlds, Waffle SDF, and C++ controllers |

---

## 5. Quick Start (World Model & RL Stack)

```bash
# Switch to the active World Model & RL branch
git checkout feat/care_rl-world-model

# 1. Verify CUDA GPU & ONNX Runtime environment
python rl_training/scripts/check_env.py

# 2. Launch interactive 2D living-room simulator (http://127.0.0.1:8095)
python rl_training/scripts/visualize_sim.py --mode web --port 8095

# 3. Train STORM World Model + Imagination Actor-Critic (BF16 on RTX 4070 Super) & auto-export ONNX
python rl_training/algorithms/train_storm.py \
  --config rl_training/configs/train_4070s.yaml \
  --total-steps 200000 --eval-every 10000 --auto-export-onnx \
  --log-dir rl_training/runs/storm_4070s \
  --save-path rl_training/checkpoints/storm_4070s.pt

# 4. Evaluate across all 8 care, vigilance, and startle scenarios
python rl_training/scripts/eval_storm.py \
  --checkpoint rl_training/checkpoints/storm_4070s_best.pt --episodes-per-persona 5

# 5. Run full automated verification suite (15 tests: schema, SafetyShield, STORM/TD-MPC2, ONNX parity, Gazebo)
pytest rl_training/tests -v
```

For detailed multi-GPU profiles (`dev_1660.yaml`, `train_4060.yaml`, `train_4070s.yaml`), WSL2 ROS 2 Jazzy + Gazebo Harmonic setup, and the full `care_interfaces` v1 contract, see [`rl_training/README.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/README.md) and [`rl_training/MODEL_SPEC.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/MODEL_SPEC.md).

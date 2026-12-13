# Mobi

World-model and reinforcement-learning stack for an expressive domestic care robot built on ROS 2 Jazzy, Jetson Orin Nano, TurtleBot3 Waffle Pi, STM32, and ESP32-S3.

English · [한국어](./README.ko.md) · Mirrored from [carebot-team/care-robot](https://github.com/carebot-team/care-robot) (all branches preserved)  
**My role:** World Model & RL Lead — active codebase in [`rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) on [`feat/care_rl-world-model`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./cad/concept/img/B_iso.png" alt="Mobi exterior shell concept" width="100%" /><br />
      <sub><b>Exterior Shell Concept</b> — rounded enclosure, visor, 2-DOF neck &amp; arms</sub>
    </td>
    <td width="50%" align="center">
      <img src="./cad/concept/img/0_now.png" alt="Mobi translucent OpenSCAD assembly" width="100%" /><br />
      <sub><b>Parametric OpenSCAD Assembly</b> — 4-tier stack, D435, LiDAR, 6-axis servos</sub>
    </td>
  </tr>
</table>

---

## Architecture

Sensors run at mismatched rates (RealSense D435 vision, touch/IMU MCUs, 2D LiDAR, microphone/LLM). Rather than blocking on the slowest stream, [`StateAggregator`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/state_aggregator.py) fuses incoming messages into a lock-free 10 Hz whiteboard with per-sensor freshness (`obs_age`). Training code lives in `rl_training/` separately from `ros2_ws/` so PyTorch dependencies stay off the edge `colcon` workspace.

```text
  RealSense D435 · 2D LiDAR · STM32 (Touch/IMU) · ESP32-S3 · Mic / LLM
                                   │
                                   ▼
                 StateAggregator (10 Hz, lock-free)
                 52D POMDP vector + optional 64×64 depth grid
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
           STORM World Model              TD-MPC2 Planner
           Causal Transformer             SimNorm latent dynamics
           32×32 latents, H=15            Safe-MPPI (H=5, N=512)
           KL surprise → caution          continuous velocity & neck
                    └──────────────┬──────────────┘
                                   ▼
                SafetyShield (Priority 0–4 overrides)
                lifted/tilt · fall · LiDAR <0.5m · dialogue · clamps
                                   │
                                   ▼
         ROS 2 care_interfaces v1 → /emotion/action · /robot/expression
```

## World Model & Reinforcement Learning

### STORM — High-Level Policy & Online Surprise
[`world_model/storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/storm.py) · [`algorithms/train_storm.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_storm.py)

- **Backbone:** Pre-Norm Causal Transformer (`d_model=512`, 4 layers, 8 heads, `context=64`; `d_model=256` dev config) over `32×32` discrete stochastic latents, optional `1×64×64` egocentric depth/occupancy CNN, and DreamerV3 `symlog` reward/value heads.
- **ONNX-safe attention:** Explicit `matmul` + additive causal masking instead of dynamic FlashAttention kernels so static-shape ONNX / TensorRT export stays deterministic.
- **Latent imagination RL:** Alternates world-model updates with Imagination Actor-Critic over `H = 15` latent rollouts (`γ = 0.99`, `λ = 0.95`).
- **Real-time KL surprise:** `StormDeployPolicy` strips the observation decoder while keeping `prior_head`, outputting the 11D action alongside posterior-vs-prior KL divergence (`wm_surprise`) in `< 10 ms` (`< 150 MB` on Orin) to measure spatial/behavioral novelty.

### TD-MPC2 — Continuous Motion & Safe-MPPI
[`world_model/tdmpc2.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/world_model/tdmpc2.py)

- Decoder-free SimNorm latent dynamics paired with **Constraint-Aware Safe-MPPI** (`H = 5`, 512 sampled trajectories, `safety_cost_weight = 10.0`) for social approach velocity and 6-axis servo smoothing.
- Reads STORM's caution level and motion style (`calm`, `hesitant`, `cowering`, `startled_flee`) into trajectory cost evaluation while penalizing collision and standoff violations.

### State, Action & Safety Shield
[`common/schema.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/schema.py) · [`common/safety_shield.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/common/safety_shield.py)

- **52D POMDP state:** Qwen3-VL 9 user actions & 6 facial emotions, STM32/ESP32 tactile & IMU events, persistent per-person and spatial familiarity, online `wm_surprise`, vigilance (`caution`), and 3D acoustic startle signals.
- **11D hybrid action:** 6 discrete intents (`WAIT`, `APPROACH_FRONT`, `KEEP_DISTANCE_OBSERVE`, `INITIATE_GREETING`, `CHECK_FALL_AROUND`, `SEEK_COVER_OR_COWER`) + 5 continuous parameters (`dist_offset`, `neck_yaw`, `neck_pitch`, `expressiveness`, `motion_speed_scale`), mapped to 17 ESP32 LVGL expressions, 6 moods, and 9 gestures.

| Priority | Trigger | Deterministic Override |
| :---: | :--- | :--- |
| **P0** | STM32 `lifted` or `tilted >= 35°` | Immediate wheel stop, servo torque release, `surprised` face |
| **P1** | `FallEvent.CONFIRMED` | Hand off control to deterministic `fall_response.py` |
| **P2** | LiDAR `< 0.50 m` or `caution >= 0.6` | Hard forward block; hesitant speed scaling and `>= 1.75 m` standoff |
| **P3** | Active dialogue, `< 2 min` cooldown, or `sleepy` | Lock out proactive greetings |
| **P4** | Servo limits & loud-noise startle | Clamp neck (`yaw ±1.22 rad`, `pitch -0.44..0.61 rad`), slew-rate limit, 4-level startle |

### Sim-to-Real, Export & Verification
- **Shared-contract simulators:** 2D living-room Gymnasium env ([`care_sim_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/care_sim_env.py), 7 user personas, Web/Tk/GIF viewer + 8-scenario scorecard) and 3D Gazebo Harmonic env ([`gazebo_care_env.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/envs/gazebo_care_env.py)) sharing the exact `StateAggregator` and `SafetyShield` used on hardware.
- **ONNX & ROS 2 bridge:** [`export_onnx.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/export/export_onnx.py) exports static opset-17 ONNX verified to `< 1e-4` parity against PyTorch. [`care_policy_node.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/ros2_bridge/care_policy_node.py) supports Shadow Mode and anonymized RLPD `.npz` transition logging.
- **Baselines & tests:** SB3 PPO baseline ([`train_ppo.py`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/algorithms/train_ppo.py)) and 15 `pytest` tests ([`tests/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training/tests)).

---

## Hardware & CAD

Mechanical assembly is written parametrically in OpenSCAD ([`cad/assembly.scad`](./cad/assembly.scad), 18 printable parts in [`cad/README.md`](./cad/README.md)) on top of a 4-tier TurtleBot3 Waffle Plate stack (**454 mm** tall, **4.7 kg** total / 2.9 kg upper body, **21.7°** forward tip margin, **0** part interferences, **35° down / 30° up** neck pitch clearance).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./cad/img/arm_pose.png" alt="Mobi articulated arm kinematics and internal stack" width="100%" /><br />
      <sub><b>Internal Stack &amp; Kinematics</b> — shoulder pitch 40°, abduction 60°</sub>
    </td>
    <td width="50%" align="center">
      <img src="./cad/img/assembly_side.png" alt="Mobi side orthographic section" width="100%" /><br />
      <sub><b>Side Section</b> — 4-tier electronics stack (batteries → Orin → Nucleo/servos → mic/head)</sub>
    </td>
  </tr>
</table>

| Node | Hardware | Responsibilities |
| :--- | :--- | :--- |
| **Training & LLM PC** | RTX 4070 Super 12GB (also 4060 / 1660) | BF16 STORM & TD-MPC2 training, real-time Qwen3-VL-4B & Kanana LLM |
| **On-Board Compute** | NVIDIA Jetson Orin Nano 8GB (Ubuntu 24.04, ROS 2 Jazzy) | STORM + TD-MPC2 ONNX/TRT (`~0.3 GB`), YOLO11n-pose, YuNet/SFace, HSEmotion, STT/TTS, Nav2 |
| **Mobile Base** | TurtleBot3 Waffle Pi (Raspberry Pi + 2D LiDAR) | Differential drive, `/scan`, `/odom` |
| **MCUs & Actuators** | ESP32-S3 · STM32 Nucleo-F411RE · 6× STS3215 · RealSense D435 | 4.3" LVGL face & head touch (ESP32), body touch & MPU-6050 IMU (STM32), 2-axis neck & dual 2-axis arms |

---

## Repository Layout

| Path / Branch | Contents |
| :--- | :--- |
| [`feat/care_rl-world-model` → `rl_training/`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/tree/feat/care_rl-world-model/rl_training) | **World Model & RL stack:** STORM, TD-MPC2, PPO, `StateAggregator`, `SafetyShield`, 2D/Gazebo envs, ONNX export, ROS 2 bridge ([`MODEL_SPEC.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/MODEL_SPEC.md)) |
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

# Train STORM World Model + Imagination Actor-Critic (BF16) and export ONNX
python rl_training/algorithms/train_storm.py \
  --config rl_training/configs/train_4070s.yaml \
  --total-steps 200000 --eval-every 10000 --auto-export-onnx \
  --log-dir rl_training/runs/storm_4070s \
  --save-path rl_training/checkpoints/storm_4070s.pt

# Run 8-scenario evaluation scorecard & 15 unit/pipeline tests
python rl_training/scripts/eval_storm.py \
  --checkpoint rl_training/checkpoints/storm_4070s_best.pt --episodes-per-persona 5
pytest rl_training/tests -v
```

Full multi-GPU configs and WSL2 ROS 2 Jazzy + Gazebo setup: [`rl_training/README.md`](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/README.md).

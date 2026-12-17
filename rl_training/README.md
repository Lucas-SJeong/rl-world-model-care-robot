# rl_training — 모비(Mobi) 월드모델 · 강화학습 개발 및 시뮬레이션

모비(Mobi)가 어르신의 상황·감정·이동을 기억하고 **언제 다가가고, 언제 말을 걸고, 낙상 시 어떻게 확인하러 갈지** 스스로 판단·제어하도록 훈련하는 **월드모델(World Model) + 강화학습(RL)** 패키지입니다.

- **빌드 분리 원칙**: Jetson Orin의 `ros2_ws/` (`colcon build`)에 무거운 PyTorch 학습 의존성이 섞이지 않도록 저장소 루트 아래 `rl_training/`에 독립 구성했습니다.
- **신규 하드웨어 분담**:
  - **외부 GPU PC (`RTX 4070 Super 12GB`)**: 실시간 운용 시 **Gemma VLM (또는 Qwen3-VL) + Kanana (~2.5GB)** 추론 + STORM/TD-MPC2 본학습 (`train_4070s.yaml` / `train_4060.yaml` / `dev_1660.yaml` 지원)
  - **로봇 본체 (`Jetson Orin Nano 8GB`)**: **STORM `StormDeployPolicy` (ONNX Runtime, Decoder 제거, `< 150MB` 목표) + STT/TTS (~0.5~1.0GB) + 경량 비전(YOLO11n-pose + ArcFace/YuNet·SFace + HSEmotion, ~0.8GB) + ROS 2/Nav2** 구동 *(TD-MPC2 Safe-MPPI 및 6-DOF 표현 정책은 현재 `HybridStormTDMPC2` PyTorch 학습·시뮬레이션 평가 경로에서 공동 구동되며, `CarePolicyNode` ONNX 추론 경로에는 추후 연동 예정)*
- 상세 모델 규격 및 하드웨어·Gemma VLM 토픽 계약: **[MODEL_SPEC.md](MODEL_SPEC.md)**

---

## 1. 한눈에 보는 작동 구조 (다른 모듈과의 연결)

카메라(YOLO)·터치·바퀴·카나나(LLM)는 각자 속도가 다르므로 **모두 멈춰 기다리지 않고(No All-Stop)**, **10 Hz 공용 화이트보드(`StateAggregator`)** 와 **4단계 안전 브레이크(`SafetyShield`)** 를 통해 맞물립니다.

```text
[D435 카메라 / YOLO / Gemma VLM] ──┐
[STM32 몸통터치/IMU] ──────────────┼─▶ StateAggregator (10 Hz 비동기 화이트보드)
[ESP32 머리터치]     ──────────────┤    · 60차원 정규화 상태벡터 (기존 52D + Gemma VLM 의미·인물기억 8D)
[RPi 터틀봇 / LiDAR] ──────────────┤    · 64x64 로컬 깊이/점유 격자 (멀티모달 옵션)
[마이크 / 카나나 상태] ────────────┘
                                │
                                ▼
             ★ 계층적 월드모델(STORM v2 × TD-MPC2) + 강화학습(Actor-Critic) ★
              · STORM v2: 과거 기억(좌측 0-패딩 마스크) + 실시간 예측 놀람도(KL Surprise) + 11D 행동
                          Two-Hot SymLog 41-bin(FP32 안정화) + 전체 문맥 병렬 상상(K=8) + V-trace 오프폴리시 보정
              · TD-MPC2:  STORM 의도 조건부 SimNorm 동역학 + 인과적 차기상태 안전비용 + Safe-MPPI
                          + 9감정·3의사표현·K=4 스타일 6-DOF 표현 정책(DIAYN, 연속 위상 적분)
                                │
                                ▼
             🛡️ SafetyShield (기본 `physical_safety_only=True` 순수 RL 물리안전 + ESP32 17종 표정 매퍼)
              · 0순위: STM32 들림/기울기(>= 21°, 실기 전방 전복 한계 21.7° 기준) → 바퀴 정지 + 서보 토크 해제 (`surprised`)
              · 1순위: YOLO 낙상 (`FallEvent.CONFIRMED`는 `delegate_confirmed_fall=True` 시 `fall_response.py`에 양보)
              · 2순위: RPi LiDAR < 0.38m (긴급 0.31m) → 전진 차단 + 바퀴 정지
              · 3순위: 카나나 대화 중(`speaking/listening/thinking`) / 쿨다운(< 2분) → 선제발화 잠금
              · 4순위: STS3215 목 서보 각도 클램핑(Yaw ±90°, Pitch -35°~+30°) 및 Slew-rate 제한
              · *(고수준 의도 결정은 순수 RL이 담당; 기존 규칙 기반 행동 오버라이드는 `physical_safety_only=False`로 선택 가능)*
                                │
                                ▼
  care_interfaces v1 출력: /emotion/action · /robot/expression (17종 표정) · /emotion/state
```

### STORM v2 × TD-MPC2 공동 학습 및 강화학습 원리
- **실행 시 (0.1초마다)**: `STORM v2`가 현재 센서와 과거 기억(초반 0-패딩 슬롯 자동 마스킹 + 좌측 정렬 `pos_emb`)을 요약해 6종 이산 의도와 연속 행동 사전분포를 제안하면, 시뮬레이션/학습 경로의 `HybridStormTDMPC2`가 **TD-MPC2 Safe-MPPI**로 5D 연속 행동을 안전 보정하고 6-DOF 표현 모션을 생성합니다. *(워밍업·ε-greedy 탐색은 `HybridStormTDMPC2.act()` 내부에서 MPPI 및 `next_prior_logits` 예측 **이전**에 적용되어 분포 어긋남을 방지하며, 에피소드 첫 틱의 0-prior KL 스파이크는 환경에 주입하지 않습니다.)*
- **학습 시 (`joint_update_step`, 오프라인 4스텝 / Gazebo 8스텝마다 교대·공동 학습)**:
  1. **1교시 (`STORM v2` 월드모델 학습)**: `terminated`와 시간 종료(`truncated`)를 분리한 `EpisodeReplayBuffer`(`depth_grid` `uint8` 양자화 저장으로 RAM 약 4배 절감)에서 시퀀스를 뽑아 가우시안 NLL 스케일($\tfrac{1}{2}\sum_i w_i (\hat{s}_i - s_i)^2$) salience-가중 60D 상태 복원, Two-Hot SymLog 보상(FP32, 출력층 0-초기화), `continue`, KL-Balanced 동역학 손실을 학습합니다.
  2. **2교시 (`Actor-Critic` 상상 + V-trace 오프폴리시 보정)**: `STORM v2`의 전체 문맥(`min(context_len, seq_len)`)을 유지한 $K = 8$ 병렬 시작점에서 **10~15스텝 가상 미래**를 롤아웃하고, 누적 지속 할인 가중치($\prod_{j \lt t} \gamma \cdot \mathrm{cont}_j$), Slow EMA Target Critic, **EMA 5~95% `ret_scale`**, `cfg.entropy_weight`, 1% 이산 unimix + Squashed Gaussian 연속 행동으로 업데이트합니다. 동시에 실제 리플레이의 `behavior_log_prob` 기반 **V-trace** 보정으로 `real_critic_loss`와 `pos_frac`-가중 `real_awr_loss`를 정합하게 결합합니다.
  3. **3교시 (`TD-MPC2` 다중 윈도우 공동 학습)**: 동일 배치 시퀀스에서 $K = 6$개(`num_train_windows`)의 $H + 1$ 윈도우를 추출해 의도 조건부 SimNorm 동역학(의도 전환 마스킹 + 심플렉스 단위 스케일), TD3 타깃 스무딩 Twin-Q, **인과적 차기 상태($s_{t+1}$) 안전비용 헤드**(LiDAR 근접, 낯선사람 과접근, Gemma 바닥 위험도, 절대 목 회전각 $\lvert \mathrm{obs}[18] \rvert$ 포화; 미관측 `jerk`는 MPPI에서만 명시적 계산), **EMA 5~95% Q-scale** 정책 사전분포, 6-DOF 표현 정책을 분리된 `GradScaler`로 동시 업데이트합니다.

---

## 2. 폴더 구조

```text
rl_training/
├─ MODEL_SPEC.md                # 모델 사양 및 ROS 2 / STM32 / ESP32 / RPi / Mic 통합 계약서
├─ pyproject.toml               # Python 패키지 의존성 정의
├─ configs/
│  ├─ dev_1660.yaml             # 로컬 개발/스모크용 (GTX 1660 6GB, FP16, 60D 벡터)
│  ├─ train_4060.yaml           # 중급 본학습용 (RTX 4060 8GB, BF16, 60D + 64x64 Depth CNN, batch 16)
│  └─ train_4070s.yaml          # 주력 고속 본학습용 (RTX 4070 Super 12GB, BF16, 60D + Depth CNN, batch 32)
├─ common/
│  ├─ schema.py                 # 보드/센서별 패킷 스키마, Gemma v2 파서, 60D 관측 / 11D 행동 · 9종 몸짓 규격
│  ├─ state_aggregator.py       # 비동기 화이트보드 + 사람별 친밀도/외형/일일기억 + 공간 친숙도 + 돌발소음/이름호출
│  ├─ safety_shield.py          # 물리안전 중심 브레이크(`physical_safety_only=True` 기본) + 4단계 경계·돌발반응
│  ├─ affective_model.py        # 확률적 OU 경계/확신도 동역학 및 사회적 완충 엔진
│  ├─ organic_emotions.py       # 8대 연속 교집합 유기 감정 동역학 + 긍정/부정 의사표현
│  ├─ elder_belief.py           # 시각 기억 + 음향 DOA + STORM prior 예측 기반 비오라클 위치 신념 추적기
│  └─ people_tracker.py         # 다인 얼굴·외형 Re-ID 지속 추적 및 유사 외형 착각 감지
├─ envs/
│  ├─ care_sim_env.py           # 초고속 2D 가상 거실 Gymnasium 환경 (인터랙티브 이벤트 지원)
│  └─ gazebo_care_env.py        # 3D Gazebo Harmonic + ROS 2 Jazzy 연동 Gymnasium 환경
├─ world_model/
│  ├─ storm.py                  # STORM v2 (Causal Transformer + 패딩마스크 + FP32 Two-Hot + V-trace AC + Deploy 래퍼)
│  ├─ tdmpc2.py                 # TD-MPC2 (SimNorm 동역학 + 인과적 안전비용 + EMA Q-scale + Safe-MPPI)
│  ├─ hybrid.py                 # HybridStormTDMPC2 계층 조율자 + 공통 `joint_update_step` + 깨끗한 워밍업 액션
│  └─ expressive_motion.py      # 9감정 교집합·3의사표현·K=4 스타일 6-DOF 표현 정책 (DIAYN, 연속 위상 적분)
├─ algorithms/
│  ├─ train_storm.py            # STORM 월드모델 + 강화학습 통합 학습 스크립트
│  └─ train_ppo.py              # Stable-Baselines3 PPO 비교 기준선 학습 스크립트
├─ export/
│  └─ export_onnx.py            # Decoder 제거 후 Jetson Orin용 정적 ONNX 추출 및 오차 검증
├─ ros2_bridge/
│  └─ care_policy_node.py       # Orin/Gazebo 겸용 ROS 2 Jazzy 정책 노드 (Shadow Mode + RLPD 로깅)
├─ gazebo/
│  ├─ worlds/mobi_living_room.sdf   # 자체 완결형 3D 거실 + 모비 + 어르신(90° 낙상 연출) 월드
│  ├─ config/ros_gz_bridge.yaml     # Gazebo Harmonic <-> ROS 2 Jazzy 토픽 브리지 설정
│  └─ launch_mobi_gazebo.sh         # 3D Gazebo + 브리지 원클릭 실행 스크립트
├─ scripts/
│  ├─ check_env.py              # GPU CUDA (FP32/FP16) 및 ONNX 런타임 점검
│  ├─ visualize_sim.py          # 실시간 2D 시뮬레이터 뷰어 (웹 브라우저 / Tkinter / GIF)
│  ├─ eval_storm.py             # 8대 돌봄·경계·돌발반응 시나리오 성적표 평가 (Random 대비)
│  ├─ train_gazebo_demo.py      # 3D Gazebo 실시간 STORM 학습 데모
│  └─ setup_wsl_ros2_gazebo.sh  # Ubuntu 24.04 (WSL2) ROS 2 Jazzy + Gazebo + 통합 venv 설치
└─ tests/
   ├─ test_pipeline.py                  # 스키마, SafetyShield, 2D 환경, STORM/TD-MPC2, 52D→60D 이식, ONNX 테스트 (12)
   ├─ test_world_model_improvements.py  # Gemma none 파싱, 패딩정렬, FP16 안전성, V-trace, 인과 비용, uint8 버퍼, resume 테스트 (10)
   └─ test_gazebo_pipeline.py           # 3D SDF/브리지, LF 줄바꿈, Gazebo 환경 및 다실 시나리오 테스트 (20)
```

---

## 3. 환경 설치 및 실행 방법

모든 명령은 저장소 루트(`care-robot/`) 기준입니다.

### 3.1 Windows GPU 파이썬 환경 설치 (`uv`)

```powershell
uv venv rl_training\.venv --python 3.11
uv pip install --python rl_training\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python rl_training\.venv\Scripts\python.exe gymnasium stable-baselines3 numpy scipy pyyaml einops tqdm tensorboard onnx onnxruntime onnxscript pillow pytest
uv pip install --python rl_training\.venv\Scripts\python.exe --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 설치 및 GPU/ONNX 검증
rl_training\.venv\Scripts\python.exe rl_training\scripts\check_env.py
```

### 3.2 실시간 2D 인터랙티브 시뮬레이터 보기

```powershell
rl_training\.venv\Scripts\python.exe rl_training\scripts\visualize_sim.py --mode web --port 8095
```
- 브라우저에서 **`http://127.0.0.1:8095`** 접속 → 지도 클릭으로 어르신 이동, **낙상 발생 / STM32 들어올림 / 터치** 버튼 테스트 및 정책(`Smart Demo`, `STORM`, `PPO`, `Random`) 실시간 전환 가능 (`use_depth_cnn=True` 및 TD-MPC2 통합 체크포인트 로드 지원, `--mode tk` 데스크톱 창, `--save-gif out.gif` 저장 지원)

### 3.3 2D 고속 학습 (`CareSimEnv`) 및 Orin 배포용 ONNX 변환

| 구분 | 로컬 개발 (`GTX 1660 6GB`) | 중급 본학습 (`RTX 4060 8GB`) | 주력 고속 본학습 (`RTX 4070 Super 12GB`) |
|---|---|---|---|
| **설정 파일** | `configs/dev_1660.yaml` | `configs/train_4060.yaml` | `configs/train_4070s.yaml` |
| **자동 정밀도** | `float16` (`sm_75` 자동 폴백) | **`bfloat16` 네이티브 (`sm_89`)** | **`bfloat16` 네이티브 (`sm_89`), batch 32** |
| **관측 / 크기** | 60차원 벡터, `d_model=256`, `16x16` | 60차원 + **`64x64` Depth CNN**, `d_model=512`, `32x32` | 60차원 + **`64x64` Depth CNN**, `d_model=512`, `32x32` |

```powershell
# 1) RTX 4070 Super(또는 4060) STORM v2 + TD-MPC2 공동 본학습
#    · 복합 평가 점수(eval/composite_score: 7종 성공률 60% + 무충돌 20% + 보상 20%) 기준 *_best.pt 자동 저장
#    · step / best_eval_score / 옵티마이저 상태 포함 저장 (--resume 시 끊김 없이 재개, 52D→60D 자동 이식)
rl_training\.venv\Scripts\python.exe rl_training\algorithms\train_storm.py `
  --config rl_training\configs\train_4060.yaml --total-steps 200000 --eval-every 10000 --auto-export-onnx `
  --log-dir rl_training\runs\storm_4060 --save-path rl_training\checkpoints\storm_4060.pt

# 2) 학습 결과 8대 돌봄·경계·돌발반응 시나리오 성적표 확인 (Random 대비 비교, MPPI 성숙도 게이팅 자동 반영)
rl_training\.venv\Scripts\python.exe rl_training\scripts\eval_storm.py `
  --checkpoint rl_training\checkpoints\storm_4060_best.pt --episodes-per-persona 5

# 3) TensorBoard 학습 곡선 확인 (http://localhost:6006)
rl_training\.venv\Scripts\tensorboard.exe --logdir rl_training\runs
```

---

## 4. 3D Gazebo Harmonic + ROS 2 Jazzy 실시간 시뮬레이션 (WSL2 Ubuntu 24.04)

> **참고**: WSL2 설치 시 C 드라이브 여유 공간이 최소 15GB 이상 필요하며, 부족할 경우 `wsl --manage Ubuntu-24.04 --move D:\WSL\Ubuntu-24.04`로 가상 디스크를 여유 드라이브로 옮긴 뒤 진행하세요.

```powershell
# 1) [최초 1회] ROS 2 Jazzy + Gazebo Harmonic + 통합 CUDA venv(~/mobi_wsl_venv) 설치
wsl -d Ubuntu-24.04 -- bash /mnt/d/robotics/care-robot/rl_training/scripts/setup_wsl_ros2_gazebo.sh

# 2) [터미널 1] 3D 거실 월드 + ROS 2 브리지 실행 (화면이 검으면 뒤에 --software-gl 추가)
wsl -d Ubuntu-24.04 -- bash /mnt/d/robotics/care-robot/rl_training/gazebo/launch_mobi_gazebo.sh

# 3) [터미널 2] 3D Gazebo 안에서 실시간 STORM 월드모델 + 강화학습 실행
#    (2D에서 미리 학습한 체크포인트가 있으면 --resume 으로 이어서 빠른 적응 가능!)
wsl -d Ubuntu-24.04 -- bash -lc "source /opt/ros/jazzy/setup.bash && export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST && source ~/mobi_wsl_venv/bin/activate && python /mnt/d/robotics/care-robot/rl_training/scripts/train_gazebo_demo.py --backend ros2 --total-steps 1000 --print-every 10"
```

---

## 5. 자동 테스트 검증 (`pytest`)

```powershell
# 자체 완결 테스트 전체 실행 (Windows / Linux 공용, 27개)
rl_training\.venv\Scripts\python.exe -m pytest rl_training\tests\test_pipeline.py rl_training\tests\test_world_model_improvements.py -v
rl_training\.venv\Scripts\python.exe -m pytest rl_training\tests\test_gazebo_pipeline.py -k "sdf_and_bridge or lf_line_endings or fall_and_lidar_shield or training_smoke_cuda or balanced_hesitation" -v

# 전체 42개 테스트 (WSL2/Ubuntu에 lidar_wander 월드 에셋 설치 시)
rl_training\.venv\Scripts\python.exe -m pytest rl_training\tests -v
```
- 총 **42개 테스트** 중 **27개**는 외부 ROS 2/Gazebo 월드 없이 즉시 실행되며, 비동기 화이트보드 지연 마스크, `care_interfaces` v1 입출력 정합성, Gemma VLM v2 `60D` 파싱(`fall_assessment.state="none"` 오탐 방지 포함) 및 무손실 `52D → 60D` 이식, Transformer 좌측 0-패딩 정렬 및 ONNX 일치(`max_abs_diff` $\lt 10^{-4}$), FP16 Two-Hot/SymExp 안정성, V-trace 상상 학습, TD-MPC2 인과적 안전비용·EMA Q-scale·Safe-MPPI, 연속 위상 표현 모션, `terminated`/`truncated` 분리 및 `uint8` depth 리플레이 버퍼, `--resume`(`weights_only=True`) 재개를 검증합니다. 나머지 15개는 `feat/gazebo-world`의 `lidar_wander` 다실 월드(`/home/ubuntu/ros2_ws/src/lidar_wander`) 환경에서 실행합니다.

---

## 6. 팀 협업 연동 현황 및 후속 권고 사항 (Qwen · Kanana · `care_interfaces`)

PR `#9`(`a0abd78`)에서 핵심 연동 2건이 이미 `main`에 반영되었으며, 현재 `rl_training/` 코드(`STATE_DIM=60` = 52D 기본 + Gemma VLM v2 8D, `TOTAL_ACTION_DIM=11`, `EMOTION_MOODS` 6종, `ROBOT_GESTURES` 9종, `/perception/scene_context`·`/perception/gemma_context`·`/odom`·`/audio/noise_event` 구독, 4단계 경계·돌발소음 반응)도 최신 규약과 하위 호환을 유지합니다.

### ✅ 반영 완료 (PR `#9` → 양측 정렬 완료)
1. **Kanana 말투에 `/emotion/state` 반영 완료**: `conversation.py`가 `/emotion/state`(6종: `neutral`, `happy`, `excited`, `sad`, `sulky`, `worried`)를 구독해 Kanana `[참고]`에 반영합니다. 우리 `care_policy_node.py`도 6종 `mood`를 1 Hz로 발행해 3초 신선도 조건을 만족합니다. *(STORM이 선제 발화를 지휘할 때는 `conversation.py`를 `proactive:=false`로 실행)*
2. **Qwen 세부 동작(`wave`, `sleepy`, `head_down`) + 장면 설명 반영 완료**: `people_tracker.py`가 `/perception/scene_context`로 발행하며, 우리 `care_policy_node.py`와 `CareSimEnv`도 이 3종 동작을 바로 입력받아 학습·대응합니다. (`sleepy` 시 자동 조용히 대기 `ELDER_SLEEPY_QUIET`)
3. **`fall_response.py` 역할 분담**: `delegate_confirmed_fall:=true` 기본값으로 `FallEvent.CONFIRMED` 구간은 기존 `fall_response.py`에 제어권을 자동 양보합니다.

### ⏳ 추후 v2 논의 권고 사항 (선택)
1. **`RobotAction.GREET` 발화 이유(`reason`) 추가 검토**: 현재 `conversation.py`는 `GREET` 수신 시 `opener="appear"` 고정입니다. 추후 `RobotAction.msg`에 `string reason` (`appear`/`comfort`/`touched`/`silence`) 추가를 합의하면 매번 첫인사만 반복하는 현상을 완전히 없앨 수 있습니다. *(우리 `safety_shield.py`는 이미 `greet_reason`을 계산 중)*
2. **`Person.arousal` 및 다수결 지연 완화 검토**: 추후 `Person.msg` v2 논의 시 활력도(`arousal`) 추가 및 VLM 다수결 창 축소를 검토하면 공감 반응 속도를 더 높일 수 있습니다.

---

## 7. Gemma VLM 출력 규격 (`gemma_scene_v2`) — 젬마 작업자 연동 가이드

VLM을 **Gemma**로 교체하면서 월드모델 상태 벡터를 **`52D → 60D` (+8D 의미·인물기억 채널)**로 확장했습니다. 기존 `52D` 체크포인트는 가중치 손실 없이 자동 이식(`52D → 60D`)되며, `care_interfaces` `.msg` 파일이나 `conversation.py`(Kanana)도 깨지지 않도록 **기존 `/perception/scene_context` (`std_msgs/String` JSON) 토픽을 그대로 하위 호환 확장**합니다 *(별도 토픽 `/perception/gemma_context`도 동일 파서로 동시 구독)*.

### 7.1 역할 분담 및 호출 주기 (Fast–Slow 하이브리드)
- **Fast Loop (`10~30 Hz`, Orin)**: `YOLO11n-pose` + 얼굴 인식(`ArcFace` 또는 `YuNet/SFace`) + 전신 `Re-ID` → 실시간 정면 얼굴 ID 확정·좌표 추적. **Gemma는 생체 얼굴 ID를 대체하지 않고, 의미·관계·오늘의 옷차림 기억을 담당합니다.**
- **Slow Loop (`0.5~2 Hz` 비동기 또는 이벤트 트리거, PC/Orin)**: **Gemma VLM**이 아래 JSON을 `/perception/scene_context`로 발행 (새 인물 등장, 낙상 의심, 이름 호출, 또는 1~2초 주기). 응답이 12초 이상 끊기면 `obs[52]` 신선도 게이트가 자동으로 `0.0`으로 감쇠되어 낡은 VLM 정보를 차단합니다.

### 7.2 Gemma VLM 출력 JSON 규격 (`gemma_scene_v2`)

```json
{
  "schema_version": "gemma_scene_v2",
  "person_id": "elder_01",
  "action": "smile",
  "event": "주인이 거실 소파에서 방문객과 웃으며 대화 중",
  "room_type": "living",
  "fall_assessment": {
    "state": "none",
    "confidence": 0.95
  },
  "owner_visitor_rapport": 0.80,
  "person_intent_to_robot": 0.35,
  "scene_social_tone": 0.70,
  "visual_hazard_score": 0.05,
  "people": [
    {
      "person_id": "elder_01",
      "is_real_person": true,
      "role_hint": "owner",
      "intent_to_robot": 0.35,
      "valence": 0.70,
      "arousal": 0.40,
      "social_interaction": "warm_talk",
      "outfit_tags": {
        "top_color": "gray",
        "top_type": "cardigan",
        "bottom_color": "black",
        "glasses": true,
        "hair": "white_short",
        "accessories": []
      },
      "appearance_note": "회색 가디건, 검정 바지, 안경 착용",
      "daily_memory_note": "거실 소파에서 방문객과 차 마시는 중"
    },
    {
      "person_id": "guest_visitor_1",
      "is_real_person": true,
      "role_hint": "visitor",
      "intent_to_robot": 0.10,
      "valence": 0.50,
      "arousal": 0.35,
      "social_interaction": "owner_endorsed",
      "outfit_tags": {
        "top_color": "blue",
        "top_type": "jacket",
        "bottom_color": "navy",
        "glasses": false,
        "hair": "black_short",
        "accessories": ["bag"]
      },
      "appearance_note": "파란 재킷, 남색 바지",
      "daily_memory_note": "주인이 반갑게 맞이한 방문객"
    }
  ]
}
```

### 7.3 필드 정의 및 월드모델 `60D` (`obs[52..59]`) / 메모리 매핑

| JSON 필드 | 허용 값 / 범위 | 월드모델 / 메모리 반영 경로 | 기대 효과 |
|---|---|---|---|
| `person_id`, `action`, `event` | 기존 `ALL_QWEN_ACTIONS` 9종 (`none`, `smile`, `cover_face`, `hug`, `clap`, `other`, `wave`, `sleepy`, `head_down`) | `obs[30..38]` + `conversation.py` | 기존 Kanana 대화 및 52D 동작 채널 100% 하위 호환 |
| *(자동 계산)* 수신 시각 차이 | `0.0 ~ 1.0` (`12초` 선형 감쇠) | **`obs[52]`** (`gemma_valid_freshness`) | VLM 지연/단절 시 월드모델이 낡은 의미 출력을 무시 |
| `owner_visitor_rapport` | `-1.0`(갈등/위협) ~ `0.0`(단독/중립) ~ `+1.0`(화기애애) | **`obs[53]`** + `>= 0.45` 시 `owner_endorsed` 자동 적용 | 주인과 친한 방문객에 대한 경계율 자동 하향, 위협 시 상향 |
| `fall_assessment.state` / `confidence` | `none` \| `resting_lying` \| `suspected_fall` \| `confirmed_fall`, `0.0 ~ 1.0` | **`obs[54]`** (`fall_semantic_conf`, `resting_lying`은 `<= 0.15`) | 단순 낮잠/스트레칭 오탐과 진짜 낙상 분리 |
| `person_intent_to_robot` | `-1.0`(거절/귀찮음) ~ `0.0`(무관심) ~ `+1.0`(부름/손짓) | **`obs[55]`** | 다가갈 타이밍(`APPROACH`/`GREET`)과 물러날 타이밍 정밀화 |
| `people[].outfit_tags` | `top_color`, `top_type`, `bottom_color`, `glasses`, `hair`, `accessories` | **`obs[56]`** (`vlm_appearance_match`) + `appearance_memory` + `person_semantic_memory` | 얼굴이 안 보이는 뒷모습·가림 구간에서도 오늘 기억한 옷차림으로 주인 재인식 유지 |
| `scene_social_tone` | `-1.0`(긴장/갈등) ~ `0.0`(일상) ~ `+1.0`(평온/활기) | **`obs[57]`** | 다인 혼재 시 불필요한 극단 공포 억제 & 위험 분위기 감지 |
| `visual_hazard_score` | `0.0`(안전) ~ `1.0`(바닥 물기/장애물/위험물) | **`obs[58]`** + `TD-MPC2` 안전비용(`compute_physical_safety_cost`) | 시각적 바닥 위험 요소 주변 자동 감속·우회 |
| `room_type` | `unknown` \| `living` \| `kitchen` \| `bedroom` \| `bathroom` \| `entrance` | **`obs[59]`** (`0.00 ~ 1.00`) | 미학습 집(`unseen_studio`)에서도 공간 성격(침실/현관/욕실) 일반화 |
| `people[].is_real_person` | `true` \| `false` | `CarePolicyNode` 유령 인물 필터 | TV 화면·거울 반사·포스터 오탐 인물 자동 제거 |
| `people[].daily_memory_note` | 짧은 한국어 문장 | `StateAggregator.person_semantic_memory` (JSON 영구 저장 지원) | 사람별 일일 맥락·방문 이력 기억 |

> **팁 (젬마 작업자용)**: 처음에는 `person_id`, `action`, `event`, `room_type`, `fall_assessment`, `owner_visitor_rapport`, `people[].outfit_tags`만 채워도 바로 효과가 나며, 누락된 선택 필드는 파서(`parse_gemma_scene_context`)가 안전 기본값으로 자동 처리합니다. 세부 예시(단순 휴식 vs 낙상, TV 오탐 필터)와 프롬프트 템플릿은 [MODEL_SPEC.md](MODEL_SPEC.md) 6장을 참고하세요.


# rl_training — 모비(Mobi) 월드모델 · 강화학습 개발 및 시뮬레이션

모비(Mobi)가 어르신의 상황·감정·이동을 기억하고 **언제 다가가고, 언제 말을 걸고, 낙상 시 어떻게 확인하러 갈지** 스스로 판단·제어하도록 훈련하는 **월드모델(World Model) + 강화학습(RL)** 패키지입니다.

- **빌드 분리 원칙**: Jetson Orin의 `ros2_ws/` (`colcon build`)에 무거운 PyTorch 학습 의존성이 섞이지 않도록 저장소 루트 아래 `rl_training/`에 독립 구성했습니다.
- **신규 하드웨어 분담**:
  - **외부 GPU PC (`RTX 4070 Super 12GB`)**: 실시간 운용 시 **Gemma VLM (또는 Qwen3-VL) + Kanana (~2.5GB)** 추론 + STORM/TD-MPC2 본학습 (`train_4070s.yaml` / `train_4060.yaml` / `dev_1660.yaml` 지원)
  - **로봇 본체 (`Jetson Orin Nano 8GB`)**: **STORM + TD-MPC2 (ONNX/TRT, ~0.3GB) + STT/TTS (~0.5~1.0GB) + 경량 비전(YOLO11n-pose + ArcFace/YuNet·SFace + HSEmotion, ~0.8GB) + ROS 2/Nav2** 구동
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
             ★ 월드모델(STORM / TD-MPC2) + 강화학습(Actor-Critic) ★
              · STORM: 과거 기억 + 실시간 예측 놀람도(KL Surprise) + 11D 행동(은신/웅크리기·속도배율 포함)
              · TD-MPC2: 4단계 경계·감정 스타일(`hesitant`/`startled_flee`/`cowering`)과 안전비용 반영 연속 제어
                                │
                                ▼
             🛡️ SafetyShield (100% 고정 우선순위 안전 브레이크 + ESP32 17종 표정 매퍼)
              · 0순위: STM32 들림/기울기(>=35°) → 바퀴 정지 + 서보 토크 해제 (`surprised`)
              · 1순위: YOLO 낙상 (`FallEvent.CONFIRMED`는 `fall_response.py`에 자동 양보 가능)
              · 2순위: RPi LiDAR < 0.50m → 전진 차단 + 바퀴 정지
              · 3순위: 카나나 대화 중(`speaking/listening/thinking`) / 쿨다운(<2분) → 선제발화 잠금
              · 4순위: 목 서보 각도 클램핑 및 급격한 회전(Slew-rate) 제한
                                │
                                ▼
  care_interfaces v1 출력: /emotion/action · /robot/expression (17종 표정) · /emotion/state
```

### STORM 월드모델과 Actor-Critic 강화학습의 맞물림 원리
- **실행 시 (0.1초마다)**: `STORM`이 현재 센서와 과거 기억을 요약 코드로 압축하면 → `Actor(행동가)`가 즉시 행동(`WAIT`, `APPROACH_FRONT`, `KEEP_DISTANCE_OBSERVE`, `INITIATE_GREETING`, `CHECK_FALL_AROUND` + 연속 파라미터)을 선택합니다.
- **학습 시 (8스텝마다 1·2교시 교대 학습)**:
  1. **1교시 (`STORM` 학습)**: 실제 경험 기록을 보고 다음 상태와 보상을 맞히며 미래 예측 오차(`loss/wm_total`)를 줄입니다.
  2. **2교시 (`Actor-Critic` 학습)**: 시뮬레이터를 건드리지 않고, `STORM`이 머릿속으로 그려주는 **10~15스텝 가상 미래(꿈)** 속에서 `Critic`이 점수를 채점하고 `Actor`가 높은 점수의 행동을 선택하도록 업데이트합니다.

---

## 2. 폴더 구조

```text
rl_training/
├─ MODEL_SPEC.md                # 모델 사양 및 ROS 2 / STM32 / ESP32 / RPi / Mic 통합 계약서
├─ pyproject.toml               # Python 패키지 의존성 정의
├─ configs/
│  ├─ dev_1660.yaml             # 로컬 개발/스모크용 (GTX 1660 6GB, FP16, 52D 벡터)
│  ├─ train_4060.yaml           # 중급 본학습용 (RTX 4060 8GB, BF16, 64x64 Depth CNN, batch 16)
│  └─ train_4070s.yaml          # 주력 고속 본학습용 (RTX 4070 Super 12GB, BF16, Depth CNN, batch 32)
├─ common/
│  ├─ schema.py                 # 보드/센서별 패킷 스키마 및 52D 관측 / 11D 행동 · 9종 몸짓 규격
│  ├─ state_aggregator.py       # 비동기 화이트보드 + 사람별 친밀도 메모리 + 공간 친숙도 + 돌발소음 감지
│  └─ safety_shield.py          # 0~4순위 안전 브레이크 + 4단계 경계·돌발반응(소리확인/쭈뼛/대피/눈가리고떨기)
├─ envs/
│  ├─ care_sim_env.py           # 초고속 2D 가상 거실 Gymnasium 환경 (인터랙티브 이벤트 지원)
│  └─ gazebo_care_env.py        # 3D Gazebo Harmonic + ROS 2 Jazzy 연동 Gymnasium 환경
├─ world_model/
│  ├─ storm.py                  # STORM (Causal Transformer WM + Imagination Actor-Critic + Deploy 래퍼)
│  └─ tdmpc2.py                 # TD-MPC2 (SimNorm 암묵적 동역학 + Safe-MPPI 플래너)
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
   ├─ test_pipeline.py          # 스키마, SafetyShield, 2D 환경, STORM/TD-MPC2, ONNX 테스트
   └─ test_gazebo_pipeline.py   # 3D SDF/브리지, LF 줄바꿈, Gazebo 환경 및 스모크 학습 테스트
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
- 브라우저에서 **`http://127.0.0.1:8095`** 접속 → 지도 클릭으로 어르신 이동, **낙상 발생 / STM32 들어올림 / 터치** 버튼 테스트 및 정책(`Smart Demo`, `STORM`, `PPO`, `Random`) 실시간 전환 가능 (`--mode tk` 데스크톱 창, `--save-gif out.gif` 저장도 지원)

### 3.3 2D 고속 학습 (`CareSimEnv`) 및 Orin 배포용 ONNX 변환

| 구분 | 로컬 개발 (`GTX 1660 6GB`) | 중급 본학습 (`RTX 4060 8GB`) | 주력 고속 본학습 (`RTX 4070 Super 12GB`) |
|---|---|---|---|
| **설정 파일** | `configs/dev_1660.yaml` | `configs/train_4060.yaml` | `configs/train_4070s.yaml` |
| **자동 정밀도** | `float16` (`sm_75` 자동 폴백) | **`bfloat16` 네이티브 (`sm_89`)** | **`bfloat16` 네이티브 (`sm_89`), batch 32** |
| **관측 / 크기** | 60차원 벡터, `d_model=256`, `16x16` | 60차원 + **`64x64` Depth CNN**, `d_model=512`, `32x32` | 60차원 + **`64x64` Depth CNN**, `d_model=512`, `32x32` |

```powershell
# 1) RTX 4070 Super(또는 4060) STORM 풀학습 + 주기적 평가(*_best.pt 자동 저장) + ONNX 자동 추출
rl_training\.venv\Scripts\python.exe rl_training\algorithms\train_storm.py `
  --config rl_training\configs\train_4070s.yaml --total-steps 200000 --eval-every 10000 --auto-export-onnx `
  --log-dir rl_training\runs\storm_4070s --save-path rl_training\checkpoints\storm_4070s.pt

# 2) 학습 결과 8대 돌봄·경계·돌발반응 시나리오 성적표 확인 (Random 대비 비교)
rl_training\.venv\Scripts\python.exe rl_training\scripts\eval_storm.py `
  --checkpoint rl_training\checkpoints\storm_4070s_best.pt --episodes-per-persona 5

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
rl_training\.venv\Scripts\python.exe -m pytest rl_training\tests -v
```
- 비동기 화이트보드 지연 마스크, `care_interfaces` v1 입출력 정합성(Qwen 9종 동작 · `Touch.gesture` · `/interaction/heard` · ESP32 17종 표정 · `fall_response.py` 양보), 사람별 친밀도 · 공간 친숙도 · 실시간 WM 놀람도(`wm_surprise`) · 경계심 기반 쭈뼛쭈뼛(`hesitant`) 이동, `SafetyShield` 0~4순위 개입, 2D/3D 환경, STORM/TD-MPC2 CUDA 학습, ONNX 변환 수치 일치(`max_abs_diff < 1e-4`), WSL 스크립트 LF 줄바꿈까지 총 **15개 테스트**를 자동 검증합니다.

---

## 6. 팀 협업 연동 현황 및 후속 권고 사항 (Qwen · Kanana · `care_interfaces`)

PR `#9`(`a0abd78`)에서 핵심 연동 2건이 이미 `main`에 반영되었으며, 우리 `rl_training/` 코드(`STATE_DIM=52`, `TOTAL_ACTION_DIM=11`, `EMOTION_MOODS` 6종, `ROBOT_GESTURES` 9종, `/perception/scene_context`·`/odom`·`/audio/noise_event` 구독, 4단계 경계·돌발소음 반응)도 최신 `main`과 100% 정렬을 마쳤습니다.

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


# gazebo_world — 3D Gazebo Harmonic 가정집 시뮬레이션 & 월드모델 연동

모비(TurtleBot3 Waffle 기반)가 실제 아파트·주택 구조의 3D Gazebo Harmonic 환경에서 자율 탐색·주인 동행·낙상 확인을 수행하고, **직접 학습한 STORM 정책** 또는 **다른 AI 개발자가 만든 월드모델(`feat/care_rl-world-model` 등)** 을 플러그앤플레이로 시뮬레이션·검증할 수 있도록 구성한 독립 워크스페이스입니다.

- **협업·병합 분리 원칙**: Jetson Orin에서 빌드되는 `ros2_ws/` 및 `feat/care_rl-world-model` 브랜치의 `rl_training/`과 충돌하지 않도록, 시뮬레이션 전용 ROS 2 패키지(`lidar_wander`)와 Gazebo-STORM 학습·평가 연동 런타임을 모두 `gazebo_world/` 하위에 독립 배치했습니다.
- **모델 바이너리 미포함**: `.pt`, `.pth`, `.onnx`, `.ts` 체크포인트와 `runs/` 학습 로그는 `gazebo_world/.gitignore`로 제외됩니다.

---

## 1. 폴더 구조 및 필수 파일

```text
gazebo_world/
├─ README.md                                  # 현재 문서
├─ build_gazebo_ws.sh                         # lidar_wander 단독 colcon 빌드 스크립트
├─ run_train4060_gazebo.sh                    # 학습·평가·실시간 3D Gazebo 통합 실행 런처
├─ ros2_pkg/lidar_wander/                     # ROS 2 Jazzy + Gazebo Harmonic 패키지
│  ├─ CMakeLists.txt / package.xml            # C++ & Python 혼합 ament_cmake 빌드 정의
│  ├─ src/
│  │  ├─ care_node.cpp                        # C++ SDF 벽·문 인식 A* 낙상 대응 및 자율 배회 노드
│  │  └─ wander_node.cpp                      # C++ 360° LiDAR 기반 반응형 장애물 회피 노드
│  ├─ worlds/
│  │  ├─ plan_home.world                      # 15m×15m 9개 공간 확장 가정집 SDF (2배속, 3D 관계 명찰·배지)
│  │  ├─ unseen_studio.world                  # 12m×10m 미학습 일반화(OOD) 검증용 스튜디오/돌봄주택 SDF (중앙 사각 기둥 포함)
│  │  └─ custom_home.world                    # 4개 공간 경량 가정집 SDF
│  ├─ models/
│  │  ├─ turtlebot3_waffle_care/model.sdf     # 실물 Mobi CAD(454mm/4.7kg, 4층 와플플레이트, D435 RGB+Depth, 6-DOF STS3215 목+펭귄팔)
│  │  ├─ prototypes/                          # 모듈형 외곽·문 벽체 프로토타입 SDF (outer_fence.sdf, door_wall.sdf)
│  │  └─ storm/
│  │     ├─ README.md                         # 외부 AI 개발자 월드모델 드롭인 안내
│  │     └─ custom_adapter.py                 # care-robot STORM v2(52D + 64×64 Depth CNN) 자동 로드·핫리로드 어댑터
│  ├─ config/
│  │  ├─ waffle_bridge.yaml                   # Gazebo Harmonic <-> ROS 2 Jazzy 14개 토픽 브리지 설정 (6-DOF 서보 포함)
│  │  └─ storm_config.yaml                    # STORM 플러그앤플레이 모델 경로·제어 모드·안전 쉴드 설정
│  ├─ launch/
│  │  ├─ plan_home.launch.py                  # plan_home.world + Waffle 스폰 + 브리지 + TF 프레임 정렬
│  │  ├─ fall_sim.launch.py                   # 통합 낙상 시뮬레이션 (STORM/A* Python 또는 C++ care_node 선택)
│  │  └─ custom_home.launch.py                # custom_home.world 실행
│  ├─ lidar_wander/
│  │  ├─ front_camera_viewer.py               # 터틀봇 정면 카메라 실시간 한글 HUD 뷰어 (/camera/image_raw + /storm_status)
│  │  ├─ sdf_planner.py                       # SDF 1.8 벽/가구 파서 + 문 통과 A* 경로계획 + 벽 가림(LOS) 레이캐스터
│  │  ├─ storm_adapter.py                     # 범용 STORM 로더 (custom_adapter / TorchScript / ONNX / PyTorch 자동 인식)
│  │  ├─ storm_care_node.py                   # ROS 2 플러그앤플레이 STORM + A* 하이브리드 낙상 대응 노드
│  │  └─ trigger_fall.py                      # 방별 낙상 3D 연출 + /fall_alert 발행 CLI
│  └─ scripts/                                # ROS 2 실행 진입점 (camera_viewer, storm_care_node, trigger_fall)
└─ storm_sim/                                 # feat/gazebo-world 단독 학습·평가용 Gazebo-STORM 연동 런타임
   ├─ pyproject.toml
   └─ rl_training/
      ├─ configs/                             # GPU별 학습 설정 (train_4060.yaml, train_4070s.yaml, dev_1660.yaml)
      ├─ common/
      │  ├─ schema.py                         # 52D 관측 / 11D 행동 규격, 역할별 친밀도 하한(주인>=0.45/가족>=0.28), 명령 과부하 분석
      │  ├─ state_aggregator.py               # 10 Hz 비동기 센서 화이트보드 + 공간 방문 친숙도 + 모호 화자 욕설 귀속
      │  ├─ affective_model.py                # 연속 확률적 정서·신뢰도 엔진 (Ornstein-Uhlenbeck SDE + 가족 사회적 완충)
      │  ├─ organic_emotions.py               # 8대 연속 교집합 감정(갸우뚱→어지러움/삐짐↔침울/놀람/기쁨/공포/행복) + 긍정/부정 의사표현
      │  ├─ elder_belief.py                   # Option-B POMDP 신념 추적기 (시각 기억 + 음향 + 이름호출 DOA + STORM WM 예측 궤적)
      │  └─ safety_shield.py                  # 0~4순위 안전 브레이크 (카메라 인식 전용 낙상 확정 + 착각정정 + 지속 시선 락)
      ├─ envs/
      │  ├─ care_sim_env.py                   # 고속 오프라인 RL 학습 환경 (카메라 주시·동행 시야 유지·WM 재포착 보상)
      │  └─ gazebo_care_env.py                # 3D Gazebo Harmonic 연동 Gymnasium 환경 (2배속, 비순간이동, 3단계 모드 게이트)
      ├─ world_model/
      │  ├─ storm.py                          # STORM v2 월드모델 (Two-Hot SymLog 분포 크리틱/보상, Slow EMA 타깃, 5-95% 리턴 정규화, 저크 억제)
      │  ├─ expressive_motion.py              # 7개 상호배타 감정(비중첩) × 4스타일(DIAYN 복수 행동) 6-DOF RL 표현 모듈 + 반복 억제 스케줄러
      │  ├─ tdmpc2.py                         # TD-MPC2 SimNorm 잠재동역학 + Two-Hot Twin-Q + 안전비용 + 스타일 조건부 표현 + Safe-MPPI
      │  └─ hybrid.py                         # 계층적 STORM v2(장기 문맥·의도·KL) + TD-MPC2 Safe-MPPI(단기 안전 연속제어·6-DOF 표현) 조율자
      ├─ algorithms/train_storm.py            # 시간 제한(--max-minutes) 고속 오프라인 학습 + ONNX 자동 내보내기
      ├─ export/export_onnx.py                # 정적 ONNX 추출 및 수치 오차 검증
      ├─ scripts/train_gazebo_demo.py         # 3D Gazebo 실시간 학습/평가(--eval-only) 드라이버
      └─ tests/test_gazebo_world.py           # SDF·브리지·C++·카메라 낙상 락·WM 추적·전환 게이트 자동 테스트
```

---

## 2. 개발 환경 준비 및 빌드

### 2.1 필수 환경 (Ubuntu 24.04 / WSL2)
- ROS 2 Jazzy + Gazebo Harmonic (`ros-jazzy-ros-gz-sim`, `ros-jazzy-ros-gz-bridge`, `ros-jazzy-ros-gz-image`, `ros-jazzy-turtlebot3-gazebo`, `python3-colcon-common-extensions`)
- PyTorch / STORM 학습 및 평가용 Python 가상환경(기본 경로: `~/mobi_wsl_venv`, 필요 시 `MOBI_VENV` 환경변수 또는 `--venv` 옵션으로 변경 가능)

```bash
# 1) ROS 2 Gazebo 패키지(lidar_wander) 단독 빌드
#    빌드 결과는 ~/mobi_gazebo_world_build 에 생성되므로 저장소가 깨끗하게 유지됩니다.
bash gazebo_world/build_gazebo_ws.sh

# 2) (선택) STORM 학습/평가용 Python 가상환경 최초 설치
bash gazebo_world/storm_sim/rl_training/scripts/setup_wsl_ros2_gazebo.sh
```

---

## 3. 다른 AI 개발자의 월드모델을 Gazebo에 시뮬레이션하기

다른 AI 개발자가 학습한 STORM(또는 호환 월드모델) 체크포인트는 **`lidar_wander`의 C++/ROS 코드를 수정하거나 재빌드하지 않고** 바로 Gazebo에 붙여 테스트할 수 있습니다.

### 3.1 드롭인(Plug-and-Play) 연동 방식

모델 파일을 `gazebo_world/ros2_pkg/lidar_wander/models/storm/` 폴더(또는 `model_dir:=`로 지정한 폴더)에 복사하면 `storm_adapter.py`가 형식을 자동 인식합니다.

| 우선순위 | 모델 형식 | 파일 예시 | 설명 |
|---|---|---|---|
| 1 | 커스텀 플러그인 | `custom_adapter.py` + `*.pt`/`*.pth` | `feat/care_rl-world-model`의 52D + 64×64 Depth CNN STORM 모델 자동 로드 및 실시간 핫리로드 지원 |
| 2 | TorchScript | `storm_model.ts`, `*.jit.pt` | 모델 클래스 정의 없이 즉시 CUDA/CPU 추론 |
| 3 | ONNX | `storm_model.onnx` | `onnxruntime` 기반 추론 |
| 4 | 표준 STORM PyTorch | `world_model.pth` + `agent.pth` (또는 단일 `.pt`) | 64×64 RGB + 36-bin LiDAR + 목표 벡터 입력의 표준 STORM 구조 자동 로드 |

- `models/storm/`에 모델 파일이 없으면 내장 벽·문 인식 A* 제어기(`classical`)로 자동 폴백됩니다.
- 커스텀 구조의 월드모델이라면 `models/storm/custom_adapter.py`에 `STORMInference(model_dir, config)` 클래스(`reset()`, `act(obs) -> (v, w)`)만 구현하면 됩니다. 자세한 규격은 [models/storm/README.md](ros2_pkg/lidar_wander/models/storm/README.md)를 참고하세요.

### 3.2 Gazebo 시뮬레이션 실행 & 낙상 시나리오 테스트

```bash
# 터미널 1: 빌드 환경 적용 후 통합 시뮬레이션 실행 (Gazebo + Waffle + STORM/A* 제어기)
source /opt/ros/jazzy/setup.bash
source ~/mobi_gazebo_world_build/install/local_setup.bash
ros2 launch lidar_wander fall_sim.launch.py

# (선택) 특정 모델 폴더/파일 지정 또는 C++ 경량 제어기(care_node.cpp)로 실행
ros2 launch lidar_wander fall_sim.launch.py model_dir:=/경로/storm_models world_model_file:=my_storm.pt
ros2 launch lidar_wander fall_sim.launch.py controller:=cpp

# 터미널 2: 정면 카메라 실시간 한글 HUD 창 열기
ros2 run lidar_wander camera_viewer

# 터미널 3: 방별 3D 낙상 연출 및 /fall_alert 발행
ros2 run lidar_wander trigger_fall --room bedroom1      # 안방 문 우회 낙상
ros2 run lidar_wander trigger_fall --room behind_wall   # 벽 바로 너머 낙상 (벽 관통 금지 검증)
ros2 run lidar_wander trigger_fall --reset              # 어르신 기립 복귀

# 시뮬레이션 도중 새 모델 파일로 교체했을 때 재시작 없이 핫리로드
ros2 service call /reload_storm_model std_srvs/srv/Trigger "{}"
```

---

## 4. STORM 강화학습 및 학습 중 실시간 Gazebo 관전

`gazebo_world/run_train4060_gazebo.sh`는 `plan_home.world`(2배속), TurtleBot3 Waffle(시선 카메라·눈가림·떨림), 정면 카메라 HUD 창, STORM 학습/평가를 한 번에 연결합니다.

### 4.1 40분 고속 오프라인 학습 (Gazebo 없이 GPU 집중 학습)

```bash
# 처음부터 40분 학습 (완료 시 storm_4060_trained.pt, _best.pt, .onnx 자동 생성)
bash gazebo_world/run_train4060_gazebo.sh --mode train-only --minutes 40

# 기존 체크포인트에서 이어서 추가 학습
bash gazebo_world/run_train4060_gazebo.sh --mode train-only --minutes 40 \
  --resume gazebo_world/storm_sim/checkpoints/storm_4060_trained.pt
```

### 4.2 학습 도중에도 다른 터미널에서 바로 Gazebo 시뮬레이션 관전

학습 중 2,000스텝마다 `ros2_pkg/lidar_wander/models/storm/storm_4060_latest.pt`가 **원자적 저장(atomic save)** 되므로, 학습을 멈추지 않고 새 터미널에서 현재 가중치의 행동을 바로 확인할 수 있습니다.

```bash
# 학습 중인 최신 스냅샷을 3D Gazebo(2배속) + 정면 카메라 HUD로 결정적 추론(--eval-only)
bash gazebo_world/run_train4060_gazebo.sh --mode eval \
  --resume gazebo_world/ros2_pkg/lidar_wander/models/storm/storm_4060_latest.pt --steps 2000

# 학습 완료 후 최고 성능 모델(_best.pt) 자동 탐색 실행
bash gazebo_world/run_train4060_gazebo.sh --mode eval --steps 2000
```

> - 학습과 `eval`을 동시에 띄워 GPU VRAM이 부족할 경우 `CUDA_VISIBLE_DEVICES="" bash gazebo_world/run_train4060_gazebo.sh --mode eval ...` 로 평가만 CPU 추론할 수 있습니다.
> - WSLg에서 Gazebo 화면이 검게 나오면 `--software-gl` 옵션을 추가하세요.

### 4.3 기타 실행 모드

| 모드 | 명령어 | 용도 |
|---|---|---|
| 실시간 3D 학습 | `bash gazebo_world/run_train4060_gazebo.sh --mode live --steps 2000` | `plan_home.world` 2배속 환경에서 직접 스텝을 밟으며 실시간 학습 |
| 고속 학습 + 핫리로드 관전 | `bash gazebo_world/run_train4060_gazebo.sh --mode fast-sync --steps 20000` | 백그라운드 고속 학습과 `fall_sim.launch.py` 자동 핫리로드 동시 실행 |
| 경량 거실 월드 | `bash gazebo_world/run_train4060_gazebo.sh --mode mobi --steps 1500` | 경량 3D 거실(`mobi_living_room.sdf`)에서 빠른 동작 확인 |

### 4.4 과적합·일반화 검증 시나리오 (미학습 `unseen_studio.world`)

기존 `plan_home.world`와 구조·벽체·중앙 사각지대 기둥·출입구가 완전히 다른 `unseen_studio.world`에서 6종 스트레스 시나리오로 일반화 성능을 검증할 수 있습니다.

| 시나리오 (`--scenario`) | 검증 항목 |
|---|---|
| `unseen_fall_behind_wall` | 미학습 집의 벽 너머 침실 낙상 → 소리/WM 탐색 → 카메라 시각 확정 및 지속 주시 |
| `stranger_crowd` | 낯선 외부인 4명 군집 진입 → 경계 상승, 거리 유지·대피·눈가림/떨림 |
| `loud_bang_startle` | 갑작스런 큰 소음(낙상 아님) → 낙상 오탐지 0건 및 놀람 반응 |
| `novel_with_family` | 미학습 낯선 공간 + 가족 곁 → 사회적 완충 안정성 확인 |
| `moving_owner_wm` | 중앙 기둥 뒤로 이동하는 주인 → 시야 유지 및 이탈 시 STORM WM 예측 추적(`wm_follow`) |
| `face_id_and_flee` | 미확인 외부인 등장 → 2축 180° 목으로 얼굴 신원 확인, 위협 시 반대 방향 대피 |
| `social_bonding` | 단순 대화 vs 쓰다듬기/따뜻한 대화/욕설·무례한 접근에 따른 동적 친밀도 변화 검증 |
| `stress_all` | 위 시나리오들을 에피소드마다 자동 순환하며 종합 성적표 출력 |

```bash
# 예: 5가지 미학습 일반화 시나리오 자동 순환 검증
bash gazebo_world/run_train4060_gazebo.sh --mode eval --scenario stress_all --steps 2000
```

---

## 5. 주요 시뮬레이션 설계 및 검증 기능

| 영역 | 구현 내용 |
|---|---|
| **3D 월드 & 2축 180° 목 팬/틸트 SDF** | `plan_home.world`(15m×15m) + 미학습 `unseen_studio.world`(12m×10m), 3D 관계 명찰·머리 위 배지, Waffle 중심 LiDAR(`/scan`), **2축 180° 목 서보(`neck_yaw_joint` ±90°, `neck_pitch_joint` ±90°)** + `/mobi/neck_pitch_cmd`, 눈 가림 양손·떨림 지느러미 |
| **시야 기반 인원 인지 & 얼굴/WM 신원 확인** | 카메라 시야에 실제 포착된 사람만 인지 인원수(`perceived_num_people`)에 등록하며, 탐사 중 빈 자리 확인 또는 STORM WM 부재 예측 시 인원수 감소. 미확인 인물은 경계를 유지하다 2축 목으로 얼굴을 확인하거나 WM 연속 예측으로 신원 추론 후 친숙도에 맞춰 경계 조정 |
| **제자리 회전 억제·반대 방향 대피·광역 탐험** | 제자리 빙글빙글 회전(`lin_vel≈0, |ang_vel|>0.45`) 대신 180° 목 스캔 + 프론티어 전진 및 페널티 적용, 도주 시 위협 대상 반대 벡터(`away_dot>0`)로 경로 계획·보상, 탐사 모드 시 미방문 원거리 셀·방 탐색 보상 |
| **동적 친밀도 학습 & STORM-RL 정합성** | **60D 상태(기존 52D + Gemma VLM 의미·인물기억 8D, 52D 체크포인트 무손실 자동 이식)** / 11D 행동. 단순 대화는 친밀도 상승이 미미하며, 쓰다듬기·친밀한 대화·주인-방문자 친밀 보증(`owner_endorsed`)·누적 교감으로 상승하고 욕설/비방·무례한 급접근은 친밀도 하락+경계 상승. STORM AC 상상 학습 시 WM 가중치 동결 및 ONNX `StormDeployPolicy` 이산 의도 토큰 분포 정렬 |
| **카메라 전용 낙상 인식 & 지속 주시** | 벽 뒤 충격음이나 추정 신호만으로는 낙상을 확정하지 않으며, **카메라가 낙상 어르신을 시각적으로 인식(`person_detected` + 낙상 감지)** 한 경우에만 비상 확정 및 카메라 시선 고정(접근·현장 대기 중 지속 주시) |
| **자유 탐험 ↔ 주인 동행 전환 게이트** | `주인동행(18~32초)` ↔ `자유탐험(15~26초)` → `주인복귀(수색)` 3단계 구조. 복귀 중에는 **카메라로 주인을 실제로 찾기 전까지** 동행 전환 및 탐험 재진입을 차단해 부자연스러운 모드 진동을 방지 |
| **시야 유지 & 월드모델 예측 추적** | 주인 동행 중 자유롭게 배회하되 카메라 시야각(FOV) 안에 주인을 유지하고, 시야 이탈 시 정답 좌표를 쓰지 않고 STORM 월드모델 디코딩·3-step 미래 상상 궤적(`ElderBeliefTracker`, `wm_follow`)으로 예상 이동 경로를 따라가 재포착 |
| **확률적 정서·신뢰도 & 안전 제어** | 룰베이스 고정 가감 대신 Ornstein-Uhlenbeck 확률 미분방정식 + 가족 사회적 완충(`affective_model.py`), 비순간이동 연속 보행, `gz.transport13` 지속 세션, LiDAR 교착 탈출 복구 |
| **RL 우선 원칙** | 행동 의도·속도·시선 탐색·소리 확인·시야 재포착은 STORM RL과 보상 설계(`care_sim_env.py`, `gazebo_care_env.py`)로 학습하고, 룰베이스는 물리 안전(기울기/들림/LiDAR 충돌), 카메라 확정 낙상 주시 락, 모드 전환 게이트에만 최소 적용 |

---

## 6. Gemma VLM 연동 출력 규격 (`gemma_scene_v2` → `60D` 월드모델)

VLM을 **Gemma**로 교체할 때 `/perception/scene_context` (`std_msgs/String` JSON, 기존 `person_id`·`action`·`event` 100% 하위 호환)에 아래 `gemma_scene_v2` 필드를 포함해 `0.5~2 Hz` 비동기 발행하면 STORM v2(`obs[52..59]`) · TD-MPC2 안전비용 · `StateAggregator` 옷차림/장기 인물 기억과 자동 동기화됩니다 *(기존 `52D` 체크포인트도 무손실 자동 이식)*.

| JSON 필드 | 범위 / 값 | 월드모델 `obs[52..59]` 및 메모리 매핑 |
|---|---|---|
| *(수신 경과)* | `12초` 선형 감쇠 `0..1` | `obs[52]` `gemma_valid_freshness` |
| `owner_visitor_rapport` | `-1.0 ~ +1.0` | `obs[53]` + `>= 0.45` 시 `owner_endorsed` 자동 적용 |
| `fall_assessment` | `{state: none\|resting_lying\|suspected_fall\|confirmed_fall, confidence: 0..1}` | `obs[54]` `fall_semantic_conf` (`resting_lying`은 `<= 0.15`) |
| `person_intent_to_robot` | `-1.0 ~ +1.0` | `obs[55]` 로봇을 향한 시각적 의도 |
| `people[].outfit_tags` | `{top_color, top_type, bottom_color, glasses, hair, accessories}` | `obs[56]` `vlm_appearance_match` + `appearance_memory` 뒷모습 재인식 |
| `scene_social_tone` | `-1.0 ~ +1.0` | `obs[57]` 실내 사회적 분위기 |
| `visual_hazard_score` | `0.0 ~ 1.0` | `obs[58]` + TD-MPC2 시각 위험 안전비용 |
| `room_type` | `unknown\|living\|kitchen\|bedroom\|bathroom\|entrance` | `obs[59]` 공간 의미 유형 코드 |
| `people[].is_real_person` | `true\|false` | `false` 시 TV·거울·포스터 오탐 인물 자동 제거 |

---

## 7. 자동 테스트 실행

```bash
PYTHONPATH=gazebo_world/storm_sim ~/mobi_wsl_venv/bin/python -m pytest gazebo_world/storm_sim/rl_training/tests/test_gazebo_world.py -v
```

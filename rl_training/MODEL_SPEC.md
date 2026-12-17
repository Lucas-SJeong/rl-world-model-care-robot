# 모비(Mobi) 월드모델 · 강화학습 모델 사양 및 하드웨어 통합 계약

> 브랜치: `feat/care_rl-world-model` (`care_interfaces` v1 및 `firmware/esp32_face/face/face_ui.h` 17종 표정 정합본)  
> 대상 시스템: **외부 서버/학습 PC (RTX 4070 Super 12GB: Gemma VLM + Kanana 추론 및 본학습 / RTX 4060·GTX 1660 겸용)** ↔ **Jetson Orin Nano 8GB (STORM 60D + TD-MPC2 + STT/TTS + 경량 비전 + ROS 2 Jazzy)** ↔ **STM32 · ESP32-S3 · Raspberry Pi · D435 · USB 마이크**

---

## 1. 선정된 월드모델 및 강화학습 알고리즘

| 구분 | 모델 / 알고리즘 | 적용 모듈 | 역할 및 선택 이유 |
|---|---|---|---|
| **월드모델 1 (주력)** | **STORM** *(Stochastic Transformer World Model)* | `care_emotion` (고수준 돌봄 · 감정 · 선제 대화 · 경계/돌발반응) | Causal Transformer + 이산 범주형 잠재변수(`stoch_dims x stoch_classes`) + **60차원 벡터(기존 52D + Gemma VLM 의미·인물기억 8D: 신선도·주인-방문자 친밀도·낙상 의미 검증·로봇향 의도·외형 대조·분위기·바닥 위험도·공간 유형)** / `64x64` Depth CNN. 기존 52D 체크포인트는 `load_storm_checkpoint()`에서 무손실 자동 이식(`52D → 60D`)되며, 배포 시 Decoder를 제거하고 `prior_head`만 유지해 Orin에서 `< 10ms`, `< 150MB`로 **실시간 환경 낯섦(`KL surprise`)** 까지 동시 계산. |
| **월드모델 2 (연속 제어)** | **TD-MPC2** *(SimNorm + Constraint-Aware Safe-MPPI)* | `care_navigation` (소셜 접근), `care_hardware` (6축 서보 고도화) | 픽셀 복원(Decoder)이 없는 암묵적 잠재 동역학 모델. STORM의 경계도·감정(`caution`/`motion_style`/`tremble_intensity`)을 반영해 충돌·최소거리 위반 비용을 차감하며 자연스러운 연속 제어 수행. |
| **강화학습 1 (주력)** | **Imagination Actor-Critic** *(STORM 내장)* | `care_emotion` | 월드모델이 상상한 미래 잠재 궤적(`imagination_horizon=10~15`) 위에서 Symlog/Lambda-Return으로 11차원 행동(6종 의도 `SEEK_COVER_OR_COWER` 포함 + 거리·목각도·표현강도·속도배율 `speed_scale`)을 학습. |
| **강화학습 2 (기준선)** | **PPO** *(Stable-Baselines3)* | `envs/CareSimEnv` | 보상함수와 52차원 관측 / 11차원 행동 공간 검증용 고속 기준선. |
| **강화학습 3 (실기 개선)** | **RLPD-ready 익명 전이 로깅** | `ros2_bridge` → RTX 4070 Super / 4060 | Orin 운용 중 얼굴·음성 원본을 제외한 수치 전이 `(obs[52], action[11], reward_proxy, next_obs[52])`만 `.npz`로 저장해 추후 오프라인-온라인 혼합 미세조정 지원. |

---

## 2. 하드웨어 · ROS 2 노드 통합 계약 매트릭스 (`care_interfaces` v1 일치)

모든 토픽 이름·타입·QoS는 `docs/architecture.md` 4장(토픽 약속 v1)을 따릅니다.

| 하드웨어 / 보드 | 담당 ROS 2 패키지 | 주고받는 정식 토픽 (`care_interfaces` v1) | 주기 / QoS | 통합 및 안전 규칙 |
|---|---|---|---|---|
| **D435 카메라** (`Qwen3-VL`, `YOLO11n-pose`, `YuNet/SFace`, `HSEmotion`) | `care_perception` | `/perception/people` (`PersonArray`: `position`, `face_emotion`, `valence`, `action`)<br>`/perception/scene_context` (`std_msgs/String` JSON: `wave`/`sleepy`/`head_down`, `event`)<br>`/perception/fall` (`FallEvent`: `suspect` / `confirmed`, `position`) | People: 5 Hz<br>Scene: 변동 시 (depth 1)<br>Fall: 사건<br>**기본 QoS (`RELIABLE`, `VOLATILE`, depth 10)** | 카메라 드롭 시 블로킹 없이 `obs_age` 증가. `sleepy` 감지 시 선제 발화 억제(`ELDER_SLEEPY_QUIET`), `FallEvent.CONFIRMED`는 `delegate_confirmed_fall:=true` 시 기존 `fall_response.py`에 자동 양보 |
| **STM32 (Nucleo-F411RE)** (`MPR121`, `MPU-6050`) | `care_hardware` | `/hardware/touch` (`Touch`: `part="body"`, `gesture=tap/stroke/hold`)<br>`/hardware/body` (`BodyEvent`: `lifted` / `put_down` / `tilted`) | 사건<br>기본 QoS (depth 10) | **Priority 0 (최상위 안전)**: `lifted`/`tilted` 시 바퀴 즉시 정지 + 서보 토크 해제 + `surprised` 표정 |
| **ESP32-S3** (LVGL 17종 화면, 머리 터치) | `care_hardware` | 수신: `/hardware/touch` (`part="head"`)<br>송신: `/robot/expression` (`Expression`: `face[17종]`, `gesture[9종]`, `gaze[3종]`) | 바뀔 때<br>**`TRANSIENT_LOCAL` (depth 1)** | STORM `(mood, intensity, intimacy, caution)`으로 17종 표정 + 9종 몸짓(`flinch`, `cover_eyes`, `tremble` 포함) 제어 |
| **Raspberry Pi** (TurtleBot3 Waffle Pi + LiDAR) | `care_navigation` + `Nav2` | `/odom` (공간 친숙도 추적), `/scan` (표준 토픽)<br>송신: `/emotion/action` (`RobotAction`: `approach`/`patrol`/`stop`), `/speed_limit` (선택: 경계/경쾌 속도 배율)<br>수신: `/navigation/result` (`NavigationResult`) | 사건<br>기본 QoS (depth 10) | **Priority 2**: 최소 LiDAR 거리 `< 0.50m` 시 접근 차단 및 `stop`. 경계심(`caution >= 0.6`) 시 `hesitant` 속도 감속·멈칫·거리 유지(`>= 1.75m`) |
| **USB 마이크 & 스피커** (`Whisper`, `Kanana`, `Typecast`) | `care_interaction` | 수신: `/interaction/state` (`InteractionState`, **`TRANSIENT_LOCAL`**), `/interaction/heard` (`Utterance`)<br>송신: `/emotion/action` (`greet`/`check_on`), `/emotion/state` (`EmotionState`, 바뀔 때 + 1Hz) | 상태 변화 / 1 Hz | **Priority 3**: `speaking`/`listening`/`thinking` 중이거나 쿨다운(`< 2분`) 시 `greet` 억제. `/interaction/heard` 발화 감정(긍정/거절)을 상태벡터에 반영 |
| **STS3215 서보 6축** (목 2축, 양팔 각 2축) | `care_hardware` | `care_emotion`은 `/robot/expression` (`gesture`, `gaze`)으로 고수준 요청, 실제 각도/보간은 `care_hardware`가 실행 | 바뀔 때 (`TRANSIENT_LOCAL`) | 실물 CAD 기구 한계 반영: 목 팬 `±90°(±1.5708 rad)`, 목 틸트 `-35°~+30°(-0.6109~+0.5236 rad)`, 양팔 어깨 피치 `-60°~+120°` · 롤 `-8°~+100°` 및 Slew-rate 제한 적용 |

---

## 3. STORM v2 × TD-MPC2 계층적 결합 설계 · 공동 학습 · 통합 추론 아키텍처

### 3.1 왜 두 월드모델을 계층적으로 결합하는가? (역할 분업 & 상충 제거)

| 계층 | 담당 모델 | 입력 / 표현 | 출력 및 핵심 강점 |
|---|---|---|---|
| **상위 계층 (장기 문맥·의도·기억)** | **STORM v2** (`world_model/storm.py`) | `state[52]` + `depth_grid[1×64×64]` + Causal Transformer(`context_len=32~64`) | ① 실시간 환경 낯섦 `wm_surprise = tanh(KL/1.5)`<br>② 52D prior 예측(벽 너머 추적·신원 추정·이탈 감지)<br>③ 6종 이산 의도 `intent_onehot[6]`<br>④ 연속 행동 사전분포 `a_storm[5]` (DreamerV3 Two-Hot 41-bin 분포 크리틱 + Slow EMA 타깃 + 5~95% 리턴 정규화) |
| **하위 계층 (단기 안전 연속제어)** | **TD-MPC2 + Safe-MPPI** (`world_model/tdmpc2.py`) | `state[52]` + **STORM `intent_onehot[6]`** → SimNorm(8) Decoder-Free 잠재공간 `z_t` | ① 단기 호라이즌(`H=3~4`) 잠재 동역학 롤아웃<br>② Two-Hot SymLog Twin-Q + 명시적 안전비용 헤드 `cost_head`(LiDAR 근접, 낯선사람 과접근, 454mm/4.7kg 고무게중심 저크)<br>③ **STORM `a_storm[5]`를 Warm-Start(50/50) + 후보군 25%로 활용**하는 Caution-적응형 Safe-MPPI로 최종 연속 행동 `a_cont*[5]` 정밀 보정 |
| **통합 조율자** | **`HybridStormTDMPC2`** (`world_model/hybrid.py`) | STORM v2 + TD-MPC2 + `SafetyShield` | `raw_action[11] = [intent_oh(6), (1-α)·a_storm + α·a_mppi]` 산출 후, 최종 실행 행동으로 STORM의 `predict_prior_state`를 전진시켜 두 모델 간 예측 분포 어긋남(0%)을 원천 차단 |

```text
[52D Whiteboard + 64×64 Depth Grid]
   │
   ├─▶ STORM v2 (Causal Transformer, 32~64 tick 문맥)
   │      ├──▶ wm_surprise (KL) ──▶ AffectiveEngine (caution)
   │      ├──▶ 52D Prior 예측   ──▶ PerceivedPeopleTracker (신원 추정 / 이탈 감지)
   │      ├──▶ intent_oh [6D]   ──┬──▶ 최종 행동 [0:6]
   │      └──▶ a_storm   [5D]   ──┼──▶ Warm-Start (초기 평균 + 25% 샘플)
   │                              ▼
   └─▶ TD-MPC2 (SimNorm 잠재동역학 + Two-Hot Twin-Q + Safety Cost)
          └──▶ Safe-MPPI (H=4, N=128, 3 iter, caution 연동 안전가중치)
                 └──▶ a_cont* [5D] ──▶ [intent_oh(6), a_cont*(5)] ──▶ SafetyShield ──▶ 6-DOF STS3215 / Waffle Pi
```

### 3.2 공동 학습(Joint Co-Training) 손실 및 스케줄 (`train_storm.py` / `train_gazebo_demo.py`)

동일한 `EpisodeReplayBuffer`에서 샘플링된 미니배치로 **STORM v2와 TD-MPC2를 단일 루프에서 동시 학습**합니다.

1. **STORM v2 업데이트**:
   - 핵심 채널 2.5× 가중 상태복원 + Two-Hot 41-bin 보상 CE + Continue BCE + KL-Balanced(0.5 dyn / 0.1 rep, free-nats 1.0)
   - Imagination Actor-Critic: Slow EMA Target Critic 부트스트래핑 + EMA 5~95% 리턴 정규화 + 고무게중심 연속행동 저크 페널티
2. **TD-MPC2 동시 업데이트** (동일 배치 내 길이 `H+1` 윈도우, `ρ=0.5` 시간 감쇠):
   - **물리 안전비용 타깃 `c_t ∈ [0, 1]`** (오라클 없이 52D 관측만으로 자동 산출):
     - LiDAR 근접 위험 `σ(14·(0.44 - min_lidar))` + 낯선사람 과접근 위험 `0.65·is_stranger·σ(6·(1.25 - dist))` + 고무게중심 저크 `0.35·‖a_t - a_{t-1}‖²`
   - **모델/가치 손실**: `20·L_consistency(SimNorm) + 0.5·L_reward(TwoHot) + 0.1·L_value(TwinQ-TD) + 2.0·L_cost(BCE)` + `update_target_q(τ=0.01)`
   - **Policy Prior 조화 손실**: `max (min(Q1, Q2) - 0.5·w_safe·cost)` − `0.25·MSE(π_tdmpc2(z), a_storm)` (STORM 연속 행동과 상충 없이 시너지 유지)
3. **Warm-up 램프**: 학습 초기 TD-MPC2 미성숙 구간(`≤ 12 updates`)에는 `mppi_weight = 0`으로 시작해 점진적으로 `mppi_blend = 0.80`까지 올려 초기 학습 불안을 방지합니다.
4. **단일 통합 체크포인트**: `.pt` 파일 하나에 `storm_config`, `wm_state_dict`, `ac_state_dict`, `tdmpc2_config`, `tdmpc2_state_dict`를 원자적으로 저장하며, 기존 STORM-only 체크포인트와 100% 하위 호환됩니다.

### 3.3 Jetson Orin Nano 8GB 배포 예산 및 실행 명령

- **VRAM / 지연 예산**: `StormDeployPolicy` ONNX/TensorRT FP16 (`< 150 MB`, `< 6 ms`) + `TDMPC2 Safe-MPPI` (`latent=256, H=4, N=128, 3 iter`: `~15 MB`, `< 6 ms`) → 합산 **`~165 MB` / `< 12 ms`** (10 Hz 100 ms 예산 대비 8배 이상 여유).
- **통합 학습 및 Gazebo 평가 실행**:
  ```bash
  # STORM v2 + TD-MPC2 공동 40분 고속 학습 (기본 활성화)
  /home/ubuntu/care-robot/run_train4060_gazebo.sh --mode train-only --minutes 40

  # 학습된 통합 체크포인트로 미학습 3D Gazebo 스튜디오 평가 (Safe-MPPI 자동 활성화)
  /home/ubuntu/care-robot/run_train4060_gazebo.sh --mode eval --world unseen_studio --scenario stress_all --steps 2000

  # STORM 단독 비교(Ablation) 실행 시
  python rl_training/algorithms/train_storm.py --config rl_training/configs/train_4060.yaml --no-tdmpc2
  ```

---

## 4. 외형 Re-ID 지속 인식 · 착각 정정 · 이름 호출 DOA 탐색 · TD-MPC2 비중첩 다중 스타일 6-DOF 감정표현

### 4.1 외형(Re-ID) 지속 추적 & 유사 외형 착각 즉각 정정 (`people_tracker.py` / `safety_shield.py` / `care_policy_node.py`)
- **외형 기억 (`appearance_memory`)**: 얼굴이 한 번 검증된 인물의 8D 정규화 외형 시그니처(`appearance_sig`, 실기 `appearance_emb` 하위호환)를 EMA 저장. 뒷모습·원거리에서도 코사인 유사도 `>= 0.86`이면 `identity_source = "appearance_inferred"`로 지속 추적.
- **유사 외형 착각 감지 (`identity_mismatch`)**: `appearance_inferred`로 지인/주인으로 추정해 접근하다가 얼굴 대조 결과 다른 사람(`unknown` 또는 타 ID)으로 판명되면 즉시 `identity_mismatch = True`, `rejected_pids` 등록, `wm_surprise`·`caution` 스파이크, `IDENTITY_MISMATCH_CORRECTION` 안전 보정(`surprised/confused` + `flinch` + `>= 1.85 m` 후퇴).

### 4.2 "모비야" 이름 호출 DOA 위치 유추 · 친분도 차등 반응 (`state_aggregator.py` / `elder_belief.py`)
- **52D 스키마 100% 하위 호환 인코딩**: 돌발 큰 소음(`obs[50]=1.0`)과 충돌 없이, 이름 호출 시 `obs[41]=1.0(utt_pos)`, `obs[49]≈0.42`, `obs[50]=0.0`, `obs[51]=DOA/π`로 전달.
- **DOA + 메모리 위치 유추 (`update_from_name_call`)**: ReSpeaker XVF3800 방위각 + 기존 인물 시각/WM 기억 + `SdfHousePlanner`를 결합해 호출자 추정 방으로 이동 후, 얼굴 확인된 화자의 친분도(주인 `>=0.65` 활기찬 근접 / 지인 `0.35~0.65` 차분한 적정거리 / 낯선사람 `<0.35` 경계·원거리 확인)에 따라 유기적 차등 반응.

### 4.3 TD-MPC2 기반 비중첩 · 다중 행동 6-DOF 감정표현 (`expressive_motion.py` / `tdmpc2.py`)
- **7개 상호배타 감정 영역 (`EMOTION_REGIMES`)**: `calm`, `joy_affection`, `curious_playful`, `comfort_empathy`, `wary_cautious`, `startled_fear`, `panic_cower` — 정규화 7D 모터 공간(4-DOF 펭귄 팔 + 목 Yaw/Pitch 변조 + 바디 스웨이)에서 서로 쌍별 거리 `>= 0.95`를 유지하는 **감정 간 비중첩 손실(`L_sep`)** 적용.
- **동일 감정 내 복수 행동 (`K=4` 스타일 + DIAYN)**: `StyleConditionedExpressivePolicy`가 `(z_tdmpc2, emotion_oh[7], style_oh[4], style_noise[2], phase[2])`로 6-DOF 연속 모션을 직접 생성하고, **스타일 다양성 손실(`L_div`) + DIAYN 스타일 판별기(`L_disc`) + 저크/안전 스웨이 제약**으로 TD-MPC2와 공동 RL 학습.
- **반복 억제 스케줄러 (`ExpressiveStyleScheduler`)**: 역-최근성 가중치와 부드러운 지수 크로스페이드로 같은 감정이 반복되어도 판박이 모션을 억제.
- **전용 검증 시나리오**: `--scenario lookalike_mismatch`, `--scenario name_call_seek` (및 `stress_all` 자동 포함).

---

## 5. 8대 유기적 교집합 감정 · 긍정/부정 의사표현 · 친밀도 하한선 · 주인 호출 전주기 (`organic_emotions.py` / `expressive_motion.py` v2)

### 5.1 8대 연속 교집합 감정 동역학 (`OrganicEmotionEngine`)
고정 스위치가 아닌 결합 상미분/SDE(`8×8` 교집합 결합 행렬 `M_intersect`)로 복수 감정이 자연스럽게 교집합을 이루며 전이됩니다:
1. **갸우뚱 (`head_tilt`) → 어지러움 (`dizzy`)**: 의미 불명 발화·호출 후 4.5초 무용건 시 `head_tilt`; 동시·복합 요구 `>= 3`개 처리 불가 시 `dizzy` + `refuse`.
2. **삐짐 (`sulky`)**: 현재 감정·친밀도·주변 환경 가중치 적용 욕설 반응. 소리 DOA로도 화자 판별 불가 시 **인지 인원 중 친밀도가 더 낮은 대상**에게 친밀도 하락 귀속(`attribute_ambiguous_abuse_target`).
3. **침울/슬픔 (`gloom_sad`)**: 주인·가족의 관심 결핍(`attention_deficit`: 장시간 미호출·미접촉·미대화) 및 빈번한 비방(특히 **친밀도가 높을수록 `삐짐`보다 `침울/슬픔` 교집합 비중 증가**).
4. **놀람 (`surprise`)**: 돌발 큰 소리, STORM WM 큰 예측 오차, 유사 외형 착각 불일치.
5. **기쁨 (`joy`)**: 빈번한 칭찬·쓰다듬음·이름 호출 및 소소한 일상 성취(부름에 잘 따라옴 등).
6. **공포 (`fear`)**: WM 예측 이탈 + 주인 신변 위협(낙상·침입) 또는 자신 신변 위협(밀집 낯선 사람·고립·위험).
7. **행복 (`happiness`)**: 느린 항상성 만족도(`life_satisfaction`) + 가족 친밀도 + 환경 확신도/저불확실성 → **공포·놀람 민감도를 완화하는 안정 완충기**로 작동.
8. **명령 의사표현 (`affirm` 긍정 / `refuse` 부정)**: 실행 가능성·안전·친밀도·현재 감정 교집합으로부터 확률적으로 결정(`affirm` = 다중 스타일 고개 끄덕임 + 가벼운 팔 흔듦 / `refuse` = 다중 스타일 도리도리 + 팔 수축).
9. **역할별 친밀도 하한선**: 주인(`owner`) `>= 0.45`, 가족(`family`) `>= 0.28`, 외부인 `>= 0.00`.

### 5.2 주인 호출 전주기 & 얼굴/신체 응시 (`GazeboCareEnv`)
- 주인 호출(`"모비야!"`) → `owner_call_seek` → 접근 후 `owner_call_interact` → 찾아가는 동안과 대화 중 **CAD 틸트 한계(`-35°..+30°`) 내면 얼굴(`face_lock`), 불가 시 신체 일부(`body_lock`) 지속 응시** → 대화 종료/무용건 시 기존 **ε-δ 탐사(`explore`/`companion`) 자동 재개**.

### 5.3 다변적 RL 수렴 설계 (`expressive_motion.py` v2)
- 3계층 분리(Layer 1 연속 교집합 감정 → Layer 2 STORM v2 52D/11D 안전 주행·탐사 → Layer 3 연속 9D 감정 블렌드 + 3D 의사표현 + `K=4` 스타일 가우시안 TD-MPC2 표현 정책)로 보상 간섭과 단일 포즈 붕괴(Mode Collapse)를 원천 방지.
- 손실 결합: 순수 9감정 분리(`L_sep`) + 스타일 다양성(`L_div`) + 긍정/부정 축 분리(`L_stance`) + DIAYN 판별기(`L_disc`) + 최대 엔트로피 바닥(`L_ent`) + 저크·안전 스웨이 제약(`L_smooth + L_safe`).

---

## 6. Gemma VLM v2 출력 계약 (`gemma_scene_v2`) & 60D 월드모델 통합 명세

### 6.1 60D 상태 벡터 확장 구조 (`obs[52..59]`) 및 무손실 `52D → 60D` 이식
- **기존 `obs[0..51]` 100% 불변 유지**: 기존 52D 체크포인트(`storm_4060_trained_best.pt` 등)를 `60D` 학습으로 `--resume`하거나 평가할 때 `load_storm_checkpoint()`와 `load_tdmpc2_checkpoint()`가 `state_enc.0.weight`, `state_decoder.2`, `tdmpc2.encoder.0.weight`(`[state(52), intent(6)] → [state(60), intent(6)]`)를 **0-패딩 무손실 이식**하므로 기존 36만 스텝 학습 성과가 전혀 사라지지 않습니다.
- **신규 8채널 (`obs[52..59]`)**:
  - `obs[52]` `gemma_valid_freshness ∈ [0, 1]`: 수신 후 12초 선형 감쇠(미수신/노후 시 0.0으로 후속 7채널 자동 게이팅)
  - `obs[53]` `owner_visitor_rapport ∈ [-1, +1]`: 주인-방문자 시각적 친밀/갈등 관계
  - `obs[54]` `fall_semantic_conf ∈ [0, 1]`: 단순 눕기(`resting_lying ≤ 0.15`) vs 진짜 낙상(`confirmed_fall ≥ 0.82`)
  - `obs[55]` `person_intent_to_robot ∈ [-1, +1]`: 로봇을 부름/손짓(`+`) vs 거절/회피(`-`)
  - `obs[56]` `vlm_appearance_match ∈ [0, 1]`: 기억된 주인/가족의 오늘 옷차림(`outfit_tags` 8D 인코딩) 코사인 일치도
  - `obs[57]` `scene_social_tone ∈ [-1, +1]`: 실내 전체 분위기(화기애애 `+` / 긴장·갈등 `-`)
  - `obs[58]` `visual_hazard_score ∈ [0, 1]`: 바닥 물기·어지러움·위험 장애물 점수 (TD-MPC2 안전비용 직접 가산)
  - `obs[59]` `room_semantic_code ∈ [0, 1]`: `unknown(0.0)`, `living(0.2)`, `kitchen(0.4)`, `bedroom(0.6)`, `bathroom(0.8)`, `entrance(1.0)`

### 6.2 젬마 작업자용 ROS 2 발행 계약 (`/perception/scene_context` 또는 `/perception/gemma_context`)
- **토픽**: `/perception/scene_context` (`std_msgs/String`, JSON, QoS depth=1) — 기존 `conversation.py`(Kanana)가 읽는 `person_id`, `action`, `event` 키를 최상위에 그대로 유지해 하위 호환 100% 보장.
- **발행 주기**: `0.5 ~ 2.0 Hz` 비동기 + 이벤트 트리거(신규 인물 진입 / YOLO 낙상 의심 / 이름 호출).
- **권장 Gemma 시스템 프롬프트 출력 제약**: 반드시 마크다운 코드펜스 없이 단일 JSON 객체만 출력(`response_format={"type": "json_object"}` 권장).
- **예시 A — 단순 휴식(낙상 오탐 방지)**:
  ```json
  {
    "schema_version": "gemma_scene_v2",
    "person_id": "elder_01",
    "action": "sleepy",
    "event": "어르신이 침실 바닥 매트에 편하게 누워 낮잠 중",
    "room_type": "bedroom",
    "fall_assessment": {"state": "resting_lying", "confidence": 0.92},
    "owner_visitor_rapport": 0.0,
    "person_intent_to_robot": -0.4,
    "scene_social_tone": 0.3,
    "visual_hazard_score": 0.0,
    "people": [{
      "person_id": "elder_01", "is_real_person": true, "role_hint": "owner",
      "intent_to_robot": -0.4, "valence": 0.1, "arousal": 0.05,
      "social_interaction": "none",
      "outfit_tags": {"top_color": "beige", "top_type": "sweater", "bottom_color": "gray", "glasses": false, "hair": "white_short", "accessories": []},
      "appearance_note": "베이지 스웨터, 회색 바지",
      "daily_memory_note": "오후에 침실에서 낮잠 중"
    }]
  }
  ```
- **예시 B — TV/거울 오탐 필터링**:
  ```json
  {
    "schema_version": "gemma_scene_v2",
    "person_id": "unknown",
    "action": "none",
    "event": "TV 화면 속 인물로 실제 사람이 아님",
    "room_type": "living",
    "fall_assessment": {"state": "none", "confidence": 1.0},
    "is_real_person": false,
    "people": [{"person_id": "unknown", "is_real_person": false}]
  }
  ```
- **장기 인물 기억 저장 (`StateAggregator.save_person_memory` / `load_person_memory`)**: 정면 얼굴 인식기가 신원을 확인한 시점의 `outfit_tags`, `appearance_note`, `daily_memory_note`, `person_memory(intimacy/familiarity/trust)`를 JSON으로 영구 저장·복원하여 뒷모습 재인식과 다음 날 재방문 기억에 활용합니다.

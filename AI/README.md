# 감정 돌봄 로봇 실행 안내

Windows PC에서 카나나 대화 서버를 실행하고, Jetson Orin에서 Qwen 비전 서버와 Whisper 로봇 앱을 실행합니다.
아래 실행 명령은 저장소의 `AI/` 폴더에서 시작합니다.

- [Windows 카나나 서버](#windows-카나나-서버)
- [Jetson Orin 앱](#jetson-orin-앱)

## Windows 카나나 서버

Windows x64와 NVIDIA GPU 환경을 기준으로 합니다. 카나나 1.5 8B Instruct를 `llama-server.exe`로 실행하고, 팀에서 따로 전달한 v6 LoRA를 적용합니다.

### 1. llama.cpp 실행 파일 받기

[llama.cpp 공식 b12431 Release](https://github.com/ggml-org/llama.cpp/releases/tag/b12431)에서 아래 ZIP 두 개를 다운로드합니다. `b12431`은 센터 PC에서 확인한 실행 파일 버전입니다.

- `llama-b12431-bin-win-cuda-13.5-x64.zip`
- `cudart-llama-bin-win-cuda-13.5-x64.zip`

두 ZIP을 이 폴더 아래 `runtime`에 풉니다. `runtime/llama-server.exe` 옆에 두 ZIP의 DLL이 같이 있어야 합니다.

### 2. 카나나 기본 모델 받기

공식 모델은 [카카오 Kanana 1.5 8B Instruct 2505](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505)입니다. 공식 저장소의 Safetensors를 받아 `llama.cpp`에서 읽을 수 있는 Q4_K_M GGUF로 변환합니다. 이미 팀과 같은 8B Instruct의 `kanana-1.5-8b-q4km.gguf`를 보유하고 있다면 `models` 폴더에 넣고 3번으로 넘어가세요.

직접 변환하는 경우 [llama.cpp b12431 소스 ZIP](https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12431.zip)을 받아 이 폴더 아래 `llama.cpp-b12431`에 풉니다. Python 3.12를 설치하고, 원본과 변환 결과를 함께 둘 수 있도록 약 50GB의 여유 공간을 확보합니다.

이 폴더에서 PowerShell을 열고 차례로 실행합니다. `venv`는 이 변환에 쓰는 Python 패키지를 별도 환경에 설치합니다.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r .\llama.cpp-b12431\requirements\requirements-convert_hf_to_gguf.txt huggingface_hub
& .\.venv\Scripts\hf.exe download kakaocorp/kanana-1.5-8b-instruct-2505 --local-dir .\models\kanana-hf
```

첫 명령으로 원본을 F16 GGUF 형식으로 변환한 뒤, 두 번째 명령으로 Q4_K_M으로 줄입니다.

```powershell
& $python .\llama.cpp-b12431\convert_hf_to_gguf.py .\models\kanana-hf --outfile .\models\kanana-1.5-8b-f16.gguf --outtype f16
& .\runtime\llama-quantize.exe .\models\kanana-1.5-8b-f16.gguf .\models\kanana-1.5-8b-q4km.gguf Q4_K_M
```

### 3. v6 LoRA를 넣고 서버 켜기

팀에서 별도로 받은 `kanana-8b-care-lora-v6.gguf`를 `models`에 넣습니다. 실행에 쓰이는 경로는 다음과 같습니다.

```text
start-kanana.cmd
runtime/
  llama-server.exe
  … DLL 파일
models/
  kanana-1.5-8b-q4km.gguf
  kanana-8b-care-lora-v6.gguf
```

```powershell
.\start-kanana.cmd --check
.\start-kanana.cmd
```

`--check`는 파일 위치와 서버 실행 파일 버전을 확인합니다. 서버 창을 켜둔 상태에서 새 PowerShell 창에서 아래 명령을 실행하면 로딩 상태를 확인할 수 있습니다.

```powershell
curl.exe --max-time 5 http://127.0.0.1:8081/health
```

Orin에서는 `127.0.0.1` 대신 서버를 실행한 Windows PC의 **LAN IP**로 접속합니다. 벤치마크의 `config.json`에도 같은 PC 주소와 포트 `8081`을 지정합니다.

## Jetson Orin 앱

Jetson Orin에서 마이크와 RealSense 카메라를 읽고, **Whisper로 받아쓰기 → PC의 카나나로 대화 응답 생성 → Typecast로 음성 재생**을 수행합니다. Orin의 Qwen3-VL은 카메라 장면을 해석하고, 같은 Orin에서 웹 대시보드를 제공합니다.

### 1. 설치 전에 준비할 것

| 준비할 항목 | 어디에 두는지 또는 어떻게 연결하는지 |
| --- | --- |
| Orin용 `llama-server` | `~/llama.cpp/build/bin/llama-server` |
| Qwen3-VL 모델과 이미지 프로젝터 | `~/models/qwen3vl-4b.gguf`, `~/models/qwen3vl-4b-mmproj.gguf` |
| 카나나 1.5 8B Instruct + v6 LoRA | **Windows 서버 PC**에 설치. 별도로 전달받은 v6를 적용한 카나나 서버의 LAN 주소와 포트 `8081`을 확인 |
| RealSense와 USB 마이크 | Orin에 연결. RealSense Python 모듈 `pyrealsense2`를 Orin 가상환경에서 불러올 수 있어야 함 |
| Typecast와 스피커 | Typecast API 키를 Orin 설정에 넣고, 스피커를 PipeWire 출력 장치로 선택. 앱은 `pw-play`로 재생 |

이 폴더에 Python 가상환경, 모델 파일, 얼굴 특징 파일, 기억 DB, 녹음, API 키를 넣을 필요는 없습니다. 낙상용 TensorRT 엔진과 패키지는 아래 선택 기능을 참고하세요.

#### Python 가상환경

이미 동작하는 `~/pyvenv`가 있으면 그 환경을 사용합니다. 새 Orin이라면 가상환경을 만들고 이 폴더에서 Python 패키지를 설치합니다.

```bash
python3 -m venv ~/pyvenv
source ~/pyvenv/bin/activate
python -m pip install -r orin/requirements.txt
```

RealSense는 Orin 환경에 맞게 설치된 Python 바인딩을 사용합니다. 아래 명령은 같은 가상환경에서 바인딩을 불러오고 현재 연결된 장치 수를 확인합니다.

```bash
python -c 'import pyrealsense2 as rs; print(len(rs.context().query_devices()))'
arecord -l
wpctl status
```

`arecord -l`은 녹음 장치, `wpctl status`는 기본 오디오 출력 장치를 보여줍니다. 마이크 이름이 기본값과 다르면 아래 앱 설정을 바꿉니다.

#### 로컬 설정

`orin/robot_runtime.py` 위쪽에서 마이크 장치와 카나나·Qwen 서버 주소를 설치 환경에 맞춥니다.

| 설정 | 바꿀 때 |
| --- | --- |
| `SLM_URL` | 카나나 서버 IP가 다를 때 `http://<서버-PC-LAN-IP>:8081/v1/chat/completions`로 지정 |
| `MIC_DEVICE` | 다른 마이크를 쓸 때 `arecord -l`에 표시된 ALSA 카드 이름·장치 번호 확인 |
| `VLM_URL` | Qwen이 같은 Orin에서 포트 `8080`으로 실행되면 기본값 사용 |
| `USE_FALL_POSE` | TensorRT 엔진 준비 전에는 `False`로 두면 카메라·대화 기능만 시험 가능 |

Typecast를 사용할 때 API 키를 현재 터미널에 입력할 수 있습니다. 아래 방식은 키 입력을 화면에 표시하지 않습니다.

```bash
read -rsp 'Typecast API key: ' TYPECAST_API_KEY
echo
export TYPECAST_API_KEY
```

항상 불러오게 하려면 GitHub 폴더 바깥의 `~/.config/care-robot/env`에 값을 `export TYPECAST_API_KEY=...` 형식으로 저장합니다. `robot-start.sh`가 해당 파일을 읽습니다. 관리자 PIN은 대시보드의 관리자 화면에서 설정할 수 있고, 저장 파일도 GitHub 폴더 바깥에 생성됩니다.

### 2. 서버 실행 순서

1. **Windows 서버 PC**에서 v6 LoRA가 적용된 카나나 서버를 시작합니다. 이 서버는 `8081`을 사용합니다.
2. **Orin의 첫 번째 터미널**에서 Qwen 모델 경로를 확인하고 서버를 시작합니다. 이 서버는 Orin 내부의 `127.0.0.1:8080`에서 대기합니다.

   ```bash
   bash start-qwen.sh --check
   bash start-qwen.sh
   ```

3. **Orin의 두 번째 터미널**에서 Whisper 시작 파일과 가상환경을 확인하고 로봇 앱을 시작합니다. 두 터미널 모두 저장소의 `AI/` 폴더에서 실행합니다.

   ```bash
   bash robot-start.sh --check
   bash robot-start.sh
   ```

   `--check`는 카메라를 열기 전에 Whisper 모델을 로드합니다. 첫 실행에서는 Whisper `small` 모델을 받는 시간이 추가될 수 있습니다. Orin에 이미 받아 둔 로컬 모델은 `bash robot-start.sh --model /경로/whisper-small`처럼 지정할 수 있습니다.

4. 같은 네트워크의 브라우저에서 `http://<Orin-IP>:8090`을 엽니다. Orin IP는 Orin 터미널에서 `hostname -I`로 확인합니다. `8080`은 Qwen 서버, `8081`은 카나나 서버, `8090`은 대시보드입니다.

평소 `./robot-start.sh`로 실행하려면 설치한 Orin에서 한 번만 `chmod +x robot-start.sh start-qwen.sh`를 실행합니다. `+x`는 두 스크립트에 실행 권한을 줍니다.

### 3. 코드별 역할

Python 코드, 설치 목록, 대시보드 웹 파일은 `orin/` 폴더에 있습니다.

일반 대화는 **`./robot-start.sh` 한 번**으로 시작합니다. 각 파일이 연결되는 순서는 다음과 같습니다.

1. **`robot-start.sh`**가 Python 가상환경을 활성화하고 로컬 설정을 읽은 뒤 Whisper 실행 파일을 시작합니다.
2. **`orin/voice_vision_chat_whisper.py`**가 Whisper `small`을 불러오고, 로봇이 녹음한 소리를 글자로 바꾸도록 연결합니다.
3. **`orin/robot_runtime.py`**가 로봇 전체 흐름을 실행합니다. 마이크로 녹음한 음성을 Whisper에 전달하고, 인식된 글을 바탕으로 카나나에서 답변을 받아 Typecast와 스피커로 읽어줍니다. 카메라 관찰과 웹 대시보드도 이 파일이 관리합니다.

| 파일 | 역할과 연결 관계 |
| --- | --- |
| `robot-start.sh` | 앱 폴더로 이동해 `~/pyvenv`를 활성화합니다. 로컬 환경 설정을 읽고 `orin/voice_vision_chat_whisper.py`를 실행합니다. `--check`, `--model`, `--wav` 인자를 그대로 전달합니다. |
| `start-kanana.cmd` | Windows에서 카나나 기본 모델과 v6 LoRA를 확인하고 `8081`에서 대화 서버를 실행합니다. `--check`로 모델 경로와 서버 실행 파일 버전을 확인합니다. |
| `start-qwen.sh` | Orin의 `llama-server`, Qwen GGUF, 이미지 프로젝터 경로를 확인하고 `8080`에서 비전 서버를 실행합니다. 이미 포트를 쓰는 서버가 있으면 중복 실행을 막습니다. |
| `orin/requirements.txt` | 공유 코드에서 직접 사용하는 Whisper, OpenCV, HSEmotion, ONNX Runtime 등 Python 패키지 목록입니다. RealSense와 TensorRT는 Orin 환경에서 준비합니다. |
| `orin/voice_vision_chat_whisper.py` | Whisper `small`을 CPU INT8로 로드해 받은 음성을 한국어로 전사합니다. 마이크 녹음은 공통 앱에서 가져오고, 복약이나 가족 연락처럼 문맥이 중요한 경우에는 필요에 따라 다시 인식하거나 확인 질문으로 연결합니다. |
| `orin/robot_runtime.py` | 마이크 녹음의 시작·종료, 카메라 관찰, Qwen·카나나 호출, 대화 이력과 사용자별 기억, Typecast 음성 생성, 스피커 재생, 대시보드를 관리합니다. 마이크 장치와 서버 주소는 이 파일에서 설정합니다. |
| `orin/stt_command_preview.py` | Whisper가 읽은 텍스트에서 복약·가족 연락·기기 조작과 관련된 표현을 정리하고, 인식 보완 또는 확인 질문이 필요한지 판단하는 규칙을 제공합니다. |
| `orin/dashboard_server.py` | 포트 `8090`에서 웹 화면, 영상, 상태 응답을 제공합니다. `/api/state`에서 현재 상태를 제공하고 `/api/control`에서 관리자 화면의 동작을 처리합니다. 관리자 PIN은 Orin의 로컬 설정에 저장합니다. |
| `orin/dashboard/index.html` | 사용자 정보, 카메라, 감정 그래프, 관리자 화면의 구조를 정의합니다. |
| `orin/dashboard/app.js` | 상태 조회 결과를 화면에 반영하고 카메라·그래프와 관리자 버튼을 연결합니다. |
| `orin/dashboard/style.css` | 대시보드의 색상, 화면 배치, 메뉴와 그래프의 스타일을 정의합니다. |
| `orin/face_identity.py` | YuNet으로 얼굴을 찾고 SFace로 특징을 만들어 등록 프로필과 비교합니다. 필요한 ONNX 모델이 없으면 코드에 지정된 출처에서 받습니다. 사용자별 얼굴 특징은 설치된 Orin에 보관합니다. |
| `orin/face_emotion.py` | 얼굴 검출과 HSEmotion 분류를 통해 표정과 변화 점수를 계산합니다. 대시보드의 현재 표정과 감정 그래프에 사용됩니다. |
| `orin/memory_store.py` | SQLite에 사용자별 기억을 저장·조회합니다. 같은 기억의 중복 방지와 선제 대화에 사용할 기억 요약도 처리합니다. |
| `orin/weather.py` | 날씨 질문을 해석하고 Open-Meteo 결과를 로봇이 읽을 수 있는 문장으로 정리합니다. |
| `orin/pose_fall_runtime.py` | YOLO 관절 결과의 위치·각도·변화 속도로 자세와 낙상 의심 상태를 판단합니다. 공통 앱은 RGB 영상을 이 모듈에 전달해 관리자 화면에 상태를 표시합니다. |
| `orin/pose_tensorrt_test.py` | TensorRT 엔진을 로드하고 이미지 전처리, 관절 결과 해석, 화면 그리기를 제공합니다. 파일 이름에 `test`가 있지만 `orin/pose_fall_runtime.py`가 직접 가져다 쓰므로 낙상 기능에 필요합니다. |

#### 선택 기능과 문제 확인

- **얼굴 등록**은 대시보드 관리자 화면에서 시작합니다. 얼굴 모델이 처음 필요한 경우 Orin에서 다운로드할 수 있어야 합니다.
- **낙상 표시**는 선택 기능입니다. Orin에서 TensorRT Python 바인딩과 `yolo11n-pose-320-mixed-fp16.engine`을 준비합니다. 엔진 위치는 `orin/pose_tensorrt_test.py`의 `DEFAULT_ENGINE`에서 확인하며, 계정 이름이나 설치 위치가 다르면 그 경로를 바꿉니다. 대시보드 연결은 RGB 관절 판단을 사용합니다.
- **Whisper WAV 시험**은 `bash robot-start.sh --wav /경로/테스트.wav`로 진행합니다. 한 개의 녹음을 인식해 스피커로 답하는 시험이며 Typecast를 사용합니다.
- **카메라가 사용 중**이라는 오류가 나면 이미 실행된 로봇 앱이나 별도 카메라 테스트가 RealSense를 사용 중인지 확인합니다.
- **대화가 늦으면** Whisper 로딩 시간, `[Whisper 기본 인식 …s]`, `AI:`가 표시되는 시점, 스피커 첫 소리 시점을 차례로 비교합니다.

## 별도로 관리하는 파일

v6 LoRA는 별도로 전달합니다. API 키, 얼굴 등록 데이터와 기억 DB는 각 장비에서 관리합니다.

typecast API키는 별로 발급 필요.

---

## Gemma VLM 교체 시 월드모델 연동 출력 규격 (`gemma_scene_v2`)

VLM을 Qwen에서 **Gemma**로 교체할 때, 아래 JSON 형태로 `/perception/scene_context` (`std_msgs/String`, 기존 `person_id`·`action`·`event` 100% 하위 호환)를 `0.5~2 Hz` 비동기 발행하면 **STORM v2 + TD-MPC2 월드모델(`60D`)** 및 **장기 인물/옷차림 기억(`StateAggregator`)**과 즉시 동기화됩니다.

- **핵심 원칙**: 정면 생체 얼굴 ID는 `face_identity.py`(YuNet/SFace 또는 ArcFace)가 `10~30 Hz`로 담당하고, **Gemma VLM**은 **① 오늘의 옷차림(`outfit_tags`) 기억, ② 주인-방문자 친밀도(`owner_visitor_rapport`), ③ 단순 눕기 vs 진짜 낙상(`fall_assessment`), ④ TV/거울 오탐 제거(`is_real_person`), ⑤ 공간 유형(`room_type`)**을 담당합니다.

```json
{
  "schema_version": "gemma_scene_v2",
  "person_id": "elder_01",
  "action": "smile",
  "event": "주인이 거실 소파에서 방문객과 웃으며 대화 중",
  "room_type": "living",
  "fall_assessment": { "state": "none", "confidence": 0.95 },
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
      "daily_memory_note": "거실 소파에서 방문객과 대화 중"
    }
  ]
}
```

- 허용 열거값:
  - `action`: `none | smile | cover_face | hug | clap | other | wave | sleepy | head_down`
  - `room_type`: `unknown | living | kitchen | bedroom | bathroom | entrance`
  - `fall_assessment.state`: `none | resting_lying | suspected_fall | confirmed_fall`
  - `social_interaction`: `none | plain_chat | calm_presence | owner_endorsed | warm_talk | petting | rude_approach | verbal_abuse`
- 상세 채널 매핑(`obs[52..59]`)과 예외 예시(단순 휴식, TV 오탐 필터)는 [rl_training/README.md](../rl_training/README.md) 7장 및 [rl_training/MODEL_SPEC.md](../rl_training/MODEL_SPEC.md) 6장을 참고하세요.

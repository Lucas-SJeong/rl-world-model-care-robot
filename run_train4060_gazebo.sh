#!/usr/bin/env bash
set -euo pipefail

# One-click STORM (train_4060.yaml) Training + 3D Gazebo Visualization + Front Camera Viewer Launcher
#
# Modes:
#   --mode train-only 시뮬레이션(Gazebo) 없이 RTX 4060 GPU로 40분(기본) 고속 본학습만 실행
#                     완료 후 체크포인트(storm_4060_trained.pt / _best.pt) + ONNX 자동 저장
#   --mode eval       학습된 체크포인트를 3D Gazebo(plan_home.world, 2배속) + 정면 카메라 창과 함께
#                     결정적 추론(평가) 모드로 시뮬레이션 관전
#   --mode live       (기본값) 15m 확장 집(plan_home) + TurtleBot3 Waffle + 정면 카메라 창에서
#                     실시간 2배속 학습 관전
#   --mode fast-sync  고속 오프라인 본학습 + 3D Gazebo 자동 핫리로드 동시 관전
#   --mode mobi       care-robot 원본 3D 거실(mobi_living_room.sdf)에서 실시간 학습
#
# Options:
#   --minutes M       train-only 목표 학습 시간(분, 기본 40분)
#   --steps N         총 학습/시뮬레이션 스텝 수
#   --resume PATH     불러올 체크포인트 경로 (eval/live/train-only 공용)
#   --world NAME      월드 선택: plan_home (기본 15m 아파트) | unseen_studio (미학습 12x10m OOD 스튜디오)
#   --scenario NAME   일반화/과적합 검증 시나리오:
#                     auto | unseen_fall_behind_wall | stranger_crowd | loud_bang_startle |
#                     novel_with_family | moving_owner_wm | face_id_and_flee | social_bonding |
#                     lookalike_mismatch | name_call_seek | emotion_showcase | fear_and_owner_rescue | stress_all
#   --eval-only       --mode eval 의 단축 옵션 (최신 학습 체크포인트로 3D 시뮬레이션 즉시 실행)
#   --use-best        eval 시 최신 체크포인트 대신 최고 평가점수(_best.pt) 우선 사용
#   --device DEV      추론/학습 장치 선택: auto | cuda | cpu
#   --headless        GUI 및 카메라 창 없이 헤드리스 실행
#   --no-camera       정면 카메라 뷰어 창만 끄고 Gazebo만 실행
#   --no-tdmpc2       TD-MPC2 Safe-MPPI 결합을 끄고 STORM v2 단독으로 실행
#   --software-gl     WSLg Ogre2 화면이 검게 나올 경우 소프트웨어 렌더링 강제

MODE="live"
STEPS=""
MINUTES="40"
RESUME=""
WORLD_NAME=""
SCENARIO="auto"
USE_BEST="false"
DEVICE_OPT="auto"
HEADLESS="false"
CAMERA_VIEW="true"
NO_TDMPC2="false"
SOFTWARE_GL="false"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"; shift 2 ;;
        --eval-only|--eval|--sim)
            MODE="eval"; shift ;;
        --use-best)
            USE_BEST="true"; shift ;;
        --device)
            DEVICE_OPT="$2"; shift 2 ;;
        --steps)
            STEPS="$2"; shift 2 ;;
        --minutes)
            MINUTES="$2"; shift 2 ;;
        --resume|--ckpt)
            RESUME="$2"; shift 2 ;;
        --world)
            WORLD_NAME="$2"; shift 2 ;;
        --scenario)
            SCENARIO="$2"; shift 2 ;;
        --headless)
            HEADLESS="true"; CAMERA_VIEW="false"; shift ;;
        --no-camera)
            CAMERA_VIEW="false"; shift ;;
        --no-tdmpc2)
            NO_TDMPC2="true"; shift ;;
        --software-gl)
            SOFTWARE_GL="true"; shift ;;
        -h|--help)
            sed -n '3,30p' "$0"; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# Auto-pick unseen_studio OOD house for generalization stress scenarios unless --world was explicitly specified
if [[ -z "${WORLD_NAME}" ]]; then
    case "${SCENARIO}" in
        unseen_fall_behind_wall|novel_with_family|moving_owner_wm|face_id_and_flee|social_bonding|lookalike_mismatch|name_call_seek|emotion_showcase|stress_all)
            WORLD_NAME="unseen_studio" ;;
        *)
            WORLD_NAME="plan_home" ;;
    esac
fi
if [[ "${WORLD_NAME}" == "unseen_studio" ]]; then
    SPAWN_X="-4.20"
    SPAWN_Y="-3.00"
else
    SPAWN_X="0.90"
    SPAWN_Y="-4.20"
fi

REPO_DIR="/home/ubuntu/care-robot"
CONFIG_FILE="${REPO_DIR}/rl_training/configs/train_4060.yaml"
VENV_PY="/home/ubuntu/mobi_wsl_venv/bin/python"
LIVE_CKPT="/home/ubuntu/ros2_ws/src/lidar_wander/models/storm/storm_4060_latest.pt"
TRAINED_CKPT="${REPO_DIR}/rl_training/checkpoints/storm_4060_trained.pt"
TRAINED_BEST="${REPO_DIR}/rl_training/checkpoints/storm_4060_trained_best.pt"

if [[ "${SOFTWARE_GL}" == "true" ]]; then
    export LIBGL_ALWAYS_SOFTWARE=1
    export GALLIUM_DRIVER=llvmpipe
fi

set +u
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/ros2_ws/install/setup.bash
set -u

# Ensure mobi_wsl_venv's own cuDNN 9 / CUDA 13 libraries come FIRST in LD_LIBRARY_PATH
VENV_SITE="/home/ubuntu/mobi_wsl_venv/lib/python3.12/site-packages"
NVIDIA_LIB_PATHS=""
for d in "${VENV_SITE}"/nvidia/*/lib "${VENV_SITE}/torch/lib"; do
    if [[ -d "${d}" ]]; then
        NVIDIA_LIB_PATHS="${NVIDIA_LIB_PATHS:+${NVIDIA_LIB_PATHS}:}${d}"
    fi
done
CLEAN_LD="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/yolo/\.venv' | paste -sd ':' -)"
export LD_LIBRARY_PATH="${NVIDIA_LIB_PATHS}${CLEAN_LD:+:${CLEAN_LD}}"
if [[ -n "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$(echo "${PYTHONPATH:-}" | tr ':' '\n' | grep -v '/yolo/\.venv' | paste -sd ':' -)"
fi

export TURTLEBOT3_MODEL="${TURTLEBOT3_MODEL:-waffle}"
# Bind ROS 2 & Gazebo gz-transport strictly to loopback (127.0.0.1) so WSL2 / Wi-Fi drops / VPN changes
# NEVER trigger "Exception sending a multicast message: Network is unreachable"!
export ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST"
export GZ_IP="${GZ_IP:-127.0.0.1}"
export IGN_IP="${IGN_IP:-127.0.0.1}"
export GZ_PARTITION="${GZ_PARTITION:-mobi_gz_$(date +%s)_$$}"

PGIDS=()
cleanup() {
    echo ""
    echo "[Launcher] 시뮬레이션 및 학습 프로세스를 종료합니다..."
    for pgid in "${PGIDS[@]:-}"; do
        kill -TERM -- "-${pgid}" 2>/dev/null || true
    done
    pkill -TERM -f "^gz sim (server|gui)" 2>/dev/null || true
    pkill -TERM -f "front_camera_viewer" 2>/dev/null || true
    sleep 1
    for pgid in "${PGIDS[@]:-}"; do
        kill -KILL -- "-${pgid}" 2>/dev/null || true
    done
    pkill -KILL -f "^gz sim (server|gui)" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

wait_for_odom() {
    local timeout_sec="${1:-15}"
    echo "[Launcher] Gazebo '/odom' 메시지 수신 대기 중 (최대 ${timeout_sec}초)..."
    "${VENV_PY}" - "${timeout_sec}" << 'PYEOF'
import sys, time, rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

timeout = float(sys.argv[1])
rclpy.init()
node = rclpy.create_node("launcher_odom_waiter")
got = [False]
qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)
sub = node.create_subscription(Odometry, "/odom", lambda _msg: got.__setitem__(0, True), qos)
deadline = time.monotonic() + timeout
while time.monotonic() < deadline and not got[0]:
    rclpy.spin_once(node, timeout_sec=0.1)
node.destroy_subscription(sub)
node.destroy_node()
rclpy.shutdown()
if got[0]:
    print("[Launcher] '/odom' 수신 확인! 시작합니다.", flush=True)
    sys.exit(0)
print("[Launcher] '/odom' 대기 완료, 시작합니다.", flush=True)
sys.exit(0)
PYEOF
}

launch_camera_viewer() {
    if [[ "${CAMERA_VIEW}" == "true" && -n "${DISPLAY:-}" ]]; then
        echo "[Launcher] 터틀봇 정면 카메라 실시간 뷰어 창을 엽니다 (/camera/image_raw)..."
        setsid "${VENV_PY}" /home/ubuntu/ros2_ws/src/lidar_wander/lidar_wander/front_camera_viewer.py \
            --image-topic /camera/image_raw --status-topic /storm_status &
        PGIDS+=($!)
    fi
}

RESUME_ARGS=()
if [[ -n "${RESUME}" ]]; then
    RESUME_ARGS=(--resume "${RESUME}")
fi
TDMPC2_ARGS=()
if [[ "${NO_TDMPC2}" == "true" ]]; then
    TDMPC2_ARGS=(--no-tdmpc2)
fi

SCEN_TRAIN_ARG=()
if [[ "${SCENARIO}" == "emotion_showcase" ]]; then
    SCEN_TRAIN_ARG=(--scenario emotion_showcase)
fi

case "${MODE}" in
    train-only|offline)
        TOTAL_STEPS="${STEPS:-0}"
        echo "=================================================================="
        echo " [MODE: train-only] Gazebo 없이 RTX 4060 고속 오프라인 본학습"
        echo " Config  : ${CONFIG_FILE}"
        echo " Budget  : ${MINUTES}분 (Ctrl+C 중단 시에도 안전 저장)"
        echo " SaveTo  : ${TRAINED_CKPT} (+ _best.pt & ONNX)"
        echo "=================================================================="
        cd "${REPO_DIR}"
        "${VENV_PY}" rl_training/algorithms/train_storm.py \
            --config "${CONFIG_FILE}" \
            --total-steps "${TOTAL_STEPS}" \
            --max-minutes "${MINUTES}" \
            --eval-every 4000 \
            --save-every 2000 \
            --live-export-path "${LIVE_CKPT}" \
            --log-dir rl_training/runs/storm_4060_trained \
            --save-path "${TRAINED_CKPT}" \
            --auto-export-onnx \
            "${SCEN_TRAIN_ARG[@]}" \
            "${TDMPC2_ARGS[@]}" \
            "${RESUME_ARGS[@]}"
        echo ""
        echo "=================================================================="
        echo " [완료] 오프라인 학습이 끝났습니다! 아래 명령으로 바로 3D 시뮬레이션을 확인하세요:"
        echo "   /home/ubuntu/care-robot/run_train4060_gazebo.sh --mode eval"
        echo "=================================================================="
        ;;

    eval|sim)
        TOTAL_STEPS="${STEPS:-0}"
        EVAL_CKPT="${RESUME}"
        if [[ -z "${EVAL_CKPT}" ]]; then
            if [[ "${USE_BEST}" == "true" && -f "${TRAINED_BEST}" ]]; then
                EVAL_CKPT="${TRAINED_BEST}"
            else
                # Pick the most recently updated trained checkpoint so ongoing training progress is always used!
                for cand in "${TRAINED_CKPT}" "${LIVE_CKPT}" "${TRAINED_BEST}"; do
                    if [[ -f "${cand}" ]]; then
                        if [[ -z "${EVAL_CKPT}" || "${cand}" -nt "${EVAL_CKPT}" ]]; then
                            EVAL_CKPT="${cand}"
                        fi
                    fi
                done
            fi
        fi
        if [[ -z "${EVAL_CKPT}" || ! -f "${EVAL_CKPT}" ]]; then
            echo "[오류] 학습된 체크포인트를 찾지 못했습니다. 먼저 --mode train-only 로 학습하거나 --resume 경로를 지정하세요." >&2
            exit 1
        fi
        if [[ "${DEVICE_OPT}" == "auto" ]] && pgrep -f "rl_training/algorithms/train_storm.py" >/dev/null 2>&1; then
            echo "[Launcher] 백그라운드 GPU 학습(train_storm.py) 감지 → 학습 OOM/D3D12 충돌 방지를 위해 추론(CPU 12Hz) + llvmpipe 렌더링으로 안전 실행합니다."
            DEVICE_OPT="cpu"
            export LIBGL_ALWAYS_SOFTWARE=1
            export GALLIUM_DRIVER=llvmpipe
        fi
        export DISPLAY="${DISPLAY:-:0}"
        echo "=================================================================="
        echo " [MODE: eval] 최신 학습 모델 3D Gazebo 시뮬레이션 관전 (2배속 + 정면 카메라 창)"
        echo " Config   : ${CONFIG_FILE}"
        echo " World    : ${WORLD_NAME} (spawn=${SPAWN_X}, ${SPAWN_Y}) | Scenario: ${SCENARIO}"
        echo " Ckpt     : ${EVAL_CKPT}"
        echo " Device   : ${DEVICE_OPT} | Steps: ${TOTAL_STEPS} (0=무제한, 에피소드 경계 자동 핫리로드)"
        echo "=================================================================="
        setsid ros2 launch lidar_wander plan_home.launch.py world:="${WORLD_NAME}" x_pose:="${SPAWN_X}" y_pose:="${SPAWN_Y}" use_sim_time:=true headless:="${HEADLESS}" &
        PGIDS+=($!)
        wait_for_odom 15
        launch_camera_viewer
        sleep 1

        cd "${REPO_DIR}"
        "${VENV_PY}" rl_training/scripts/train_gazebo_demo.py \
            --config "${CONFIG_FILE}" \
            --backend ros2 \
            --world-profile "${WORLD_NAME}" \
            --scenario "${SCENARIO}" \
            --sim-speed 2.0 \
            --eval-only \
            --device "${DEVICE_OPT}" \
            --resume "${EVAL_CKPT}" \
            --total-steps "${TOTAL_STEPS}" \
            --episode-steps 260 \
            --print-every 10 \
            --log-dir rl_training/runs/storm_4060_eval \
            "${TDMPC2_ARGS[@]}"
        ;;

    live)
        TOTAL_STEPS="${STEPS:-2000}"
        echo "=================================================================="
        echo " [MODE: live] 3D Gazebo (${WORLD_NAME}) + TurtleBot3 Waffle 실시간 학습"
        echo " Config   : ${CONFIG_FILE}"
        echo " World    : ${WORLD_NAME} | Scenario: ${SCENARIO} | Steps: ${TOTAL_STEPS}"
        echo "=================================================================="
        setsid ros2 launch lidar_wander plan_home.launch.py world:="${WORLD_NAME}" x_pose:="${SPAWN_X}" y_pose:="${SPAWN_Y}" use_sim_time:=true headless:="${HEADLESS}" &
        PGIDS+=($!)
        wait_for_odom 15
        launch_camera_viewer
        sleep 1

        cd "${REPO_DIR}"
        "${VENV_PY}" rl_training/scripts/train_gazebo_demo.py \
            --config "${CONFIG_FILE}" \
            --backend ros2 \
            --world-profile "${WORLD_NAME}" \
            --scenario "${SCENARIO}" \
            --sim-speed 2.0 \
            --total-steps "${TOTAL_STEPS}" \
            --episode-steps 220 \
            --save-every 200 \
            --print-every 10 \
            --live-export-path "${LIVE_CKPT}" \
            --save-path rl_training/checkpoints/storm_4060_plan_home.pt \
            --log-dir rl_training/runs/storm_4060_plan_home \
            "${TDMPC2_ARGS[@]}" \
            "${RESUME_ARGS[@]}"
        ;;

    fast-sync)
        TOTAL_STEPS="${STEPS:-20000}"
        echo "=================================================================="
        echo " [MODE: fast-sync] RTX 4060 고속 본학습 + 3D Gazebo 실시간 자동 동기화"
        echo " Config   : ${CONFIG_FILE}"
        echo " Steps    : ${TOTAL_STEPS}"
        echo " LiveCkpt : ${LIVE_CKPT}"
        echo "=================================================================="
        setsid ros2 launch lidar_wander fall_sim.launch.py headless:="${HEADLESS}" &
        PGIDS+=($!)
        wait_for_odom 15
        launch_camera_viewer
        sleep 1

        echo "[Launcher] 별도 터미널에서 'ros2 run lidar_wander trigger_fall --room bedroom1' 등으로 낙상 테스트를 바로 할 수 있습니다!"
        cd "${REPO_DIR}"
        "${VENV_PY}" rl_training/algorithms/train_storm.py \
            --config "${CONFIG_FILE}" \
            --total-steps "${TOTAL_STEPS}" \
            --eval-every 2500 \
            --save-every 500 \
            --live-export-path "${LIVE_CKPT}" \
            --log-dir rl_training/runs/storm_4060_fast \
            --save-path rl_training/checkpoints/storm_4060.pt \
            --auto-export-onnx \
            "${SCEN_TRAIN_ARG[@]}" \
            "${TDMPC2_ARGS[@]}" \
            "${RESUME_ARGS[@]}"
        ;;

    mobi)
        TOTAL_STEPS="${STEPS:-1500}"
        echo "=================================================================="
        echo " [MODE: mobi] care-robot 3D 거실(mobi_living_room) + train_4060 실시간 학습"
        echo " Config : ${CONFIG_FILE}"
        echo " Steps  : ${TOTAL_STEPS}"
        echo "=================================================================="
        MOBI_ARGS=()
        if [[ "${HEADLESS}" == "true" ]]; then
            MOBI_ARGS+=(--headless)
        fi
        if [[ "${SOFTWARE_GL}" == "true" ]]; then
            MOBI_ARGS+=(--software-gl)
        fi
        setsid bash "${REPO_DIR}/rl_training/gazebo/launch_mobi_gazebo.sh" "${MOBI_ARGS[@]}" &
        PGIDS+=($!)
        wait_for_odom 15
        sleep 1

        cd "${REPO_DIR}"
        "${VENV_PY}" rl_training/scripts/train_gazebo_demo.py \
            --config "${CONFIG_FILE}" \
            --backend ros2 \
            --world-profile mobi_living_room \
            --sim-speed 2.0 \
            --total-steps "${TOTAL_STEPS}" \
            --episode-steps 140 \
            --save-every 200 \
            --print-every 10 \
            --live-export-path "${LIVE_CKPT}" \
            --save-path rl_training/checkpoints/storm_4060_mobi.pt \
            --log-dir rl_training/runs/storm_4060_mobi \
            "${TDMPC2_ARGS[@]}" \
            "${RESUME_ARGS[@]}"
        ;;

    *)
        echo "지원하지 않는 --mode: ${MODE} (train-only | eval | live | fast-sync | mobi 중 선택)" >&2
        exit 1
        ;;
esac

#!/usr/bin/env bash
set -euo pipefail

# Launch 3D Mobi Living Room in Gazebo Harmonic + ROS 2 Jazzy ros_gz_bridge
# Usage:
#   bash launch_mobi_gazebo.sh                # 3D GUI window (WSLg)
#   bash launch_mobi_gazebo.sh --headless     # Headless fast simulation
#   bash launch_mobi_gazebo.sh --software-gl  # Use Mesa llvmpipe if WSLg Ogre2 GPU fails

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORLD_FILE="${SCRIPT_DIR}/worlds/mobi_living_room.sdf"
BRIDGE_CFG="${SCRIPT_DIR}/config/ros_gz_bridge.yaml"

GZ_ARGS=("-r")
for arg in "$@"; do
    case "$arg" in
        --headless)
            GZ_ARGS=("-s" "-r")
            ;;
        --software-gl)
            export LIBGL_ALWAYS_SOFTWARE=1
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    echo "ROS 2 Jazzy가 설치되어 있지 않습니다. 먼저 setup_wsl_ros2_gazebo.sh를 실행해 주세요." >&2
    exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
set -u
export ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST"
export GZ_IP="${GZ_IP:-127.0.0.1}"
export IGN_IP="${IGN_IP:-127.0.0.1}"

echo "[Gazebo] Starting 3D Living Room: ${WORLD_FILE}"
gz sim "${GZ_ARGS[@]}" "${WORLD_FILE}" &
GZ_PID=$!

cleanup() {
    echo "[Gazebo] Shutting down bridge and Gazebo..."
    kill "${BRIDGE_PID:-}" "${GZ_PID:-}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

sleep 2
echo "[Bridge] Starting ros_gz_bridge with ${BRIDGE_CFG}"
ros2 run ros_gz_bridge parameter_bridge --ros-args -p "config_file:=${BRIDGE_CFG}" &
BRIDGE_PID=$!

wait "${GZ_PID}"

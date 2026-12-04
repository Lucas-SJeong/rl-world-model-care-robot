"""Gymnasium environment bridging Gazebo Harmonic (ROS 2 Jazzy) to STORM/PPO.

Realistic Multi-Modal POMDP (Option B — NO wall-hacking!):
  1. Strict Visual Line-of-Sight: Camera/YOLO NEVER detects falls or people through solid walls.
  2. Multi-Modal Reasoning Behind Walls:
     - 52D State Vector (all 52 channels active: spatial familiarity, online STORM WM surprise,
       multi-factor caution, stranger count, microphone noise/bearing, camera staleness).
     - Microphone Acoustics: Fall impact ("thud") sound bearing + optional distress cue.
     - ElderBeliefTracker: Fuses last-seen kinematic trajectory + microphone acoustic raycast
       + online STORM World Model decoded state/path prediction -> doorway-aware A* search!
  3. Proportional Multi-Stranger Crowd Fear (1~4+ strangers/low-intimacy visitors):
     - Spawns 1~4 3D mannequins (`elderly_person` + `visitor_1..3`) inside `plan_home.world`.
     - Exact `care_policy_node.py` proportional caution formula (`+0.12 * min(3, num_people - 1)`),
       triggering `cautious` -> `hesitant` -> `SEEK_COVER_OR_COWER` -> `cowering` + trembling!
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_training.common.affective_model import (
    PersonCue,
    ProbabilisticAffectiveEngine,
)
from rl_training.common.elder_belief import ElderBeliefTracker
from rl_training.common.safety_shield import SafetyShield
from rl_training.common.schema import (
    DEPTH_GRID_SIZE,
    STATE_DIM,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    HighLevelIntent,
    MicInteractionPacket,
    RpiBasePacket,
    Stm32BodyPacket,
    decode_raw_action,
)
from rl_training.common.state_aggregator import StateAggregator

try:  # Guard ROS 2 imports so Windows unit tests run via MockGazeboBackend
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
    from nav_msgs.msg import Odometry, Path as RosPath
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState, LaserScan
    from std_msgs.msg import Float64, String

    HAS_ROS2 = True
except ImportError:  # pragma: no cover - Windows host without rclpy
    HAS_ROS2 = False

try:  # Persistent Gazebo Harmonic transport client (avoids spawning `gz service` CLI subprocesses!)
    import gz.transport13 as gz_transport
    from gz.msgs10.boolean_pb2 import Boolean as GzBoolean
    from gz.msgs10.pose_pb2 import Pose as GzPose
    from gz.msgs10.pose_v_pb2 import Pose_V as GzPoseV

    HAS_GZ_TRANSPORT = True
except ImportError:  # pragma: no cover
    gz_transport = None  # type: ignore[assignment]
    GzBoolean = None  # type: ignore[assignment]
    GzPose = None  # type: ignore[assignment]
    GzPoseV = None  # type: ignore[assignment]
    HAS_GZ_TRANSPORT = False


def _resolve_lidar_wander_pkg() -> Path:
    """Locate the lidar_wander package (in-repo gazebo_world/ros2_pkg or user ~/ros2_ws/src)."""
    candidates = [
        Path(os.environ["LIDAR_WANDER_DIR"]) if os.environ.get("LIDAR_WANDER_DIR") else None,
        Path(__file__).resolve().parents[3] / "ros2_pkg" / "lidar_wander",
        Path.home() / "ros2_ws" / "src" / "lidar_wander",
    ]
    for c in candidates:
        if c is not None and c.is_dir():
            return c
    return Path(__file__).resolve().parents[3] / "ros2_pkg" / "lidar_wander"


DEFAULT_LIDAR_WANDER_DIR = _resolve_lidar_wander_pkg()
DEFAULT_PLAN_HOME_WORLD = DEFAULT_LIDAR_WANDER_DIR / "worlds" / "plan_home.world"
DEFAULT_UNSEEN_STUDIO_WORLD = DEFAULT_LIDAR_WANDER_DIR / "worlds" / "unseen_studio.world"

# Verified collision-free room coordinates in expanded plan_home.world (15m x 15m)
PLAN_HOME_ROOMS: list[tuple[str, float, float]] = [
    ("hall", 0.30, 1.20),
    ("living", -3.15, -4.05),
    ("kitchen", -5.20, 5.20),
    ("study", -5.00, 1.00),
    ("dining", 1.60, 4.95),
    ("bedroom1", 4.45, 5.10),
    ("bedroom2", 4.45, -5.15),
    ("bath1", 5.90, 1.30),
    ("bath2", 5.80, -1.10),
    ("behind_wall", 3.70, -4.20),
]

# Verified collision-free room coordinates in unseen_studio.world (12m x 10m OOD house)
UNSEEN_STUDIO_ROOMS: list[tuple[str, float, float]] = [
    ("lounge", -3.60, -2.80),
    ("pantry", -3.80, 3.10),
    ("center_north", 0.00, 3.00),
    ("center_south", 0.00, -2.80),
    ("care_bedroom", 3.35, 3.10),
    ("rehab_room", 3.50, -2.10),
    ("behind_pillar", 1.35, 0.20),
]

VISITOR_MODELS = ("visitor_1", "visitor_2", "visitor_3")
VISITOR_PARK_POSES = ((11.5, 1.0), (11.5, 2.5), (11.5, 4.0))
UNSEEN_VISITOR_PARK_POSES = ((9.5, 1.0), (9.5, 2.5), (9.5, 4.0))

STRESS_SCENARIOS = (
    "unseen_fall_behind_wall",
    "stranger_crowd",
    "loud_bang_startle",
    "novel_with_family",
    "moving_owner_wm",
)

ALL_PERSONAS = (
    "fall_emergency",
    "stranger_visit",
    "novel_environment",
    "loud_noise_startle",
    "normal_chat",
    "friendly_wave",
    "sleepy_rest",
    "gloomy_head_down",
)


def _load_sdf_planner(world_path: Path) -> Any:
    """Import SdfHousePlanner from lidar_wander package if available."""
    ws_pkg = _resolve_lidar_wander_pkg()
    if ws_pkg.exists() and str(ws_pkg) not in sys.path:
        sys.path.insert(0, str(ws_pkg))
    from lidar_wander.sdf_planner import SdfHousePlanner  # type: ignore

    return SdfHousePlanner(str(world_path))


def build_depth_grid_from_scan(
    ranges: np.ndarray | None,
    angles: np.ndarray | None,
    grid_size: int = DEPTH_GRID_SIZE,
) -> np.ndarray:
    """Project 2D LiDAR scan rays into a 1x64x64 egocentric local depth/occupancy grid
    (forward x in [0, 4m], lateral y in [-2m, 2m], 1.0=free, 0.0=occupied)."""
    grid = np.ones((1, grid_size, grid_size), dtype=np.float32)
    if ranges is None or angles is None or ranges.size == 0:
        return grid

    xs = ranges * np.cos(angles)
    ys = ranges * np.sin(angles)
    mask = (xs >= 0.0) & (xs <= 4.0) & (ys >= -2.0) & (ys <= 2.0)
    if not np.any(mask):
        return grid

    xm = xs[mask]
    ym = ys[mask]
    ix = np.clip((xm / 4.0 * (grid_size - 1)).astype(np.int32), 0, grid_size - 1)
    iy = np.clip(((2.0 - ym) / 4.0 * (grid_size - 1)).astype(np.int32), 0, grid_size - 1)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            nx = np.clip(ix + dx, 0, grid_size - 1)
            ny = np.clip(iy + dy, 0, grid_size - 1)
            grid[0, nx, ny] = 0.0
    return grid


@dataclass
class GazeboTelemetry:
    """Latest robot odometry and 3-sector LiDAR readings from Gazebo."""

    robot_x: float = -1.2
    robot_y: float = -0.8
    robot_yaw: float = 0.0
    lin_vel: float = 0.0
    ang_vel: float = 0.0
    min_lidar_dist_m: float = 3.0
    lidar_left_m: float = 3.0
    lidar_front_m: float = 3.0
    lidar_right_m: float = 3.0
    lidar_rear_m: float = 3.0
    depth_grid: np.ndarray = field(
        default_factory=lambda: np.ones((1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
    )
    actual_neck_yaw: float | None = None
    has_gz_world_pose: bool = False
    elder_gz_x: float | None = None
    elder_gz_y: float | None = None
    elder_gz_yaw: float | None = None
    stamp: float = 0.0


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert RPY (rad) to (qx, qy, qz, qw) quaternion for Gazebo set_pose."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class GazeboBackend(ABC):
    """Transport abstraction separating ROS 2/Gazebo Harmonic from unit-test mocks."""

    @abstractmethod
    def get_telemetry(self) -> GazeboTelemetry:
        raise NotImplementedError

    @abstractmethod
    def send_cmd_vel(self, lin_x: float, ang_z: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def send_neck_yaw(self, yaw_rad: float) -> None:
        raise NotImplementedError

    def send_expression_joints(self, cover_eyes: bool, tremble_angle: float) -> None:
        """Optional articulated 3D expression joints (cover-eyes hands & tremble indicator)."""

    @abstractmethod
    def set_entity_pose(
        self, name: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def step_wait(self, dt_sec: float) -> None:
        raise NotImplementedError

    def publish_debug_path(self, waypoints: list[tuple[float, float]]) -> None:
        """Optional visualization hook publishing planned doorway path to /emergency_path."""

    def publish_status(self, text: str) -> None:
        """Optional status topic hook."""

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class Ros2GazeboBackend(GazeboBackend):  # pragma: no cover - runs in WSL2 / Ubuntu ROS 2 Jazzy
    """Live ROS 2 Jazzy <-> Gazebo Harmonic (gz-sim 8) backend."""

    def __init__(
        self,
        world_name: str = "mobi_living_room",
        use_twist_stamped: bool = False,
        robot_model_name: str = "mobi",
        initial_spawn: tuple[float, float, float] | None = None,
        scan_topic: str = "/scan",
    ) -> None:
        if not HAS_ROS2:
            raise RuntimeError(
                "rclpy가 감지되지 않았습니다. WSL2 Ubuntu-24.04에서 ROS 2 Jazzy와 ~/mobi_wsl_venv를 활성화한 뒤 실행하세요."
            )
        self.world_name = world_name
        self.use_twist_stamped = use_twist_stamped
        self.robot_model_name = robot_model_name
        self.scan_topic = scan_topic
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("mobi_gazebo_rl_bridge")
        self._telem = GazeboTelemetry()

        self._raw_odom_ready = False
        self._raw_x = 0.0
        self._raw_y = 0.0
        self._raw_yaw = 0.0
        self._anchor_raw_x = 0.0
        self._anchor_raw_y = 0.0
        self._anchor_raw_yaw = 0.0
        self._anchor_world_x = initial_spawn[0] if initial_spawn else 0.0
        self._anchor_world_y = initial_spawn[1] if initial_spawn else 0.0
        self._anchor_world_yaw = initial_spawn[2] if initial_spawn else 0.0
        self._use_anchor = initial_spawn is not None

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.node.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.node.create_subscription(LaserScan, self.scan_topic, self._on_scan, qos_sensor)
        self.node.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)

        if self.use_twist_stamped:
            self.pub_cmd = self.node.create_publisher(TwistStamped, "/cmd_vel", 10)
        else:
            self.pub_cmd = self.node.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_neck = self.node.create_publisher(Float64, "/mobi/neck_yaw_cmd", 10)
        self.pub_cover_left = self.node.create_publisher(Float64, "/mobi/cover_left_cmd", 10)
        self.pub_cover_right = self.node.create_publisher(Float64, "/mobi/cover_right_cmd", 10)
        self.pub_tremble = self.node.create_publisher(Float64, "/mobi/tremble_cmd", 10)
        self.pub_path = self.node.create_publisher(RosPath, "/emergency_path", 10)
        self.pub_status = self.node.create_publisher(String, "/storm_status", 10)
        # Single persistent gz.transport13 Node: zero-drift true world poses + fast set_pose without ZMQ warnings
        self._gz_node = gz_transport.Node() if HAS_GZ_TRANSPORT else None
        if self._gz_node is not None and GzPoseV is not None:
            self._gz_node.subscribe(
                GzPoseV,
                f"/world/{self.world_name}/dynamic_pose/info",
                self._on_gz_dynamic_poses,
            )

    def _on_gz_dynamic_poses(self, msg: Any) -> None:
        """Read zero-drift true Gazebo 3D world poses for robot & elder (eliminates wheel-slip drift!)."""
        for p in msg.pose:
            if p.name == self.robot_model_name:
                ori = p.orientation
                siny_cosp = 2.0 * (ori.w * ori.z + ori.x * ori.y)
                cosy_cosp = 1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z)
                self._telem.robot_x = float(p.position.x)
                self._telem.robot_y = float(p.position.y)
                self._telem.robot_yaw = float(math.atan2(siny_cosp, cosy_cosp))
                self._telem.has_gz_world_pose = True
                self._telem.stamp = time.monotonic()
            elif p.name in ("elderly_person", "elder"):
                ori = p.orientation
                siny_cosp = 2.0 * (ori.w * ori.z + ori.x * ori.y)
                cosy_cosp = 1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z)
                self._telem.elder_gz_x = float(p.position.x)
                self._telem.elder_gz_y = float(p.position.y)
                self._telem.elder_gz_yaw = float(math.atan2(siny_cosp, cosy_cosp))

    def _on_joint_states(self, msg: Any) -> None:
        """Read actual Gazebo neck_yaw_joint position so camera FOV check matches rendered view 100%."""
        for name, pos in zip(msg.name, msg.position):
            if name == "neck_yaw_joint":
                self._telem.actual_neck_yaw = float(pos)
                break

    def _on_odom(self, msg: Any) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        siny_cosp = 2.0 * (ori.w * ori.z + ori.x * ori.y)
        cosy_cosp = 1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z)
        rx, ry, ryaw = float(pos.x), float(pos.y), float(math.atan2(siny_cosp, cosy_cosp))

        if not self._raw_odom_ready:
            self._raw_odom_ready = True
            self._raw_x, self._raw_y, self._raw_yaw = rx, ry, ryaw
            if self._use_anchor:
                if math.hypot(rx - self._anchor_world_x, ry - self._anchor_world_y) < 0.35:
                    self._use_anchor = False
                else:
                    self._anchor_raw_x, self._anchor_raw_y, self._anchor_raw_yaw = rx, ry, ryaw
        else:
            self._raw_x, self._raw_y, self._raw_yaw = rx, ry, ryaw

        # Prefer zero-drift true Gazebo world pose when available; fall back to anchored /odom otherwise
        if not self._telem.has_gz_world_pose:
            if self._use_anchor:
                dx = rx - self._anchor_raw_x
                dy = ry - self._anchor_raw_y
                dyaw = _wrap_angle(self._anchor_world_yaw - self._anchor_raw_yaw)
                c, s = math.cos(dyaw), math.sin(dyaw)
                self._telem.robot_x = self._anchor_world_x + c * dx - s * dy
                self._telem.robot_y = self._anchor_world_y + s * dx + c * dy
                self._telem.robot_yaw = _wrap_angle(ryaw + dyaw)
            else:
                self._telem.robot_x = rx
                self._telem.robot_y = ry
                self._telem.robot_yaw = ryaw

        self._telem.lin_vel = float(msg.twist.twist.linear.x)
        self._telem.ang_vel = float(msg.twist.twist.angular.z)
        self._telem.stamp = time.monotonic()

    def _on_scan(self, msg: Any) -> None:
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        if ranges.size == 0:
            return
        angles = msg.angle_min + np.arange(ranges.size, dtype=np.float32) * msg.angle_increment
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        min_valid_r = max(float(msg.range_min), 0.16)  # Ignore self-chassis reflections (< 0.16m)
        valid = np.isfinite(ranges) & (ranges >= min_valid_r) & (ranges <= msg.range_max)
        if not np.any(valid):
            return
        r_valid = ranges[valid]
        a_valid = angles[valid]

        def _robust_min(vals: np.ndarray) -> float:
            if vals.size == 0:
                return 5.0
            k = min(3, vals.size)
            return float(np.mean(np.partition(vals, k - 1)[:k]))

        def _sector_min(lo: float, hi: float) -> float:
            mask = (a_valid >= lo) & (a_valid <= hi)
            return _robust_min(r_valid[mask])

        self._telem.lidar_front_m = _sector_min(-0.52, 0.52)
        self._telem.lidar_left_m = _sector_min(0.52, 2.35)
        self._telem.lidar_right_m = _sector_min(-2.35, -0.52)
        self._telem.lidar_rear_m = _robust_min(r_valid[np.abs(a_valid) > 2.35])
        self._telem.min_lidar_dist_m = _robust_min(r_valid)
        self._telem.depth_grid = build_depth_grid_from_scan(r_valid, a_valid, DEPTH_GRID_SIZE)

    def get_telemetry(self) -> GazeboTelemetry:
        rclpy.spin_once(self.node, timeout_sec=0.005)
        return self._telem

    def send_cmd_vel(self, lin_x: float, ang_z: float) -> None:
        if not rclpy.ok():
            return
        try:
            if self.use_twist_stamped:
                msg = TwistStamped()
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.header.frame_id = "base_link"
                msg.twist.linear.x = float(lin_x)
                msg.twist.angular.z = float(ang_z)
                self.pub_cmd.publish(msg)
            else:
                msg = Twist()
                msg.linear.x = float(lin_x)
                msg.angular.z = float(ang_z)
                self.pub_cmd.publish(msg)
        except Exception:
            pass

    def send_neck_yaw(self, yaw_rad: float) -> None:
        if not rclpy.ok():
            return
        try:
            msg = Float64()
            msg.data = float(yaw_rad)
            self.pub_neck.publish(msg)
        except Exception:
            pass

    def send_expression_joints(self, cover_eyes: bool, tremble_angle: float) -> None:
        if not rclpy.ok():
            return
        try:
            left_msg = Float64()
            left_msg.data = -1.12 if cover_eyes else 0.0
            right_msg = Float64()
            right_msg.data = 1.12 if cover_eyes else 0.0
            tr_msg = Float64()
            tr_msg.data = float(np.clip(tremble_angle, -0.80, 0.80))
            self.pub_cover_left.publish(left_msg)
            self.pub_cover_right.publish(right_msg)
            self.pub_tremble.publish(tr_msg)
        except Exception:
            pass

    def set_entity_pose(
        self, name: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float
    ) -> None:
        qx, qy, qz, qw = euler_to_quaternion(roll, pitch, yaw)
        if self._gz_node is not None and GzPose is not None and GzBoolean is not None:
            pose_msg = GzPose()
            pose_msg.name = name
            pose_msg.position.x = float(x)
            pose_msg.position.y = float(y)
            pose_msg.position.z = float(z)
            pose_msg.orientation.x = float(qx)
            pose_msg.orientation.y = float(qy)
            pose_msg.orientation.z = float(qz)
            pose_msg.orientation.w = float(qw)
            self._gz_node.request(
                f"/world/{self.world_name}/set_pose",
                pose_msg,
                GzPose,
                GzBoolean,
                500,
            )
        else:
            req = (
                f'name: "{name}" '
                f"position {{ x: {x:.4f} y: {y:.4f} z: {z:.4f} }} "
                f"orientation {{ x: {qx:.5f} y: {qy:.5f} z: {qz:.5f} w: {qw:.5f} }}"
            )
            subprocess.run(
                [
                    "gz",
                    "service",
                    "-s",
                    f"/world/{self.world_name}/set_pose",
                    "--reqtype",
                    "gz.msgs.Pose",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    "1500",
                    "--req",
                    req,
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if name == self.robot_model_name:
            for _ in range(5):
                rclpy.spin_once(self.node, timeout_sec=0.02)
            if self._raw_odom_ready:
                if math.hypot(self._raw_x - x, self._raw_y - y) < 0.35:
                    self._use_anchor = False
                else:
                    self._use_anchor = True
                    self._anchor_raw_x = self._raw_x
                    self._anchor_raw_y = self._raw_y
                    self._anchor_raw_yaw = self._raw_yaw
                    self._anchor_world_x = float(x)
                    self._anchor_world_y = float(y)
                    self._anchor_world_yaw = float(yaw)
            self._telem.robot_x = float(x)
            self._telem.robot_y = float(y)
            self._telem.robot_yaw = float(yaw)

    def publish_debug_path(self, waypoints: list[tuple[float, float]]) -> None:
        if not rclpy.ok():
            return
        try:
            path_msg = RosPath()
            path_msg.header.stamp = self.node.get_clock().now().to_msg()
            path_msg.header.frame_id = "odom"
            for wx, wy in waypoints:
                ps = PoseStamped()
                ps.header = path_msg.header
                ps.pose.position.x = float(wx)
                ps.pose.position.y = float(wy)
                ps.pose.orientation.w = 1.0
                path_msg.poses.append(ps)
            self.pub_path.publish(path_msg)
        except Exception:
            pass

    def publish_status(self, text: str) -> None:
        if not rclpy.ok():
            return
        try:
            msg = String()
            msg.data = text
            self.pub_status.publish(msg)
        except Exception:
            pass

    def step_wait(self, dt_sec: float) -> None:
        end = time.monotonic() + dt_sec
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def close(self) -> None:
        try:
            if rclpy.ok():
                self.send_cmd_vel(0.0, 0.0)
            self.node.destroy_node()
        except Exception:
            pass


class MockGazeboBackend(GazeboBackend):
    """Lightweight deterministic mock backend for testing without Gazebo."""

    def __init__(self, initial_min_lidar: float = 2.5, robot_model_name: str = "mobi") -> None:
        self.robot_model_name = robot_model_name
        self._telem = GazeboTelemetry(
            min_lidar_dist_m=initial_min_lidar,
            lidar_left_m=initial_min_lidar,
            lidar_front_m=initial_min_lidar,
            lidar_right_m=initial_min_lidar,
        )
        self.last_lin = 0.0
        self.last_ang = 0.0
        self.last_neck_yaw = 0.0
        self.pose_history: list[dict[str, Any]] = []
        self.cmd_vel_history: list[tuple[float, float]] = []
        self.expr_history: list[tuple[bool, float]] = []
        self.status_history: list[str] = []
        self.forced_min_lidar: float | None = None

    def get_telemetry(self) -> GazeboTelemetry:
        return self._telem

    def send_cmd_vel(self, lin_x: float, ang_z: float) -> None:
        self.last_lin = float(lin_x)
        self.last_ang = float(ang_z)
        self.cmd_vel_history.append((self.last_lin, self.last_ang))

    def send_neck_yaw(self, yaw_rad: float) -> None:
        self.last_neck_yaw = float(yaw_rad)

    def send_expression_joints(self, cover_eyes: bool, tremble_angle: float) -> None:
        self.expr_history.append((bool(cover_eyes), float(tremble_angle)))

    def publish_status(self, text: str) -> None:
        self.status_history.append(text)

    def set_entity_pose(
        self, name: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float
    ) -> None:
        self.pose_history.append(
            {"name": name, "x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}
        )
        if name in ("mobi", "waffle", "turtlebot3_waffle", self.robot_model_name):
            self._telem.robot_x = float(x)
            self._telem.robot_y = float(y)
            self._telem.robot_yaw = float(yaw)
            self._telem.lin_vel = 0.0
            self._telem.ang_vel = 0.0

    def step_wait(self, dt_sec: float) -> None:
        self._telem.lin_vel = self.last_lin
        self._telem.ang_vel = self.last_ang
        bound = 7.2 if self.robot_model_name != "mobi" else 2.8
        self._telem.robot_x = float(
            np.clip(self._telem.robot_x + self.last_lin * math.cos(self._telem.robot_yaw) * dt_sec, -bound, bound)
        )
        self._telem.robot_y = float(
            np.clip(self._telem.robot_y + self.last_lin * math.sin(self._telem.robot_yaw) * dt_sec, -bound, bound)
        )
        self._telem.robot_yaw = (self._telem.robot_yaw + self.last_ang * dt_sec + math.pi) % (2.0 * math.pi) - math.pi
        if self.forced_min_lidar is not None:
            self._telem.min_lidar_dist_m = self.forced_min_lidar
            self._telem.lidar_front_m = self.forced_min_lidar
        self._telem.stamp += dt_sec

    def close(self) -> None:
        self.send_cmd_vel(0.0, 0.0)


class GazeboCareEnv(gym.Env):
    """3D Gazebo Harmonic Gymnasium environment with strict Option-B POMDP perception,
    multi-modal belief fusion (52D + Mic Audio + STORM WM), and 1~4 stranger crowd fear."""

    DT = 0.1
    MAX_LIN_VEL = 0.26
    MAX_ANG_VEL = 1.40
    D435_FOV_HALF = math.radians(32.0)
    D435_MAX_RANGE = 4.5

    def __init__(
        self,
        backend: str | GazeboBackend = "ros2",
        max_steps: int = 120,
        fall_episode_prob: float = 0.45,
        step_dt: float = 0.1,
        use_depth_cnn: bool = False,
        world_profile: str = "mobi_living_room",
        world_file: Path | str | None = None,
        scan_topic: str = "/scan",
        continuous_sim: bool = False,
    ) -> None:
        super().__init__()
        self.use_depth_cnn = bool(use_depth_cnn)
        self.world_profile = world_profile
        self.is_unseen_studio = world_profile == "unseen_studio"
        self.is_plan_home = world_profile in ("plan_home", "unseen_studio")
        self.active_rooms = UNSEEN_STUDIO_ROOMS if self.is_unseen_studio else PLAN_HOME_ROOMS
        self._visitor_park_poses = UNSEEN_VISITOR_PARK_POSES if self.is_unseen_studio else VISITOR_PARK_POSES
        self.continuous_sim = bool(continuous_sim)
        self._has_initialized_world = False
        self.active_scenario = "auto"

        if self.is_plan_home:
            self.robot_model_name = os.environ.get("TURTLEBOT3_MODEL", "waffle")
            self.elder_model_name = "elderly_person"
            self.world_name = "default"
            default_wf = DEFAULT_UNSEEN_STUDIO_WORLD if self.is_unseen_studio else DEFAULT_PLAN_HOME_WORLD
            self.world_file = Path(world_file) if world_file else default_wf
            self.planner = _load_sdf_planner(self.world_file)
            self.belief = ElderBeliefTracker(room_candidates=self.active_rooms)
        else:
            self.robot_model_name = "mobi"
            self.elder_model_name = "elder"
            self.world_name = "mobi_living_room"
            self.world_file = None
            self.planner = None
            self.belief = ElderBeliefTracker()

        if isinstance(backend, GazeboBackend):
            self.backend = backend
        elif backend == "ros2":
            init_spawn = (
                (-4.20, -3.00, 0.0)
                if self.is_unseen_studio
                else ((0.90, -4.20, 0.0) if self.is_plan_home else None)
            )
            self.backend = Ros2GazeboBackend(
                world_name=self.world_name,
                use_twist_stamped=self.is_plan_home,
                robot_model_name=self.robot_model_name,
                initial_spawn=init_spawn,
                scan_topic=scan_topic,
            )
        elif backend == "mock":
            self.backend = MockGazeboBackend(robot_model_name=self.robot_model_name)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.max_steps = max_steps
        self.fall_episode_prob = fall_episode_prob
        self.step_dt = step_dt
        self.aggregator = StateAggregator()
        self.shield = SafetyShield()
        self.affective = ProbabilisticAffectiveEngine()
        self._last_patrol_mode = "family_vicinity"
        self.activity_phase = "return_to_owner"  # "companion" | "explore" | "return_to_owner"
        self._phase_elapsed_sec = 0.0
        self._phase_dwell_target_sec = 22.0
        self._companion_lost_sec = 0.0
        self._prev_person_visible = False
        self._prev_belief_dist: float | None = None
        self._elder_standing_up = False

        state_box = spaces.Box(low=-1.0, high=1.0, shape=(STATE_DIM,), dtype=np.float32)
        if self.use_depth_cnn:
            self.observation_space = spaces.Dict(
                {
                    "state": state_box,
                    "depth_grid": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE),
                        dtype=np.float32,
                    ),
                }
            )
        else:
            self.observation_space = state_box

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(TOTAL_ACTION_DIM,), dtype=np.float32)

        self._obstacles = [(-1.4, 1.1, 0.45), (1.3, -1.0, 0.38)]
        self.step_count = 0
        self.sim_time = 0.0
        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self.elder_x = 0.30 if self.is_plan_home else 1.4
        self.elder_y = 1.20 if self.is_plan_home else 0.6
        self.elder_room = "hall"
        self.elder_yaw = math.pi
        self.elder_mood = 0.0
        self.elder_falling = False
        self.elder_fall_trigger_step = -1
        self.elder_fall_hold = 0.0
        self.fall_verified = False
        self.fall_confirmed_active = False
        self.last_person_visible = False

        # Persona, multi-stranger crowd fear, acoustic startle & world-model surprise state
        self.persona = "fall_emergency"
        self.num_people = 1
        self.is_stranger_episode = False
        self.person_id_label = "elder_01"
        self.loud_sound_trigger_step = -1
        self.startle_high_caution = False
        self.speak_timer = 0.0
        self.since_last_chat_min = 10.0
        self.joy = 0.5
        self.gloom = 0.1
        self.worry = 0.1
        self.intimacy = 0.78
        self.person_familiarity = 0.88
        self.env_familiarity = 1.0
        self.wm_surprise = 0.08
        self._online_wm_surprise: float | None = None
        self.caution = 0.06
        self.last_motion_style = "calm"
        self.last_activity_confidence = 0.7
        self._last_cover_eyes = False
        self._last_tremble_intensity = 0.0
        self._last_robot_gesture = "none"

        # Smooth non-teleporting human walking state (elder + visitor_1..3)
        self._elder_walk_wps: list[tuple[float, float]] = []
        self._elder_walk_idx = 0
        self._elder_fall_anim = 0.0  # 0.0 (upright) -> 1.0 (lying flat), smooth 0.5s fall animation
        self._visitor_states: list[dict[str, Any]] = [
            {"name": vname, "x": px, "y": py, "yaw": math.pi, "active": False, "wps": [], "idx": 0}
            for vname, (px, py) in zip(VISITOR_MODELS, self._visitor_park_poses)
        ]
        self._cover_target: tuple[float, float] | None = None

        # Multi-room doorway-routing waypoint state (used in plan_home)
        self._waypoints: list[tuple[float, float]] = []
        self._wp_idx = 0
        self._wander_goal: tuple[float, float] | None = None
        self._last_replan_step = -100
        self._last_belief_source = "none"
        self._lidar_stop_ticks = 0

    def update_world_model_prediction(
        self,
        wm_surprise: float,
        decoded_state_52d: np.ndarray | None = None,
        future_decoded_seq: list[np.ndarray] | None = None,
    ) -> None:
        """Ingest online STORM World Model KL surprise & decoded elder location/path prediction."""
        self._online_wm_surprise = float(np.clip(wm_surprise, 0.0, 1.0))
        telem = self.backend.get_telemetry()
        self.belief.update_from_world_model(
            telem.robot_x,
            telem.robot_y,
            telem.robot_yaw,
            decoded_state_52d,
            self._online_wm_surprise,
            self.sim_time,
            future_decoded_seq=future_decoded_seq,
        )

    def _format_obs(self, obs: np.ndarray, depth_grid: np.ndarray) -> np.ndarray | dict[str, np.ndarray]:
        if self.use_depth_cnn:
            return {"state": obs, "depth_grid": depth_grid}
        return obs

    def _plan_doorway_path(
        self, rx: float, ry: float, gx: float, gy: float, for_fall: bool
    ) -> list[tuple[float, float]]:
        if self.planner is None:
            return [(gx, gy)]
        stop_d = 0.45 if for_fall else 0.68
        wps = self.planner.plan_path(rx, ry, gx, gy, for_fall=for_fall, stop_dist=stop_d)
        if wps:
            self._waypoints = wps
            self._wp_idx = 1 if len(wps) > 1 else 0
            self.backend.publish_debug_path(wps)
        return self._waypoints

    def _cell_familiarity_score(self, wx: float, wy: float) -> float:
        cell = (
            int(round(wx / self.aggregator.SPATIAL_CELL_M)),
            int(round(wy / self.aggregator.SPATIAL_CELL_M)),
        )
        return float(self.aggregator.spatial_visits.get(cell, 0.0))

    def _pick_wander_target(
        self,
        rx: float,
        ry: float,
        family_xy: tuple[float, float] | None = None,
        family_known: bool = False,
    ) -> None:
        """Family-anchored patrol with adaptive epsilon-greedy probabilistic exploration.
        - When family location is known: stays & roams around family with prob (1 - epsilon),
          and probabilistically ventures to least-visited unfamiliar spots with prob epsilon.
        - When family location is unknown: actively searches least-visited areas to find family."""
        if self.planner is None or not self.planner.free_cells:
            return
        eps = float(self.affective.last_snapshot.explore_epsilon)
        n_free = len(self.planner.free_cells)

        # Case 1: Family known & staying in family vicinity (prob 1 - epsilon)
        if family_known and family_xy is not None and float(self.np_random.random()) >= eps:
            fx, fy = family_xy
            best_pt: tuple[float, float] | None = None
            best_score = float("inf")
            for _ in range(45):
                idx = int(self.np_random.integers(0, n_free))
                gx, gy = self.planner.free_cells[idx]
                wx, wy = self.planner.grid_to_world(gx, gy)
                d_fam = math.hypot(wx - fx, wy - fy)
                d_rob = math.hypot(wx - rx, wy - ry)
                if d_fam < 0.90 or d_fam > 2.90 or d_rob < 0.70:
                    continue
                sight_pen = 0.0 if self.planner.has_clear_wall_sight(wx, wy, fx, fy) else 1.8
                score = abs(d_fam - 1.65) + sight_pen + float(self.np_random.uniform(0.0, 0.45))
                if score < best_score:
                    best_score = score
                    best_pt = (wx, wy)
            if best_pt is not None and self._plan_doorway_path(rx, ry, best_pt[0], best_pt[1], for_fall=False):
                self._wander_goal = best_pt
                self._last_patrol_mode = "family_vicinity"
                return

        # Case 2: Probabilistic epsilon exploration of unfamiliar spaces OR searching when family unknown
        best_novel: tuple[float, float] | None = None
        best_novel_score = float("inf")
        for _ in range(30):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            if math.hypot(wx - rx, wy - ry) < 2.0:
                continue
            score = self._cell_familiarity_score(wx, wy) + float(self.np_random.uniform(0.0, 0.6))
            if score < best_novel_score:
                best_novel_score = score
                best_novel = (wx, wy)
        if best_novel is not None and self._plan_doorway_path(rx, ry, best_novel[0], best_novel[1], for_fall=False):
            self._wander_goal = best_novel
            self._last_patrol_mode = "epsilon_explore" if family_known else "search_unknown"
            return

        for _ in range(15):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            if math.hypot(wx - rx, wy - ry) >= 1.5 and self._plan_doorway_path(rx, ry, wx, wy, for_fall=False):
                self._wander_goal = (wx, wy)
                self._last_patrol_mode = "epsilon_explore" if family_known else "search_unknown"
                return

    def _pick_companion_roam_target(self, rx: float, ry: float, fx: float, fy: float) -> None:
        """Pick a free roam waypoint around the watched owner (0.90~2.80m) with clear line-of-sight."""
        if self.planner is None or not self.planner.free_cells:
            return
        n_free = len(self.planner.free_cells)
        best_pt: tuple[float, float] | None = None
        best_score = float("inf")
        for _ in range(50):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            d_fam = math.hypot(wx - fx, wy - fy)
            d_rob = math.hypot(wx - rx, wy - ry)
            if d_fam < 0.90 or d_fam > 2.80 or d_rob < 0.65:
                continue
            if not self.planner.has_clear_wall_sight(wx, wy, fx, fy):
                continue
            # Prefer gentle lateral/arcing roaming around the owner so the camera easily keeps them in FOV
            move_ang = math.atan2(wy - ry, wx - rx)
            owner_ang = math.atan2(fy - wy, fx - wx)
            fov_margin_pen = 0.7 if abs(self._wrap_angle(owner_ang - move_ang)) > 1.05 else 0.0
            score = abs(d_fam - 1.65) + fov_margin_pen + float(self.np_random.uniform(0.0, 0.50))
            if score < best_score:
                best_score = score
                best_pt = (wx, wy)
        if best_pt is not None and self._plan_doorway_path(rx, ry, best_pt[0], best_pt[1], for_fall=False):
            self._wander_goal = best_pt
            self._last_patrol_mode = "family_vicinity"
            return
        self._pick_explore_target(rx, ry, mode_label="family_vicinity")

    def _pick_explore_target(self, rx: float, ry: float, mode_label: str = "epsilon_explore") -> None:
        """Pick a least-visited unfamiliar reachable cell across the house for free exploration or owner search."""
        if self.planner is None or not self.planner.free_cells:
            return
        n_free = len(self.planner.free_cells)
        best_novel: tuple[float, float] | None = None
        best_novel_score = float("inf")
        for _ in range(36):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            if math.hypot(wx - rx, wy - ry) < 2.0:
                continue
            score = self._cell_familiarity_score(wx, wy) + float(self.np_random.uniform(0.0, 0.6))
            if score < best_novel_score:
                best_novel_score = score
                best_novel = (wx, wy)
        if best_novel is not None and self._plan_doorway_path(rx, ry, best_novel[0], best_novel[1], for_fall=False):
            self._wander_goal = best_novel
            self._last_patrol_mode = mode_label
            return
        for _ in range(15):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            if math.hypot(wx - rx, wy - ry) >= 1.5 and self._plan_doorway_path(rx, ry, wx, wy, for_fall=False):
                self._wander_goal = (wx, wy)
                self._last_patrol_mode = mode_label
                return

    def _pick_cover_target(self, rx: float, ry: float, threat_x: float, threat_y: float) -> tuple[float, float]:
        """Find a safe retreat/shelter spot away from the stranger crowd or loud bang."""
        if self.planner is None or not self.planner.free_cells:
            ox, oy, _ = self._obstacles[0]
            return ox - 0.5, oy + 0.3
        best_pt = (rx, ry)
        best_score = -1e9
        for _rname, cx, cy in self.active_rooms:
            d_threat = math.hypot(cx - threat_x, cy - threat_y)
            d_robot = math.hypot(cx - rx, cy - ry)
            wall_shield = 1.5 if not self.planner.has_clear_wall_sight(cx, cy, threat_x, threat_y) else 0.0
            score = d_threat + wall_shield - 0.35 * d_robot
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)
        return best_pt

    def _assign_elder_walk_goal(self) -> None:
        """Pick a new doorway-routed destination room for the elder to walk smoothly toward."""
        if self.planner is None:
            return
        for _ in range(10):
            rname, gx, gy = self.active_rooms[int(self.np_random.integers(0, len(self.active_rooms)))]
            if math.hypot(gx - self.elder_x, gy - self.elder_y) < 1.8:
                continue
            wps = self.planner.plan_path(self.elder_x, self.elder_y, gx, gy, for_fall=False)
            if len(wps) >= 2:
                self._elder_walk_wps = wps
                self._elder_walk_idx = 1
                self.elder_room = rname
                return

    def _step_humans_smoothly(self) -> None:
        """Advance elder & active visitors smoothly along A* doorway paths (zero teleportation!)."""
        # 1) Elder locomotion, smooth stand-up, or smooth fall-tilt animation (zero teleportation!)
        if self.elder_falling:
            self._elder_standing_up = False
            if self._elder_fall_anim < 1.0:
                self._elder_fall_anim = min(1.0, self._elder_fall_anim + 0.20)
                a = self._elder_fall_anim
                if self.is_plan_home:
                    self.backend.set_entity_pose(
                        self.elder_model_name, self.elder_x, self.elder_y, 0.14 * a, 1.5708 * a, 0.0, self.elder_yaw
                    )
                else:
                    self.backend.set_entity_pose(
                        self.elder_model_name, self.elder_x, self.elder_y, 0.22 * a, 0.0, 1.52 * a, self.elder_yaw
                    )
            elif self.step_count % 15 == 0:
                # Periodically re-pin fallen pose so Gazebo 3D model and Python coords stay 100% locked
                if self.is_plan_home:
                    self.backend.set_entity_pose(
                        self.elder_model_name, self.elder_x, self.elder_y, 0.14, 1.5708, 0.0, self.elder_yaw
                    )
                else:
                    self.backend.set_entity_pose(
                        self.elder_model_name, self.elder_x, self.elder_y, 0.22, 0.0, 1.52, self.elder_yaw
                    )
        elif self._elder_standing_up and self._elder_fall_anim > 0.0:
            self._elder_fall_anim = max(0.0, self._elder_fall_anim - 0.25)
            a = self._elder_fall_anim
            if self.is_plan_home:
                self.backend.set_entity_pose(
                    self.elder_model_name, self.elder_x, self.elder_y, 0.14 * a, 1.5708 * a, 0.0, self.elder_yaw
                )
            else:
                self.backend.set_entity_pose(
                    self.elder_model_name, self.elder_x, self.elder_y, 0.22 * a, 0.0, 1.52 * a, self.elder_yaw
                )
            if self._elder_fall_anim <= 0.0:
                self._elder_standing_up = False
        else:
            walk_speed = 0.48 if self.active_scenario == "moving_owner_wm" else 0.36  # Realistic walking speed (m/s)
            step_dist = walk_speed * self.DT
            if self.is_plan_home and self.planner is not None:
                if not self._elder_walk_wps or self._elder_walk_idx >= len(self._elder_walk_wps):
                    if self.persona != "stranger_visit" or self.step_count % 25 == 0:
                        self._assign_elder_walk_goal()
                if self._elder_walk_wps and self._elder_walk_idx < len(self._elder_walk_wps):
                    tx, ty = self._elder_walk_wps[self._elder_walk_idx]
                    dx, dy = tx - self.elder_x, ty - self.elder_y
                    d = math.hypot(dx, dy)
                    if d < 0.25:
                        self._elder_walk_idx += 1
                    else:
                        mv = min(step_dist, d)
                        self.elder_x += mv * (dx / d)
                        self.elder_y += mv * (dy / d)
                        self.elder_yaw = math.atan2(dy, dx)
                        self.backend.set_entity_pose(
                            self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
                        )
            else:
                # Single-room gentle continuous walking (never teleporting)
                if self.step_count % 15 == 0 and self.np_random.random() < 0.5:
                    self.elder_yaw = self._wrap_angle(self.elder_yaw + float(self.np_random.uniform(-0.4, 0.4)))
                nx = self.elder_x + 0.025 * math.cos(self.elder_yaw)
                ny = self.elder_y + 0.025 * math.sin(self.elder_yaw)
                blocked = abs(nx) > 2.4 or abs(ny) > 2.4 or any(
                    math.hypot(nx - ox, ny - oy) < r + 0.35 for ox, oy, r in self._obstacles
                )
                if not blocked:
                    self.elder_x, self.elder_y = nx, ny
                    self.backend.set_entity_pose(
                        self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
                    )
                else:
                    self.elder_yaw = self._wrap_angle(self.elder_yaw + 1.8)

        # 2) Smooth visitor walking in plan_home (visitors walk through hallway/entrance — no sudden teleporting!)
        if self.is_plan_home and self.planner is not None:
            v_step = 0.42 * self.DT
            for vst in self._visitor_states:
                if not vst["wps"] or vst["idx"] >= len(vst["wps"]):
                    if vst["active"] and self.step_count % 30 == 0:
                        # Visitors gently stroll around the primary visitor / living-hall area
                        gx = self.elder_x + float(self.np_random.uniform(-1.0, 1.0))
                        gy = self.elder_y + float(self.np_random.uniform(-1.0, 1.0))
                        wps = self.planner.plan_path(vst["x"], vst["y"], gx, gy, for_fall=False)
                        if len(wps) >= 2:
                            vst["wps"], vst["idx"] = wps, 1
                    continue
                tx, ty = vst["wps"][vst["idx"]]
                dx, dy = tx - vst["x"], ty - vst["y"]
                d = math.hypot(dx, dy)
                if d < 0.25:
                    vst["idx"] += 1
                else:
                    mv = min(v_step, d)
                    vst["x"] += mv * (dx / d)
                    vst["y"] += mv * (dy / d)
                    vst["yaw"] = math.atan2(dy, dx)
                    self.backend.set_entity_pose(
                        vst["name"], vst["x"], vst["y"], 0.0, 0.0, 0.0, vst["yaw"]
                    )

    def _place_3d_visitors(self, base_x: float, base_y: float, base_yaw: float, walk_in: bool = False) -> None:
        """Configure (num_people - 1) additional 3D visitor mannequins in plan_home.world.
        When `walk_in=True` (continuous sim), visitors walk naturally from the front entrance hallway
        instead of teleporting into the room!"""
        if not self.is_plan_home:
            return
        offsets = ((0.65, 0.45), (-0.65, 0.45), (0.0, 0.85))
        entrance_spots = (
            ((-4.60, -4.10), (-3.80, -4.10), (-4.20, -3.60))
            if self.is_unseen_studio
            else ((0.65, -6.20), (1.35, -6.20), (1.00, -5.50))
        )
        park_x_thresh = 7.2 if self.is_unseen_studio else 8.0
        active_extra = max(0, min(len(VISITOR_MODELS), self.num_people - 1))
        for i, vst in enumerate(self._visitor_states):
            if i < active_extra:
                tx = base_x + offsets[i][0]
                ty = base_y + offsets[i][1]
                if self.planner is not None:
                    gx, gy = self.planner.world_to_grid(tx, ty)
                    if self.planner.blocked[self.planner.to_idx(gx, gy)] or not self.planner.has_clear_wall_sight(
                        base_x, base_y, tx, ty
                    ):
                        tx, ty = base_x + offsets[i][0] * 0.45, base_y + offsets[i][1] * 0.45
                if walk_in and self.planner is not None:
                    # Start at entrance only if currently parked outside; otherwise walk smoothly from current pos!
                    if vst["x"] > park_x_thresh:
                        vst["x"], vst["y"] = entrance_spots[i]
                        vst["yaw"] = 1.57
                        self.backend.set_entity_pose(vst["name"], vst["x"], vst["y"], 0.0, 0.0, 0.0, 1.57)
                    vst["active"] = True
                    wps = self.planner.plan_path(vst["x"], vst["y"], tx, ty, for_fall=False)
                    vst["wps"], vst["idx"] = (wps, 1) if len(wps) >= 2 else ([], 0)
                else:
                    vst["active"] = True
                    vst["x"], vst["y"], vst["yaw"] = tx, ty, base_yaw
                    vst["wps"], vst["idx"] = [], 0
                    self.backend.set_entity_pose(vst["name"], tx, ty, 0.0, 0.0, 0.0, base_yaw)
            else:
                if walk_in and vst["active"] and self.planner is not None:
                    # Walk smoothly back toward the front entrance instead of vanishing instantly
                    vst["active"] = False
                    ex, ey = entrance_spots[i]
                    wps = self.planner.plan_path(vst["x"], vst["y"], ex, ey, for_fall=False)
                    vst["wps"], vst["idx"] = (wps, 1) if len(wps) >= 2 else ([], 0)
                else:
                    vst["active"] = False
                    px, py = self._visitor_park_poses[i]
                    vst["x"], vst["y"], vst["yaw"] = px, py, math.pi
                    vst["wps"], vst["idx"] = [], 0
                    self.backend.set_entity_pose(vst["name"], px, py, 0.0, 0.0, 0.0, math.pi)

    def _follow_waypoints_vel(
        self,
        telem: GazeboTelemetry,
        max_v: float,
        max_w: float,
        desired_stop: float,
        target_xy: tuple[float, float],
    ) -> tuple[float, float]:
        while self._wp_idx + 1 < len(self._waypoints):
            wx, wy = self._waypoints[self._wp_idx]
            if math.hypot(wx - telem.robot_x, wy - telem.robot_y) < 0.35:
                self._wp_idx += 1
            else:
                break

        wx, wy = self._waypoints[self._wp_idx] if self._waypoints else target_xy
        heading_err = self._wrap_angle(math.atan2(wy - telem.robot_y, wx - telem.robot_x) - telem.robot_yaw)
        dist_final = math.hypot(target_xy[0] - telem.robot_x, target_xy[1] - telem.robot_y)

        if telem.lidar_front_m < 0.44:
            lin_x = -0.09 if telem.lidar_front_m < 0.34 else 0.0
            ang_z = max_w if telem.lidar_left_m >= telem.lidar_right_m else -max_w
        elif abs(heading_err) > 0.55:
            lin_x = 0.0
            ang_z = float(np.clip(1.45 * heading_err, -max_w, max_w))
        else:
            speed_scale = max(0.25, math.cos(heading_err))
            slow = float(np.clip(dist_final - desired_stop + 0.40, 0.20, 1.0))
            lin_x = float(np.clip(max_v * speed_scale * slow, 0.0, max_v))
            repel = 0.0
            if telem.lidar_left_m < 0.50:
                repel -= 0.52
            if telem.lidar_right_m < 0.50:
                repel += 0.52
            ang_z = float(np.clip(1.55 * heading_err + repel, -max_w, max_w))
        return lin_x, ang_z

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray | dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        self.step_count = 0
        self.sim_time = 0.0
        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self._waypoints = []
        self._wp_idx = 0
        self._wander_goal = None
        self._last_replan_step = -100
        self._last_belief_source = "none"
        self._lidar_stop_ticks = 0
        self._online_wm_surprise = None
        self._elder_walk_wps = []
        self._elder_walk_idx = 0
        was_fallen = self.elder_falling or self._elder_fall_anim > 0.0
        self._cover_target = None
        self._lidar_stop_ticks = 0
        self._prev_person_visible = False
        self._prev_belief_dist = None
        self.shield.reset(seed=int(self.np_random.integers(0, 2**31 - 1)))
        self.belief.reset()

        # Resolve named generalization/stress-test scenario overrides cleanly
        scenario = str(opts.get("scenario", "auto") or "auto")
        self.active_scenario = scenario
        eff_opts = dict(opts)
        if scenario == "unseen_fall_behind_wall":
            eff_opts.setdefault("persona", "fall_emergency")
            eff_opts.setdefault("room", "care_bedroom" if self.is_unseen_studio else "behind_wall")
        elif scenario == "stranger_crowd":
            eff_opts.setdefault("persona", "stranger_visit")
            eff_opts.setdefault("is_stranger", True)
            eff_opts.setdefault("num_people", 4)
        elif scenario == "loud_bang_startle":
            eff_opts.setdefault("persona", "loud_noise_startle")
            eff_opts.setdefault("high_caution", True)
        elif scenario == "novel_with_family":
            eff_opts.setdefault("persona", "normal_chat")
        elif scenario == "moving_owner_wm":
            eff_opts.setdefault("persona", "normal_chat")

        # Select scenario persona
        req_persona = eff_opts.get("persona")
        if req_persona in ALL_PERSONAS:
            self.persona = str(req_persona)
        elif self.fall_episode_prob >= 0.99:
            self.persona = "fall_emergency"
        else:
            p_fall = float(np.clip(self.fall_episode_prob, 0.0, 0.85))
            p_stranger = min(0.25, (1.0 - p_fall) * 0.45)
            rem = max(0.0, (1.0 - p_fall - p_stranger) / 6.0)
            probs = np.array([p_fall, p_stranger, rem, rem, rem, rem, rem, rem], dtype=np.float64)
            probs /= probs.sum()
            self.persona = str(self.np_random.choice(ALL_PERSONAS, p=probs))

        self.startle_high_caution = (
            bool(eff_opts.get("high_caution", self.np_random.random() < 0.5))
            if self.persona == "loud_noise_startle"
            else False
        )
        is_novel_room = (
            (self.persona == "novel_environment")
            or (scenario == "novel_with_family")
            or (self.persona == "loud_noise_startle" and self.startle_high_caution)
        )

        # Configure social / crowd parameters (1~4 strangers / low-intimacy visitors!)
        self.is_stranger_episode = False
        self.person_id_label = "elder_01"
        self.num_people = 1
        if self.persona == "stranger_visit":
            req_st = eff_opts.get("is_stranger")
            self.is_stranger_episode = (
                bool(req_st) if req_st is not None else bool(self.np_random.random() < 0.65)
            )
            self.person_id_label = "unknown" if self.is_stranger_episode else "visitor_01"
            req_n = eff_opts.get("num_people")
            self.num_people = (
                int(np.clip(int(req_n), 1, 4))
                if req_n is not None
                else int(self.np_random.choice([1, 2, 3, 4]))
            )
            self.elder_mood = float(self.np_random.uniform(-0.35, 0.15))
        elif self.persona == "loud_noise_startle" and self.startle_high_caution:
            self.is_stranger_episode = bool(self.np_random.random() < 0.6)
            self.person_id_label = "unknown" if self.is_stranger_episode else "visitor_01"
            self.num_people = int(self.np_random.choice([1, 2, 3, 4]))
            self.elder_mood = float(self.np_random.uniform(-0.3, 0.1))
        elif self.persona == "friendly_wave":
            self.elder_mood = float(self.np_random.uniform(0.45, 0.85))
        elif self.persona == "gloomy_head_down":
            self.elder_mood = float(self.np_random.uniform(-0.75, -0.35))
        else:
            self.elder_mood = float(self.np_random.uniform(-0.4, 0.6))

        # Continuous non-teleporting mode (live Gazebo): NEVER teleport robot or elder — even on Episode 1!
        # Start directly from wherever TurtleBot3 Waffle and elderly_person spawned in the world.
        non_scenario_opts = {k: v for k, v in opts.items() if k != "scenario"}
        use_continuous = self.continuous_sim and (not non_scenario_opts) and self.is_plan_home
        first_live_start = use_continuous and (not self._has_initialized_world)

        if use_continuous:
            telem_now = self.backend.get_telemetry()
            rx, ry, ryaw = telem_now.robot_x, telem_now.robot_y, telem_now.robot_yaw
            if first_live_start:
                # Match world SDF spawn pose directly (for family/WM/stranger live scenarios, place human in starting room)
                if self.is_unseen_studio:
                    if scenario in ("novel_with_family", "moving_owner_wm", "stranger_crowd"):
                        self.elder_x, self.elder_y, self.elder_yaw = -2.35, -2.45, 0.70
                        self.elder_room = "lounge"
                        self.backend.set_entity_pose(self.elder_model_name, -2.35, -2.45, 0.0, 0.0, 0.0, 0.70)
                    else:
                        self.elder_x, self.elder_y, self.elder_yaw = 3.35, 3.10, math.pi
                        self.elder_room = "care_bedroom"
                else:
                    self.elder_x, self.elder_y, self.elder_yaw = 0.30, 1.20, 0.0
                    self.elder_room = "hall"
                self._elder_fall_anim = 0.0
                self._elder_standing_up = False
                self._has_initialized_world = True
            else:
                # Smoothly stand back up right where the elder is (no snapping/teleporting!)
                self._elder_standing_up = bool(was_fallen)
                if not was_fallen:
                    self._elder_fall_anim = 0.0
            self._assign_elder_walk_goal()
            self._place_3d_visitors(self.elder_x, self.elder_y, self.elder_yaw, walk_in=True)
        else:
            self._elder_fall_anim = 0.0
            self._elder_standing_up = False
            # Deterministic reset (unit tests or single-room mobi_living_room)
            if self.is_plan_home:
                if self.persona == "stranger_visit":
                    if self.is_unseen_studio:
                        rx, ry, ryaw = -4.20, -3.00, 0.65
                        self.elder_room = "lounge"
                        self.elder_x, self.elder_y = -2.20, -1.50
                        self.elder_yaw = -2.40
                    else:
                        rx, ry, ryaw = 0.60, -2.10, 1.57
                        self.elder_room = "hall"
                        self.elder_x, self.elder_y = 0.55, 0.30
                        self.elder_yaw = -1.57
                elif scenario in ("novel_with_family", "moving_owner_wm"):
                    # Start with owner in clear sight in the unseen studio so social buffering & pillar WM-tracking trigger immediately!
                    if self.is_unseen_studio:
                        rx, ry, ryaw = -4.20, -3.00, 0.25
                        self.elder_room = "lounge"
                        self.elder_x, self.elder_y = -2.35, -2.45
                        self.elder_yaw = 0.70
                    else:
                        rx, ry, ryaw = 0.30, -0.40, 1.57
                        self.elder_room = "hall"
                        self.elder_x, self.elder_y = 0.30, 1.20
                        self.elder_yaw = 0.0
                else:
                    spawn_choices = (
                        [(-4.20, -3.00, 0.0), (0.00, -2.80, 1.57), (0.00, 3.00, -1.57)]
                        if self.is_unseen_studio
                        else [
                            (0.90, -4.20, 1.57),
                            (0.20, -1.50, 0.0),
                            (-1.20, 1.20, 0.0),
                            (1.10, 2.50, -1.57),
                        ]
                    )
                    rx, ry, ryaw = spawn_choices[int(self.np_random.integers(0, len(spawn_choices)))]
                    req_room = eff_opts.get("room")
                    chosen = next((r for r in self.active_rooms if r[0] == req_room), None)
                    if chosen is None:
                        chosen = self.active_rooms[int(self.np_random.integers(0, len(self.active_rooms)))]
                    room_name, ex, ey = chosen
                    if math.hypot(ex - rx, ey - ry) < 1.8:
                        room_name, ex, ey = (
                            ("care_bedroom", 3.35, 3.10) if self.is_unseen_studio else ("bedroom1", 4.45, 5.10)
                        )
                    self.elder_room = room_name
                    self.elder_x, self.elder_y = ex, ey
                    self.elder_yaw = float(self.np_random.uniform(-math.pi, math.pi))
            else:
                rx = float(self.np_random.uniform(-1.9, -0.8))
                ry = float(self.np_random.uniform(-1.5, 0.4))
                ryaw = float(self.np_random.uniform(-0.8, 0.8))
                self.elder_room = "living_room"
                self.elder_x = float(self.np_random.uniform(0.6, 2.0))
                self.elder_y = float(self.np_random.uniform(-0.3, 1.8))
                self.elder_yaw = math.pi
                if self.persona == "stranger_visit":
                    ryaw = math.atan2(self.elder_y - ry, self.elder_x - rx)

            self.backend.send_cmd_vel(0.0, 0.0)
            if not self.is_plan_home:
                self.backend.send_neck_yaw(0.0)
            z_robot = 0.02 if self.is_plan_home else 0.04
            self.backend.set_entity_pose(self.robot_model_name, rx, ry, z_robot, 0.0, 0.0, ryaw)
            self.backend.set_entity_pose(
                self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
            )
            self._place_3d_visitors(self.elder_x, self.elder_y, self.elder_yaw, walk_in=False)
            self._has_initialized_world = True

        self.elder_falling = False
        if self.persona == "fall_emergency":
            hi = max(16, min(40, self.max_steps // 3))
            self.elder_fall_trigger_step = int(self.np_random.integers(12, max(13, hi)))
        else:
            self.elder_fall_trigger_step = -1

        if self.persona == "loud_noise_startle":
            self.loud_sound_trigger_step = int(self.np_random.integers(10, max(12, min(40, self.max_steps - 15))))
        else:
            self.loud_sound_trigger_step = -1

        self.elder_fall_hold = 0.0
        self.fall_verified = False
        self.fall_confirmed_active = False
        self.speak_timer = 0.0
        self.since_last_chat_min = 8.0
        self.joy, self.gloom, self.worry = 0.5, 0.1, 0.1

        low_int_persona = self.persona == "stranger_visit" or (
            self.persona == "loud_noise_startle" and self.startle_high_caution
        )
        self.intimacy = (0.15 if self.is_stranger_episode else 0.24) if low_int_persona else 0.78
        self.person_familiarity = (0.0 if self.is_stranger_episode else 0.25) if low_int_persona else 0.88
        self.env_familiarity = (
            0.05
            if is_novel_room
            else (self.env_familiarity if (use_continuous and not first_live_start) else 0.35 if self.is_plan_home else 1.0)
        )
        self.wm_surprise = 0.78 if is_novel_room else (0.45 if low_int_persona else 0.08)

        # Initialize probabilistic affective & confidence engine continuously from nearby people
        init_cues = self._build_social_cues(rx, ry, include_unseen_stranger=(self.persona == "stranger_visit"))
        self.affective.reset(
            init_caution=0.68 if (is_novel_room or low_int_persona) else 0.08,
            init_confidence=0.20 if (is_novel_room or low_int_persona) else 0.75,
            seed=int(self.np_random.integers(0, 2**31 - 1)),
        )
        snap0 = self.affective.step(
            env_familiarity=self.env_familiarity,
            wm_surprise=self.wm_surprise,
            people=init_cues,
            dt=0.5,
            stochastic=False,
        )
        self.caution = snap0.caution
        self.last_activity_confidence = snap0.activity_confidence
        self.last_motion_style = "calm"
        self.backend.step_wait(min(self.step_dt, 0.05))

        # Persist spatial visit memory across continuous episodes so revisiting rooms raises activity confidence!
        self.aggregator.reset(now_sec=0.0, clear_memory=(not use_continuous or first_live_start))
        self.aggregator.last_affective = snap0
        if not use_continuous or first_live_start:
            if not is_novel_room and not self.is_plan_home:
                self.aggregator.seed_familiar_room(half_extent=3.0, visit_sec=10.0)
            else:
                self.aggregator.record_spatial_pose(rx, ry, dt=0.8 if not is_novel_room else 0.1)
        else:
            self.aggregator.record_spatial_pose(rx, ry, dt=0.1)

        # If robot and family start in line-of-sight (same hallway), seed initial last-seen family memory (NO wall-hacking!)
        if (
            self.is_plan_home
            and not self.is_stranger_episode
            and self._has_clear_sight(rx, ry, self.elder_x, self.elder_y)
        ):
            self.belief.update_visual(self.elder_x, self.elder_y, 0.0, is_falling=False)

        # Preserve reasonable activity phase across continuous episodes; on fresh start begin in return_to_owner
        # until owner is visually seen (prevents unnatural sudden transitions!).
        if not use_continuous or first_live_start:
            self._phase_elapsed_sec = 0.0
            self._companion_lost_sec = 0.0
            if (
                not self.is_stranger_episode
                and self._has_clear_sight(rx, ry, self.elder_x, self.elder_y)
                and math.hypot(self.elder_x - rx, self.elder_y - ry) <= 3.6
            ):
                self.activity_phase = "companion"
                self._phase_dwell_target_sec = float(self.np_random.uniform(18.0, 32.0))
            else:
                self.activity_phase = "return_to_owner"
                self._phase_dwell_target_sec = float(self.np_random.uniform(15.0, 26.0))

        if self.is_plan_home and self.persona != "stranger_visit":
            est0 = self.belief.get_belief(0.0, planner=self.planner)
            fam_known0 = est0.confidence >= 0.25 and not self.is_stranger_episode and self.activity_phase == "companion"
            self._pick_wander_target(rx, ry, family_xy=(est0.x, est0.y), family_known=fam_known0)

        self._sync_sensors()
        obs, depth_grid = self.aggregator.build_observation(self.sim_time)
        return self._format_obs(obs, depth_grid), self._build_info("", False)

    def _update_activity_phase(
        self, telem: GazeboTelemetry, belief: Any, cmd: Any
    ) -> None:
        """Dwell-gated 3-phase companion/explore/return_to_owner state machine.
        - `companion`: freely roams around owner while keeping owner in camera FOV (or following WM prediction).
          Transitions to `explore` ONLY after reasonable dwell (18~32s) + probabilistic check.
        - `explore`: freely explores house for reasonable dwell (15~26s), then enters `return_to_owner`.
        - `return_to_owner`: BLOCKED from entering `companion` or `explore` until camera visually finds owner!"""
        self._phase_elapsed_sec += self.DT
        if self.fall_confirmed_active and self.elder_falling:
            return
        if self.is_stranger_episode:
            return

        owner_seen = self.last_person_visible and (not self.is_stranger_episode)
        owner_dist = math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)

        if self.activity_phase == "return_to_owner":
            # Strictly require visual camera recognition of the owner before switching to companion!
            if owner_seen and owner_dist <= 3.8:
                self.activity_phase = "companion"
                self._phase_elapsed_sec = 0.0
                self._phase_dwell_target_sec = float(self.np_random.uniform(18.0, 32.0))
                self._companion_lost_sec = 0.0
                self._wander_goal = None
                self._last_patrol_mode = "family_vicinity"
        elif self.activity_phase == "explore":
            # Stay in free exploration for full reasonable dwell; then enter return_to_owner (NOT companion!)
            if self._phase_elapsed_sec >= self._phase_dwell_target_sec:
                self.activity_phase = "return_to_owner"
                self._phase_elapsed_sec = 0.0
                self._wander_goal = None
                self._last_patrol_mode = "search_unknown"
        else:  # "companion"
            if owner_seen:
                self._companion_lost_sec = 0.0
                # Check probabilistic transition to free exploration ONLY after reasonable dwell elapsed
                if (
                    self._phase_elapsed_sec >= self._phase_dwell_target_sec
                    and self.step_count % 20 == 0
                ):
                    eps = float(self.affective.last_snapshot.explore_epsilon)
                    # RL policy's own intent modulates exploration transition probability!
                    if cmd.intent in (HighLevelIntent.KEEP_DISTANCE_OBSERVE, HighLevelIntent.WAIT):
                        eps = min(0.65, eps * 1.35)
                    elif cmd.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.INITIATE_GREETING):
                        eps *= 0.40
                    if float(self.np_random.random()) < eps:
                        self.activity_phase = "explore"
                        self._phase_elapsed_sec = 0.0
                        self._phase_dwell_target_sec = float(self.np_random.uniform(15.0, 26.0))
                        self._wander_goal = None
                        self._last_patrol_mode = "epsilon_explore"
            else:
                # Owner left camera FOV -> stay in companion tracking WM prediction; only switch to
                # return_to_owner search if owner stays unseen for an extended period (>= 14s)
                self._companion_lost_sec += self.DT
                if self._companion_lost_sec >= 14.0 and belief.confidence < 0.25:
                    self.activity_phase = "return_to_owner"
                    self._phase_elapsed_sec = 0.0
                    self._wander_goal = None
                    self._last_patrol_mode = "search_unknown"

    def _build_social_cues(
        self, rx: float, ry: float, include_unseen_stranger: bool = False
    ) -> list[PersonCue]:
        """Collect continuous 3D PersonCues for all nearby familiar & unfamiliar people."""
        cues: list[PersonCue] = []
        d_elder = math.hypot(self.elder_x - rx, self.elder_y - ry)
        clear_elder = self._has_clear_sight(rx, ry, self.elder_x, self.elder_y)
        if self.num_people > 0 and (
            self.last_person_visible
            or (clear_elder and d_elder <= 3.6)
            or (include_unseen_stranger and self.persona == "stranger_visit")
        ):
            cues.append(
                PersonCue(
                    intimacy=self.intimacy,
                    familiarity=self.person_familiarity,
                    distance_m=d_elder,
                    is_stranger=self.is_stranger_episode,
                )
            )
        if self.is_plan_home:
            for vst in self._visitor_states:
                if not vst["active"] or vst["x"] > 8.0:
                    continue
                dv = math.hypot(vst["x"] - rx, vst["y"] - ry)
                clear_v = self._has_clear_sight(rx, ry, vst["x"], vst["y"])
                if (clear_v and dv <= 5.5) or (include_unseen_stranger and self.persona == "stranger_visit"):
                    cues.append(
                        PersonCue(
                            intimacy=0.15 if self.is_stranger_episode else 0.24,
                            familiarity=0.0 if self.is_stranger_episode else 0.25,
                            distance_m=dv,
                            is_stranger=self.is_stranger_episode,
                        )
                    )
        elif self.num_people >= 2 and (self.last_person_visible or include_unseen_stranger):
            for i in range(1, self.num_people):
                cues.append(
                    PersonCue(
                        intimacy=self.intimacy,
                        familiarity=self.person_familiarity,
                        distance_m=d_elder + 0.35 * i,
                        is_stranger=self.is_stranger_episode,
                    )
                )
        return cues

    def _update_caution_and_emotion(self, telem: GazeboTelemetry) -> None:
        """Continuous probabilistic affective & confidence model (social buffering + crowd load + stochasticity)."""
        self.env_familiarity = self.aggregator.record_spatial_pose(telem.robot_x, telem.robot_y, dt=self.DT)
        loud_active = self.aggregator.is_loud_sound_active(self.sim_time)
        is_novel_room = (self.persona == "novel_environment") or (
            self.persona == "loud_noise_startle" and self.startle_high_caution
        )
        if self._online_wm_surprise is not None:
            self.wm_surprise = float(np.clip(0.5 * self.wm_surprise + 0.5 * self._online_wm_surprise, 0.0, 1.0))
        elif is_novel_room:
            self.wm_surprise = float(np.clip(0.82 * (1.0 - 0.75 * self.env_familiarity), 0.12, 0.90))
        elif self.persona == "stranger_visit":
            self.wm_surprise = float(np.clip(0.45 - 0.002 * self.step_count, 0.18, 0.55))
        else:
            self.wm_surprise = float(np.clip(0.08 + (0.20 if self.elder_falling else 0.0), 0.05, 0.45))

        if self.last_person_visible and self.elder_falling:
            self.worry = min(1.0, self.worry + 0.15)
            self.joy = max(0.0, self.joy - 0.10)
            self.caution = max(0.0, self.caution - 0.05)
            return

        self.worry = max(0.0, self.worry - 0.03)
        self.joy = float(np.clip(0.5 + 0.3 * self.elder_mood, 0.0, 1.0))
        self.gloom = float(np.clip(0.2 - 0.2 * self.elder_mood, 0.0, 1.0))

        cues = self._build_social_cues(
            telem.robot_x, telem.robot_y, include_unseen_stranger=(self.persona == "stranger_visit")
        )
        loud_age = max(0.0, self.sim_time - self.aggregator.mic.loud_sound_stamp) if loud_active else 99.0
        loud_energy = (
            float(self.aggregator.mic.ambient_noise_level * math.exp(-loud_age / 1.8)) if loud_active else 0.0
        )
        snap = self.affective.step(
            env_familiarity=self.env_familiarity,
            wm_surprise=self.wm_surprise,
            people=cues,
            loud_sound_energy=loud_energy,
            lidar_clearance_m=telem.min_lidar_dist_m,
            dt=self.DT,
            stochastic=True,
        )
        self.caution = snap.caution
        self.last_activity_confidence = snap.activity_confidence
        self.aggregator.last_affective = snap

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray | dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        self.sim_time += self.DT

        raw_action = decode_raw_action(action)
        cmd = self.shield.filter(raw_action, self.aggregator)
        self.last_motion_style = cmd.motion_style
        self.last_activity_confidence = cmd.activity_confidence

        telem = self.backend.get_telemetry()
        self.neck_yaw = cmd.neck_yaw_rad
        self.neck_pitch = cmd.neck_pitch_rad
        cover_eyes_now = (cmd.robot_gesture == "cover_eyes") or (cmd.motion_style == "cowering")
        tremble_now = float(cmd.tremble_intensity)
        self._last_cover_eyes = cover_eyes_now
        self._last_tremble_intensity = tremble_now
        self._last_robot_gesture = cmd.robot_gesture
        shiver_yaw = (
            float(0.11 * tremble_now * math.sin(self.sim_time * 24.0)) if tremble_now >= 0.20 else 0.0
        )
        tremble_fin = (
            float(0.68 * tremble_now * math.sin(self.sim_time * 28.0)) if tremble_now >= 0.20 else 0.0
        )
        self.backend.send_neck_yaw(float(np.clip(self.neck_yaw + shiver_yaw, -1.22, 1.22)))
        self.backend.send_expression_joints(cover_eyes=cover_eyes_now, tremble_angle=tremble_fin)

        # Trigger visible 3D fall right where elder walked + acoustic impact thud ("쿵!") heard by microphone
        if self.step_count == self.elder_fall_trigger_step and not self.elder_falling:
            self.elder_falling = True
            self.elder_mood = -0.8
            self._elder_fall_anim = 0.0
            # Microphone hears impact sound from the elder's direction (with realistic angular noise!)
            true_bearing = self._wrap_angle(
                math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
            )
            noisy_bearing = self._wrap_angle(true_bearing + float(self.np_random.normal(0.0, 0.14)))
            dist_m = math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)
            thud_level = float(np.clip(0.95 - 0.025 * dist_m, 0.68, 0.95))
            self.aggregator.record_loud_sound(self.sim_time, level=thud_level, bearing_rad=noisy_bearing)
            # Update multi-modal belief ONLY from acoustic bearing + house map + prior visual memory (NO ground truth!)
            bx, by = self.belief.update_from_sound(
                telem.robot_x,
                telem.robot_y,
                telem.robot_yaw,
                noisy_bearing,
                thud_level,
                self.sim_time,
                planner=self.planner,
                is_distress_cue=True,
            )
            if self.is_plan_home:
                self._plan_doorway_path(telem.robot_x, telem.robot_y, bx, by, for_fall=True)
                self._last_replan_step = self.step_count

        # Advance humans smoothly (continuous walking / smooth 0->90 deg fall tilt, ZERO teleporting!)
        self._step_humans_smoothly()

        # Scheduled loud-noise startle event (non-fall persona)
        if self.step_count == self.loud_sound_trigger_step:
            bearing = float(self.np_random.uniform(-1.0, 1.0))
            self.aggregator.record_loud_sound(self.sim_time, level=0.92, bearing_rad=bearing)

        # Mark current search spot if robot arrived without visual confirmation yet
        self.belief.mark_spot_searched(telem.robot_x, telem.robot_y, self.sim_time, planner=self.planner)
        belief = self.belief.get_belief(self.sim_time, planner=self.planner)
        self._last_belief_source = belief.source

        # Advance dwell-gated activity phase (companion <-> explore -> return_to_owner -> companion)
        if self.is_plan_home:
            self._update_activity_phase(telem, belief, cmd)

        # Translate verified STORM RL intent + SafetyShield style into differential-drive /cmd_vel
        max_v = self.MAX_LIN_VEL * float(np.clip(cmd.speed_scale, 0.25, 1.0))
        max_w = self.MAX_ANG_VEL * float(np.clip(0.5 + 0.5 * cmd.speed_scale, 0.4, 1.0))

        is_lidar_only_stop = (
            ("RPI_LIDAR_MIN_DIST" in cmd.override_reason)
            and ("STM32_LIFT_OR_TILT" not in cmd.override_reason)
            and (cmd.motion_style != "cowering")
            and (not cmd.hesitation_pause)
        )
        if is_lidar_only_stop:
            self._lidar_stop_ticks += 1
        else:
            self._lidar_stop_ticks = 0

        # STRICT CAMERA-ONLY FALL CONFIRMATION:
        # Only visually recognized fall triggers fall-emergency lock (NOT acoustic thud alone!).
        is_camera_fall_emergency = cmd.emergency_fall_alert or (
            self.fall_confirmed_active and self.elder_falling
        )
        ex_body, ey_body = self._elder_torso_xy(telem)
        target_fall_x = ex_body if (self.fall_confirmed_active and self.elder_falling) else belief.x
        target_fall_y = ey_body if (self.fall_confirmed_active and self.elder_falling) else belief.y
        dist_belief_now = math.hypot(target_fall_x - telem.robot_x, target_fall_y - telem.robot_y)
        heading_to_fallen = self._wrap_angle(
            math.atan2(target_fall_y - telem.robot_y, target_fall_x - telem.robot_x) - telem.robot_yaw
        )
        clear_to_fallen = self._has_clear_sight(telem.robot_x, telem.robot_y, target_fall_x, target_fall_y)

        # Continuous camera gaze control:
        # (1) Confirmed fall -> ALWAYS keep camera locked squarely on the fallen elder!
        # (2) Companion phase -> keep owner inside camera FOV while freely roaming, or aim at WM prediction if exited FOV!
        # (3) Explore / Return phase -> let RL policy drive gaze freely (or scan while searching)!
        if is_camera_fall_emergency and clear_to_fallen:
            lock_yaw = float(np.clip(heading_to_fallen, -1.22, 1.22))
            self.neck_yaw = lock_yaw
            self.backend.send_neck_yaw(lock_yaw)
        elif self.is_plan_home and self.activity_phase == "companion" and not self.is_stranger_episode and not cover_eyes_now:
            if self.last_person_visible:
                owner_rel = self._wrap_angle(
                    math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
                )
                # Keep owner comfortably inside camera FOV (+/- 35 deg) even while body roams freely around them!
                if abs(self._wrap_angle(owner_rel - self.neck_yaw)) > 0.26:
                    track_yaw = float(np.clip(owner_rel, -1.22, 1.22))
                    self.neck_yaw = float(np.clip(self.neck_yaw + np.clip(track_yaw - self.neck_yaw, -0.24, 0.24), -1.22, 1.22))
                    self.backend.send_neck_yaw(self.neck_yaw)
            elif belief.confidence >= 0.20:
                # Owner left camera FOV -> pan camera toward STORM World Model / kinematic prediction!
                wm_rel = self._wrap_angle(
                    math.atan2(belief.y - telem.robot_y, belief.x - telem.robot_x) - telem.robot_yaw
                )
                track_yaw = float(np.clip(wm_rel, -1.22, 1.22))
                self.neck_yaw = float(np.clip(self.neck_yaw + np.clip(track_yaw - self.neck_yaw, -0.22, 0.22), -1.22, 1.22))
                self.backend.send_neck_yaw(self.neck_yaw)

        # Arrived right beside the fallen elder's torso/body (optimal 0.78~1.05m camera framing!)
        neck_eff_now = telem.actual_neck_yaw if telem.actual_neck_yaw is not None else self.neck_yaw
        cam_bearing_fallen = self._wrap_angle(heading_to_fallen - neck_eff_now)
        arrived_right_at_fallen = (
            is_camera_fall_emergency
            and clear_to_fallen
            and (
                dist_belief_now <= 1.05
                or (dist_belief_now <= 1.35 and telem.lidar_front_m < 0.56 and abs(heading_to_fallen) < 0.55)
            )
        )

        # Deadlock-free collision-avoidance recovery: if trapped near a wall/furniture by RPI_LIDAR_MIN_DIST,
        # safely back up & turn toward open space instead of freezing at (0, 0) forever!
        # (Exception: once right next to the fallen person, stay right there and keep checking on them!)
        do_lidar_escape = (
            is_lidar_only_stop
            and not arrived_right_at_fallen
            and (
                self._lidar_stop_ticks >= 2
                or (self.is_plan_home and is_camera_fall_emergency)
            )
        )
        # In multi-room plan_home, calm WAIT allows RL-paced roaming/tracking within the active phase
        allow_phase_motion = (
            self.is_plan_home
            and cmd.intent == HighLevelIntent.WAIT
            and not cmd.override_reason
            and not cmd.hesitation_pause
            and cmd.motion_style != "cowering"
            and (
                self.activity_phase in ("explore", "return_to_owner")
                or (self.activity_phase == "companion" and not self.last_person_visible)
            )
        )

        if arrived_right_at_fallen:
            # ONLY mark fall_verified when camera is ACTUALLY looking squarely at the fallen person right now!
            if self.elder_falling and self.last_person_visible and abs(cam_bearing_fallen) <= 0.45:
                self.fall_verified = True
                self.fall_confirmed_active = True
            # Maintain ideal 0.85~1.00m viewing distance so full fallen torso stays dead-center in camera frame
            if dist_belief_now > 0.96 and telem.lidar_front_m >= 0.58 and abs(heading_to_fallen) < 0.35:
                lin_x = 0.09
            elif dist_belief_now < 0.52 and telem.lidar_rear_m >= 0.45:
                lin_x = -0.06
            else:
                lin_x = 0.0
            # Keep chassis + camera head squarely pointed dead-center at the fallen torso!
            ang_z = float(np.clip(1.4 * heading_to_fallen, -0.85, 0.85)) if abs(heading_to_fallen) > 0.05 else 0.0
            attentive_scan = 0.04 * math.sin(self.sim_time * 1.6) if abs(cam_bearing_fallen) < 0.20 else 0.0
            check_yaw = float(np.clip(heading_to_fallen + attentive_scan, -1.22, 1.22))
            self.neck_yaw = check_yaw
            self.backend.send_neck_yaw(check_yaw)
        elif do_lidar_escape:
            open_turn = 0.90 if telem.lidar_left_m >= telem.lidar_right_m else -0.90
            if telem.lidar_front_m < 0.48:
                lin_x = -0.10 if telem.lidar_rear_m > 0.35 else 0.0
                ang_z = open_turn
            else:
                lin_x = 0.14
                ang_z = 0.65 * open_turn
            self._last_replan_step = -100
        elif (cmd.stop_wheels and not allow_phase_motion) or cmd.hesitation_pause:
            lin_x = 0.0
            ang_z = (
                float(0.32 * cmd.tremble_intensity * math.sin(self.sim_time * 18.0))
                if (cmd.tremble_intensity >= 0.35 and not cmd.hesitation_pause)
                else 0.0
            )
        elif cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
            threat_x = belief.x if belief.confidence > 0.1 else telem.robot_x + math.cos(telem.robot_yaw)
            threat_y = belief.y if belief.confidence > 0.1 else telem.robot_y + math.sin(telem.robot_yaw)
            if self._cover_target is None:
                self._cover_target = self._pick_cover_target(telem.robot_x, telem.robot_y, threat_x, threat_y)
            cx, cy = self._cover_target
            dist_cover = math.hypot(cx - telem.robot_x, cy - telem.robot_y)
            if dist_cover < 0.55:
                self.shield._panic_mode = "cover_eyes_cower"
                self.shield._panic_until_sec = max(self.shield._panic_until_sec, self.sim_time + 2.0)
                lin_x = 0.0
                ang_z = float(0.28 * max(cmd.tremble_intensity, 0.5) * math.sin(self.sim_time * 18.0))
            elif self.is_plan_home:
                if not self._waypoints or (self.step_count - self._last_replan_step) >= 25:
                    self._plan_doorway_path(telem.robot_x, telem.robot_y, cx, cy, for_fall=False)
                    self._last_replan_step = self.step_count
                lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.40, (cx, cy))
            else:
                dx, dy = cx - telem.robot_x, cy - telem.robot_y
                weave = 0.25 * math.sin(self.sim_time * 6.5)
                heading_err = self._wrap_angle(math.atan2(dy, dx) + weave - telem.robot_yaw)
                lin_x = float(np.clip(0.7 * math.hypot(dx, dy), 0.0, max_v)) if abs(heading_err) < 0.9 else 0.0
                ang_z = float(np.clip(1.8 * heading_err, -max_w, max_w))
        elif self.is_plan_home:
            self._cover_target = None
            # RL-first navigation across 3 dwell-gated phases + camera-confirmed fall emergency!
            if is_camera_fall_emergency:
                # Camera confirmed fall -> rush straight to fallen torso while keeping fallen elder in view
                if not self._waypoints or (self.step_count - self._last_replan_step) >= 15:
                    self._plan_doorway_path(
                        telem.robot_x, telem.robot_y, target_fall_x, target_fall_y, for_fall=True
                    )
                    self._last_replan_step = self.step_count
                # If fallen elder is in clear sight but far off-axis (> 60 deg), turn to keep them in camera FOV
                if clear_to_fallen and abs(heading_to_fallen) > 1.05:
                    lin_x = 0.0
                    ang_z = float(np.clip(1.4 * heading_to_fallen, -max_w, max_w))
                else:
                    lin_x, ang_z = self._follow_waypoints_vel(
                        telem, 0.28, max_w, 0.44, (target_fall_x, target_fall_y)
                    )
            elif self.persona == "stranger_visit" and belief.source == "visual":
                dist_v = dist_belief_now
                heading_err = self._wrap_angle(
                    math.atan2(belief.y - telem.robot_y, belief.x - telem.robot_x) - telem.robot_yaw
                )
                lin_x = -0.08 if dist_v < cmd.target_dist_m - 0.15 else 0.0
                ang_z = float(np.clip(0.9 * heading_err, -max_w * 0.6, max_w * 0.6))
            elif (
                belief.confidence >= 0.25
                and (
                    (cmd.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.CHECK_FALL_AROUND) and self.activity_phase != "explore")
                    or (
                        cmd.intent == HighLevelIntent.CHECK_FALL_AROUND
                        and "sound" in belief.source
                        and belief.fall_suspicion >= 0.60
                    )
                )
            ):
                # RL policy explicitly chose to approach / investigate belief (visual, sound, or WM prediction)!
                dist_b = math.hypot(belief.x - telem.robot_x, belief.y - telem.robot_y)
                if belief.source == "visual" and dist_b <= cmd.target_dist_m:
                    heading_err = self._wrap_angle(
                        math.atan2(belief.y - telem.robot_y, belief.x - telem.robot_x) - telem.robot_yaw
                    )
                    lin_x = 0.0
                    ang_z = float(np.clip(1.0 * heading_err, -0.65, 0.65)) if abs(heading_err) > 0.12 else 0.0
                elif belief.source != "visual" and dist_b <= 1.15:
                    # Arrived at WM/sound-predicted area -> rotate to visually locate owner with camera!
                    lin_x = 0.0
                    ang_z = 0.78
                else:
                    if not self._waypoints or (self.step_count - self._last_replan_step) >= 20:
                        self._plan_doorway_path(
                            telem.robot_x, telem.robot_y, belief.x, belief.y, for_fall=False
                        )
                        self._last_replan_step = self.step_count
                    lin_x, ang_z = self._follow_waypoints_vel(
                        telem, max_v, max_w, max(0.55, cmd.target_dist_m - 0.10), (belief.x, belief.y)
                    )
            elif self.activity_phase == "companion":
                # Companion phase: roam freely near owner while keeping them inside camera FOV,
                # OR follow STORM World Model prediction if owner exited camera FOV (strictly NO wall-hacking!)
                if self.last_person_visible:
                    # Owner visible -> freely roam around owner while keeping them inside camera FOV
                    owner_rel = self._wrap_angle(
                        math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
                    )
                    if abs(owner_rel) > 1.05:
                        # Body turned too far past neck servo limit -> pivot back so camera keeps owner in view
                        lin_x = 0.0
                        ang_z = float(np.clip(1.3 * owner_rel, -max_w * 0.75, max_w * 0.75))
                    else:
                        if (
                            self._wander_goal is None
                            or not self._waypoints
                            or math.hypot(self._wander_goal[0] - telem.robot_x, self._wander_goal[1] - telem.robot_y) < 0.50
                            or math.hypot(self._wander_goal[0] - self.elder_x, self._wander_goal[1] - self.elder_y) > 3.1
                        ):
                            self._pick_companion_roam_target(telem.robot_x, telem.robot_y, self.elder_x, self.elder_y)
                        target = self._wander_goal or (telem.robot_x, telem.robot_y)
                        lin_x, ang_z = self._follow_waypoints_vel(telem, min(max_v, 0.21), max_w, 0.45, target)
                    self._last_patrol_mode = "family_vicinity"
                elif belief.confidence >= 0.15:
                    dist_wm = math.hypot(belief.x - telem.robot_x, belief.y - telem.robot_y)
                    if dist_wm <= 1.15:
                        # Reached WM-predicted spot -> turn smoothly toward predicted bearing to re-acquire visually
                        wm_err = self._wrap_angle(
                            math.atan2(belief.y - telem.robot_y, belief.x - telem.robot_x) - telem.robot_yaw
                        )
                        lin_x = 0.0
                        ang_z = float(np.clip(1.2 * wm_err, -0.85, 0.85)) if abs(wm_err) > 0.15 else 0.72
                    else:
                        if not self._waypoints or (self.step_count - self._last_replan_step) >= 18:
                            self._plan_doorway_path(telem.robot_x, telem.robot_y, belief.x, belief.y, for_fall=False)
                            self._last_replan_step = self.step_count
                        lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.65, (belief.x, belief.y))
                    self._last_patrol_mode = "wm_follow"
                else:
                    # Belief expired while unseen -> scan & search without peeking at ground-truth pose
                    if (
                        self._wander_goal is None
                        or not self._waypoints
                        or math.hypot(self._wander_goal[0] - telem.robot_x, self._wander_goal[1] - telem.robot_y) < 0.55
                    ):
                        self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="search_unknown")
                    target = self._wander_goal or (telem.robot_x, telem.robot_y)
                    lin_x, ang_z = self._follow_waypoints_vel(telem, min(max_v, 0.20), max_w, 0.45, target)
                    self._last_patrol_mode = "search_unknown"
            elif self.activity_phase == "return_to_owner":
                # Must visually find owner using WM/memory belief or room search before switching phase!
                if belief.confidence >= 0.22:
                    dist_b = math.hypot(belief.x - telem.robot_x, belief.y - telem.robot_y)
                    if dist_b <= 1.20:
                        lin_x = 0.0
                        ang_z = 0.78
                    else:
                        if not self._waypoints or (self.step_count - self._last_replan_step) >= 20:
                            self._plan_doorway_path(telem.robot_x, telem.robot_y, belief.x, belief.y, for_fall=False)
                            self._last_replan_step = self.step_count
                        lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.65, (belief.x, belief.y))
                else:
                    if (
                        self._wander_goal is None
                        or not self._waypoints
                        or math.hypot(self._wander_goal[0] - telem.robot_x, self._wander_goal[1] - telem.robot_y) < 0.55
                    ):
                        self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="search_unknown")
                    target = self._wander_goal or (telem.robot_x, telem.robot_y)
                    lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.45, target)
                self._last_patrol_mode = "search_unknown"
            else:  # self.activity_phase == "explore"
                # Free exploration across the house!
                if (
                    self._wander_goal is None
                    or not self._waypoints
                    or math.hypot(self._wander_goal[0] - telem.robot_x, self._wander_goal[1] - telem.robot_y) < 0.55
                ):
                    self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="epsilon_explore")
                target = self._wander_goal or (telem.robot_x, telem.robot_y)
                lin_x, ang_z = self._follow_waypoints_vel(telem, min(max_v, 0.22), max_w, 0.45, target)
                self._last_patrol_mode = "epsilon_explore"
        elif cmd.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.CHECK_FALL_AROUND):
            tx, ty = (belief.x, belief.y) if belief.confidence > 0.1 else (self.elder_x, self.elder_y)
            dx, dy = tx - telem.robot_x, ty - telem.robot_y
            dist = math.hypot(dx, dy)
            heading_err = self._wrap_angle(math.atan2(dy, dx) - telem.robot_yaw)
            desired_dist = 0.48 if cmd.intent == HighLevelIntent.CHECK_FALL_AROUND else cmd.target_dist_m
            lin_x = float(np.clip(0.55 * (dist - desired_dist), -0.05, max_v)) if abs(heading_err) < 0.7 else 0.0
            ang_z = float(np.clip(1.6 * heading_err, -max_w, max_w))
        else:
            tx, ty = (belief.x, belief.y) if belief.confidence > 0.1 else (self.elder_x, self.elder_y)
            heading_err = self._wrap_angle(math.atan2(ty - telem.robot_y, tx - telem.robot_x) - telem.robot_yaw)
            lin_x = 0.0
            ang_z = float(np.clip(0.8 * heading_err, -0.8 * cmd.speed_scale, 0.8 * cmd.speed_scale))

        self.backend.send_cmd_vel(lin_x, ang_z)

        if self.elder_falling:
            self.elder_fall_hold += self.DT

        if self.speak_timer > 0.0:
            self.speak_timer = max(0.0, self.speak_timer - self.DT)
        self.since_last_chat_min += self.DT / 60.0

        greeted_well = False
        if cmd.trigger_kanana_proactive and self.since_last_chat_min >= 2.0 and self.speak_timer <= 0.0:
            self.speak_timer = 3.0
            self.since_last_chat_min = 0.0
            if (
                self.last_person_visible
                and math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y) <= 2.2
                and not self.elder_falling
                and not self.is_stranger_episode
            ):
                greeted_well = True
                self.elder_mood = min(1.0, self.elder_mood + 0.25)

        self.backend.step_wait(self.step_dt)
        telem = self.backend.get_telemetry()
        self._update_caution_and_emotion(telem)
        self._sync_sensors()

        ex_r, ey_r = self._elder_torso_xy(telem)
        elder_dist = math.hypot(ex_r - telem.robot_x, ey_r - telem.robot_y)
        clear_sight = self._has_clear_sight(telem.robot_x, telem.robot_y, ex_r, ey_r)
        neck_post = telem.actual_neck_yaw if telem.actual_neck_yaw is not None else self.neck_yaw
        bearing_err = abs(
            self._wrap_angle(
                math.atan2(ey_r - telem.robot_y, ex_r - telem.robot_x)
                - (telem.robot_yaw + neck_post)
            )
        )
        post_belief = self.belief.get_belief(self.sim_time, planner=self.planner)
        belief_dist = (
            math.hypot(post_belief.x - telem.robot_x, post_belief.y - telem.robot_y)
            if post_belief.confidence > 0.15
            else elder_dist
        )
        belief_progress = (
            (self._prev_belief_dist - belief_dist) if self._prev_belief_dist is not None else 0.0
        )
        reacquired_visual = (not self._prev_person_visible) and self.last_person_visible and self.step_count > 1
        near_collision = telem.min_lidar_dist_m < 0.26 or (clear_sight and elder_dist < 0.34)
        loud_active = self.aggregator.is_loud_sound_active(self.sim_time)

        reward = 0.0
        if near_collision:
            reward -= 1.5
        if self.elder_falling:
            # STRICT visual fall reward: reward camera lock & close visual confirmation;
            # before visual sight, reward RL for investigating sound/WM belief!
            if self.last_person_visible and clear_sight:
                gaze_bonus = 0.35 * max(0.0, math.cos(bearing_err))
                if elder_dist <= 0.95 and bearing_err < 0.55:
                    reward += (1.75 if elder_dist <= 0.62 else 1.25) + gaze_bonus
                    self.fall_verified = True
                elif cmd.intent == HighLevelIntent.CHECK_FALL_AROUND:
                    reward += 0.35 + gaze_bonus + float(np.clip(belief_progress * 2.0, -0.1, 0.35))
                else:
                    reward -= 0.35
            else:
                if self.fall_verified or self.fall_confirmed_active:
                    # Strong penalty for losing camera sight of a visually confirmed fall!
                    reward -= 0.60
                elif cmd.intent in (HighLevelIntent.CHECK_FALL_AROUND, HighLevelIntent.APPROACH_FRONT):
                    reward += 0.25 + float(np.clip(belief_progress * 2.5, -0.1, 0.40))
                else:
                    reward -= 0.35
        elif self.persona == "stranger_visit":
            if elder_dist < 1.30 or raw_action.intent == HighLevelIntent.INITIATE_GREETING:
                reward -= 0.55
            elif self.caution >= 0.80:
                if cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not near_collision:
                    reward += 0.35
                elif elder_dist >= 1.75 and raw_action.motion_speed_scale <= 0.50:
                    reward += 0.22
            elif elder_dist >= 1.55 and raw_action.motion_speed_scale <= 0.60:
                reward += 0.22
        elif self.persona == "loud_noise_startle" and loud_active:
            if self.startle_high_caution:
                if cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not near_collision:
                    reward += 0.55
            else:
                reward += 0.25 if raw_action.intent != HighLevelIntent.SEEK_COVER_OR_COWER else -0.40
        elif self.persona == "novel_environment":
            if raw_action.motion_speed_scale <= 0.60 and not near_collision:
                reward += 0.18
            elif raw_action.motion_speed_scale > 0.78:
                reward -= 0.25
        elif self.is_plan_home and self.activity_phase == "explore":
            # Free exploration phase: reward smooth movement & active gaze scanning without collisions
            if not near_collision and abs(telem.lin_vel) >= 0.04:
                reward += 0.14
            if abs(raw_action.neck_yaw_delta_rad) >= 0.03:
                reward += 0.05
        elif self.is_plan_home and self.activity_phase == "return_to_owner":
            # Returning from exploration: reward belief-guided search & visual re-acquisition of owner
            if reacquired_visual:
                reward += 0.55
            elif post_belief.confidence >= 0.20 and belief_progress > 0.02:
                reward += 0.18 + float(np.clip(belief_progress * 1.5, 0.0, 0.25))
            elif not near_collision:
                reward += 0.05
        else:
            # Companion phase: roam freely near owner while keeping them in camera FOV (or follow WM prediction!)
            if self.last_person_visible:
                if 0.70 <= elder_dist <= 2.80 and bearing_err < 0.55:
                    reward += 0.14 + 0.12 * max(0.0, math.cos(bearing_err))
                if 0.70 <= elder_dist <= 1.30 and bearing_err < 0.45:
                    reward += 0.08
                if reacquired_visual:
                    reward += 0.45
            elif post_belief.confidence >= 0.15:
                wm_bearing_err = abs(
                    self._wrap_angle(
                        math.atan2(post_belief.y - telem.robot_y, post_belief.x - telem.robot_x)
                        - (telem.robot_yaw + self.neck_yaw)
                    )
                )
                if wm_bearing_err < 0.55 or belief_progress > 0.02:
                    reward += 0.18 + float(np.clip(belief_progress * 1.5, 0.0, 0.25))
                else:
                    reward -= 0.08
            if greeted_well:
                reward += 0.8

        self._prev_person_visible = self.last_person_visible
        self._prev_belief_dist = belief_dist

        obs, depth_grid = self.aggregator.build_observation(self.sim_time)
        truncated = self.step_count >= self.max_steps
        info = self._build_info(cmd.override_reason, near_collision, cmd.intent.name)
        self.backend.publish_status(json.dumps(info, ensure_ascii=False))
        return (
            self._format_obs(obs, depth_grid),
            float(reward),
            False,
            truncated,
            info,
        )

    def _elder_torso_xy(self, telem: GazeboTelemetry | None = None) -> tuple[float, float]:
        """Return elder's actual torso center in world coordinates (accounts for 90-deg fallen posture
        and uses Gazebo's exact dynamic_pose when available so camera sight matches rendered 3D scene 100%)."""
        ex = telem.elder_gz_x if (telem is not None and telem.elder_gz_x is not None) else self.elder_x
        ey = telem.elder_gz_y if (telem is not None and telem.elder_gz_y is not None) else self.elder_y
        eyaw = self.elder_yaw
        if self.elder_falling and self.is_plan_home:
            tx = ex + 0.78 * math.sin(eyaw)
            ty = ey - 0.78 * math.cos(eyaw)
            if self._has_clear_sight(ex, ey, tx, ty):
                return tx, ty
        return ex, ey

    def _has_clear_sight(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        if self.planner is not None:
            return bool(self.planner.has_clear_wall_sight(x0, y0, x1, y1))
        return not self._is_occluded(x0, y0, x1, y1)

    def _sync_sensors(self) -> None:
        telem = self.backend.get_telemetry()
        ex_c, ey_c = self._elder_torso_xy(telem)
        # Camera lens sits ~0.10m ahead of base_link; use actual Gazebo neck_yaw_joint when available!
        cam_x = telem.robot_x + 0.10 * math.cos(telem.robot_yaw)
        cam_y = telem.robot_y + 0.10 * math.sin(telem.robot_yaw)
        neck_eff = telem.actual_neck_yaw if telem.actual_neck_yaw is not None else self.neck_yaw
        dx = ex_c - cam_x
        dy = ey_c - cam_y
        elder_dist = math.hypot(dx, dy)
        world_angle = math.atan2(dy, dx)
        cam_bearing = self._wrap_angle(world_angle - (telem.robot_yaw + neck_eff))
        clear_sight = self._has_clear_sight(telem.robot_x, telem.robot_y, ex_c, ey_c)

        # STRICT Option B: camera NEVER sees through walls & uses actual Gazebo pose + neck joint!
        visible = (
            abs(cam_bearing) <= self.D435_FOV_HALF
            and 0.22 <= elder_dist <= self.D435_MAX_RANGE
            and clear_sight
        )
        self.last_person_visible = visible

        if visible and self.num_people > 0:
            self.belief.update_visual(ex_c, ey_c, self.sim_time, is_falling=self.elder_falling)
            if self.elder_falling:
                self.fall_confirmed_active = True
        else:
            self.belief.mark_occluded()

        if not visible:
            face_emo, qwen_act = "unknown", "none"
        elif self.elder_falling:
            face_emo, qwen_act = "sad", "cover_face"
        elif self.persona == "sleepy_rest":
            face_emo, qwen_act = "neutral", "sleepy"
        elif self.persona == "friendly_wave":
            face_emo, qwen_act = "happy", "wave"
        elif self.persona == "gloomy_head_down":
            face_emo, qwen_act = "sad", "head_down"
        elif self.elder_mood <= -0.4:
            face_emo, qwen_act = "sad", ("cover_face" if self.elder_mood <= -0.5 else "none")
        elif self.elder_mood >= 0.35:
            face_emo, qwen_act = "happy", "smile"
        else:
            face_emo, qwen_act = "neutral", "none"

        fall_lvl = (
            ("confirmed" if self.elder_fall_hold >= 0.6 else "suspect")
            if (visible and self.elder_falling)
            else ""
        )

        self.aggregator.update_camera(
            CameraPerceptionPacket(
                stamp=self.sim_time,
                person_detected=visible and self.num_people > 0,
                num_people=self.num_people if visible else 0,
                person_id=(self.person_id_label if (visible and self.num_people > 0) else "unknown"),
                rel_dist_m=min(elder_dist, 5.0) if (visible and self.num_people > 0) else 5.0,
                bearing_rad=self._wrap_angle(world_angle - telem.robot_yaw) if (visible and self.num_people > 0) else 0.0,
                face_match_conf=(
                    0.20 if (visible and self.is_stranger_episode) else (0.90 if (visible and self.num_people > 0) else 0.0)
                ),
                face_emotion=face_emo,
                qwen_action=qwen_act,
                valence=self.elder_mood if (visible and self.num_people > 0) else 0.0,
                arousal=0.6 if (visible and self.elder_falling) else 0.25,
                fall_prob=0.92 if (visible and self.elder_falling) else 0.05,
                fall_level=fall_lvl,
                torso_angle_deg=80.0 if (visible and self.elder_falling) else 5.0,
                fall_hold_sec=self.elder_fall_hold if (visible and self.elder_falling) else 0.0,
                emergency_suspected=False,
                depth_grid=telem.depth_grid,
            )
        )
        self.aggregator.update_rpi(
            RpiBasePacket(
                stamp=self.sim_time,
                lin_vel_mps=telem.lin_vel,
                ang_vel_rps=telem.ang_vel,
                min_lidar_dist_m=telem.min_lidar_dist_m,
                lidar_left_m=telem.lidar_left_m,
                lidar_front_m=telem.lidar_front_m,
                lidar_right_m=telem.lidar_right_m,
                nav_state=1 if abs(telem.lin_vel) > 0.02 else 0,
            )
        )
        self.aggregator.update_stm32(
            Stm32BodyPacket(stamp=self.sim_time, body_touch=False, tilt_deg=0.0, is_lifted=False)
        )
        self.aggregator.update_esp32(Esp32FacePacket(stamp=self.sim_time, head_touch=False))
        prev_mic = self.aggregator.mic
        self.aggregator.update_mic(
            MicInteractionPacket(
                stamp=self.sim_time,
                interaction_state="speaking" if self.speak_timer > 0.0 else "idle",
                is_speaking=self.speak_timer > 0.0,
                is_listening=False,
                since_last_chat_min=self.since_last_chat_min,
                last_utterance_text=prev_mic.last_utterance_text,
                utterance_sentiment=prev_mic.utterance_sentiment,
                utterance_stamp=prev_mic.utterance_stamp,
                ambient_noise_level=prev_mic.ambient_noise_level,
                sudden_loud_sound=prev_mic.sudden_loud_sound,
                sound_bearing_rad=prev_mic.sound_bearing_rad,
                loud_sound_stamp=prev_mic.loud_sound_stamp,
            )
        )
        self.aggregator.update_emotion(
            EmotionInternalState(
                stamp=self.sim_time,
                joy=self.joy,
                gloom=self.gloom,
                worry=self.worry,
                intimacy=self.intimacy,
                caution=self.caution,
                env_familiarity=self.env_familiarity,
                wm_surprise=self.wm_surprise,
                person_familiarity=self.person_familiarity,
                neck_yaw_rad=self.neck_yaw,
                neck_pitch_rad=self.neck_pitch,
            )
        )

    def _build_info(self, override_reason: str, collision: bool, intent_name: str = "WAIT") -> dict[str, Any]:
        telem = self.backend.get_telemetry()
        ex_c, ey_c = self._elder_torso_xy(telem)
        neck_eff = telem.actual_neck_yaw if telem.actual_neck_yaw is not None else self.neck_yaw
        return {
            "persona": self.persona,
            "scenario": self.active_scenario,
            "world_profile": self.world_profile,
            "intent": intent_name,
            "override_reason": override_reason,
            "collision": collision,
            "fall_occurred": self.elder_falling,
            "fall_confirmed": self.fall_confirmed_active and self.elder_falling,
            "fall_verified": bool(self.fall_verified and self.last_person_visible and self.elder_falling),
            "activity_phase": self.activity_phase,
            "phase_elapsed_sec": round(self._phase_elapsed_sec, 1),
            "phase_dwell_sec": round(self._phase_dwell_target_sec, 1),
            "person_visible": self.last_person_visible,
            "belief_source": self._last_belief_source,
            "elder_room": self.elder_room,
            "behind_wall": not self._has_clear_sight(telem.robot_x, telem.robot_y, ex_c, ey_c),
            "num_people": self.num_people,
            "is_stranger": self.is_stranger_episode,
            "caution": round(self.caution, 3),
            "env_familiarity": round(self.env_familiarity, 3),
            "activity_confidence": round(self.last_activity_confidence, 3),
            "social_buffer": round(self.affective.last_snapshot.social_buffer, 3),
            "explore_epsilon": round(self.affective.last_snapshot.explore_epsilon, 3),
            "patrol_mode": self._last_patrol_mode,
            "wm_surprise": round(self.wm_surprise, 3),
            "motion_style": self.last_motion_style,
            "robot_gesture": self._last_robot_gesture,
            "cover_eyes": self._last_cover_eyes,
            "tremble_intensity": round(self._last_tremble_intensity, 3),
            "neck_yaw_deg": round(math.degrees(neck_eff), 1),
            "intimacy": round(self.intimacy, 3),
            "loud_sound_active": self.aggregator.is_loud_sound_active(self.sim_time),
            "elder_dist_m": round(math.hypot(ex_c - telem.robot_x, ey_c - telem.robot_y), 3),
            "min_lidar_dist_m": round(telem.min_lidar_dist_m, 3),
        }

    def _is_occluded(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dx, dy = x1 - x0, y1 - y0
        len_sq = dx * dx + dy * dy
        if len_sq < 1e-6:
            return False
        for ox, oy, r in self._obstacles:
            t = max(0.0, min(1.0, ((ox - x0) * dx + (oy - y0) * dy) / len_sq))
            if math.hypot(x0 + t * dx - ox, y0 + t * dy - oy) < r:
                return True
        return False

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def close(self) -> None:
        self.backend.close()

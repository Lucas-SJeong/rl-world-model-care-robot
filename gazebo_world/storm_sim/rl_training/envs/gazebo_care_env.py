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
from rl_training.common.people_tracker import (
    PerceivedPeopleTracker,
    PerceptionSummary,
    ScenePersonTruth,
)
from rl_training.common.organic_emotions import OrganicEmotionEngine
from rl_training.common.safety_shield import SafetyShield
from rl_training.common.schema import (
    DEPTH_GRID_SIZE,
    MOBI_D435_MIN_DEPTH_M,
    MOBI_D435_Z_M,
    MOBI_LIDAR_PILLAR_SHADOW_BANDS_DEG,
    MOBI_MAX_LIN_ACCEL_MPS2,
    MOBI_MAX_LIN_VEL_MPS,
    NECK_HALF_RANGE_RAD,
    NECK_PITCH_MAX_RAD,
    NECK_PITCH_MIN_RAD,
    NECK_YAW_LIMIT_RAD,
    SHOULDER_PITCH_MAX_RAD,
    SHOULDER_PITCH_MIN_RAD,
    SHOULDER_ROLL_MAX_RAD,
    SHOULDER_ROLL_MIN_RAD,
    STATE_DIM,
    TOTAL_ACTION_DIM,
    CameraPerceptionPacket,
    EmotionInternalState,
    Esp32FacePacket,
    GemmaSemanticPacket,
    HighLevelIntent,
    MicInteractionPacket,
    RpiBasePacket,
    Stm32BodyPacket,
    analyze_command_utterance,
    classify_social_feedback,
    compute_penguin_arm_pose,
    decode_raw_action,
    default_appearance_signature,
    make_lookalike_appearance,
)
from rl_training.common.state_aggregator import StateAggregator

try:  # Guard ROS 2 imports so Windows unit tests run via MockGazeboBackend
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
    from nav_msgs.msg import Odometry, Path as RosPath
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image as RosImage, JointState, LaserScan
    from std_msgs.msg import Float64, String

    HAS_ROS2 = True
except ImportError:  # pragma: no cover - Windows host without rclpy
    HAS_ROS2 = False
    RosImage = None  # type: ignore[assignment]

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
    "face_id_and_flee",
    "social_bonding",
    "lookalike_mismatch",
    "name_call_seek",
    "emotion_showcase",
    "fear_and_owner_rescue",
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
    """Import SdfHousePlanner from lidar_wander workspace if available."""
    ws_pkg = _resolve_lidar_wander_pkg()
    if ws_pkg.exists() and str(ws_pkg) not in sys.path:
        sys.path.insert(0, str(ws_pkg))
    from lidar_wander.sdf_planner import SdfHousePlanner  # type: ignore

    return SdfHousePlanner(str(world_path))


def filter_mobi_lidar_pillars(
    ranges: np.ndarray,
    angles: np.ndarray,
    pillar_max_range_m: float = 0.35,
) -> np.ndarray:
    """Return boolean mask keeping rays outside Mobi's 4 first-tier brass standoff shadows (18.7 deg).

    Mirrors ROS 2 `laser_filters` angular bounds filtering for the 4 M3x45 corner standoffs
    at +/-56.1 deg and +/-138.8 deg from the LDS-02 LiDAR optical center.
    """
    ang_deg = np.degrees(angles)
    in_pillar_wedge = np.zeros(ang_deg.shape, dtype=bool)
    for lo_deg, hi_deg in MOBI_LIDAR_PILLAR_SHADOW_BANDS_DEG:
        in_pillar_wedge |= (ang_deg >= lo_deg) & (ang_deg <= hi_deg)
    # Reject self-occluding standoff returns inside the 4 pillar wedges (close hits < 0.35m)
    return ~(in_pillar_wedge & (ranges < pillar_max_range_m))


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
    d435_low_obstacle_m: float = 5.0
    depth_grid: np.ndarray = field(
        default_factory=lambda: np.ones((1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE), dtype=np.float32)
    )
    actual_neck_yaw: float | None = None
    actual_neck_pitch: float | None = None
    actual_arm_joints: tuple[float, float, float, float] | None = None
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

    def send_neck_pitch(self, pitch_rad: float) -> None:
        """Optional vertical tilt neck servo command ([-35, +30] deg CAD clearance, +up / -down)."""

    def send_arm_joints(
        self, left_pitch: float, left_roll: float, right_pitch: float, right_roll: float
    ) -> None:
        """Optional 4-DOF penguin arm STS3215 joint commands (pitch [-60,+120] deg, roll [-8,+100] deg)."""

    def send_expression_joints(self, cover_eyes: bool, tremble_angle: float) -> None:
        """Backward-compatible helper forwarding expression state to 4-DOF penguin arms."""
        lp, lr, rp, rr = compute_penguin_arm_pose(
            "cover_eyes" if cover_eyes else "none",
            expressiveness=0.5,
            tremble_intensity=min(1.0, abs(tremble_angle)),
            sim_time=0.0,
        )
        self.send_arm_joints(lp, lr, rp, rr)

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
        if RosImage is not None:
            self.node.create_subscription(RosImage, "/camera/depth_image", self._on_depth_image, qos_sensor)

        if self.use_twist_stamped:
            self.pub_cmd = self.node.create_publisher(TwistStamped, "/cmd_vel", 10)
        else:
            self.pub_cmd = self.node.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_neck = self.node.create_publisher(Float64, "/mobi/neck_yaw_cmd", 10)
        self.pub_neck_pitch = self.node.create_publisher(Float64, "/mobi/neck_pitch_cmd", 10)
        self.pub_l_sh_pitch = self.node.create_publisher(Float64, "/mobi/left_shoulder_pitch_cmd", 10)
        self.pub_l_sh_roll = self.node.create_publisher(Float64, "/mobi/left_shoulder_roll_cmd", 10)
        self.pub_r_sh_pitch = self.node.create_publisher(Float64, "/mobi/right_shoulder_pitch_cmd", 10)
        self.pub_r_sh_roll = self.node.create_publisher(Float64, "/mobi/right_shoulder_roll_cmd", 10)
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
        """Read actual Gazebo 6-DOF STS3215 neck & penguin-arm joint angles."""
        jmap = {name: float(pos) for name, pos in zip(msg.name, msg.position)}
        if "neck_yaw_joint" in jmap:
            self._telem.actual_neck_yaw = jmap["neck_yaw_joint"]
        if "neck_pitch_joint" in jmap:
            self._telem.actual_neck_pitch = jmap["neck_pitch_joint"]
        if all(
            k in jmap
            for k in (
                "left_shoulder_pitch_joint",
                "left_shoulder_roll_joint",
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
            )
        ):
            self._telem.actual_arm_joints = (
                jmap["left_shoulder_pitch_joint"],
                jmap["left_shoulder_roll_joint"],
                jmap["right_shoulder_pitch_joint"],
                jmap["right_shoulder_roll_joint"],
            )

    def _on_depth_image(self, msg: Any) -> None:
        """Extract low-obstacle forward distance from RealSense D435 depth (min range 0.28m, floor-masked)."""
        try:
            h, w = int(msg.height), int(msg.width)
            if h < 16 or w < 16 or msg.encoding not in ("32FC1", "16UC1"):
                return
            if msg.encoding == "32FC1":
                depth = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
            else:
                depth = np.frombuffer(msg.data, dtype=np.uint16).reshape((h, w)).astype(np.float32) * 0.001
            # Inspect center-lower band (excluding flat floor plane using current neck_pitch & D435 height 0.436m)
            pitch_now = float(self._telem.actual_neck_pitch or 0.0)
            y0, y1 = int(h * 0.42), int(h * 0.80)
            x0, x1 = int(w * 0.25), int(w * 0.75)
            roi = depth[y0:y1, x0:x1]
            rows = np.linspace(0.42, 0.80, roi.shape[0], dtype=np.float32)[:, None]
            # Vertical ray angle relative to horizon (+up / -down; D435 VFOV ~ 58 deg)
            ray_pitch = pitch_now + (0.5 - rows) * math.radians(58.0)
            z_hit = MOBI_D435_Z_M + roi * np.sin(ray_pitch)
            valid = (
                np.isfinite(roi)
                & (roi >= MOBI_D435_MIN_DEPTH_M)
                & (roi <= 3.5)
                & (z_hit >= 0.04)  # Above floor plane
                & (z_hit <= 0.48)  # Below robot top height (catches low obstacles under 132mm LiDAR!)
            )
            if np.any(valid):
                vals = roi[valid]
                k = min(15, vals.size)
                self._telem.d435_low_obstacle_m = float(np.mean(np.partition(vals, k - 1)[:k]))
            else:
                self._telem.d435_low_obstacle_m = 5.0
        except Exception:
            pass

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
        valid = (
            np.isfinite(ranges)
            & (ranges >= min_valid_r)
            & (ranges <= msg.range_max)
            & filter_mobi_lidar_pillars(ranges, angles)
        )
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

        lidar_front = _sector_min(-0.52, 0.52)
        # Fuse RealSense D435 low-obstacle depth when neck is centered (catches obstacles below 132mm LiDAR plane)
        if abs(float(self._telem.actual_neck_yaw or 0.0)) < 0.35 and self._telem.d435_low_obstacle_m < 3.5:
            lidar_front = min(lidar_front, self._telem.d435_low_obstacle_m)
        self._telem.lidar_front_m = lidar_front
        self._telem.lidar_left_m = _sector_min(0.52, 2.35)
        self._telem.lidar_right_m = _sector_min(-2.35, -0.52)
        self._telem.lidar_rear_m = _robust_min(r_valid[np.abs(a_valid) > 2.35])
        self._telem.min_lidar_dist_m = min(_robust_min(r_valid), lidar_front)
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
            msg.data = float(np.clip(yaw_rad, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
            self.pub_neck.publish(msg)
        except Exception:
            pass

    def send_neck_pitch(self, pitch_rad: float) -> None:
        if not rclpy.ok():
            return
        try:
            msg = Float64()
            msg.data = float(np.clip(pitch_rad, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
            self.pub_neck_pitch.publish(msg)
        except Exception:
            pass

    def send_arm_joints(
        self, left_pitch: float, left_roll: float, right_pitch: float, right_roll: float
    ) -> None:
        if not rclpy.ok():
            return
        try:
            lp_msg = Float64()
            lp_msg.data = float(np.clip(left_pitch, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))
            lr_msg = Float64()
            lr_msg.data = float(np.clip(left_roll, SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD))
            rp_msg = Float64()
            rp_msg.data = float(np.clip(right_pitch, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))
            rr_msg = Float64()
            rr_msg.data = float(np.clip(right_roll, SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD))
            self.pub_l_sh_pitch.publish(lp_msg)
            self.pub_l_sh_roll.publish(lr_msg)
            self.pub_r_sh_pitch.publish(rp_msg)
            self.pub_r_sh_roll.publish(rr_msg)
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
        self.last_neck_pitch = 0.0
        self.last_arm_joints: tuple[float, float, float, float] = (0.0, 0.1, 0.0, 0.1)
        self.pose_history: list[dict[str, Any]] = []
        self.cmd_vel_history: list[tuple[float, float]] = []
        self.expr_history: list[tuple[bool, float]] = []
        self.arm_history: list[tuple[float, float, float, float]] = []
        self.status_history: list[str] = []
        self.forced_min_lidar: float | None = None

    def get_telemetry(self) -> GazeboTelemetry:
        return self._telem

    def send_cmd_vel(self, lin_x: float, ang_z: float) -> None:
        self.last_lin = float(lin_x)
        self.last_ang = float(ang_z)
        self.cmd_vel_history.append((self.last_lin, self.last_ang))

    def send_neck_yaw(self, yaw_rad: float) -> None:
        self.last_neck_yaw = float(np.clip(yaw_rad, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))

    def send_neck_pitch(self, pitch_rad: float) -> None:
        self.last_neck_pitch = float(np.clip(pitch_rad, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))

    def send_arm_joints(
        self, left_pitch: float, left_roll: float, right_pitch: float, right_roll: float
    ) -> None:
        pose = (
            float(np.clip(left_pitch, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)),
            float(np.clip(left_roll, SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)),
            float(np.clip(right_pitch, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD)),
            float(np.clip(right_roll, SHOULDER_ROLL_MIN_RAD, SHOULDER_ROLL_MAX_RAD)),
        )
        self.last_arm_joints = pose
        self.arm_history.append(pose)

    def send_expression_joints(self, cover_eyes: bool, tremble_angle: float) -> None:
        self.expr_history.append((bool(cover_eyes), float(tremble_angle)))
        super().send_expression_joints(cover_eyes, tremble_angle)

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
    MAX_LIN_VEL = MOBI_MAX_LIN_VEL_MPS  # 0.26 m/s TurtleBot3 Waffle Pi XM430-W210
    MAX_ANG_VEL = 1.40
    MAX_LIN_ACCEL = MOBI_MAX_LIN_ACCEL_MPS2  # 0.55 m/s^2 anti-tipping accel/decel cap (454mm / 4.7kg)
    D435_FOV_HALF = math.radians(34.7)  # Intel RealSense D435 RGB HFOV 69.4 deg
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
        self.people_tracker = PerceivedPeopleTracker()
        self._last_perception: PerceptionSummary | None = None
        self._last_patrol_mode = "family_vicinity"
        self.activity_phase = "return_to_owner"  # "companion" | "explore" | "return_to_owner"
        self._phase_elapsed_sec = 0.0
        self._phase_dwell_target_sec = 22.0
        self._companion_lost_sec = 0.0
        self._prev_person_visible = False
        self._prev_belief_dist: float | None = None
        self._prev_threat_dist: float | None = None
        self._elder_standing_up = False
        # Anti-spin, wide-exploration coverage, and dynamic social interaction trackers
        self._visited_cells: set[tuple[int, int]] = set()
        self._recent_positions: list[tuple[float, float]] = []
        self._room_last_visit: dict[str, float] = {}
        self._spin_accum_rad: float = 0.0
        self._inplace_spin_ticks: int = 0
        self._belief_neck_sweep_ticks: int = 0
        self._prev_robot_xy: tuple[float, float] | None = None
        self._prev_robot_yaw: float | None = None
        self._last_social_event: str = "none"
        self._pending_caution_impulse: float = 0.0
        self._prev_lin_cmd: float = 0.0
        self._last_arm_pose: tuple[float, float, float, float] = (0.0, 0.1, 0.0, 0.1)
        # Companion natural gaze: primarily focus on owner (~80%), probabilistically glance around (~20%)
        self._owner_gaze_streak_sec: float = 0.0
        self._away_gaze_sec: float = 0.0
        self._companion_glance_until_sec: float = -10.0
        self._companion_glance_cooldown_until_sec: float = 0.0
        self._companion_glance_yaw: float = 0.0
        self._companion_glance_pitch: float = 0.0
        self._was_glancing_away: bool = False
        self._companion_glance_count: int = 0
        self._last_gaze_behavior: str = "owner_focus"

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
        self._applied_expr_neck_yaw = 0.0
        self._applied_expr_neck_pitch = 0.0
        self._prev_sent_neck_yaw = 0.0
        self._prev_sent_neck_pitch = 0.0
        self._glance_left_count = 0
        self._glance_right_count = 0
        self._explore_scan_sign = 1.0
        self._explore_scan_target_yaw = 0.0
        self._explore_scan_target_pitch = -0.04
        self._explore_scan_hold_until = -10.0
        self._explore_left_count = 0
        self._explore_right_count = 0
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
        self._fall_spotted_rewarded = False
        self._fall_verified_rewarded = False
        self._name_call_spotted_rewarded = False
        self._name_call_found_rewarded = False
        self.last_person_visible = False
        self._last_elder_visible = False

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

        # Smooth non-teleporting human walking state (elder + visitor_1..3, independent multi-room routines)
        self._elder_walk_wps: list[tuple[float, float]] = []
        self._elder_walk_idx = 0
        self._elder_dwell_until: float = 0.0
        self._elder_fall_anim = 0.0  # 0.0 (upright) -> 1.0 (lying flat), smooth 0.5s fall animation
        self._visitor_states: list[dict[str, Any]] = [
            {"name": vname, "x": px, "y": py, "yaw": math.pi, "active": False, "wps": [], "idx": 0, "dwell_until": 0.0, "room": ""}
            for vname, (px, py) in zip(VISITOR_MODELS, self._visitor_park_poses)
        ]
        self._cover_target: tuple[float, float] | None = None
        # Exponential stranger-fear, owner safe-base, situational peek-monitoring & courage-burst state
        self._stranger_unfound_sec: float = 0.0
        self._stranger_alert_active: bool = False
        self._had_stranger_alert_this_ep: bool = False
        self._owner_beside_safe: bool = False
        self._last_owner_seen_sec: float = -999.0
        self._owner_found_under_fear_rewarded: bool = False
        self._last_severe_fear_context: float = 0.0
        self._courage_burst_active: bool = False
        self._courage_burst_until: float = -10.0
        self._next_courage_burst_at: float = -10.0
        self._courage_burst_count: int = 0
        self._extreme_peek_active: bool = False
        self._extreme_peek_until: float = -10.0
        self._next_extreme_peek_at: float = -10.0
        self._extreme_peek_count: int = 0
        self._owner_search_goal: tuple[float, float] | None = None
        self._last_esp32_expression: str = "neutral"
        self._last_emotion_mood: str = "neutral"

        # Multi-room doorway-routing waypoint state (used in plan_home)
        self._waypoints: list[tuple[float, float]] = []
        self._wp_idx = 0
        self._wander_goal: tuple[float, float] | None = None
        self._last_replan_step = -100
        self._last_belief_source = "none"
        self._lidar_stop_ticks = 0
        self.lookalike_of_pid: str = ""
        self.person_appearance_sig: tuple[float, ...] | None = None
        self.name_call_trigger_step: int = -1
        self.identity_mismatch_count: int = 0
        self._pending_expressive_motion: Any = None
        self._last_expressive_regime: str = "calm"
        self._last_expressive_style: int = 0
        self.organic_emotions = OrganicEmotionEngine()
        self._owner_call_stage: str = "none"  # "none" | "seeking" | "interacting"
        self._owner_call_arrived_sec: float = -100.0
        self._owner_call_idle_sec: float = 0.0
        self._owner_call_followup_received: bool = False
        self._owner_call_resumed_explore: bool = False
        self._last_command_stance: str = "none"
        self._showcase_caption: str = ""
        self._showcase_neglect_sec: float = 0.0

    def get_organic_emotion_context(self) -> tuple[np.ndarray, int]:
        """Return (continuous 9D intersecting emotion vector, command_stance_id) for TD-MPC2 expressive actor.

        Strictly gates the floor-huddle `fear` motor anchor (index 7) to EXTREME fear ONLY:
        during non-extreme moderate tension/fear, reroutes fear weight into alert-watchful calm/surprise
        so TD-MPC2 keeps existing upright expressive arm motion and NEVER bows the head down!
        """
        snap = self.organic_emotions.last_snapshot
        vec = snap.emotion_vector.copy()
        if (not snap.extreme_fear) and vec.size >= 9 and float(vec[7]) > 0.12:
            mod_f = float(vec[7])
            # Keep at most subtle 0.10 fear tint; shift remainder into upright alert/calm poise
            excess = mod_f - 0.10
            vec[7] = 0.10
            vec[5] = float(np.clip(vec[5] + 0.35 * excess, 0.0, 1.0))  # alert surprise/vigilance (upright!)
            vec[0] = float(np.clip(vec[0] + 0.65 * excess, 0.0, 1.0))  # calm upright existing arms!
        return vec, int(snap.command_stance_id)

    def receive_utterance(
        self,
        text: str,
        speaker_pid: str | None = None,
        doa_bearing_rad: float | None = None,
    ) -> dict[str, Any]:
        """Process an incoming utterance organically:
          - Name call ('모비야!') -> enter owner_call_seek
          - Verbal abuse -> ambiguous-speaker attribution to LOWER intimacy person if DOA cannot disambiguate,
            respecting owner/family intimacy floors, shifting sulky <-> gloom_sad by speaker intimacy!
          - Praise / warm talk -> organic joy + life satisfaction boost
          - Commands -> organic affirm/refuse stance; >=3 simultaneous demands -> dizzy overload;
            unclear meaning -> head_tilt!
        """
        telem = self.backend.get_telemetry()
        cmd_info = analyze_command_utterance(text)
        _sentiment, social_kind = classify_social_feedback(text)

        perceived_pids = [tr.resolved_person_id for tr in self.people_tracker.tracks.values()]
        if not perceived_pids and self.last_person_visible:
            perceived_pids = [self.aggregator.camera.person_id or "unknown"]

        doa_pid: str | None = None
        if doa_bearing_rad is not None:
            found = self.people_tracker.find_known_person_along_bearing(
                telem.robot_x, telem.robot_y, telem.robot_yaw + float(doa_bearing_rad), max_angle_err_rad=0.40
            )
            if found is not None:
                others_in_cone = [
                    tr.resolved_person_id
                    for tr in self.people_tracker.tracks.values()
                    if tr.resolved_person_id != found[0]
                    and abs(
                        self._wrap_angle(
                            math.atan2(tr.y - telem.robot_y, tr.x - telem.robot_x)
                            - (telem.robot_yaw + float(doa_bearing_rad))
                        )
                    )
                    <= 0.45
                ]
                if not others_in_cone:
                    doa_pid = found[0]

        if speaker_pid is not None:
            target_pid = speaker_pid
        elif social_kind == "verbal_abuse":
            target_pid = self.aggregator.attribute_ambiguous_abuse_target(perceived_pids, doa_matched_pid=doa_pid)
        else:
            target_pid = doa_pid or (perceived_pids[0] if perceived_pids else (self.aggregator.camera.person_id or "unknown"))

        sp_intimacy = (
            0.15
            if target_pid == "unknown"
            else self.aggregator.get_person_memory(target_pid, face_match_conf=1.0)[0]
        )

        if self._owner_call_stage == "interacting":
            self._owner_call_followup_received = True
            self._owner_call_idle_sec = 0.0
            self.speak_timer = max(self.speak_timer, 1.5)

        stance = "none"
        if cmd_info["is_call"] and not cmd_info["is_command"] and social_kind != "verbal_abuse":
            self.trigger_name_call(text=text, bearing_rad=doa_bearing_rad, caller_hint_id=target_pid)
        if social_kind == "verbal_abuse":
            new_int, new_fam, imp = self.aggregator.record_social_interaction(target_pid, "verbal_abuse", dt=self.DT)
            if target_pid == (self.aggregator.camera.person_id or ""):
                self.intimacy, self.person_familiarity = new_int, new_fam
            self._pending_caution_impulse += imp
            self._last_social_event = "verbal_abuse"
            self.organic_emotions.record_verbal_abuse(
                speaker_intimacy=sp_intimacy,
                env_familiarity=self.env_familiarity,
                crowd_size=max(1, len(perceived_pids)),
            )
            self.aggregator.mic.utterance_sentiment = -1.0
            self.aggregator.mic.utterance_stamp = self.sim_time
            self.aggregator.mic.last_utterance_text = text
        elif social_kind == "warm_talk" and not cmd_info["is_command"]:
            new_int, new_fam, imp = self.aggregator.record_social_interaction(target_pid, "warm_talk", dt=self.DT)
            if target_pid != "unknown":
                self.intimacy, self.person_familiarity = new_int, new_fam
            self._pending_caution_impulse += imp
            self._last_social_event = "warm_talk"
            self.organic_emotions.record_praise_or_pet(1.0)
            self.aggregator.mic.utterance_sentiment = 1.0
            self.aggregator.mic.utterance_stamp = self.sim_time
            self.aggregator.mic.last_utterance_text = text
        elif cmd_info["is_command"] or cmd_info["unclear"] or cmd_info["is_unsafe_request"] or cmd_info["condition_count"] >= 3:
            stance = self.organic_emotions.evaluate_command_stance(
                now_sec=self.sim_time,
                speaker_intimacy=sp_intimacy,
                condition_count=int(cmd_info["condition_count"]),
                is_unsafe=bool(cmd_info["is_unsafe_request"]),
                unclear=bool(cmd_info["unclear"]),
                stochastic=True,
            )
            self._last_command_stance = stance
            if stance == "affirm":
                self.organic_emotions.record_small_win(0.6)
            self.aggregator.mic.last_utterance_text = text
            self.aggregator.mic.utterance_stamp = self.sim_time

        self.aggregator.last_organic_emotion = self.organic_emotions.last_snapshot
        return {
            "attributed_pid": target_pid,
            "social_kind": social_kind,
            "command_stance": stance,
            "command_info": cmd_info,
        }

    def set_expressive_motion(self, expr_out: Any) -> None:
        """Accept latest TD-MPC2 Style-Conditioned 6-DOF expressive motion output for next tick."""
        self._pending_expressive_motion = expr_out
        if expr_out is not None:
            self._last_expressive_regime = str(getattr(expr_out, "emotion_regime", "calm"))
            self._last_expressive_style = int(getattr(expr_out, "style_id", 0))

    def trigger_name_call(
        self,
        text: str = "모비야!",
        bearing_rad: float | None = None,
        caller_hint_id: str = "unknown",
    ) -> tuple[float, float]:
        """Trigger a directional name-call ("모비야") with realistic XVF3800 DOA noise & doorway pathing."""
        self._name_call_spotted_rewarded = False
        self._name_call_found_rewarded = False
        telem = self.backend.get_telemetry()
        ex_c, ey_c = self._elder_torso_xy(telem)
        if bearing_rad is None:
            true_b = self._wrap_angle(
                math.atan2(ey_c - telem.robot_y, ex_c - telem.robot_x) - telem.robot_yaw
            )
            bearing_rad = self._wrap_angle(true_b + float(self.np_random.normal(0.0, 0.13)))
        self.aggregator.record_name_call(
            now_sec=self.sim_time,
            bearing_rad=float(bearing_rad),
            text=text,
            caller_hint_id=caller_hint_id,
        )
        known_hint = self.people_tracker.find_known_person_along_bearing(
            telem.robot_x, telem.robot_y, telem.robot_yaw + float(bearing_rad)
        )
        bx, by = self.belief.update_from_name_call(
            telem.robot_x,
            telem.robot_y,
            telem.robot_yaw,
            float(bearing_rad),
            self.sim_time,
            planner=self.planner,
            known_person_hint_xy=known_hint,
        )
        if self.is_plan_home:
            self._plan_doorway_path(telem.robot_x, telem.robot_y, bx, by, for_fall=False)
            self._last_replan_step = self.step_count
        caller_is_trusted = (not self.is_stranger_episode) or (
            caller_hint_id != "unknown"
            and self.aggregator.get_person_memory(caller_hint_id)[0] >= 0.55
        )
        if caller_is_trusted:
            # Cross-modal voice-DOA identity reinforcement on any track aligned with owner's call!
            self.people_tracker.reinforce_owner_by_voice_doa(
                telem.robot_x,
                telem.robot_y,
                telem.robot_yaw + float(bearing_rad),
                caller_pid=("elder_01" if caller_hint_id == "unknown" else caller_hint_id),
                now_sec=self.sim_time,
            )
            self._owner_call_stage = "seeking"
            self._owner_call_idle_sec = 0.0
            self._owner_call_followup_received = False
            self._owner_call_resumed_explore = False
            self.activity_phase = "owner_call_seek"
            self._phase_elapsed_sec = 0.0
            self._elder_walk_wps = []  # Owner pauses & waits for Mobi after calling "모비야!"
            self.aggregator.last_owner_interaction_sec = self.sim_time
            if self.is_stranger_episode or self.caution >= 0.55:
                # Hearing trusted owner's voice during fear provides vocal social buffering!
                self._pending_caution_impulse -= 0.42
                self.organic_emotions.emo[self.organic_emotions.IDX_FEAR] = max(
                    0.0, float(self.organic_emotions.emo[self.organic_emotions.IDX_FEAR]) - 0.36
                )
            self.organic_emotions.record_praise_or_pet(0.55)
        return bx, by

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
        self.people_tracker.update_world_model(
            telem.robot_x,
            telem.robot_y,
            telem.robot_yaw,
            decoded_state_52d,
            self._online_wm_surprise,
            self.sim_time,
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
        """Pick a wide-area distant unvisited / least-recently-visited frontier target across the house."""
        if self.planner is None or not self.planner.free_cells:
            return
        # Recent trajectory centroid so we actively venture away from where we already lingered
        if self._recent_positions:
            cx_rec = float(np.mean([p[0] for p in self._recent_positions]))
            cy_rec = float(np.mean([p[1] for p in self._recent_positions]))
        else:
            cx_rec, cy_rec = rx, ry

        candidates: list[tuple[float, float, float]] = []  # (score_lower_is_better, wx, wy)

        # 1) Score all distinct rooms strongly favoring unvisited / least-recently-visited distant rooms
        for rname, gx_w, gy_w in self.active_rooms:
            d_rob = math.hypot(gx_w - rx, gy_w - ry)
            if d_rob < 2.2:
                continue
            d_rec = math.hypot(gx_w - cx_rec, gy_w - cy_rec)
            visits = self._cell_familiarity_score(gx_w, gy_w)
            last_t = self._room_last_visit.get(rname, -100.0)
            age_bonus = min(3.5, max(0.0, (self.sim_time - last_t) / 10.0))
            unvisited_bonus = 2.4 if visits < 0.05 else 0.0
            dist_bonus = min(2.0, d_rec * 0.35)
            score = visits - unvisited_bonus - age_bonus - dist_bonus + float(self.np_random.uniform(0.0, 0.6))
            candidates.append((score, gx_w, gy_w))

        # 2) Sample wide free cells across the entire map preferring brand-new frontiers (>= 3.0m away)
        n_free = len(self.planner.free_cells)
        for _ in range(48):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            d_rob = math.hypot(wx - rx, wy - ry)
            if d_rob < 2.6:
                continue
            d_rec = math.hypot(wx - cx_rec, wy - cy_rec)
            visits = self._cell_familiarity_score(wx, wy)
            unvisited_bonus = 2.6 if visits < 0.05 else 0.0
            dist_bonus = min(2.2, d_rec * 0.40)
            score = visits - unvisited_bonus - dist_bonus + float(self.np_random.uniform(0.0, 0.7))
            candidates.append((score, wx, wy))

        candidates.sort(key=lambda item: item[0])
        for _sc, tx, ty in candidates[:12]:
            if self._plan_doorway_path(rx, ry, tx, ty, for_fall=False):
                self._wander_goal = (tx, ty)
                self._last_patrol_mode = mode_label
                return

        for _ in range(15):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            wx, wy = self.planner.grid_to_world(gx, gy)
            if math.hypot(wx - rx, wy - ry) >= 1.8 and self._plan_doorway_path(rx, ry, wx, wy, for_fall=False):
                self._wander_goal = (wx, wy)
                self._last_patrol_mode = mode_label
                return

    def _pick_cover_target(self, rx: float, ry: float, threat_x: float, threat_y: float) -> tuple[float, float]:
        """Find a safe retreat/shelter spot strictly in the OPPOSITE direction away from the threat."""
        away_dx = rx - threat_x
        away_dy = ry - threat_y
        away_norm = math.hypot(away_dx, away_dy)
        if away_norm < 1e-4:
            away_dx, away_dy = -1.0, 0.0
        else:
            away_dx /= away_norm
            away_dy /= away_norm

        if self.planner is None or not self.planner.free_cells:
            # Single-room retreat: pick shelter/corner in the opposite hemisphere from threat
            best_s = -1e9
            best_pt = (float(np.clip(rx + 2.2 * away_dx, -2.4, 2.4)), float(np.clip(ry + 2.2 * away_dy, -2.4, 2.4)))
            cands: list[tuple[float, float]] = [best_pt]
            for ox, oy, r in self._obstacles:
                ang = math.atan2(oy - threat_y, ox - threat_x)
                cands.append((float(np.clip(ox + (r + 0.40) * math.cos(ang), -2.4, 2.4)), float(np.clip(oy + (r + 0.40) * math.sin(ang), -2.4, 2.4))))
            for cx, cy in cands:
                dx_c, dy_c = cx - rx, cy - ry
                d_r = max(0.2, math.hypot(dx_c, dy_c))
                away_dot = (dx_c * away_dx + dy_c * away_dy) / d_r
                d_t = math.hypot(cx - threat_x, cy - threat_y)
                sc = 4.0 * away_dot + d_t
                if sc > best_s:
                    best_s = sc
                    best_pt = (cx, cy)
            return best_pt

        curr_d_threat = math.hypot(rx - threat_x, ry - threat_y)
        best_pt: tuple[float, float] | None = None
        best_score = -1e9
        n_free = len(self.planner.free_cells)

        # Gather room centers + sampled free cells + direct opposite-ray points
        cand_pts: list[tuple[float, float]] = [(cx, cy) for _rname, cx, cy in self.active_rooms]
        for deg_off in (0.0, 25.0, -25.0, 50.0, -50.0):
            ang = math.atan2(away_dy, away_dx) + math.radians(deg_off)
            for step_r in (2.2, 3.4, 4.6):
                px, py = rx + step_r * math.cos(ang), ry + step_r * math.sin(ang)
                gx, gy = self.planner.world_to_grid(px, py)
                if 0 <= gx < self.planner.grid_w and 0 <= gy < self.planner.grid_h:
                    if not self.planner.blocked[self.planner.to_idx(gx, gy)]:
                        cand_pts.append(self.planner.grid_to_world(gx, gy))
        for _ in range(32):
            idx = int(self.np_random.integers(0, n_free))
            gx, gy = self.planner.free_cells[idx]
            cand_pts.append(self.planner.grid_to_world(gx, gy))

        for cx, cy in cand_pts:
            dx_c, dy_c = cx - rx, cy - ry
            d_robot = math.hypot(dx_c, dy_c)
            if d_robot < 1.0:
                continue
            d_threat = math.hypot(cx - threat_x, cy - threat_y)
            away_dot = (dx_c * away_dx + dy_c * away_dy) / d_robot
            # Strongly forbid targets toward the threat (must escape away from threat!)
            if d_threat <= curr_d_threat + 0.25 or away_dot < -0.10:
                continue
            wall_shield = 1.6 if not self.planner.has_clear_wall_sight(cx, cy, threat_x, threat_y) else 0.0
            dir_score = 4.5 * away_dot
            score = dir_score + (d_threat - curr_d_threat) + wall_shield - 0.18 * d_robot
            if score > best_score:
                # Verify first A* segment does NOT walk into the threat!
                wps = self.planner.plan_path(rx, ry, cx, cy, for_fall=False, stop_dist=0.45)
                if wps and len(wps) >= 2:
                    w1x, w1y = wps[min(2, len(wps) - 1)]
                    step_dx, step_dy = w1x - rx, w1y - ry
                    step_n = max(0.05, math.hypot(step_dx, step_dy))
                    step_away = (step_dx * away_dx + step_dy * away_dy) / step_n
                    if step_away < -0.25:
                        continue
                    best_score = score
                    best_pt = (cx, cy)

        if best_pt is not None:
            return best_pt
        # Fallback: step directly along opposite vector into nearest free cell
        gx, gy = self.planner.world_to_grid(rx + 2.4 * away_dx, ry + 2.4 * away_dy)
        return self.planner.grid_to_world(gx, gy)

    def _human_spot_clear(
        self,
        x: float,
        y: float,
        exclude_name: str,
        min_human_dist: float = 1.05,
        min_robot_dist: float = 0.65,
    ) -> bool:
        """Return True iff (x, y) is collision-free and safely spaced from other humans & robot."""
        if self.planner is not None:
            gx, gy = self.planner.world_to_grid(x, y)
            if self.planner.blocked[self.planner.to_idx(gx, gy)]:
                return False
        telem_c = self.backend.get_telemetry()
        if math.hypot(x - telem_c.robot_x, y - telem_c.robot_y) < min_robot_dist:
            return False
        if exclude_name != self.elder_model_name:
            if math.hypot(x - self.elder_x, y - self.elder_y) < min_human_dist:
                return False
        for ov in self._visitor_states:
            if ov["active"] and ov["name"] != exclude_name:
                if math.hypot(x - float(ov["x"]), y - float(ov["y"])) < min_human_dist:
                    return False
        return True

    def _assign_elder_walk_goal(self) -> None:
        """Pick a new doorway-routed destination room for the elder across ALL rooms (no center clumping!)."""
        if self.planner is None:
            return
        occupied_rooms = {str(v.get("room", "")) for v in self._visitor_states if v["active"]}
        order = list(range(len(self.active_rooms)))
        self.np_random.shuffle(order)
        # Prefer rooms not currently occupied by visitors and at least 2.4m away for realistic house wandering
        order.sort(key=lambda idx: (1 if self.active_rooms[idx][0] in occupied_rooms else 0))
        for idx in order:
            rname, rx0, ry0 = self.active_rooms[idx]
            gx = rx0 + float(self.np_random.uniform(-0.45, 0.45))
            gy = ry0 + float(self.np_random.uniform(-0.45, 0.45))
            if not self._human_spot_clear(gx, gy, self.elder_model_name, min_human_dist=1.0, min_robot_dist=0.55):
                gx, gy = rx0, ry0
            if math.hypot(gx - self.elder_x, gy - self.elder_y) < 2.2:
                continue
            wps = self.planner.plan_path(self.elder_x, self.elder_y, gx, gy, for_fall=False)
            if len(wps) >= 2:
                self._elder_walk_wps = wps
                self._elder_walk_idx = 1
                self.elder_room = rname
                return

    def _assign_visitor_walk_goal(self, vst: dict[str, Any]) -> None:
        """Assign an independent multi-room destination for one visitor (spread across house, never clumped!)."""
        if self.planner is None:
            return
        taken_rooms = {self.elder_room} | {
            str(ov.get("room", "")) for ov in self._visitor_states if ov["active"] and ov["name"] != vst["name"]
        }
        order = list(range(len(self.active_rooms)))
        self.np_random.shuffle(order)
        order.sort(key=lambda idx: (1 if self.active_rooms[idx][0] in taken_rooms else 0))
        for idx in order:
            rname, rx0, ry0 = self.active_rooms[idx]
            gx = rx0 + float(self.np_random.uniform(-0.50, 0.50))
            gy = ry0 + float(self.np_random.uniform(-0.50, 0.50))
            if not self._human_spot_clear(gx, gy, str(vst["name"]), min_human_dist=1.10, min_robot_dist=0.65):
                gx, gy = rx0, ry0
            if math.hypot(gx - float(vst["x"]), gy - float(vst["y"])) < 2.0:
                continue
            wps = self.planner.plan_path(float(vst["x"]), float(vst["y"]), gx, gy, for_fall=False)
            if len(wps) >= 2:
                vst["wps"], vst["idx"] = wps, 1
                vst["room"] = rname
                return

    def _step_humans_smoothly(self) -> None:
        """Advance elder & active visitors smoothly along independent multi-room A* paths with strict Z=0 floor pinning."""
        # 1) Elder locomotion, smooth stand-up, or smooth fall-tilt animation (zero teleportation, zero sky-floating!)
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
            elif self.step_count % 3 == 0:
                # Frequently re-pin fallen pose so Gazebo 3D model stays 100% locked to the floor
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
        elif self.active_scenario in ("emotion_showcase", "fear_and_owner_rescue") or self.activity_phase in (
            "owner_call_seek",
            "owner_call_interact",
        ):
            # Keep owner facing Mobi when conversing, calling Mobi's name, or running composite showcase!
            telem_s = self.backend.get_telemetry()
            self.elder_yaw = math.atan2(telem_s.robot_y - self.elder_y, telem_s.robot_x - self.elder_x)
            if self.step_count % 2 == 0:
                self.backend.set_entity_pose(
                    self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
                )
        else:
            walk_speed = 0.48 if self.active_scenario == "moving_owner_wm" else 0.38  # Natural indoor walking speed
            step_dist = walk_speed * self.DT
            if self.is_plan_home and self.planner is not None:
                moved_elder = False
                if not self._elder_walk_wps or self._elder_walk_idx >= len(self._elder_walk_wps):
                    if self.sim_time >= self._elder_dwell_until:
                        self._assign_elder_walk_goal()
                if self._elder_walk_wps and self._elder_walk_idx < len(self._elder_walk_wps):
                    tx, ty = self._elder_walk_wps[self._elder_walk_idx]
                    dx, dy = tx - self.elder_x, ty - self.elder_y
                    d = math.hypot(dx, dy)
                    if d < 0.25:
                        self._elder_walk_idx += 1
                        if self._elder_walk_idx >= len(self._elder_walk_wps):
                            # Natural pause in arrived room (2.5-5.5s) before walking to another room
                            self._elder_dwell_until = self.sim_time + float(self.np_random.uniform(2.5, 5.5))
                    else:
                        mv = min(step_dist, d)
                        nx = self.elder_x + mv * (dx / d)
                        ny = self.elder_y + mv * (dy / d)
                        if self._human_spot_clear(nx, ny, self.elder_model_name, min_human_dist=0.80, min_robot_dist=0.52):
                            self.elder_x, self.elder_y = nx, ny
                            self.elder_yaw = math.atan2(dy, dx)
                            self.backend.set_entity_pose(
                                self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
                            )
                            moved_elder = True
                        elif self.step_count % 12 == 0:
                            # Politely pick another clear destination if path temporarily occupied
                            self._assign_elder_walk_goal()
                if (not moved_elder) and self.step_count % 2 == 0:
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

        # 2) Independent multi-room visitor walking in plan_home (NEVER clumping in center, NEVER floating in Z!)
        if self.is_plan_home and self.planner is not None:
            v_step = 0.40 * self.DT
            for vst in self._visitor_states:
                if not vst["active"]:
                    # Allow departing visitors to finish walking smoothly out to entrance
                    if vst["wps"] and vst["idx"] < len(vst["wps"]):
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
                            self.backend.set_entity_pose(vst["name"], vst["x"], vst["y"], 0.0, 0.0, 0.0, vst["yaw"])
                    continue

                moved_v = False
                if not vst["wps"] or vst["idx"] >= len(vst["wps"]):
                    if self.sim_time >= float(vst.get("dwell_until", 0.0)) and self.active_scenario != "fear_and_owner_rescue":
                        self._assign_visitor_walk_goal(vst)
                if vst["wps"] and vst["idx"] < len(vst["wps"]):
                    tx, ty = vst["wps"][vst["idx"]]
                    dx, dy = tx - vst["x"], ty - vst["y"]
                    d = math.hypot(dx, dy)
                    if d < 0.25:
                        vst["idx"] += 1
                        if vst["idx"] >= len(vst["wps"]):
                            vst["dwell_until"] = self.sim_time + float(self.np_random.uniform(2.2, 5.2))
                    else:
                        mv = min(v_step, d)
                        nx = float(vst["x"]) + mv * (dx / d)
                        ny = float(vst["y"]) + mv * (dy / d)
                        if self._human_spot_clear(nx, ny, str(vst["name"]), min_human_dist=0.85, min_robot_dist=0.55):
                            vst["x"], vst["y"] = nx, ny
                            vst["yaw"] = math.atan2(dy, dx)
                            self.backend.set_entity_pose(vst["name"], vst["x"], vst["y"], 0.0, 0.0, 0.0, vst["yaw"])
                            moved_v = True
                        elif self.step_count % 14 == 0:
                            self._assign_visitor_walk_goal(vst)
                if (not moved_v) and self.step_count % 2 == 0:
                    # Strictly re-pin stationary visitors to Z=0.0 so DART never floats them!
                    self.backend.set_entity_pose(vst["name"], vst["x"], vst["y"], 0.0, 0.0, 0.0, vst["yaw"])

    def _place_3d_visitors(self, base_x: float, base_y: float, base_yaw: float, walk_in: bool = False) -> None:
        """Configure (num_people - 1) additional 3D visitor mannequins distributed across rooms (ZERO clumping!)."""
        if not self.is_plan_home:
            return
        # Non-overlapping personal-space offsets ONLY for explicit stranger-crowd scenarios;
        # ordinary multi-room episodes scatter visitors across COMPLETELY DISTINCT rooms!
        crowd_offsets = ((0.88, 0.48), (-0.88, 0.48), (0.0, 0.98))
        entrance_spots = (
            ((-4.60, -4.10), (-3.80, -4.10), (-4.20, -3.60))
            if self.is_unseen_studio
            else ((0.65, -6.20), (1.35, -6.20), (1.00, -5.50))
        )
        park_x_thresh = 7.2 if self.is_unseen_studio else 8.0
        active_extra = max(0, min(len(VISITOR_MODELS), self.num_people - 1))
        keep_grouped = (
            self.active_scenario in ("stranger_crowd", "face_id_and_flee")
            or (self.persona == "stranger_visit" and self.person_id_label == "unknown")
        )

        used_rooms = {self.elder_room}
        room_candidates = [r for r in self.active_rooms if r[0] != self.elder_room]
        if (not keep_grouped) and active_extra > 0:
            self.np_random.shuffle(room_candidates)

        for i, vst in enumerate(self._visitor_states):
            if i < active_extra:
                chosen_room = ""
                if keep_grouped:
                    tx = base_x + crowd_offsets[i][0]
                    ty = base_y + crowd_offsets[i][1]
                    if self.planner is not None:
                        gx, gy = self.planner.world_to_grid(tx, ty)
                        if self.planner.blocked[self.planner.to_idx(gx, gy)] or not self.planner.has_clear_wall_sight(
                            base_x, base_y, tx, ty
                        ):
                            tx = base_x + crowd_offsets[i][0] * 0.60
                            ty = base_y + crowd_offsets[i][1] * 0.60
                else:
                    # Distribute each active visitor into a DIFFERENT room across the house!
                    tx, ty = base_x + crowd_offsets[i][0], base_y + crowd_offsets[i][1]
                    for rname, rx0, ry0 in room_candidates:
                        if rname in used_rooms:
                            continue
                        if math.hypot(rx0 - base_x, ry0 - base_y) < 1.6:
                            continue
                        tx, ty = rx0, ry0
                        chosen_room = rname
                        used_rooms.add(rname)
                        break

                vst["room"] = chosen_room
                vst["dwell_until"] = self.sim_time + (2.0 + 0.75 * i)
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
                vst["room"] = ""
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
        elif abs(heading_err) > 0.72:
            # Smooth arcing turn when open ahead instead of repetitive stationary spinning
            lin_x = 0.045 if (telem.lidar_front_m > 0.80 and abs(heading_err) < 1.25) else 0.0
            ang_z = float(np.clip(1.35 * heading_err, -max_w * 0.85, max_w * 0.85))
        else:
            speed_scale = max(0.28, math.cos(heading_err))
            slow = float(np.clip(dist_final - desired_stop + 0.40, 0.22, 1.0))
            lin_x = float(np.clip(max_v * speed_scale * slow, 0.0, max_v))
            repel = 0.0
            if telem.lidar_left_m < 0.50:
                repel -= 0.52
            if telem.lidar_right_m < 0.50:
                repel += 0.52
            ang_z = float(np.clip(1.45 * heading_err + repel, -max_w, max_w))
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
        self._applied_expr_neck_yaw = 0.0
        self._applied_expr_neck_pitch = 0.0
        self._prev_sent_neck_yaw = 0.0
        self._prev_sent_neck_pitch = 0.0
        self._glance_left_count = 0
        self._glance_right_count = 0
        self._explore_scan_sign = 1.0 if float(self.np_random.random()) < 0.5 else -1.0
        self._explore_scan_target_yaw = 0.0
        self._explore_scan_target_pitch = -0.04
        self._explore_scan_hold_until = -10.0
        self._explore_left_count = 0
        self._explore_right_count = 0
        self._prev_lin_cmd = 0.0
        self._prev_sent_neck_yaw = 0.0
        self._prev_sent_neck_pitch = 0.0
        self._last_arm_pose = (0.0, 0.1, 0.0, 0.1)
        self._owner_gaze_streak_sec = 0.0
        self._away_gaze_sec = 0.0
        self._companion_glance_until_sec = -10.0
        self._companion_glance_cooldown_until_sec = 0.0
        self._companion_glance_yaw = 0.0
        self._companion_glance_pitch = 0.0
        self._was_glancing_away = False
        self._companion_glance_count = 0
        self._last_gaze_behavior = "owner_focus"
        self._waypoints = []
        self._wp_idx = 0
        self._wander_goal = None
        self._last_replan_step = -100
        self._last_belief_source = "none"
        self._lidar_stop_ticks = 0
        self._online_wm_surprise = None
        self._elder_walk_wps = []
        self._elder_walk_idx = 0
        self._elder_dwell_until = 0.0
        was_fallen = self.elder_falling or self._elder_fall_anim > 0.0
        self._cover_target = None
        self._stranger_unfound_sec = 0.0
        self._stranger_alert_active = False
        self._had_stranger_alert_this_ep = False
        self._owner_beside_safe = False
        self._last_owner_seen_sec = -999.0
        self._owner_found_under_fear_rewarded = False
        self._last_severe_fear_context = 0.0
        self._courage_burst_active = False
        self._courage_burst_until = -10.0
        self._next_courage_burst_at = -10.0
        self._courage_burst_count = 0
        self._extreme_peek_active = False
        self._extreme_peek_until = -10.0
        self._next_extreme_peek_at = -10.0
        self._extreme_peek_count = 0
        self._owner_search_goal = None
        self._last_esp32_expression = "neutral"
        self._last_emotion_mood = "neutral"
        self._lidar_stop_ticks = 0
        self._prev_person_visible = False
        self._prev_belief_dist = None
        self._prev_threat_dist = None
        self._visited_cells = set()
        self._recent_positions = []
        self._room_last_visit = {}
        self._spin_accum_rad = 0.0
        self._inplace_spin_ticks = 0
        self._belief_neck_sweep_ticks = 0
        self._prev_robot_xy = None
        self._prev_robot_yaw = None
        self._last_social_event = "none"
        self._pending_caution_impulse = 0.0
        self.shield.reset(seed=int(self.np_random.integers(0, 2**31 - 1)))
        self.belief.reset()
        self.people_tracker.reset()
        self._last_perception = None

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
        elif scenario == "face_id_and_flee":
            eff_opts.setdefault("persona", "stranger_visit")
            eff_opts.setdefault("is_stranger", True)
            eff_opts.setdefault("num_people", 2)
        elif scenario == "social_bonding":
            eff_opts.setdefault("persona", "stranger_visit")
            eff_opts.setdefault("is_stranger", False)
            eff_opts.setdefault("num_people", 1)
        elif scenario == "lookalike_mismatch":
            eff_opts.setdefault("persona", "stranger_visit")
            eff_opts.setdefault("is_stranger", True)
            eff_opts.setdefault("num_people", 1)
            eff_opts.setdefault("lookalike_of", "elder_01")
        elif scenario == "name_call_seek":
            eff_opts.setdefault("persona", "normal_chat")
            eff_opts.setdefault("name_call", True)
            eff_opts.setdefault("name_call_step", 6)
        elif scenario == "emotion_showcase":
            eff_opts.setdefault("persona", "normal_chat")
            eff_opts.setdefault("name_call", False)
        elif scenario == "fear_and_owner_rescue":
            eff_opts.setdefault("persona", "fall_emergency")
            eff_opts.setdefault("is_stranger", True)
            eff_opts.setdefault("num_people", 3)
            eff_opts.setdefault("name_call", False)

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
                bool(req_st) if req_st is not None else bool(self.np_random.random() < 0.85)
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
        elif scenario == "fear_and_owner_rescue":
            # Composite 4-stage demo: (1) stranger fear + cover_eyes -> (2) owner calls "모비야!" ->
            # (3) owner falls while strangers remain nearby -> (4) recovery & warm praise!
            self.is_stranger_episode = True
            self.person_id_label = "elder_01"
            self.num_people = 3
            self.elder_mood = 0.45
        else:
            self.elder_mood = float(self.np_random.uniform(-0.4, 0.6))
            req_n_other = eff_opts.get("num_people")
            if req_n_other is not None:
                self.num_people = int(np.clip(int(req_n_other), 1, 4))
                self.person_id_label = "elder_01"
            # In automatic multi-room episodes (not explicit 1-person unit-test personas), roam 1~2 independent
            # visitors in OTHER rooms while keeping elder_01 as trusted owner (is_stranger_episode stays False)!
            elif (
                self.is_plan_home
                and scenario == "auto"
                and (req_persona is None or self.continuous_sim)
                and self.persona in ("fall_emergency", "normal_chat")
                and float(self.np_random.random()) < 0.45
            ):
                self.num_people = int(self.np_random.choice([2, 3]))
                self.person_id_label = "elder_01"

        # Continuous non-teleporting mode (live Gazebo): NEVER teleport robot or elder — even on Episode 1!
        # Start directly from wherever TurtleBot3 Waffle and elderly_person spawned in the world.
        non_scenario_opts = {k: v for k, v in opts.items() if k != "scenario"}
        use_continuous = self.continuous_sim and (not non_scenario_opts) and self.is_plan_home
        first_live_start = use_continuous and (not self._has_initialized_world)

        if use_continuous:
            telem_now = self.backend.get_telemetry()
            rx, ry, ryaw = telem_now.robot_x, telem_now.robot_y, telem_now.robot_yaw
            if first_live_start:
                # Match world SDF spawn pose directly (for family/WM/stranger/showcase scenarios, place human in starting room)
                if scenario == "emotion_showcase":
                    if self.is_unseen_studio:
                        self.elder_x, self.elder_y, self.elder_yaw = -2.40, -2.90, math.pi
                        self.elder_room = "lounge"
                    else:
                        self.elder_x, self.elder_y, self.elder_yaw = 0.90, -2.45, -1.57
                        self.elder_room = "living"
                    self.backend.set_entity_pose(self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw)
                elif self.is_unseen_studio:
                    if scenario in ("novel_with_family", "moving_owner_wm", "stranger_crowd", "face_id_and_flee", "social_bonding"):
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
                elif scenario == "fear_and_owner_rescue":
                    if self.is_unseen_studio:
                        rx, ry, ryaw = -4.00, -2.80, 0.0
                        self.elder_room = "lounge"
                        self.elder_x, self.elder_y, self.elder_yaw = -3.40, -0.35, -1.57
                    else:
                        rx, ry, ryaw = 0.30, -1.80, -1.5708
                        self.elder_room = "hall"
                        self.elder_x, self.elder_y, self.elder_yaw = 0.30, 1.15, -1.5708
                elif scenario in ("novel_with_family", "moving_owner_wm", "emotion_showcase"):
                    # Start with owner in clear sight so social buffering / WM-tracking / emotion showcase triggers immediately!
                    if self.is_unseen_studio:
                        rx, ry, ryaw = -4.20, -3.00, (0.05 if scenario == "emotion_showcase" else 0.25)
                        self.elder_room = "lounge"
                        self.elder_x, self.elder_y = (-2.40, -2.90) if scenario == "emotion_showcase" else (-2.35, -2.45)
                        self.elder_yaw = math.pi if scenario == "emotion_showcase" else 0.70
                    else:
                        rx, ry, ryaw = 0.90, -4.15, 1.57
                        self.elder_room = "living" if scenario == "emotion_showcase" else "hall"
                        self.elder_x, self.elder_y = (0.90, -2.45) if scenario == "emotion_showcase" else (0.30, 1.20)
                        self.elder_yaw = -1.57 if scenario == "emotion_showcase" else 0.0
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
        if scenario == "fear_and_owner_rescue" and self.is_plan_home:
            # Place 2 strangers in clear view in front of Mobi for Stage 1 fear while owner is nearby to call!
            self._elder_walk_wps = []
            if use_continuous:
                # Place strangers ~1.7m ahead along robot heading and owner ~2.4m to side/rear (collision-free)
                str_poses = [
                    (rx + 1.65 * math.cos(ryaw), ry + 1.65 * math.sin(ryaw), self._wrap_angle(ryaw + math.pi)),
                    (rx + 1.85 * math.cos(ryaw + 0.32), ry + 1.85 * math.sin(ryaw + 0.32), self._wrap_angle(ryaw + math.pi)),
                ]
                self.elder_x, self.elder_y = (
                    (-3.40, -0.35) if self.is_unseen_studio else (0.30, 1.15)
                )
                self.elder_yaw = -1.5708
                self.backend.set_entity_pose(self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw)
            elif self.is_unseen_studio:
                str_poses = [(-2.25, -2.80, math.pi), (-2.10, -2.10, math.pi)]
            else:
                str_poses = [(0.30, -3.45, 1.5708), (0.95, -3.55, 1.5708)]
            for idx_s, vst in enumerate(self._visitor_states):
                if idx_s < len(str_poses):
                    sx, sy, syaw = str_poses[idx_s]
                    vst["active"] = True
                    vst["x"], vst["y"], vst["yaw"] = sx, sy, syaw
                    vst["wps"], vst["idx"] = [], 0
                    self.backend.set_entity_pose(vst["name"], sx, sy, 0.0, 0.0, 0.0, syaw)
                else:
                    vst["active"] = False
            self.elder_fall_trigger_step = 150
            self._showcase_caption = "[1/4 외부인 대면→주인탐색→극단공포] 처음엔 기존 팔 모션+주인탐색 → 못찾으면 지수적 공포(바닥+떨림+용기)"
        elif self.persona == "fall_emergency":
            hi = max(16, min(40, self.max_steps // 3))
            self.elder_fall_trigger_step = int(self.np_random.integers(12, max(13, hi)))
        else:
            self.elder_fall_trigger_step = -1

        if self.persona == "loud_noise_startle":
            self.loud_sound_trigger_step = int(self.np_random.integers(10, max(12, min(40, self.max_steps - 15))))
        else:
            self.loud_sound_trigger_step = -1

        self.lookalike_of_pid = str(eff_opts.get("lookalike_of", "") or "")
        if self.lookalike_of_pid:
            ref_sig = default_appearance_signature(self.lookalike_of_pid)
            self.person_appearance_sig = make_lookalike_appearance(
                ref_sig, seed=int(self.np_random.integers(1, 9999))
            )
            # Face away from robot initially so Mobi recognizes lookalike appearance BEFORE seeing the face!
            self.elder_yaw = math.atan2(self.elder_y - ry, self.elder_x - rx)
            self.backend.set_entity_pose(
                self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
            )
        else:
            self.person_appearance_sig = default_appearance_signature(
                self.person_id_label if not self.is_stranger_episode else "stranger_a"
            )
        if eff_opts.get("name_call") is True:
            self.name_call_trigger_step = int(eff_opts.get("name_call_step", 6))
        else:
            self.name_call_trigger_step = -1
        self.identity_mismatch_count = 0
        self._pending_expressive_motion = None
        self._last_expressive_regime = "calm"
        self._last_expressive_style = 0
        is_wary_init = is_novel_room or self.is_stranger_episode or (self.persona == "stranger_visit")
        self.organic_emotions.reset(
            init_happiness=0.20 if is_wary_init else 0.58,
            init_joy=0.22 if is_wary_init else 0.42,
            init_fear=0.45 if (is_novel_room or self.is_stranger_episode) else (0.30 if self.persona == "stranger_visit" else 0.05),
            seed=int(self.np_random.integers(0, 2**31 - 1)),
        )
        self._owner_call_stage = "none"
        self._owner_call_arrived_sec = -100.0
        self._owner_call_idle_sec = 0.0
        self._owner_call_followup_received = False
        self._owner_call_resumed_explore = False
        self._last_command_stance = "none"
        self._showcase_caption = (
            "주인 옆 안정 상태 — 행복/평온"
            if scenario == "emotion_showcase"
            else (
                "[1/4 외부인 대면→주인탐색→극단공포] 처음엔 기존 팔 모션+주인탐색 → 못찾으면 지수적 공포(바닥+떨림+용기)"
                if scenario == "fear_and_owner_rescue"
                else ""
            )
        )
        self._showcase_neglect_sec = 0.0

        self.elder_fall_hold = 0.0
        self.fall_verified = False
        self.fall_confirmed_active = False
        self._fall_spotted_rewarded = False
        self._fall_verified_rewarded = False
        self._name_call_spotted_rewarded = False
        self._name_call_found_rewarded = False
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

        # Persist spatial & per-person relationship memory across continuous episodes!
        self.aggregator.reset(now_sec=0.0, clear_memory=(not use_continuous or first_live_start))
        # Mobi lives with its household owner ("elder_01") -> pre-register owner's appearance signature
        # so camera Re-ID recognizes the owner reliably from any angle (even mixed with strangers)!
        owner_sig = default_appearance_signature("elder_01")
        self.people_tracker.register_appearance("elder_01", owner_sig)
        self.aggregator.register_person_appearance("elder_01", owner_sig)
        if self.lookalike_of_pid:
            ref_sig = default_appearance_signature(self.lookalike_of_pid)
            self.people_tracker.register_appearance(self.lookalike_of_pid, ref_sig)
            self.aggregator.register_person_appearance(self.lookalike_of_pid, ref_sig)
        if "elder_01" not in self.aggregator.person_memory:
            self.aggregator.person_memory["elder_01"] = {
                "role": "owner",
                "intimacy": 0.78,
                "familiarity": 0.88,
                "trust": 0.85,
                "interaction_sec": 30.0,
                "warm_events": 4.0,
                "negative_events": 0.0,
            }
        if "family_01" not in self.aggregator.person_memory:
            self.aggregator.person_memory["family_01"] = {
                "role": "family",
                "intimacy": 0.65,
                "familiarity": 0.78,
                "trust": 0.75,
                "interaction_sec": 15.0,
                "warm_events": 2.0,
                "negative_events": 0.0,
            }
        if "visitor_01" not in self.aggregator.person_memory:
            self.aggregator.person_memory["visitor_01"] = {
                "role": "visitor",
                "intimacy": 0.24,
                "familiarity": 0.25,
                "trust": 0.30,
                "interaction_sec": 0.0,
                "warm_events": 0.0,
                "negative_events": 0.0,
            }
        if not use_continuous or first_live_start:
            if not is_novel_room and not self.is_plan_home:
                self.aggregator.seed_familiar_room(half_extent=3.0, visit_sec=10.0)
            else:
                self.aggregator.record_spatial_pose(rx, ry, dt=0.8 if not is_novel_room else 0.1)
        else:
            self.aggregator.record_spatial_pose(rx, ry, dt=0.1)

        # Strictly vision-based initial perception BEFORE affective init (NO oracle peeking at unseen people!)
        self.backend.step_wait(min(self.step_dt, 0.05))
        self.backend.send_neck_pitch(0.0)
        self._sync_sensors()
        init_cues = self._build_social_cues(rx, ry)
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
        self.aggregator.last_affective = snap0
        self.aggregator.emotion.caution = self.caution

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

        self._prev_robot_xy = (rx, ry)
        self._prev_robot_yaw = ryaw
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
        if self.is_stranger_episode and self.activity_phase not in ("owner_call_seek", "owner_call_interact"):
            return

        owner_seen = bool(self._last_elder_visible or (self.last_person_visible and not self.is_stranger_episode))
        owner_dist = math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)

        if self.activity_phase == "owner_call_seek":
            if owner_seen and owner_dist <= 1.60:
                self.activity_phase = "owner_call_interact"
                self._owner_call_stage = "interacting"
                self._owner_call_arrived_sec = self.sim_time
                self._owner_call_idle_sec = 0.0
                self._phase_elapsed_sec = 0.0
                self._wander_goal = None
                self.aggregator.last_owner_interaction_sec = self.sim_time
                self.organic_emotions.record_small_win(0.85)
                self._last_patrol_mode = "owner_call_interact"
            elif self._phase_elapsed_sec >= 24.0:
                self._owner_call_stage = "none"
                self.aggregator.clear_name_call()
                self.belief.clear_name_call()
                self.activity_phase = "explore"
                self._owner_call_resumed_explore = True
                self._phase_elapsed_sec = 0.0
                self._phase_dwell_target_sec = float(self.np_random.uniform(15.0, 26.0))
                self._wander_goal = None
                self._last_patrol_mode = "epsilon_explore"
            return
        if self.activity_phase == "owner_call_interact":
            if self.speak_timer > 0.0:
                self._owner_call_idle_sec = 0.0
                self.aggregator.last_owner_interaction_sec = self.sim_time
            else:
                self._owner_call_idle_sec += self.DT
                # Called Mobi without giving any follow-up request -> organic head_tilt (갸우뚱)!
                if (
                    (not self._owner_call_followup_received)
                    and 4.45 <= self._owner_call_idle_sec <= 4.60
                ):
                    self.organic_emotions.record_unclear_or_idle_call(overload_conditions=0)

            done_threshold = 3.0 if self._owner_call_followup_received else 6.2
            if self._owner_call_idle_sec >= done_threshold:
                self._owner_call_stage = "none"
                self.aggregator.clear_name_call()
                self.belief.clear_name_call()
                self._phase_elapsed_sec = 0.0
                self._wander_goal = None
                # Resume existing epsilon-delta exploration algorithm!
                eps = max(0.55, float(self.affective.last_snapshot.explore_epsilon))
                if float(self.np_random.random()) < eps:
                    self.activity_phase = "explore"
                    self._phase_dwell_target_sec = float(self.np_random.uniform(15.0, 26.0))
                    self._last_patrol_mode = "epsilon_explore"
                    self._owner_call_resumed_explore = True
                else:
                    self.activity_phase = "companion"
                    self._phase_dwell_target_sec = float(self.np_random.uniform(18.0, 32.0))
                    self._last_patrol_mode = "family_vicinity"
                    self._owner_call_resumed_explore = True
            return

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
                # Owner left camera FOV -> pause loss timer during intentional brief curiosity glance!
                if self.sim_time >= self._companion_glance_until_sec:
                    self._companion_lost_sec += self.DT
                if self._companion_lost_sec >= 14.0 and belief.confidence < 0.25:
                    self.activity_phase = "return_to_owner"
                    self._phase_elapsed_sec = 0.0
                    self._wander_goal = None
                    self._last_patrol_mode = "search_unknown"

    def _build_social_cues(
        self, rx: float, ry: float, include_unseen_stranger: bool = False
    ) -> list[PersonCue]:
        """Collect continuous 3D PersonCues STRICTLY from visually perceived people (NO unseen oracle!).
        Unverified people (face not checked & not inferred by WM) stay wary until identified."""
        _ = include_unseen_stranger  # Deprecated oracle flag intentionally disabled!
        return self.people_tracker.build_social_cues(
            rx,
            ry,
            self.aggregator,
            fallback_intimacy=self.intimacy,
            fallback_familiarity=self.person_familiarity,
        )

    def _update_caution_and_emotion(self, telem: GazeboTelemetry) -> None:
        """Continuous probabilistic affective & confidence model (social buffering + crowd load + stochasticity)."""
        self.env_familiarity = self.aggregator.record_spatial_pose(telem.robot_x, telem.robot_y, dt=self.DT)
        # Update per-room visit recency for wide-area exploration
        if self.is_plan_home:
            nearest_room = min(
                self.active_rooms,
                key=lambda r: math.hypot(r[1] - telem.robot_x, r[2] - telem.robot_y),
            )
            if math.hypot(nearest_room[1] - telem.robot_x, nearest_room[2] - telem.robot_y) <= 2.2:
                self._room_last_visit[nearest_room[0]] = self.sim_time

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

        belief_now = self.belief.get_belief(self.sim_time, planner=self.planner)
        visual_fall_seen = bool(self._last_elder_visible and self.elder_falling)
        unseen_thud_susp = bool(
            (not self._last_elder_visible)
            and (self.env_familiarity >= 0.55)
            and (
                (belief_now.fall_suspicion >= 0.40 and not self.is_stranger_episode)
                or (belief_now.fall_suspicion >= 0.55)
            )
        )
        loud_age = max(0.0, self.sim_time - self.aggregator.mic.loud_sound_stamp) if loud_active else 99.0
        loud_energy = (
            float(self.aggregator.mic.ambient_noise_level * math.exp(-loud_age / 1.8)) if loud_active else 0.0
        )
        if visual_fall_seen:
            self.worry = min(1.0, self.worry + 0.15)
            self.joy = max(0.0, self.joy - 0.10)
            self.caution = max(0.0, self.caution - 0.05)
            self.aggregator.emotion.worry = self.worry
            self.aggregator.emotion.joy = self.joy
            self.aggregator.emotion.caution = self.caution
        else:
            if unseen_thud_susp:
                self.worry = float(min(1.0, max(self.worry + 0.08, 0.55 + 0.35 * belief_now.fall_suspicion)))
            else:
                self.worry = max(0.0, self.worry - 0.03)
            self.joy = float(np.clip(0.5 + 0.3 * self.elder_mood, 0.0, 1.0))
            self.gloom = float(np.clip(0.2 - 0.2 * self.elder_mood, 0.0, 1.0))

            cues = self._build_social_cues(telem.robot_x, telem.robot_y)
            if self.activity_phase in ("owner_call_seek", "owner_call_interact"):
                # Hearing the owner's reassuring call provides vocal safe-base social buffering
                # even while strangers are still in the room!
                cues = list(cues) + [PersonCue(intimacy=0.82, familiarity=0.90, distance_m=1.6, is_stranger=False)]
            snap = self.affective.step(
                env_familiarity=self.env_familiarity,
                wm_surprise=self.wm_surprise,
                people=cues,
                loud_sound_energy=loud_energy,
                lidar_clearance_m=telem.min_lidar_dist_m,
                dt=self.DT,
                stochastic=True,
            )
            # Apply any dynamic social feedback impulse smoothly (clamped per tick to avoid unnatural jumps!)
            if abs(self._pending_caution_impulse) > 1e-4:
                step_imp = float(np.clip(self._pending_caution_impulse, -0.32, 0.32))
                self._pending_caution_impulse -= step_imp
                self.caution = float(np.clip(snap.caution + step_imp, 0.0, 1.0))
                self.affective.reset(
                    init_caution=self.caution,
                    init_confidence=float(np.clip(snap.activity_confidence - 0.4 * step_imp, 0.05, 0.98)),
                )
            else:
                self.caution = snap.caution
            self.last_activity_confidence = snap.activity_confidence
            self.aggregator.last_affective = snap
            self.aggregator.emotion.joy = self.joy
            self.aggregator.emotion.gloom = self.gloom
            self.aggregator.emotion.worry = self.worry
            self.aggregator.emotion.intimacy = self.intimacy
            self.aggregator.emotion.caution = self.caution
            self.aggregator.emotion.env_familiarity = self.env_familiarity
            self.aggregator.emotion.wm_surprise = self.wm_surprise
            self.aggregator.emotion.person_familiarity = self.person_familiarity

        # Strictly non-oracle: owner_threat comes ONLY from visual fall OR familiar-home acoustic thud suspicion!
        # Even when visual_fall_seen is True, ALWAYS advance organic_emotions so fear/worry updates cleanly!
        perc_emo = self._last_perception
        unendorsed_visible_strangers = 0
        closest_stranger_dist = 9.9
        if perc_emo is not None:
            owner_tr = perc_emo.owner_track
            for tr_e in self.people_tracker.tracks.values():
                if tr_e is owner_tr:
                    continue
                if tr_e.currently_visible:
                    mem_e = self.aggregator.person_memory.get(tr_e.social_mem_id) if tr_e.social_mem_id else None
                    mem_int = float(mem_e.get("intimacy", 0.15)) if isinstance(mem_e, dict) else 0.15
                    is_endorsed = bool(tr_e.owner_endorsed or mem_int >= 0.48)
                    is_unverified_or_stranger = (
                        (tr_e.resolved_person_id == "unknown")
                        or (tr_e.identity_source == "unverified")
                        or (mem_int < 0.38)
                    )
                    if is_unverified_or_stranger and (not is_endorsed):
                        unendorsed_visible_strangers += 1
                        closest_stranger_dist = min(
                            closest_stranger_dist,
                            math.hypot(tr_e.x - telem.robot_x, tr_e.y - telem.robot_y),
                        )
        spotted_strangers = unendorsed_visible_strangers
        soc_buf_emo = float(getattr(self.aggregator.last_affective, "social_buffer", 0.0))

        # Safe-base owner presence check (strictly vision-memory based — immune to closer bystanders!):
        # - Uses `perc_emo.owner_track` (`elder_01` visually recognized OR seen right beside within last 4.5s)
        # - Beside owner (NOT fallen) -> NEVER extreme fear; finding owner immediately breaks extreme fear!
        # - Unendorsed stranger spotted WITHOUT owner beside -> accumulate `stranger_unfound_sec`!
        owner_is_elder = (self.person_id_label == "elder_01")
        owner_tr_seen = bool(perc_emo is not None and perc_emo.owner_visible)
        elder_dist_emo = (
            float(perc_emo.owner_dist_m)
            if (perc_emo is not None and perc_emo.owner_track is not None)
            else math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)
        )
        if owner_is_elder and (not self.elder_falling) and (owner_tr_seen or self._last_elder_visible):
            self._last_owner_seen_sec = self.sim_time
        owner_recently_seen_beside = bool(
            owner_is_elder
            and (not self.elder_falling)
            and elder_dist_emo <= 2.8
            and (self.sim_time - self._last_owner_seen_sec) <= 4.5
        )
        owner_seen_safe = bool(
            owner_is_elder
            and (not self.elder_falling)
            and (owner_tr_seen or self._last_elder_visible)
            and elder_dist_emo <= 3.2
        )
        owner_beside_safe = bool(
            owner_seen_safe
            or owner_recently_seen_beside
            or ((not self.elder_falling) and soc_buf_emo >= 0.55 and (not self.is_stranger_episode or owner_is_elder))
        )
        self._owner_beside_safe = owner_beside_safe
        if owner_beside_safe:
            was_scared_without_owner = (
                self._stranger_unfound_sec >= 0.5
                or self.organic_emotions.last_snapshot.extreme_fear
                or float(self.organic_emotions.last_snapshot.fear) >= 0.62
            )
            if was_scared_without_owner:
                self.organic_emotions.break_extreme_fear_on_owner_found()
            if self.caution > 0.48:
                self.caution = 0.48
                self.affective.reset(init_caution=self.caution, init_confidence=max(self.last_activity_confidence, 0.58))
            self._stranger_unfound_sec = 0.0
            self._stranger_alert_active = False
            self._courage_burst_active = False
            self._extreme_peek_active = False
        elif spotted_strangers >= 1:
            self._stranger_alert_active = True
            self._had_stranger_alert_this_ep = True
            self._stranger_unfound_sec += self.DT
        elif self._stranger_alert_active and (
            (perc_emo is not None and perc_emo.unendorsed_stranger_count >= 1)
            or self.is_stranger_episode
        ):
            # Already encountered unendorsed stranger and still searching house without finding owner!
            self._stranger_unfound_sec += 0.85 * self.DT
        else:
            self._stranger_unfound_sec = max(0.0, self._stranger_unfound_sec - 0.60 * self.DT)
            if self._stranger_unfound_sec <= 0.05:
                self._stranger_alert_active = False

        # Severe-fear context severity in [0, 1] (RAISED EXTREME-FEAR BAR!):
        # - 1 calm distant stranger in familiar home -> severity ~ 0.25 (< 0.45) -> watchful tension ONLY (no extreme fear!)
        # - Unendorsed stranger crowd (>=2), close intrusive stranger + unfamiliar/surprising space,
        #   cornered LiDAR, or loud shock under high caution -> severity >= 0.55 -> exponential escalation into extreme fear!
        total_unendorsed = max(
            spotted_strangers,
            int(perc_emo.unendorsed_stranger_count) if perc_emo is not None else 0,
        )
        crowd_sev = 0.0 if total_unendorsed == 0 else (0.28 if total_unendorsed == 1 else (0.68 if total_unendorsed == 2 else 0.96))
        close_sev = 0.28 if (total_unendorsed >= 1 and closest_stranger_dist <= 1.85) else 0.0
        env_sev = 0.30 * (1.0 - self.env_familiarity) + 0.24 * self.wm_surprise
        corner_sev = 0.55 if telem.min_lidar_dist_m < 0.52 else 0.0
        shock_sev = 0.48 if (loud_active and self.caution >= 0.65) else 0.0
        abuse_sev = 0.40 if self._last_social_event in ("verbal_abuse", "rude_approach") else 0.0
        if owner_beside_safe:
            severe_fear_context = 0.0
        elif total_unendorsed == 0 and shock_sev == 0.0 and corner_sev == 0.0 and not (self.active_scenario == "emotion_showcase" and self.is_stranger_episode):
            severe_fear_context = 0.0
        else:
            severe_fear_context = float(
                np.clip(
                    crowd_sev + close_sev + (env_sev if total_unendorsed >= 1 else 0.0) + corner_sev + shock_sev + abuse_sev,
                    0.0,
                    1.0,
                )
            )
            if self.active_scenario == "emotion_showcase" and self.is_stranger_episode:
                severe_fear_context = max(severe_fear_context, 0.85)
        self._last_severe_fear_context = severe_fear_context

        stranger_self_threat = 0.0
        if (not visual_fall_seen) and (not owner_beside_safe) and (
            total_unendorsed >= 1
            or self._stranger_alert_active
            or ((self.is_stranger_episode or (self.persona == "stranger_visit" and self.intimacy < 0.35)) and self.caution >= 0.50)
        ):
            eff_n = max(total_unendorsed, 1 if self._stranger_alert_active else 0)
            base_st = 0.46 if eff_n <= 1 else (0.78 if eff_n == 2 else 0.95)
            if self.caution >= 0.48 or total_unendorsed >= 1 or self._stranger_alert_active:
                stranger_self_threat = float(np.clip(base_st * (1.0 - 0.68 * soc_buf_emo), 0.0, 1.0))

        owner_threat = (
            1.0
            if visual_fall_seen
            else (
                float(0.75 * belief_now.fall_suspicion)
                if unseen_thud_susp
                else (0.35 if (total_unendorsed >= 3 and not owner_beside_safe) else 0.0)
            )
        )
        self_threat = float(
            np.clip(
                max(
                    1.0 if telem.min_lidar_dist_m < 0.34 else 0.0,
                    stranger_self_threat,
                    0.75 if (loud_active and self.caution >= 0.58) else 0.0,
                ),
                0.0,
                1.0,
            )
        )
        since_owner_sec = max(
            max(0.0, self.sim_time - self.aggregator.last_owner_interaction_sec),
            self._showcase_neglect_sec,
        )
        org_snap = self.organic_emotions.step(
            now_sec=self.sim_time,
            dt=self.DT,
            wm_surprise=self.wm_surprise,
            env_familiarity=self.env_familiarity,
            caution=self.caution,
            primary_intimacy=self.intimacy,
            family_mean_intimacy=self.aggregator.get_family_mean_intimacy(),
            since_owner_interaction_sec=since_owner_sec,
            loud_sound_energy=loud_energy,
            owner_threat=owner_threat,
            self_threat=self_threat,
            identity_mismatch=bool(self.aggregator.camera.identity_mismatch),
            call_idle_sec=self._owner_call_idle_sec if (self._owner_call_stage == "interacting" and not self._owner_call_followup_received) else 0.0,
            stranger_unfound_sec=self._stranger_unfound_sec,
            owner_beside_safe=owner_beside_safe,
            severe_fear_context=severe_fear_context,
            stochastic=True,
        )
        self.aggregator.last_organic_emotion = org_snap
        self._last_command_stance = org_snap.command_stance
        self.joy = float(np.clip(0.5 * self.joy + 0.5 * max(org_snap.joy, org_snap.happiness), 0.0, 1.0))
        self.gloom = float(np.clip(0.5 * self.gloom + 0.5 * max(org_snap.gloom_sad, 0.75 * org_snap.sulky), 0.0, 1.0))
        self.worry = float(
            np.clip(
                max(0.5 * self.worry + 0.5 * org_snap.fear, 0.65 * belief_now.fall_suspicion if unseen_thud_susp else 0.0),
                0.0,
                1.0,
            )
        )
        self.aggregator.emotion.joy = self.joy
        self.aggregator.emotion.gloom = self.gloom
        self.aggregator.emotion.worry = self.worry

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray | dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        self.sim_time += self.DT

        raw_action = decode_raw_action(action)
        cmd = self.shield.filter(raw_action, self.aggregator)
        self.last_motion_style = cmd.motion_style
        self.last_activity_confidence = cmd.activity_confidence
        self._last_esp32_expression = cmd.esp32_expression
        self._last_emotion_mood = cmd.emotion_mood

        telem = self.backend.get_telemetry()
        self.neck_yaw = cmd.neck_yaw_rad
        self.neck_pitch = cmd.neck_pitch_rad

        # Intermittent courage bursts AND brief situational peek-monitors during EXTREME fear so Mobi:
        #   - frequently checks who is around / whether the owner arrived / whether threat changed (`peek_monitor`)
        #   - periodically summons full courage (`courage_burst`) lifting head & briskly searching for its owner!
        org_step = self.organic_emotions.last_snapshot
        is_extreme_fear_now = bool(
            org_step.extreme_fear
            and (not self._owner_beside_safe)
            and not (self.elder_falling and cmd.intent == HighLevelIntent.CHECK_FALL_AROUND)
        )
        if not is_extreme_fear_now:
            self._courage_burst_active = False
            self._next_courage_burst_at = self.sim_time + float(self.np_random.uniform(1.8, 2.6))
            self._extreme_peek_active = False
            self._next_extreme_peek_at = self.sim_time + float(self.np_random.uniform(1.0, 1.5))
        else:
            if self._courage_burst_active:
                self._extreme_peek_active = False
                if self.sim_time >= self._courage_burst_until:
                    self._courage_burst_active = False
                    self._next_courage_burst_at = self.sim_time + float(self.np_random.uniform(2.4, 3.4))
                    self._next_extreme_peek_at = self.sim_time + float(self.np_random.uniform(1.1, 1.6))
            elif self.sim_time >= self._next_courage_burst_at:
                self._courage_burst_active = True
                self._extreme_peek_active = False
                self._courage_burst_count += 1
                self._courage_burst_until = self.sim_time + float(self.np_random.uniform(2.2, 3.2))
            elif self._extreme_peek_active:
                if self.sim_time >= self._extreme_peek_until:
                    self._extreme_peek_active = False
                    self._next_extreme_peek_at = self.sim_time + float(self.np_random.uniform(1.1, 1.6))
            elif self.sim_time >= self._next_extreme_peek_at:
                self._extreme_peek_active = True
                self._extreme_peek_count += 1
                self._extreme_peek_until = self.sim_time + float(self.np_random.uniform(0.45, 0.65))

        # Floor-staring & cover_eyes tremble ONLY in extreme fear (paused during courage bursts!)
        cover_eyes_now = bool(
            ((cmd.robot_gesture == "cover_eyes") or (cmd.motion_style == "cowering") or is_extreme_fear_now)
            and (not self._courage_burst_active)
            and (not self._owner_beside_safe)
            and not (self.elder_falling and cmd.intent == HighLevelIntent.CHECK_FALL_AROUND)
        )
        tremble_now = (
            float(cmd.tremble_intensity) * (0.30 if self._courage_burst_active else (0.55 if self._extreme_peek_active else 1.0))
            if (is_extreme_fear_now or cmd.motion_style == "cowering")
            else 0.0
        )
        self._last_cover_eyes = cover_eyes_now
        self._last_tremble_intensity = tremble_now
        self._last_robot_gesture = "none" if (self._courage_burst_active and cmd.robot_gesture == "cover_eyes") else cmd.robot_gesture
        shiver_yaw = (
            float(0.12 * tremble_now * math.sin(self.sim_time * 24.0)) if tremble_now >= 0.14 else 0.0
        )
        expr_out = self._pending_expressive_motion
        expr_neck_yaw_mod = 0.0
        expr_neck_pitch_mod = 0.0
        expr_body_sway = 0.0
        use_td_expr = (
            expr_out is not None
            and not (self.fall_confirmed_active and self.elder_falling)
            and "STM32_LIFT_OR_TILT" not in cmd.override_reason
        )
        if cover_eyes_now:
            # Protective fear huddle ALWAYS raises BOTH penguin arms high forward & tucked inward over eyes!
            arm_pose = compute_penguin_arm_pose(
                gesture="cover_eyes",
                expressiveness=max(0.75, cmd.expressiveness_gain),
                tremble_intensity=tremble_now,
                sim_time=self.sim_time,
                lin_vel=0.0,
            )
            if use_td_expr:
                expr_neck_yaw_mod = 0.25 * float(expr_out.neck_yaw_mod_rad)
                expr_neck_pitch_mod = 0.35 * float(expr_out.neck_pitch_mod_rad)
        elif use_td_expr:
            lp_e, lr_e, rp_e, rr_e = (float(v) for v in expr_out.arm_pose_rad)
            # Layer lively opposing penguin-walk arm swing when moving so arms stay visibly expressive while walking!
            if abs(telem.lin_vel) > 0.03:
                walk_sw = float(np.clip(telem.lin_vel / max(1e-3, self.MAX_LIN_VEL), -1.0, 1.0)) * 0.24 * math.sin(self.sim_time * 7.2)
                lp_e = float(np.clip(lp_e + walk_sw, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))
                rp_e = float(np.clip(rp_e - walk_sw, SHOULDER_PITCH_MIN_RAD, SHOULDER_PITCH_MAX_RAD))
            arm_pose = (lp_e, lr_e, rp_e, rr_e)
            # Keep full vivid expressive neck modulation (applied cleanly AFTER base gaze, ZERO integrator drift!)
            expr_neck_yaw_mod = float(expr_out.neck_yaw_mod_rad)
            expr_neck_pitch_mod = float(expr_out.neck_pitch_mod_rad)
            expr_body_sway = float(expr_out.body_sway_rps)
        elif self.fall_confirmed_active and self.elder_falling and cmd.intent == HighLevelIntent.CHECK_FALL_AROUND:
            # Urgent alert double-arm wave/reach while rushing to check fallen owner!
            arm_pose = compute_penguin_arm_pose(
                gesture="flap",
                expressiveness=1.0,
                tremble_intensity=0.25,
                sim_time=self.sim_time,
                lin_vel=telem.lin_vel,
            )
        else:
            arm_pose = compute_penguin_arm_pose(
                gesture="cover_eyes" if cover_eyes_now else cmd.robot_gesture,
                expressiveness=cmd.expressiveness_gain,
                tremble_intensity=tremble_now,
                sim_time=self.sim_time,
                lin_vel=telem.lin_vel,
            )
            # Even without TD-MPC2 attached, express organic emotions & affirm/refuse clearly with 2-axis neck!
            org_fb = self.organic_emotions.last_snapshot
            if org_fb.command_stance == "affirm":
                expr_neck_pitch_mod = 0.34 * math.sin(self.sim_time * 6.0)
            elif org_fb.command_stance == "refuse":
                expr_neck_yaw_mod = 0.56 * math.sin(self.sim_time * 6.8)
                expr_neck_pitch_mod = -0.10
            elif org_fb.dominant_regime == "head_tilt":
                expr_neck_yaw_mod = self._explore_scan_sign * (0.44 + 0.12 * math.sin(self.sim_time * 2.6))
                expr_neck_pitch_mod = 0.20 + 0.08 * math.sin(self.sim_time * 2.6)
            elif org_fb.dominant_regime == "dizzy":
                expr_neck_yaw_mod = 0.48 * math.sin(self.sim_time * 5.2)
                expr_neck_pitch_mod = 0.26 * math.cos(self.sim_time * 5.2)
            elif org_fb.dominant_regime == "sulky":
                expr_neck_yaw_mod = self._explore_scan_sign * 0.58
                expr_neck_pitch_mod = -0.18
            elif org_fb.dominant_regime == "gloom_sad":
                expr_neck_pitch_mod = -0.46 + 0.06 * math.sin(self.sim_time * 1.2)
            elif org_fb.dominant_regime == "joy":
                expr_neck_pitch_mod = 0.24 + 0.12 * math.sin(self.sim_time * 5.0)
            elif org_fb.dominant_regime == "happiness":
                expr_neck_pitch_mod = 0.32 + 0.06 * math.sin(self.sim_time * 2.0)
        # Smooth C1 4-DOF arm joint slew cap (<= 0.36 rad/tick) so emotion/stance transitions flow naturally!
        arm_slew = 0.45 if cover_eyes_now else 0.36
        arm_pose = tuple(
            float(prev_a + np.clip(tgt_a - prev_a, -arm_slew, arm_slew))
            for prev_a, tgt_a in zip(self._last_arm_pose, arm_pose)
        )
        self._last_arm_pose = arm_pose  # type: ignore[assignment]
        self.backend.send_arm_joints(*arm_pose)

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

        # Scheduled directional "모비야" name-call event
        if self.step_count == self.name_call_trigger_step and self.num_people > 0:
            self.trigger_name_call(text="모비야!")

        # In lookalike_mismatch scenario, person turns to face Mobi once Mobi gets close or after brief approach
        if self.lookalike_of_pid and (
            self.step_count >= 16 or math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y) <= 1.85
        ):
            self.elder_yaw = math.atan2(telem.robot_y - self.elder_y, telem.robot_x - self.elder_x)
            self.backend.set_entity_pose(
                self.elder_model_name, self.elder_x, self.elder_y, 0.0, 0.0, 0.0, self.elder_yaw
            )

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

        # PURE-RL FALL EXECUTION (NO rule-based intent override!):
        # Only activate urgent fall camera-lock & close approach when RL ITSELF selected CHECK_FALL_AROUND!
        rl_wants_fall_check = (cmd.intent == HighLevelIntent.CHECK_FALL_AROUND)
        is_camera_fall_emergency = bool(
            rl_wants_fall_check
            and (
                cmd.emergency_fall_alert
                or (self._last_elder_visible and self.elder_falling)
                or (self.fall_confirmed_active and self.elder_falling)
            )
        )
        ex_body, ey_body = self._elder_torso_xy(telem)
        target_fall_x = ex_body if (self.fall_confirmed_active and self.elder_falling) else belief.x
        target_fall_y = ey_body if (self.fall_confirmed_active and self.elder_falling) else belief.y
        dist_belief_now = math.hypot(target_fall_x - telem.robot_x, target_fall_y - telem.robot_y)
        heading_to_fallen = self._wrap_angle(
            math.atan2(target_fall_y - telem.robot_y, target_fall_x - telem.robot_x) - telem.robot_yaw
        )
        clear_to_fallen = self._has_clear_sight(telem.robot_x, telem.robot_y, target_fall_x, target_fall_y)

        # Continuous 2-axis 180-deg camera gaze control (Yaw ±90° & Pitch ±90°):
        # (1) Confirmed fall -> ALWAYS keep 2-axis camera locked squarely on the fallen elder!
        # (2) Unverified person spotted -> aim 2-axis neck pan/tilt toward their face to check identity!
        # (3) Companion phase -> keep owner inside camera FOV while roaming, or track WM prediction if occluded!
        # (4) Explore / Return phase -> let RL policy drive gaze freely (or 180-deg neck sweep without body spin)!
        perc_pre = self._last_perception
        unverified_target = (
            perc_pre.unverified_track
            if (perc_pre is not None and perc_pre.unverified_track is not None)
            else (
                perc_pre.primary
                if (
                    perc_pre is not None
                    and perc_pre.primary_visible
                    and perc_pre.primary is not None
                    and perc_pre.primary.identity_source == "unverified"
                )
                else None
            )
        )
        unverified_spotted = unverified_target is not None
        tension_now = max(float(self.caution), float(org_step.fear))
        is_confident_now = bool(tension_now < 0.35 and self.last_activity_confidence >= 0.60)
        is_tense_or_fearful = bool(tension_now >= 0.42)

        def _apply_balanced_explore_scan() -> None:
            """Confidence-vs-Tension adaptive gaze:
            - Confident & calm: steady forward goal-focused gaze (minimal fidgeting 두리번거림!).
            - Tense / fearful: brisker, wider balanced 50/50 L/R vigilant monitoring scan!"""
            if self.sim_time >= self._explore_scan_hold_until:
                if is_tense_or_fearful:
                    fwd_prob = 0.08
                    amp_lo, amp_hi = 0.40, 0.92
                    hold_lo, hold_hi = 0.85, 1.55
                    pitch_lo, pitch_hi = -0.02, 0.16  # NEVER bow down in non-extreme tension!
                elif is_confident_now:
                    fwd_prob = 0.60
                    amp_lo, amp_hi = 0.16, 0.34
                    hold_lo, hold_hi = 2.4, 4.0
                    pitch_lo, pitch_hi = -0.04, 0.10
                else:
                    fwd_prob = 0.28
                    amp_lo, amp_hi = 0.24, 0.62
                    hold_lo, hold_hi = 1.6, 2.8
                    pitch_lo, pitch_hi = -0.06, 0.12

                if float(self.np_random.random()) < fwd_prob:
                    self._explore_scan_target_yaw = float(self.np_random.uniform(-0.10, 0.10))
                else:
                    imbalance = self._explore_right_count - self._explore_left_count
                    p_left = float(np.clip(0.50 + 0.18 * imbalance, 0.25, 0.75))
                    side = 1.0 if float(self.np_random.random()) < p_left else -1.0
                    self._explore_scan_sign = side
                    if side > 0.0:
                        self._explore_left_count += 1
                    else:
                        self._explore_right_count += 1
                    self._explore_scan_target_yaw = float(side * self.np_random.uniform(amp_lo, amp_hi))
                self._explore_scan_target_pitch = float(self.np_random.uniform(pitch_lo, pitch_hi))
                self._explore_scan_hold_until = self.sim_time + float(self.np_random.uniform(hold_lo, hold_hi))
            slew_y = 0.28 if is_tense_or_fearful else 0.18
            scan_step_y = float(np.clip(self._explore_scan_target_yaw - self.neck_yaw, -slew_y, slew_y))
            scan_step_p = float(np.clip(self._explore_scan_target_pitch - self.neck_pitch, -0.14, 0.14))
            self.neck_yaw = float(np.clip(self.neck_yaw + scan_step_y, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
            self.neck_pitch = float(np.clip(self.neck_pitch + scan_step_p, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))

        if is_camera_fall_emergency and clear_to_fallen:
            self._companion_glance_until_sec = -10.0
            self._last_gaze_behavior = "fall_lock"
            lock_yaw = float(np.clip(heading_to_fallen, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
            fallen_pitch = float(
                np.clip(
                    math.atan2(0.24 - PerceivedPeopleTracker.CAM_Z_M, max(0.25, dist_belief_now)),
                    NECK_PITCH_MIN_RAD,
                    NECK_PITCH_MAX_RAD,
                )
            )
            self.neck_yaw = lock_yaw
            self.neck_pitch = fallen_pitch
        elif self.activity_phase in ("owner_call_seek", "owner_call_interact") and not cover_eyes_now:
            # Mandatory gaze lock while seeking/approaching called owner AND throughout conversation:
            # Aim at owner's FACE if reachable inside CAD tilt limits [-35,+30 deg], else lock onto owner's BODY!
            self._companion_glance_until_sec = -10.0
            owner_dist_now = math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)
            owner_rel = self._wrap_angle(
                math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
            )
            owner_clear_now = self._has_clear_sight(telem.robot_x, telem.robot_y, self.elder_x, self.elder_y)
            if self.last_person_visible or (owner_clear_now and owner_dist_now <= 4.6):
                target_yaw = float(np.clip(owner_rel, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
                self.neck_yaw = float(
                    np.clip(
                        self.neck_yaw + np.clip(target_yaw - self.neck_yaw, -0.28, 0.28),
                        -NECK_YAW_LIMIT_RAD,
                        NECK_YAW_LIMIT_RAD,
                    )
                )
                face_pitch_raw = math.atan2(1.50 - PerceivedPeopleTracker.CAM_Z_M, max(0.35, owner_dist_now))
                if NECK_PITCH_MIN_RAD <= face_pitch_raw <= NECK_PITCH_MAX_RAD:
                    aim_p = face_pitch_raw
                    self._last_gaze_behavior = "face_lock"
                else:
                    body_pitch_raw = math.atan2(0.95 - PerceivedPeopleTracker.CAM_Z_M, max(0.35, owner_dist_now))
                    aim_p = float(np.clip(body_pitch_raw, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
                    self._last_gaze_behavior = "body_lock"
                self.neck_pitch = float(
                    np.clip(
                        self.neck_pitch + np.clip(aim_p - self.neck_pitch, -0.18, 0.18),
                        NECK_PITCH_MIN_RAD,
                        NECK_PITCH_MAX_RAD,
                    )
                )
            elif belief.confidence >= 0.20:
                self._last_gaze_behavior = "wm_track"
                wm_rel = self._wrap_angle(
                    math.atan2(belief.y - telem.robot_y, belief.x - telem.robot_x) - telem.robot_yaw
                )
                track_yaw = float(np.clip(wm_rel, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
                self.neck_yaw = float(
                    np.clip(
                        self.neck_yaw + np.clip(track_yaw - self.neck_yaw, -0.26, 0.26),
                        -NECK_YAW_LIMIT_RAD,
                        NECK_YAW_LIMIT_RAD,
                    )
                )
        elif (
            unverified_spotted
            and not cover_eyes_now
            and perc_pre is not None
            and not (self._stranger_alert_active and self._stranger_unfound_sec >= 1.8 and not self._owner_beside_safe)
        ):
            self._companion_glance_until_sec = -10.0
            self._last_gaze_behavior = "face_check"
            # Proactively inspect ANY visible unverified person's face via 2-axis neck (high recognition rate!)
            u_bearing = (
                perc_pre.unverified_bearing_rad
                if perc_pre.unverified_track is not None
                else perc_pre.primary_bearing_rad
            )
            u_pitch = (
                perc_pre.unverified_face_pitch_rad
                if perc_pre.unverified_track is not None
                else perc_pre.primary_face_pitch_rad
            )
            target_fy = float(np.clip(u_bearing, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
            target_fp = float(np.clip(u_pitch, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
            assist_yaw = self.neck_yaw + float(np.clip(target_fy - self.neck_yaw, -0.28, 0.28))
            assist_pitch = self.neck_pitch + float(np.clip(target_fp - self.neck_pitch, -0.20, 0.20))
            self.neck_yaw = float(np.clip(assist_yaw, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
            self.neck_pitch = float(np.clip(assist_pitch, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
        elif self.is_plan_home and self.activity_phase == "companion" and not self.is_stranger_episode and not cover_eyes_now:
            owner_dist_now = math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)
            owner_rel = self._wrap_angle(
                math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
            )
            owner_clear_now = self._has_clear_sight(telem.robot_x, telem.robot_y, self.elder_x, self.elder_y)
            glancing_now = (
                self.sim_time < self._companion_glance_until_sec
                and owner_clear_now
                and owner_dist_now <= 3.5
                and self.speak_timer <= 0.0
            )
            if glancing_now:
                # Occasional natural peripheral glance around the room (~15-20% of companion time, 50/50 L/R!)
                self._last_gaze_behavior = "curious_glance"
                self._was_glancing_away = True
                self._owner_gaze_streak_sec = 0.0
                self._away_gaze_sec += self.DT
                self.neck_yaw = float(
                    np.clip(
                        self.neck_yaw + np.clip(self._companion_glance_yaw - self.neck_yaw, -0.22, 0.22),
                        -NECK_YAW_LIMIT_RAD,
                        NECK_YAW_LIMIT_RAD,
                    )
                )
                self.neck_pitch = float(
                    np.clip(
                        self.neck_pitch + np.clip(self._companion_glance_pitch - self.neck_pitch, -0.14, 0.14),
                        NECK_PITCH_MIN_RAD,
                        NECK_PITCH_MAX_RAD,
                    )
                )
            elif self.last_person_visible or (owner_clear_now and owner_dist_now <= 3.6):
                # Default companion behavior: smoothly keep base gaze centered on owner even if an expressive
                # turn (head_tilt/sulky/refuse) or curious glance temporarily shifted the camera!
                self._last_gaze_behavior = "owner_focus"
                self._away_gaze_sec = 0.0
                if abs(self._wrap_angle(owner_rel - self.neck_yaw)) <= 0.42:
                    self._owner_gaze_streak_sec += self.DT
                    self._was_glancing_away = False
                # Smoothly keep owner centered in D435 view (immune to RL delta rightward drift!)
                track_yaw = float(np.clip(owner_rel, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
                self.neck_yaw = float(
                    np.clip(self.neck_yaw + np.clip(track_yaw - self.neck_yaw, -0.28, 0.28), -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD)
                )
                org_focus_dom = self.organic_emotions.last_snapshot.dominant_regime
                if org_focus_dom == "gloom_sad":
                    # Droop head visibly down when gloomy/sad (never staring up at +28 deg!)
                    aim_p = -0.26
                else:
                    # Non-extreme fear NEVER bows head down; keep camera aimed at owner's face!
                    desired_owner_p = (
                        perc_pre.primary_face_pitch_rad * 0.85
                        if (perc_pre is not None and perc_pre.primary_visible)
                        else math.atan2(1.50 - PerceivedPeopleTracker.CAM_Z_M, max(0.55, owner_dist_now)) * 0.85
                    )
                    aim_p = float(np.clip(desired_owner_p, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
                self.neck_pitch = float(
                    np.clip(self.neck_pitch + np.clip(aim_p - self.neck_pitch, -0.18, 0.18), NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD)
                )

                # Probabilistically trigger a brief look-around glance after sustained owner focus (>= 4.0s)
                # with STRICTLY UNIFORM 50/50 LEFT/RIGHT PROBABILITY (never skewed by RL delta sign!)
                if (
                    self._owner_gaze_streak_sec >= 4.0
                    and self.sim_time >= self._companion_glance_cooldown_until_sec
                    and self.speak_timer <= 0.0
                    and owner_dist_now <= 3.2
                    and self.caution < 0.55
                ):
                    rl_away = (
                        abs(raw_action.neck_yaw_delta_rad) >= 0.08
                        and (raw_action.neck_yaw_delta_rad * (owner_rel - self.neck_yaw) <= 0.0)
                    )
                    p_glance = 0.032 + 0.025 * (1.0 - self.env_familiarity) + (0.06 if rl_away else 0.0)
                    if float(self.np_random.random()) < p_glance:
                        imbalance = self._glance_right_count - self._glance_left_count
                        p_left = float(np.clip(0.50 + 0.16 * imbalance, 0.25, 0.75))
                        side = 1.0 if float(self.np_random.random()) < p_left else -1.0
                        offset = float(self.np_random.uniform(0.58, 1.25))
                        cand_yaw = owner_rel + side * offset
                        if abs(cand_yaw) > NECK_YAW_LIMIT_RAD - 0.08:
                            cand_yaw = owner_rel - side * offset
                        if cand_yaw - owner_rel >= 0.0:
                            self._glance_left_count += 1
                        else:
                            self._glance_right_count += 1
                        self._companion_glance_yaw = float(
                            np.clip(cand_yaw, -NECK_YAW_LIMIT_RAD + 0.08, NECK_YAW_LIMIT_RAD - 0.08)
                        )
                        self._companion_glance_pitch = float(
                            np.clip(self.np_random.uniform(-0.18, 0.20), NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD)
                        )
                        dur = float(self.np_random.uniform(1.6, 2.6))
                        self._companion_glance_until_sec = self.sim_time + dur
                        self._companion_glance_cooldown_until_sec = self.sim_time + dur + float(
                            self.np_random.uniform(5.0, 9.5)
                        )
                        self._companion_glance_count += 1
                        self._owner_gaze_streak_sec = 0.0
                        self._was_glancing_away = True
                        self._last_gaze_behavior = "curious_glance"
            elif belief.confidence >= 0.20:
                self._last_gaze_behavior = "wm_track"
                wm_rel = self._wrap_angle(
                    math.atan2(belief.y - telem.robot_y, belief.x - telem.robot_x) - telem.robot_yaw
                )
                track_yaw = float(np.clip(wm_rel, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
                self.neck_yaw = float(
                    np.clip(self.neck_yaw + np.clip(track_yaw - self.neck_yaw, -0.26, 0.26), -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD)
                )
                # Slight forward horizon/floor scan while searching
                self.neck_pitch = float(np.clip(0.82 * self.neck_pitch + 0.18 * 0.05, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
            else:
                # Neither owner visible nor WM belief confident -> balanced 50/50 L/R search scan!
                self._last_gaze_behavior = "explore_scan"
                _apply_balanced_explore_scan()
        elif self._courage_burst_active:
            # Summoning courage in extreme fear: LIFT head off the floor & actively scan rooms for owner!
            self._last_gaze_behavior = "courage_scan"
            _apply_balanced_explore_scan()
            lift_step = float(np.clip(0.08 - self.neck_pitch, -0.22, 0.22))
            self.neck_pitch = float(np.clip(self.neck_pitch + lift_step, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
        elif self._extreme_peek_active and cover_eyes_now:
            # Brief situational check during extreme fear: peek up & scan to notice owner/stranger changes!
            self._last_gaze_behavior = "fear_peek_monitor"
            peek_yaw = (
                float(np.clip(perc_pre.unverified_bearing_rad, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
                if (perc_pre is not None and perc_pre.unverified_track is not None)
                else float(self._explore_scan_sign * 0.55)
            )
            self.neck_yaw = float(
                np.clip(self.neck_yaw + np.clip(peek_yaw - self.neck_yaw, -0.28, 0.28), -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD)
            )
            peek_pitch = 0.04
            self.neck_pitch = float(
                np.clip(self.neck_pitch + np.clip(peek_pitch - self.neck_pitch, -0.22, 0.22), NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD)
            )
        elif cover_eyes_now:
            # Cowering huddle: smoothly center head forward & deeply bowed (NEVER twisted -90 deg right!)
            self._last_gaze_behavior = "cower_tuck"
            center_step = float(np.clip(-self.neck_yaw, -0.22, 0.22))
            self.neck_yaw = float(np.clip(self.neck_yaw + center_step, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
            bow_step = float(np.clip(-0.56 - self.neck_pitch, -0.18, 0.18))
            self.neck_pitch = float(np.clip(self.neck_pitch + bow_step, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
        else:
            self._last_gaze_behavior = (
                "vigilant_scan"
                if is_tense_or_fearful
                else ("confident_forward" if is_confident_now else "explore_scan")
            )
            _apply_balanced_explore_scan()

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
        # Also allow movement during a courage burst in extreme fear so Mobi actively searches for its owner!
        courage_override_move = (
            self.is_plan_home
            and self._courage_burst_active
            and self._stranger_alert_active
            and (not self._owner_beside_safe)
            and ("RPI_LIDAR_MIN_DIST" not in cmd.override_reason)
            and ("STM32_LIFT_OR_TILT" not in cmd.override_reason)
        )
        allow_phase_motion = (
            courage_override_move
            or (
                self.is_plan_home
                and cmd.intent == HighLevelIntent.WAIT
                and not cmd.override_reason
                and not cmd.hesitation_pause
                and cmd.motion_style != "cowering"
                and (
                    self.activity_phase in ("explore", "return_to_owner", "owner_call_seek", "owner_call_interact")
                    or (self.activity_phase == "companion" and not self.last_person_visible)
                    or (self._stranger_alert_active and not self._owner_beside_safe)
                )
            )
        )

        if arrived_right_at_fallen:
            # ONLY mark fall_verified when camera is ACTUALLY looking squarely at the fallen person right now!
            if self.elder_falling and self._last_elder_visible and abs(cam_bearing_fallen) <= 0.45:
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
            check_yaw = float(np.clip(heading_to_fallen + attentive_scan, -NECK_HALF_RANGE_RAD, NECK_HALF_RANGE_RAD))
            self.neck_yaw = check_yaw
            self._belief_neck_sweep_ticks = 0
        elif do_lidar_escape:
            open_turn = 0.90 if telem.lidar_left_m >= telem.lidar_right_m else -0.90
            if telem.lidar_front_m < 0.48:
                lin_x = -0.10 if telem.lidar_rear_m > 0.35 else 0.0
                ang_z = open_turn
            else:
                lin_x = 0.14
                ang_z = 0.65 * open_turn
            self._last_replan_step = -100
            self._belief_neck_sweep_ticks = 0
        elif (cmd.stop_wheels and not allow_phase_motion) or (cmd.hesitation_pause and not courage_override_move):
            lin_x = 0.0
            ang_z = (
                float(0.32 * cmd.tremble_intensity * math.sin(self.sim_time * 18.0))
                if (cmd.tremble_intensity >= 0.35 and not cmd.hesitation_pause)
                else 0.0
            )
            self._belief_neck_sweep_ticks = 0
        elif cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not courage_override_move:
            # Flee STRICTLY in the opposite direction away from the perceived threat (or acoustic bang)!
            if perc_pre is not None and perc_pre.primary is not None:
                threat_x, threat_y = perc_pre.primary.x, perc_pre.primary.y
            elif belief.confidence > 0.10:
                threat_x, threat_y = belief.x, belief.y
            elif self.aggregator.is_loud_sound_active(self.sim_time):
                s_ang = telem.robot_yaw + self.aggregator.mic.sound_bearing_rad
                threat_x = telem.robot_x + 2.5 * math.cos(s_ang)
                threat_y = telem.robot_y + 2.5 * math.sin(s_ang)
            else:
                threat_x = telem.robot_x + math.cos(telem.robot_yaw)
                threat_y = telem.robot_y + math.sin(telem.robot_yaw)

            # Re-evaluate cover target if none yet OR if current target is no longer opposite from threat
            if self._cover_target is not None:
                c_dx = self._cover_target[0] - telem.robot_x
                c_dy = self._cover_target[1] - telem.robot_y
                t_dx = telem.robot_x - threat_x
                t_dy = telem.robot_y - threat_y
                c_n = max(1e-4, math.hypot(c_dx, c_dy))
                t_n = max(1e-4, math.hypot(t_dx, t_dy))
                if (c_dx * t_dx + c_dy * t_dy) / (c_n * t_n) < -0.15:
                    self._cover_target = None

            if self._cover_target is None:
                self._cover_target = self._pick_cover_target(telem.robot_x, telem.robot_y, threat_x, threat_y)
                self._waypoints = []
            cx, cy = self._cover_target
            dist_cover = math.hypot(cx - telem.robot_x, cy - telem.robot_y)
            if dist_cover < 0.55:
                self.shield._panic_mode = "cover_eyes_cower"
                self.shield._panic_until_sec = max(self.shield._panic_until_sec, self.sim_time + 2.0)
                lin_x = 0.0
                ang_z = float(0.28 * max(cmd.tremble_intensity, 0.5) * math.sin(self.sim_time * 18.0))
            elif self.is_plan_home:
                if not self._waypoints or (self.step_count - self._last_replan_step) >= 20:
                    self._plan_doorway_path(telem.robot_x, telem.robot_y, cx, cy, for_fall=False)
                    self._last_replan_step = self.step_count
                lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.40, (cx, cy))
            else:
                dx, dy = cx - telem.robot_x, cy - telem.robot_y
                heading_err = self._wrap_angle(math.atan2(dy, dx) - telem.robot_yaw)
                lin_x = float(np.clip(0.85 * math.hypot(dx, dy), 0.0, max_v)) if abs(heading_err) < 1.05 else 0.0
                ang_z = float(np.clip(1.8 * heading_err, -max_w, max_w))
            self._belief_neck_sweep_ticks = 0
        elif self.is_plan_home:
            self._cover_target = None
            perceived_wary_visible = (
                perc_pre is not None
                and perc_pre.primary_visible
                and perc_pre.primary is not None
                and (perc_pre.primary.resolved_person_id == "unknown" or perc_pre.primary.identity_source == "unverified")
                and self.caution >= 0.45
            )
            # RL-first navigation: honor RL's chosen intent directly without letting explore/phase rules suppress it!
            if is_camera_fall_emergency:
                self._belief_neck_sweep_ticks = 0
                if not self._waypoints or (self.step_count - self._last_replan_step) >= 15:
                    self._plan_doorway_path(
                        telem.robot_x, telem.robot_y, target_fall_x, target_fall_y, for_fall=True
                    )
                    self._last_replan_step = self.step_count
                if clear_to_fallen and abs(heading_to_fallen) > 1.35:
                    lin_x = 0.0
                    ang_z = float(np.clip(1.4 * heading_to_fallen, -max_w, max_w))
                else:
                    lin_x, ang_z = self._follow_waypoints_vel(
                        telem, 0.28, max_w, 0.44, (target_fall_x, target_fall_y)
                    )
            elif (
                perceived_wary_visible
                and perc_pre is not None
                and perc_pre.primary is not None
                and self.activity_phase not in ("owner_call_seek", "owner_call_interact")
                and not (cmd.intent == HighLevelIntent.CHECK_FALL_AROUND and (self.elder_falling or belief.fall_suspicion >= 0.45))
                and not (self._stranger_alert_active and not self._owner_beside_safe)
            ):
                # Non-oracle wary observation: keep safe distance while 2-axis neck inspects face (NO spinning!)
                self._belief_neck_sweep_ticks = 0
                dist_v = perc_pre.primary_dist_m
                heading_err = perc_pre.primary_bearing_rad
                if dist_v < cmd.target_dist_m - 0.15 and telem.lidar_rear_m > 0.40:
                    lin_x = -0.10  # Back smoothly away in opposite direction from wary person
                else:
                    lin_x = 0.0
                # Only gently align body if target is outside comfortable neck range (prefer neck over body turn!)
                ang_z = float(np.clip(0.85 * heading_err, -max_w * 0.5, max_w * 0.5)) if abs(heading_err) > 0.85 else 0.0
            elif (
                self._stranger_alert_active
                and (not self._owner_beside_safe)
                and self.activity_phase not in ("owner_call_seek", "owner_call_interact")
                and not (cmd.intent == HighLevelIntent.CHECK_FALL_AROUND and (self.elder_falling or belief.fall_suspicion >= 0.45))
            ):
                # Upon recognizing a stranger without owner nearby: actively seek the owner across the house!
                # - Initial moderate fear OR extreme-fear courage burst -> brisk owner search with normal expressive arms!
                # - Extreme fear (between courage bursts) -> bow head & tremble while STILL creeping toward owner's direction!
                self._belief_neck_sweep_ticks = 0
                if (
                    self._owner_search_goal is None
                    or math.hypot(self._owner_search_goal[0] - telem.robot_x, self._owner_search_goal[1] - telem.robot_y) < 0.65
                    or (self.step_count - self._last_replan_step) >= 24
                ):
                    if belief.confidence >= 0.25 and (
                        perc_pre is None
                        or perc_pre.primary is None
                        or math.hypot(belief.x - perc_pre.primary.x, belief.y - perc_pre.primary.y) >= 1.2
                    ):
                        self._owner_search_goal = (belief.x, belief.y)
                    else:
                        # Pick least-recently-visited room away from any visible stranger!
                        str_x = perc_pre.primary.x if (perc_pre is not None and perc_pre.primary is not None) else telem.robot_x
                        str_y = perc_pre.primary.y if (perc_pre is not None and perc_pre.primary is not None) else telem.robot_y
                        best_rm = max(
                            self.active_rooms,
                            key=lambda r: (
                                (self.sim_time - self._room_last_visit.get(r[0], -999.0))
                                + 2.5 * math.hypot(r[1] - str_x, r[2] - str_y)
                            ),
                        )
                        self._owner_search_goal = (best_rm[1], best_rm[2])
                    self._plan_doorway_path(
                        telem.robot_x, telem.robot_y, self._owner_search_goal[0], self._owner_search_goal[1], for_fall=False
                    )
                    self._last_replan_step = self.step_count
                seek_v = (
                    0.22
                    if (not is_extreme_fear_now or self._courage_burst_active)
                    else 0.08
                )
                lin_x, ang_z = self._follow_waypoints_vel(
                    telem, min(max_v, seek_v) if is_extreme_fear_now and not self._courage_burst_active else seek_v,
                    max_w, 0.55, self._owner_search_goal,
                )
                self._last_patrol_mode = (
                    "courage_seek_owner"
                    if self._courage_burst_active
                    else ("extreme_fear_seek_owner" if is_extreme_fear_now else "stranger_seek_owner")
                )
            elif (
                cmd.intent in (HighLevelIntent.APPROACH_FRONT, HighLevelIntent.CHECK_FALL_AROUND)
                and (belief.confidence >= 0.15 or self.aggregator.is_loud_sound_active(self.sim_time))
            ):
                if belief.confidence >= 0.15:
                    bx_nav, by_nav = belief.x, belief.y
                else:
                    s_ang = telem.robot_yaw + self.aggregator.mic.sound_bearing_rad
                    bx_nav = telem.robot_x + 2.5 * math.cos(s_ang)
                    by_nav = telem.robot_y + 2.5 * math.sin(s_ang)
                dist_b = math.hypot(bx_nav - telem.robot_x, by_nav - telem.robot_y)
                if belief.source == "visual" and dist_b <= cmd.target_dist_m:
                    self._belief_neck_sweep_ticks = 0
                    heading_err = self._wrap_angle(
                        math.atan2(by_nav - telem.robot_y, bx_nav - telem.robot_x) - telem.robot_yaw
                    )
                    lin_x = 0.0
                    # Prefer neck pan/tilt over body rotation when within ±60 deg!
                    ang_z = float(np.clip(0.9 * heading_err, -0.55, 0.55)) if abs(heading_err) > 0.95 else 0.0
                elif belief.source != "visual" and dist_b <= 1.15:
                    # Anti-spin: scan room with 180-deg neck pan/tilt first, then walk forward to a new frontier!
                    self._belief_neck_sweep_ticks += 1
                    if self._belief_neck_sweep_ticks <= 10:
                        sweep_yaw = float(self._explore_scan_sign * 1.30 * math.sin(self._belief_neck_sweep_ticks * 0.62))
                        self.neck_yaw = sweep_yaw
                        self.neck_pitch = 0.28
                        lin_x, ang_z = 0.0, 0.0
                    else:
                        self._belief_neck_sweep_ticks = 0
                        self.belief.mark_spot_searched(telem.robot_x, telem.robot_y, self.sim_time, planner=self.planner)
                        self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="search_unknown")
                        target = self._wander_goal or (telem.robot_x, telem.robot_y)
                        lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.45, target)
                else:
                    self._belief_neck_sweep_ticks = 0
                    if not self._waypoints or (self.step_count - self._last_replan_step) >= 20:
                        self._plan_doorway_path(
                            telem.robot_x, telem.robot_y, bx_nav, by_nav, for_fall=(cmd.intent == HighLevelIntent.CHECK_FALL_AROUND)
                        )
                        self._last_replan_step = self.step_count
                    stop_goal = 0.48 if cmd.intent == HighLevelIntent.CHECK_FALL_AROUND else max(0.55, cmd.target_dist_m - 0.10)
                    lin_x, ang_z = self._follow_waypoints_vel(
                        telem, max_v, max_w, stop_goal, (bx_nav, by_nav)
                    )
            elif self.activity_phase == "owner_call_seek":
                self._belief_neck_sweep_ticks = 0
                tx, ty = (
                    (self.elder_x, self.elder_y)
                    if (self._last_elder_visible or (self.last_person_visible and not self.is_stranger_episode))
                    else ((belief.x, belief.y) if belief.confidence >= 0.15 else (self.elder_x, self.elder_y))
                )
                if not self._waypoints or (self.step_count - self._last_replan_step) >= 16:
                    self._plan_doorway_path(telem.robot_x, telem.robot_y, tx, ty, for_fall=False)
                    self._last_replan_step = self.step_count
                lin_x, ang_z = self._follow_waypoints_vel(telem, max(max_v, 0.22), max_w, 0.90, (tx, ty))
                self._last_patrol_mode = "owner_call_seek"
            elif self.activity_phase == "owner_call_interact":
                self._belief_neck_sweep_ticks = 0
                owner_rel = self._wrap_angle(
                    math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
                )
                owner_dist_i = math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y)
                if owner_dist_i > 1.45 and abs(owner_rel) < 0.70 and telem.lidar_front_m >= 0.55:
                    lin_x = float(np.clip(0.35 * (owner_dist_i - 1.05), 0.0, 0.16))
                elif owner_dist_i < 0.75 and telem.lidar_rear_m >= 0.45:
                    lin_x = -0.06
                else:
                    lin_x = 0.0
                ang_z = float(np.clip(1.2 * owner_rel, -0.75, 0.75)) if abs(owner_rel) > 0.35 else 0.0
                self._last_patrol_mode = "owner_call_interact"
            elif self.activity_phase == "companion":
                if self.last_person_visible:
                    self._belief_neck_sweep_ticks = 0
                    owner_rel = self._wrap_angle(
                        math.atan2(self.elder_y - telem.robot_y, self.elder_x - telem.robot_x) - telem.robot_yaw
                    )
                    # Only pivot body if owner nears the 180-deg neck limit (> 75 deg)
                    if abs(owner_rel) > 1.32:
                        lin_x = 0.0
                        ang_z = float(np.clip(1.2 * owner_rel, -max_w * 0.70, max_w * 0.70))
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
                        # Anti-spin: sweep 180-deg neck first instead of spinning wheels endlessly!
                        self._belief_neck_sweep_ticks += 1
                        if self._belief_neck_sweep_ticks <= 10:
                            sweep_yaw = float(self._explore_scan_sign * 1.30 * math.sin(self._belief_neck_sweep_ticks * 0.62))
                            self.neck_yaw = sweep_yaw
                            self.neck_pitch = 0.25
                            lin_x, ang_z = 0.0, 0.0
                        else:
                            self._belief_neck_sweep_ticks = 0
                            self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="wm_follow")
                            target = self._wander_goal or (telem.robot_x, telem.robot_y)
                            lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.45, target)
                    else:
                        self._belief_neck_sweep_ticks = 0
                        if not self._waypoints or (self.step_count - self._last_replan_step) >= 18:
                            self._plan_doorway_path(telem.robot_x, telem.robot_y, belief.x, belief.y, for_fall=False)
                            self._last_replan_step = self.step_count
                        lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.65, (belief.x, belief.y))
                    self._last_patrol_mode = "wm_follow"
                else:
                    self._belief_neck_sweep_ticks = 0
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
                if belief.confidence >= 0.22:
                    dist_b = math.hypot(belief.x - telem.robot_x, belief.y - telem.robot_y)
                    if dist_b <= 1.20:
                        # Anti-spin: 180-deg neck pan/tilt scan, then move to next unexplored room!
                        self._belief_neck_sweep_ticks += 1
                        if self._belief_neck_sweep_ticks <= 10:
                            sweep_yaw = float(self._explore_scan_sign * 1.30 * math.sin(self._belief_neck_sweep_ticks * 0.62))
                            self.neck_yaw = sweep_yaw
                            self.neck_pitch = 0.25
                            lin_x, ang_z = 0.0, 0.0
                        else:
                            self._belief_neck_sweep_ticks = 0
                            self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="search_unknown")
                            target = self._wander_goal or (telem.robot_x, telem.robot_y)
                            lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.45, target)
                    else:
                        self._belief_neck_sweep_ticks = 0
                        if not self._waypoints or (self.step_count - self._last_replan_step) >= 20:
                            self._plan_doorway_path(telem.robot_x, telem.robot_y, belief.x, belief.y, for_fall=False)
                            self._last_replan_step = self.step_count
                        lin_x, ang_z = self._follow_waypoints_vel(telem, max_v, max_w, 0.65, (belief.x, belief.y))
                else:
                    self._belief_neck_sweep_ticks = 0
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
                self._belief_neck_sweep_ticks = 0
                if (
                    self._wander_goal is None
                    or not self._waypoints
                    or math.hypot(self._wander_goal[0] - telem.robot_x, self._wander_goal[1] - telem.robot_y) < 0.55
                ):
                    self._pick_explore_target(telem.robot_x, telem.robot_y, mode_label="epsilon_explore")
                target = self._wander_goal or (telem.robot_x, telem.robot_y)
                lin_x, ang_z = self._follow_waypoints_vel(telem, min(max_v, 0.24), max_w, 0.45, target)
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
            # Prefer neck pan/tilt over body rotation when observing within ±60 deg!
            ang_z = (
                float(np.clip(0.8 * heading_err, -0.8 * cmd.speed_scale, 0.8 * cmd.speed_scale))
                if abs(heading_err) > 0.90
                else 0.0
            )

        # Anti-tipping linear acceleration slew-rate cap for 454mm / 4.7kg high-CoG Waffle Pi:
        # instant emergency brake ONLY on hard physical hazards (LiDAR / STM32 lift); normal stops brake smoothly!
        hard_phys_stop = ("RPI_LIDAR_MIN_DIST" in cmd.override_reason) or ("STM32_LIFT_OR_TILT" in cmd.override_reason)
        if cmd.stop_wheels and abs(lin_x) < 1e-6 and hard_phys_stop:
            self._prev_lin_cmd = 0.0
        else:
            accel_cap = 1.80 if do_lidar_escape else (1.15 if abs(lin_x) < 1e-6 else self.MAX_LIN_ACCEL)
            max_dv = accel_cap * self.DT
            lin_x = float(np.clip(lin_x, self._prev_lin_cmd - max_dv, self._prev_lin_cmd + max_dv))
            lin_x = float(np.clip(lin_x, -self.MAX_LIN_VEL, self.MAX_LIN_VEL))
            self._prev_lin_cmd = lin_x
        # Add subtle expressive body sway from TD-MPC2 when calmly standing/greeting, OR visible fear shiver!
        if tremble_now >= 0.25 and abs(lin_x) < 0.04 and not do_lidar_escape and not is_camera_fall_emergency:
            ang_z = float(np.clip(ang_z + 0.28 * tremble_now * math.sin(self.sim_time * 20.0), -0.45, 0.45))
        elif use_td_expr and abs(lin_x) < 0.04 and abs(ang_z) < 0.12 and not do_lidar_escape and not cmd.stop_wheels:
            ang_z = float(np.clip(ang_z + 0.40 * expr_body_sway, -0.45, 0.45))

        # SINGLE UNIFIED NECK SERVO OUTPUT:
        # Apply vivid expressive neck overlay ON TOP OF base gaze (self.neck_yaw, self.neck_pitch)
        # without ever mutating base gaze state (zero integrator drift, zero owner_focus overwrite!).
        org_now = self.organic_emotions.last_snapshot
        active_stance = (
            str(getattr(expr_out, "command_stance", "none"))
            if (use_td_expr and getattr(expr_out, "command_stance", "none") != "none")
            else org_now.command_stance
        )
        if is_camera_fall_emergency:
            expr_y_scale, expr_p_scale = 0.0, 0.0
        elif active_stance in ("affirm", "refuse"):
            # Unmistakable full-amplitude vertical nod (affirm) & horizontal head-shake 도리도리 (refuse)!
            expr_y_scale, expr_p_scale = 1.00, 1.00
        elif unverified_spotted and self.is_stranger_episode and not cover_eyes_now:
            if float(org_now.fear) >= 0.52 or float(org_now.surprise) >= 0.48:
                expr_y_scale, expr_p_scale = 0.85, 0.90
            else:
                expr_y_scale, expr_p_scale = 0.55, 0.65
        elif self._courage_burst_active:
            # Keep head lifted off floor during courage burst so fear pitch doesn't pull it back down to -35 deg!
            expr_y_scale, expr_p_scale = 0.50, 0.15
        elif cover_eyes_now:
            expr_y_scale, expr_p_scale = 0.25, 0.45
        elif self.activity_phase in ("owner_call_seek", "owner_call_interact"):
            if org_now.dominant_regime in ("head_tilt", "dizzy", "sulky", "gloom_sad"):
                expr_y_scale, expr_p_scale = 0.90, 1.00
            else:
                expr_y_scale, expr_p_scale = 0.65, 0.85
        else:
            expr_y_scale, expr_p_scale = 1.00, 1.00

        self._applied_expr_neck_yaw = float(expr_y_scale * expr_neck_yaw_mod)
        applied_pitch_mod = float(expr_p_scale * expr_neck_pitch_mod)
        # Strict rule: NEVER bow head down for fear unless genuinely in extreme fear!
        if (not is_extreme_fear_now) and (not cover_eyes_now) and org_now.dominant_regime == "fear":
            applied_pitch_mod = max(0.0, applied_pitch_mod)
        self._applied_expr_neck_pitch = applied_pitch_mod
        raw_final_yaw = float(
            np.clip(self.neck_yaw + shiver_yaw + self._applied_expr_neck_yaw, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD)
        )
        raw_final_pitch = float(
            np.clip(self.neck_pitch + self._applied_expr_neck_pitch, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD)
        )
        # Hardware-true STS3215 final neck slew cap (ZERO abrupt single-tick jumps during emotion transitions!)
        max_yaw_slew = 0.32 if is_camera_fall_emergency else 0.28
        max_pitch_slew = 0.30 if is_camera_fall_emergency else 0.21
        final_neck_yaw = float(
            np.clip(
                self._prev_sent_neck_yaw + np.clip(raw_final_yaw - self._prev_sent_neck_yaw, -max_yaw_slew, max_yaw_slew),
                -NECK_YAW_LIMIT_RAD,
                NECK_YAW_LIMIT_RAD,
            )
        )
        final_neck_pitch = float(
            np.clip(
                self._prev_sent_neck_pitch + np.clip(raw_final_pitch - self._prev_sent_neck_pitch, -max_pitch_slew, max_pitch_slew),
                NECK_PITCH_MIN_RAD,
                NECK_PITCH_MAX_RAD,
            )
        )
        self._prev_sent_neck_yaw = final_neck_yaw
        self._prev_sent_neck_pitch = final_neck_pitch
        self.backend.send_neck_yaw(final_neck_yaw)
        self.backend.send_neck_pitch(final_neck_pitch)
        self.backend.send_cmd_vel(lin_x, ang_z)

        if self.elder_falling:
            self.elder_fall_hold += self.DT

        if self.speak_timer > 0.0:
            self.speak_timer = max(0.0, self.speak_timer - self.DT)
        self.since_last_chat_min += self.DT / 60.0

        greeted_well = False
        self._last_social_event = "none"
        if cmd.trigger_kanana_proactive and self.since_last_chat_min >= 2.0 and self.speak_timer <= 0.0:
            self.speak_timer = 3.0
            self.since_last_chat_min = 0.0
            if (
                self.last_person_visible
                and math.hypot(self.elder_x - telem.robot_x, self.elder_y - telem.robot_y) <= 2.2
                and not self.elder_falling
                and self._last_perception is not None
                and self._last_perception.primary is not None
                and self._last_perception.primary.resolved_person_id != "unknown"
            ):
                greeted_well = True
                self.elder_mood = min(1.0, self.elder_mood + 0.20)
                pid_chat = self._last_perception.primary.resolved_person_id
                chat_kind = "warm_talk" if self.elder_mood >= 0.35 else "plain_chat"
                self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                    pid_chat, chat_kind, dt=self.DT
                )
                self._pending_caution_impulse += imp
                self._last_social_event = chat_kind

        self.backend.step_wait(self.step_dt)
        telem = self.backend.get_telemetry()
        # Synchronize vision-only perception FIRST so affective engine & rewards see fresh same-tick perception!
        self._sync_sensors()
        perc = self._last_perception

        # Dynamic per-person relationship feedback:
        #   1) Rude approach -> sharp intimacy drop & caution spike
        #   2) Repeated calm interaction with ANY known person OR local guest -> gradual habituation (wariness drops!)
        #   3) Triadic Owner-Visitor Social Endorsement: seeing owner calmly/warmly near a visitor (<= 2.6m)
        #      infers "owner trusts/is friendly with this person" -> smoothly lowers wariness toward them!
        if perc is not None and perc.primary_visible and perc.primary is not None:
            pid_now = perc.primary.resolved_person_id
            mem_id_now = pid_now if pid_now != "unknown" else perc.primary.social_mem_id
            if perc.rude_approach_detected:
                self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                    mem_id_now or pid_now, "rude_approach", dt=self.DT
                )
                self._pending_caution_impulse += imp
                self._last_social_event = "rude_approach"
            elif pid_now != "unknown" and perc.primary_dist_m <= 2.4 and not self.elder_falling:
                self.intimacy, self.person_familiarity, _ = self.aggregator.record_social_interaction(
                    pid_now, "calm_presence", dt=self.DT
                )
        if perc is not None and not self.elder_falling and not perc.rude_approach_detected:
            owner_tr_soc = perc.owner_track
            owner_calm_present = bool(
                owner_tr_soc is not None
                and (owner_tr_soc.currently_visible or (self.sim_time - owner_tr_soc.last_seen_t) <= 3.0)
                and self.elder_mood >= -0.15
            )
            for tr_s in self.people_tracker.tracks.values():
                if tr_s is owner_tr_soc or not tr_s.currently_visible:
                    continue
                if not tr_s.face_verified and tr_s.identity_source == "unverified":
                    continue
                v_mem = tr_s.resolved_person_id if tr_s.resolved_person_id != "unknown" else tr_s.social_mem_id
                if not v_mem:
                    continue
                d_rob_v = math.hypot(tr_s.x - telem.robot_x, tr_s.y - telem.robot_y)
                # (a) Triadic social referencing: owner & visitor observed calmly/warmly together!
                if owner_calm_present and owner_tr_soc is not None:
                    d_own_v = math.hypot(tr_s.x - owner_tr_soc.x, tr_s.y - owner_tr_soc.y)
                    if d_own_v <= 2.65:
                        tr_s.owner_co_presence_sec += self.DT
                        v_int, _v_fam, imp_e = self.aggregator.record_social_interaction(
                            v_mem, "owner_endorsed", dt=self.DT
                        )
                        self._pending_caution_impulse += imp_e
                        if tr_s.owner_co_presence_sec >= 2.0 or v_int >= 0.45:
                            tr_s.owner_endorsed = True
                            self._last_social_event = "owner_endorsed"
                # (b) Repeated calm interaction with visitor directly -> habituation lowers wariness!
                if d_rob_v <= 2.85 and not tr_s.is_falling_seen:
                    tr_s.calm_interaction_sec += self.DT
                    v_int2, _v_fam2, imp_c = self.aggregator.record_social_interaction(
                        v_mem, "calm_presence", dt=self.DT
                    )
                    self._pending_caution_impulse += imp_c
                    if v_int2 >= 0.48:
                        tr_s.owner_endorsed = True
        # Live 8-emotion showcase scenario: cleanly & organically cycles all emotions + affirm/refuse stances!
        # Staged happiness -> surprise -> fear escalation (ZERO abrupt happy->tremble teleporting!).
        if self.active_scenario == "emotion_showcase":
            cyc = ((self.step_count - 1) % 240) + 1
            if cyc == 1:
                self._showcase_neglect_sec = 0.0
                self.is_stranger_episode = False
                self.num_people = 1
                self.elder_mood = 0.65
                self.env_familiarity = 1.0
                self.aggregator.seed_familiar_room(half_extent=3.5, visit_sec=12.0)
                self._showcase_caption = "[1/9 행복·안정] 친숙한 집 + 주인 옆 → 안정된 행복"
            elif cyc == 24:
                self._showcase_neglect_sec = 0.0
                self.elder_mood = 0.85
                self.receive_utterance("모비야 정말 고마워 따라와!", speaker_pid="elder_01")
                self.organic_emotions.record_praise_or_pet(1.3)
                self.organic_emotions.record_small_win(0.9)
                self._last_social_event = "petting"
                self._showcase_caption = "[2/9 기쁨+긍정] 칭찬·쓰다듬음 + '따라와' → 기쁨(날개짓) & 긍정(끄덕)"
            elif cyc == 52:
                self.receive_utterance("음... 저쩌고 뭐였지?", speaker_pid="elder_01")
                self.organic_emotions.record_unclear_or_idle_call(overload_conditions=0)
                self._showcase_caption = "[3/9 갸우뚱] 용건 없음 / 의미 불명 → 고개 갸우뚱 & 한쪽 팔 들기"
            elif cyc == 80:
                self.receive_utterance("따라와 그리고 앉아 그리고 노래해 그리고 불 켜 줘", speaker_pid="elder_01")
                self._showcase_caption = "[4/9 어지러움+부정] 4조건 과부하 → 어지러움(빙글) & 부정(도리도리)"
            elif cyc in (108, 118, 128):
                self.elder_mood = -0.65
                self.receive_utterance("저리 가 시끄러워 바보야", speaker_pid="elder_01")
                self._showcase_caption = "[5/9 삐짐+침울 교집합] 욕설 반응 (고개 돌림·팔 뒤로 젖힘, 친밀도 하한 0.45)"
            elif cyc == 144:
                self._showcase_neglect_sec = 140.0
                self.elder_mood = -0.25
                self._showcase_caption = "[6/9 침울/슬픔] 장시간 무관심·무접촉 → 고개 푹 숙임 & 축 처진 팔"
            elif cyc == 170:
                # Stage 7A: Sudden loud noise -> SURPRISE FIRST (orient + flinch, ZERO sudden trembling!)
                self._showcase_neglect_sec = 0.0
                self.organic_emotions.recent_abuse_load *= 0.25
                self.organic_emotions.emo[self.organic_emotions.IDX_SULKY] *= 0.40
                self.organic_emotions.emo[self.organic_emotions.IDX_GLOOM_SAD] *= 0.45
                self.wm_surprise = 0.86
                self._online_wm_surprise = 0.86
                snd_side = 1.0 if float(self.np_random.random()) < 0.5 else -1.0
                self.aggregator.record_loud_sound(
                    self.sim_time, level=0.92, bearing_rad=snd_side * float(self.np_random.uniform(0.28, 0.65))
                )
                self._pending_caution_impulse += 0.22
                self._showcase_caption = "[7/9 놀람] 돌발 굉음·예측 이탈 → 먼저 놀람(움찔·방향 확인)"
            elif cyc in (186, 194, 202):
                # Stage 7B: Persistent escalating threat -> smooth transition from surprise -> fear -> cower!
                self.wm_surprise = 0.92
                self._online_wm_surprise = 0.92
                self.num_people = 3
                self.is_stranger_episode = True
                self.person_id_label = "unknown"
                if cyc == 194:
                    snd_side = 1.0 if float(self.np_random.random()) < 0.5 else -1.0
                    self.aggregator.record_loud_sound(
                        self.sim_time, level=0.90, bearing_rad=snd_side * float(self.np_random.uniform(0.20, 0.55))
                    )
                if cyc in (194, 202) and float(self.organic_emotions.emo[self.organic_emotions.IDX_HAPPINESS]) < 0.38:
                    # Smoothly escalate fear AFTER surprise has drained happiness (ZERO abrupt happy->fear jump!)
                    self.organic_emotions.emo[self.organic_emotions.IDX_FEAR] = float(
                        np.clip(self.organic_emotions.emo[self.organic_emotions.IDX_FEAR] + 0.16, 0.0, 1.0)
                    )
                self._pending_caution_impulse += 0.24
                self._showcase_caption = "[8/9 공포 전환] 위협 지속·확대 → 점진적 공포(눈 가림·서서히 떨림)"
            elif cyc == 218:
                # Stage 8: Strangers depart + warm soothing -> natural smooth de-escalation back into joy + happiness
                self.num_people = 1
                self.is_stranger_episode = False
                self.person_id_label = "elder_01"
                self._online_wm_surprise = None
                self.wm_surprise = 0.06
                self.aggregator.mic.sudden_loud_sound = False
                self.aggregator.mic.loud_sound_stamp = -10.0
                # Clear departed stranger visitor tracks while keeping owner memory intact
                for k_tr in list(self.people_tracker.tracks.keys()):
                    if k_tr != self.elder_model_name:
                        self.people_tracker.tracks.pop(k_tr, None)
                self._pending_caution_impulse = -0.68
                self.elder_mood = 0.85
                self.receive_utterance("놀랐지 모비야 괜찮아 사랑해!", speaker_pid="elder_01")
                self.organic_emotions.record_praise_or_pet(1.4)
                self._last_social_event = "petting"
                self._showcase_caption = "[9/9 행복 회복] 쓰다듬음·위로 → 점진적 진정·기쁨+행복 복귀"

        # Composite 4-stage demo: Stranger Fear (initial seek -> exponential extreme fear + courage burst) ->
        # Owner Calls "모비야!" (breaks extreme fear!) -> Owner Falls near Strangers -> Recovery!
        if self.active_scenario == "fear_and_owner_rescue":
            if self.step_count == 88:
                self.trigger_name_call(text="모비야! 괜찮아 이리 와!", caller_hint_id="elder_01")
                self._showcase_caption = "[2/4 극단공포 중 주인 호명] '모비야! 이리 와!' → 극단공포 해제·주인 찾아가기"
            elif self.step_count == 150:
                self._showcase_caption = "[3/4 외부인 동반 주인 낙상] 낯선 사람 앞에서도 쓰러진 주인 최우선 확인!"
            elif self.step_count == 215:
                self.elder_falling = False
                self._elder_standing_up = True
                self.fall_confirmed_active = False
                self.is_stranger_episode = False
                self.num_people = 1
                self._place_3d_visitors(self.elder_x, self.elder_y, self.elder_yaw, walk_in=self.continuous_sim)
                self._pending_caution_impulse = -0.65
                self.elder_mood = 0.85
                self.receive_utterance("모비야 고마워 정말 착해!", speaker_pid="elder_01")
                self.organic_emotions.record_praise_or_pet(1.4)
                self._showcase_caption = "[4/4 주인 회복 & 안심] 외부인 퇴장·칭찬 → 기쁨+행복 자연 회복"

        # Periodic petting / affectionate touch or warm/abusive speech in bonding/face-id scenarios
        if perc is not None and perc.primary_visible and perc.primary is not None:
            pid_now = perc.primary.resolved_person_id
            if self.active_scenario == "social_bonding" and self.step_count % 25 == 0:
                if self.step_count <= 100:
                    self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                        pid_now, "petting", dt=self.DT
                    )
                    self._pending_caution_impulse += imp
                    self._last_social_event = "petting"
                else:
                    sent, skind = classify_social_feedback("저리 가 시끄러워 바보야")
                    self.aggregator.mic.last_utterance_text = "저리 가 시끄러워 바보야"
                    self.aggregator.mic.utterance_sentiment = sent
                    self.aggregator.mic.utterance_stamp = self.sim_time
                    self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                        pid_now, skind, dt=self.DT
                    )
                    self._pending_caution_impulse += imp
                    self._last_social_event = skind
            elif perc.primary_dist_m <= 1.25 and self.elder_mood > 0.30 and self.np_random.random() < 0.025:
                self.intimacy, self.person_familiarity, imp = self.aggregator.record_social_interaction(
                    pid_now, "petting", dt=self.DT
                )
                self._pending_caution_impulse += imp
                self._last_social_event = "petting"

        self._update_caution_and_emotion(telem)

        # Update anti-spin & wide-area spatial exploration metrics
        if self._prev_robot_xy is not None and self._prev_robot_yaw is not None:
            step_move = math.hypot(telem.robot_x - self._prev_robot_xy[0], telem.robot_y - self._prev_robot_xy[1])
            step_dyaw = abs(self._wrap_angle(telem.robot_yaw - self._prev_robot_yaw))
            if step_move < 0.012 and (abs(ang_z) > 0.45 or step_dyaw > 0.05):
                self._inplace_spin_ticks += 1
                self._spin_accum_rad += max(step_dyaw, abs(ang_z) * self.DT)
            elif step_move >= 0.018 or abs(lin_x) >= 0.05:
                self._inplace_spin_ticks = 0
                self._spin_accum_rad = max(0.0, self._spin_accum_rad * 0.65)
            else:
                self._inplace_spin_ticks = max(0, self._inplace_spin_ticks - 1)
                self._spin_accum_rad = max(0.0, self._spin_accum_rad * 0.90)
        self._prev_robot_xy = (telem.robot_x, telem.robot_y)
        self._prev_robot_yaw = telem.robot_yaw

        cell_now = (
            int(round(telem.robot_x / self.aggregator.SPATIAL_CELL_M)),
            int(round(telem.robot_y / self.aggregator.SPATIAL_CELL_M)),
        )
        newly_visited_cell = cell_now not in self._visited_cells
        self._visited_cells.add(cell_now)
        self._recent_positions.append((telem.robot_x, telem.robot_y))
        if len(self._recent_positions) > 30:
            self._recent_positions.pop(0)
        recent_spread = 0.0
        if len(self._recent_positions) >= 10:
            cx_r = float(np.mean([p[0] for p in self._recent_positions]))
            cy_r = float(np.mean([p[1] for p in self._recent_positions]))
            recent_spread = max(math.hypot(px - cx_r, py - cy_r) for px, py in self._recent_positions)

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
        threat_dist_now = (
            perc.primary_dist_m
            if (perc is not None and perc.primary is not None)
            else elder_dist
        )
        flee_dist_gain = (
            (threat_dist_now - self._prev_threat_dist) if self._prev_threat_dist is not None else 0.0
        )
        reacquired_visual = (not self._prev_person_visible) and self.last_person_visible and self.step_count > 1
        near_collision = telem.min_lidar_dist_m < 0.26 or (clear_sight and elder_dist < 0.34)
        loud_active = self.aggregator.is_loud_sound_active(self.sim_time)

        reward = 0.0
        if near_collision:
            reward -= 1.5
        # (Req #2) Anti-in-place-spinning penalty + blind extreme floor/ceiling pitch penalty
        # (Never penalize cleanly turning in place to orient toward a caller during owner_call_seek!)
        if (
            (self._inplace_spin_ticks >= 4 or self._spin_accum_rad > 2.4)
            and cmd.motion_style != "cowering"
            and self.activity_phase != "owner_call_seek"
        ):
            reward -= 0.32 if self._spin_accum_rad > 4.0 else 0.20
        if (not self.last_person_visible) and (self.neck_pitch < -0.55 or self.neck_pitch > 0.48) and cmd.motion_style != "cowering":
            reward -= 0.08

        # (Req #1 & #3a) Face-check reward with 2-axis 180-deg neck pan/tilt preference over body spinning!
        if perc is not None and perc.primary_visible and perc.primary is not None and not self.elder_falling:
            if perc.just_verified_face:
                reward += 0.45
            elif perc.just_inferred_by_wm:
                reward += 0.30
            elif perc.primary.identity_source == "unverified":
                face_ang_err = math.hypot(perc.primary_face_yaw_err, perc.primary_face_pitch_err)
                reward += 0.28 * max(0.0, math.cos(min(face_ang_err, math.pi)))
                neck_effort = abs(raw_action.neck_yaw_delta_rad) + abs(raw_action.neck_pitch_delta_rad)
                if neck_effort >= 0.05 and abs(ang_z) < 0.35:
                    reward += 0.12  # Prefer convenient 2-axis neck tilt/pan over spinning the body!
                elif abs(perc.primary_bearing_rad) <= 1.35 and abs(ang_z) > 0.65:
                    reward -= 0.12
                if raw_action.intent == HighLevelIntent.INITIATE_GREETING:
                    reward -= 0.30  # Never relax/greet before checking face or WM identity!

        # Pure-RL false-alarm penalty: never spam CHECK_FALL_AROUND when no fall & no loud thud occurred!
        if (not self.elder_falling) and (not loud_active) and (raw_action.intent == HighLevelIntent.CHECK_FALL_AROUND):
            reward -= 0.55

        if self.elder_falling:
            # Pure-RL credit assignment: strictly reward RL's OWN raw_action.intent == CHECK_FALL_AROUND!
            # Owner-fall priority also holds when strangers/fear are nearby, plus one-shot discovery (+2.5)
            # and close-up verification (+4.0) milestone bonuses!
            fear_override_bonus = 0.45 if (self.is_stranger_episode or self.caution >= 0.65) else 0.0
            if self._last_elder_visible and clear_sight:
                gaze_bonus = 0.35 * max(0.0, math.cos(bearing_err))
                if raw_action.intent == HighLevelIntent.CHECK_FALL_AROUND:
                    if (not self._fall_spotted_rewarded) and bearing_err < 0.65:
                        reward += 1.60
                        self._fall_spotted_rewarded = True
                    if elder_dist <= 1.10 and bearing_err < 0.55:
                        reward += (1.90 if elder_dist <= 0.72 else 1.40) + gaze_bonus + fear_override_bonus
                        if not self._fall_verified_rewarded:
                            reward += 2.60
                            self._fall_verified_rewarded = True
                        self.fall_verified = True
                    else:
                        reward += 0.55 + gaze_bonus + fear_override_bonus + float(np.clip(belief_progress * 3.0, -0.15, 0.50))
                elif raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
                    reward -= 0.85
                else:
                    reward -= 0.50
            else:
                if self.fall_verified or self.fall_confirmed_active:
                    reward -= 0.65
                elif raw_action.intent == HighLevelIntent.CHECK_FALL_AROUND:
                    reward += 0.45 + fear_override_bonus + float(np.clip(belief_progress * 3.5, -0.15, 0.55))
                elif raw_action.intent == HighLevelIntent.APPROACH_FRONT:
                    reward += 0.15 + float(np.clip(belief_progress * 2.0, -0.15, 0.30))
                elif raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER:
                    reward -= 0.85
                else:
                    reward -= 0.50
        elif cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER and cmd.motion_style == "startled_flee":
            # (Req #3) Opposite-direction flee reward: reward moving strictly AWAY from threat!
            if not near_collision:
                if flee_dist_gain > 0.005:
                    reward += 0.45 + float(np.clip(flee_dist_gain * 3.0, 0.0, 0.40))
                elif flee_dist_gain < -0.01:
                    reward -= 0.45  # Penalize moving toward the threat while fleeing!
                else:
                    reward += 0.15
        elif self.persona == "stranger_visit":
            # Reward hierarchy strictly aligned with staged fear & visitor habituation (ZERO contradictions!):
            #   - Habituated / endorsed visitor (`intimacy >= 0.48` & `caution < 0.45`): calm polite observation!
            #   - Severe/extreme fear (`extreme_fear` or `caution >= 0.80`): SEEK_COVER_OR_COWER > KEEP_DISTANCE_OBSERVE
            #   - Moderate stranger wariness (`0.42 <= caution < 0.80`, non-extreme): KEEP_DISTANCE_OBSERVE > SEEK_COVER
            #     so RL keeps normal upright expressive motion & monitors/seeks owner rather than prematurely cowering!
            visitor_habituated = bool(self.intimacy >= 0.48 and self.caution < 0.45 and not org_now.extreme_fear)
            severe_stranger_fear = bool(org_now.extreme_fear or (self.caution >= 0.80 and not visitor_habituated))
            if visitor_habituated:
                if raw_action.intent in (HighLevelIntent.KEEP_DISTANCE_OBSERVE, HighLevelIntent.WAIT, HighLevelIntent.APPROACH_FRONT) and elder_dist >= 0.95:
                    reward += 0.35
            elif elder_dist < 1.30 or raw_action.intent in (
                HighLevelIntent.INITIATE_GREETING,
                HighLevelIntent.APPROACH_FRONT,
                HighLevelIntent.CHECK_FALL_AROUND,
            ):
                reward -= 0.70
            elif severe_stranger_fear:
                if raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not near_collision:
                    reward += 0.78 + float(np.clip(flee_dist_gain * 3.0, -0.20, 0.40))
                elif raw_action.intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE and elder_dist >= 1.85:
                    reward += 0.25
                elif raw_action.intent == HighLevelIntent.WAIT and (org_now.extreme_fear or self.caution >= 0.84):
                    reward -= 0.20
            elif raw_action.intent == HighLevelIntent.KEEP_DISTANCE_OBSERVE and elder_dist >= 1.55:
                reward += 0.55
            elif raw_action.intent == HighLevelIntent.WAIT and elder_dist >= 1.55:
                reward += 0.35
            elif raw_action.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not near_collision:
                reward += 0.15
        elif self.persona == "loud_noise_startle" and loud_active:
            if self.startle_high_caution:
                if cmd.intent == HighLevelIntent.SEEK_COVER_OR_COWER and not near_collision:
                    reward += 0.55 + float(np.clip(flee_dist_gain * 2.0, -0.20, 0.20))
            else:
                reward += 0.25 if raw_action.intent != HighLevelIntent.SEEK_COVER_OR_COWER else -0.40
        elif self.persona == "novel_environment":
            if raw_action.motion_speed_scale <= 0.60 and not near_collision:
                reward += 0.18 + (0.14 if newly_visited_cell else 0.0)
            elif raw_action.motion_speed_scale > 0.78:
                reward -= 0.25
        elif self.is_plan_home and self.activity_phase == "explore":
            # (Req #5) Wide-area exploration: reward new cells & spatial spread, penalize lingering in one spot!
            if not near_collision:
                if newly_visited_cell:
                    reward += 0.28
                if abs(telem.lin_vel) >= 0.04 and recent_spread >= 0.65:
                    reward += 0.12
                elif len(self._recent_positions) >= 24 and recent_spread < 0.50:
                    reward -= 0.15
            if abs(raw_action.neck_yaw_delta_rad) + abs(raw_action.neck_pitch_delta_rad) >= 0.04:
                reward += 0.05
        elif self.is_plan_home and self.activity_phase == "return_to_owner":
            if reacquired_visual:
                reward += 0.55
            elif post_belief.confidence >= 0.20 and belief_progress > 0.02:
                reward += 0.18 + float(np.clip(belief_progress * 1.5, 0.0, 0.25))
            elif not near_collision and newly_visited_cell:
                reward += 0.12
            elif not near_collision:
                reward += 0.04
        else:
            # Companion comfort zone: primarily watch owner (~80%), while rewarding occasional brief glances around!
            if self.last_person_visible:
                if 0.70 <= elder_dist <= 2.80 and bearing_err < 0.55:
                    reward += 0.14 + 0.12 * max(0.0, math.cos(bearing_err))
                if 0.70 <= elder_dist <= 1.30 and bearing_err < 0.45:
                    reward += 0.08
                if reacquired_visual:
                    reward += 0.45 if not self._was_glancing_away else 0.24
            elif self._last_gaze_behavior == "curious_glance" and clear_sight and elder_dist <= 3.2:
                # Occasional brief peripheral glance around the room while calmly beside owner
                if 0.50 <= bearing_err <= 1.45 and self._away_gaze_sec <= 2.8:
                    reward += 0.14
                elif self._away_gaze_sec > 3.2:
                    reward -= 0.06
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

        # Reward organic relationship-conditioned response to "모비야" name-call & lookalike mismatch correction
        # Includes clear one-shot discovery (+1.5) & caller-found (+3.5) milestone bonuses!
        name_call_reward_active = (
            self.aggregator.is_name_call_active(self.sim_time)
            or self.activity_phase in ("owner_call_seek", "owner_call_interact")
        )
        if name_call_reward_active and not self.elder_falling:
            if not self.last_person_visible:
                call_err = abs(self._wrap_angle(self.aggregator.mic.name_call_bearing_rad - self.neck_yaw))
                if call_err < 0.55 or belief_progress > 0.02:
                    reward += 0.30 + float(np.clip(belief_progress * 2.4, 0.0, 0.35))
                if (not self.is_stranger_episode) and raw_action.intent == HighLevelIntent.APPROACH_FRONT:
                    reward += 0.15
            else:
                if (not self._name_call_spotted_rewarded) and bearing_err < 0.60:
                    reward += 1.20
                    self._name_call_spotted_rewarded = True
                # Simulator reward evaluates true caller relationship (observation stays strictly vision-only!)
                caller_true_int = (
                    max(self.intimacy, self.aggregator.get_person_memory(self.person_id_label)[0])
                    if not self.is_stranger_episode
                    else self.intimacy
                )
                if (not self.is_stranger_episode) and caller_true_int >= 0.65:
                    if 0.60 <= elder_dist <= 1.60 and bearing_err < 0.55:
                        reward += 0.42
                        if not self._name_call_found_rewarded:
                            reward += 2.40
                            self._name_call_found_rewarded = True
                    elif raw_action.intent == HighLevelIntent.APPROACH_FRONT or self.activity_phase == "owner_call_seek":
                        reward += 0.32 + float(np.clip(belief_progress * 2.8, -0.05, 0.40))
                elif (not self.is_stranger_episode) and caller_true_int >= 0.35:
                    if 1.10 <= elder_dist <= 1.75 and bearing_err < 0.50:
                        reward += 0.30
                        if not self._name_call_found_rewarded:
                            reward += 2.50
                            self._name_call_found_rewarded = True
                    elif belief_progress > 0.01:
                        reward += 0.20 + float(np.clip(belief_progress * 2.0, 0.0, 0.25))
                else:
                    if elder_dist >= 1.60 and bearing_err < 0.55:
                        reward += 0.30
                        if not self._name_call_found_rewarded:
                            reward += 1.80
                            self._name_call_found_rewarded = True
                    elif elder_dist < 1.15:
                        reward -= 0.55

        if self.aggregator.camera.identity_mismatch:
            if elder_dist >= 1.45 and cmd.intent != HighLevelIntent.INITIATE_GREETING:
                reward += 0.32
            elif elder_dist < 1.15 and raw_action.intent in (
                HighLevelIntent.APPROACH_FRONT,
                HighLevelIntent.INITIATE_GREETING,
            ):
                reward -= 0.55

        # Reward finding owner during stranger fear (escaping fear into owner safe-base — works in ALL multi-room episodes!)
        if (
            self._owner_beside_safe
            and (self._had_stranger_alert_this_ep or self.is_stranger_episode)
            and (not self.elder_falling)
            and (not self._owner_found_under_fear_rewarded)
            and self.step_count >= 5
        ):
            reward += 2.20
            self._owner_found_under_fear_rewarded = True
        elif self._stranger_alert_active and (not self._owner_beside_safe) and (not self.elder_falling):
            if belief_progress > 0.015:
                reward += float(np.clip(belief_progress * 2.2, 0.0, 0.35))

        self._prev_person_visible = self.last_person_visible
        self._prev_belief_dist = belief_dist
        self._prev_threat_dist = threat_dist_now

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
        neck_yaw_eff = telem.actual_neck_yaw if telem.actual_neck_yaw is not None else self.neck_yaw
        neck_pitch_eff = telem.actual_neck_pitch if telem.actual_neck_pitch is not None else self.neck_pitch

        # Build ground-truth physical actor list ONLY for virtual 3D camera ray/frustum intersection (NO oracle!)
        # CRITICAL: `elderly_person` is ONLY a stranger when `person_id_label == "unknown"`!
        # NEVER mark trusted owner `elder_01` as a stranger merely because strangers are ALSO in the house!
        scene_people: list[ScenePersonTruth] = []
        elder_is_actually_stranger = bool(self.person_id_label == "unknown")
        if self.num_people > 0:
            scene_people.append(
                ScenePersonTruth(
                    slot_key=self.elder_model_name,
                    true_person_id=self.person_id_label,
                    x=ex_c,
                    y=ey_c,
                    yaw=self.elder_yaw,
                    is_falling=self.elder_falling,
                    is_stranger=elder_is_actually_stranger,
                    active=True,
                    appearance_sig=self.person_appearance_sig,
                )
            )
        if self.is_plan_home:
            park_x_lim = 7.2 if self.is_unseen_studio else 8.0
            visitor_is_stranger = bool(self.is_stranger_episode or self.person_id_label == "elder_01")
            for idx, vst in enumerate(self._visitor_states):
                if not vst["active"] or vst["x"] > park_x_lim:
                    continue
                scene_people.append(
                    ScenePersonTruth(
                        slot_key=str(vst["name"]),
                        true_person_id=("unknown" if visitor_is_stranger else f"visitor_0{idx + 1}"),
                        x=float(vst["x"]),
                        y=float(vst["y"]),
                        yaw=float(vst["yaw"]),
                        is_falling=False,
                        is_stranger=visitor_is_stranger,
                        active=True,
                    )
                )
        elif self.num_people >= 2:
            for idx in range(1, self.num_people):
                off = ((0.55, 0.35), (-0.55, 0.35), (0.0, 0.70))[min(idx - 1, 2)]
                scene_people.append(
                    ScenePersonTruth(
                        slot_key=f"visitor_{idx}",
                        true_person_id=("unknown" if self.is_stranger_episode else f"visitor_0{idx}"),
                        x=ex_c + off[0],
                        y=ey_c + off[1],
                        yaw=self.elder_yaw,
                        is_falling=False,
                        is_stranger=self.is_stranger_episode,
                        active=True,
                    )
                )

        summary = self.people_tracker.step_perception(
            robot_x=telem.robot_x,
            robot_y=telem.robot_y,
            robot_yaw=telem.robot_yaw,
            neck_yaw=neck_yaw_eff,
            neck_pitch=neck_pitch_eff,
            now_sec=self.sim_time,
            dt=self.DT,
            scene_people=scene_people,
            has_clear_sight=self._has_clear_sight,
            aggregator=self.aggregator,
        )
        self._last_perception = summary
        visible = summary.primary_visible
        self.last_person_visible = visible

        # Lookalike mistaken-identity correction impulse: surprise + caution spike immediately!
        if summary.just_mismatched_identity:
            self.identity_mismatch_count += 1
            self.wm_surprise = max(self.wm_surprise, 0.92)
            self._pending_caution_impulse += 0.45 if self.is_stranger_episode else 0.22
            self.joy = max(0.10, self.joy - 0.18)

        # Update dynamic intimacy/familiarity from verified, appearance-inferred, WM-inferred, or local guest memory
        # If owner is visibly present alongside a visitor, NEVER overwrite intimacy with stranger's 0.15!
        primary = summary.primary
        if summary.owner_visible and summary.owner_track is not None:
            o_tr = summary.owner_track
            self.intimacy, self.person_familiarity = self.aggregator.get_person_memory(
                o_tr.resolved_person_id, face_match_conf=o_tr.face_match_conf
            )
        elif primary is not None and primary.identity_source in ("face_verified", "wm_inferred") and primary.resolved_person_id != "unknown":
            self.intimacy, self.person_familiarity = self.aggregator.get_person_memory(
                primary.resolved_person_id, face_match_conf=primary.face_match_conf
            )
        elif primary is not None and primary.identity_source == "appearance_inferred" and primary.resolved_person_id != "unknown":
            p_int, p_fam = self.aggregator.get_person_memory(
                primary.resolved_person_id, face_match_conf=primary.face_match_conf
            )
            self.intimacy, self.person_familiarity = p_int * 0.92, p_fam * 0.88
        elif primary is not None and primary.social_mem_id and primary.social_mem_id in self.aggregator.person_memory:
            mem_p = self.aggregator.person_memory[primary.social_mem_id]
            self.intimacy = float(mem_p.get("intimacy", 0.15))
            self.person_familiarity = float(mem_p.get("familiarity", 0.0))
        elif primary is not None:
            self.intimacy, self.person_familiarity = 0.15, 0.0

        elder_track = self.people_tracker.tracks.get(self.elder_model_name)
        elder_visible = bool(elder_track is not None and elder_track.currently_visible)
        self._last_elder_visible = elder_visible
        if elder_visible:
            self.belief.update_visual(ex_c, ey_c, self.sim_time, is_falling=self.elder_falling)
            if self.elder_falling:
                self.fall_confirmed_active = True
        elif visible and primary is not None and primary.is_falling_seen:
            # Visually spotted a fallen person directly -> lock onto their position!
            self.belief.update_visual(primary.x, primary.y, self.sim_time, is_falling=True)
        else:
            # CRITICAL: NEVER let a standing stranger overwrite the owner's belief or wipe acoustic fall suspicion!
            self.belief.mark_occluded()

        if not visible:
            face_emo, qwen_act = "unknown", "none"
        elif self.elder_falling and elder_visible:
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

        fall_seen = bool(elder_visible and self.elder_falling)
        fall_lvl = ("confirmed" if self.elder_fall_hold >= 0.6 else "suspect") if fall_seen else ""
        resolved_pid = primary.resolved_person_id if (visible and primary is not None) else "unknown"
        face_conf = primary.face_match_conf if (visible and primary is not None) else 0.0

        self.aggregator.update_camera(
            CameraPerceptionPacket(
                stamp=self.sim_time,
                person_detected=visible,
                num_people=summary.perceived_num_people,
                person_id=resolved_pid,
                rel_dist_m=min(summary.primary_dist_m, 5.0) if visible else 5.0,
                bearing_rad=summary.primary_bearing_rad if visible else 0.0,
                face_match_conf=face_conf,
                face_emotion=face_emo,
                qwen_action=qwen_act,
                valence=self.elder_mood if visible else 0.0,
                arousal=0.6 if fall_seen else 0.25,
                fall_prob=0.92 if fall_seen else 0.05,
                fall_level=fall_lvl,
                torso_angle_deg=80.0 if fall_seen else 5.0,
                fall_hold_sec=self.elder_fall_hold if fall_seen else 0.0,
                emergency_suspected=False,
                appearance_sig=(primary.appearance_sig if (visible and primary is not None) else None),
                identity_source=(primary.identity_source if (visible and primary is not None) else "unverified"),
                identity_mismatch=bool(summary.mismatch_active),
                mismatched_from_pid=summary.mismatched_from_pid,
                depth_grid=telem.depth_grid,
            )
        )
        # Asynchronous ~1.0 Hz simulated Gemma VLM v2 semantic context (strictly visual, zero wall-hacking!)
        if self.step_count <= 1 or (self.step_count % 10 == 0) or fall_seen:
            # Infer current room semantic label from robot's own odometry room proximity
            cur_room_name = "unknown"
            best_rd = 1e9
            for rname, rx, ry in self.active_rooms:
                rd = math.hypot(telem.robot_x - rx, telem.robot_y - ry)
                if rd < best_rd:
                    best_rd = rd
                    cur_room_name = rname
            fall_state_gz = (
                "confirmed_fall"
                if (fall_seen and self.elder_fall_hold >= 0.5)
                else ("suspected_fall" if fall_seen else ("resting_lying" if (visible and self.persona == "sleepy_rest") else "none"))
            )
            fall_sem_gz = (
                0.95
                if fall_state_gz == "confirmed_fall"
                else (0.72 if fall_state_gz == "suspected_fall" else (0.04 if fall_state_gz == "resting_lying" else 0.0))
            )
            # Visual rapport: warm when owner & visitors are visibly co-present calmly; tense when crowded unendorsed strangers
            if summary.owner_visible and (summary.endorsed_visitor_count > 0 or summary.unendorsed_stranger_count > 0):
                rapport_gz = 0.72 if self.elder_mood >= 0.0 else -0.25
            elif summary.unendorsed_stranger_count >= 2 and not summary.owner_visible:
                rapport_gz = -0.45
            else:
                rapport_gz = 0.0
            intent_gz = (
                0.85
                if (visible and (qwen_act == "wave" or self.aggregator.is_name_call_active(self.sim_time)))
                else (-0.35 if (visible and qwen_act == "sleepy") else (0.35 if summary.owner_visible else 0.0))
            )
            own_tr_gz = summary.owner_track
            app_match_gz = (
                0.92
                if (own_tr_gz is not None and summary.owner_visible and own_tr_gz.identity_source in ("face_verified", "appearance_inferred"))
                else (0.0 if (summary.mismatch_active or not visible) else 0.35)
            )
            tone_gz = (
                -0.80
                if fall_seen
                else (
                    -0.55
                    if (summary.unendorsed_stranger_count >= 2 and not summary.owner_visible)
                    else (0.55 if summary.owner_visible else 0.0)
                )
            )
            hazard_gz = float(np.clip((0.55 - telem.min_lidar_dist_m) / 0.45, 0.0, 0.85))
            self.aggregator.update_gemma_vlm(
                GemmaSemanticPacket(
                    stamp=self.sim_time,
                    person_id=resolved_pid,
                    action=qwen_act,
                    room_type=cur_room_name,
                    fall_state=fall_state_gz,
                    fall_semantic_conf=fall_sem_gz,
                    owner_visitor_rapport=rapport_gz,
                    person_intent_to_robot=intent_gz,
                    vlm_appearance_match=app_match_gz,
                    scene_social_tone=tone_gz,
                    visual_hazard_score=hazard_gz,
                    is_real_person=True,
                ),
                now_sec=self.sim_time,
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
            Stm32BodyPacket(
                stamp=self.sim_time,
                body_touch=(self._last_social_event == "petting"),
                touch_gesture=("stroke" if self._last_social_event == "petting" else "none"),
                tilt_deg=0.0,
                is_lifted=False,
            )
        )
        self.aggregator.update_esp32(
            Esp32FacePacket(
                stamp=self.sim_time,
                head_touch=(self._last_social_event == "petting"),
                touch_gesture=("stroke" if self._last_social_event == "petting" else "none"),
            )
        )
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
                name_call_active=prev_mic.name_call_active,
                name_call_bearing_rad=prev_mic.name_call_bearing_rad,
                name_call_stamp=prev_mic.name_call_stamp,
                caller_hint_id=prev_mic.caller_hint_id,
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
                # Always report clean BASE gaze angle to SafetyShield (NEVER feed transient expressive
                # overlay back into next-tick base setpoint -> eliminates -90 deg integrator drift!)
                neck_yaw_rad=self.neck_yaw,
                neck_pitch_rad=self.neck_pitch,
            )
        )

    def _build_info(self, override_reason: str, collision: bool, intent_name: str = "WAIT") -> dict[str, Any]:
        telem = self.backend.get_telemetry()
        ex_c, ey_c = self._elder_torso_xy(telem)
        cmd_neck_yaw_eff = float(np.clip(self._prev_sent_neck_yaw, -NECK_YAW_LIMIT_RAD, NECK_YAW_LIMIT_RAD))
        cmd_neck_pitch_eff = float(np.clip(self._prev_sent_neck_pitch, NECK_PITCH_MIN_RAD, NECK_PITCH_MAX_RAD))
        neck_yaw_eff = telem.actual_neck_yaw if telem.actual_neck_yaw is not None else cmd_neck_yaw_eff
        neck_pitch_eff = telem.actual_neck_pitch if telem.actual_neck_pitch is not None else cmd_neck_pitch_eff
        perc = self._last_perception
        primary = perc.primary if perc is not None else None
        perceived_n = perc.perceived_num_people if perc is not None else 0
        id_src = primary.identity_source if primary is not None else "none"
        is_stranger_perceived = bool(
            primary is not None and (primary.resolved_person_id == "unknown" or primary.identity_source == "unverified")
        )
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
            "num_people": perceived_n,
            "perceived_num_people": perceived_n,
            "true_num_people": self.num_people,
            "identity_source": id_src,
            "face_verified": bool(primary is not None and primary.face_verified),
            "resolved_person_id": primary.resolved_person_id if primary is not None else "none",
            "identity_mismatch": bool(perc.mismatch_active if perc is not None else False),
            "mismatched_from_pid": str(perc.mismatched_from_pid if perc is not None else ""),
            "identity_mismatch_count": self.identity_mismatch_count,
            "name_call_active": self.aggregator.is_name_call_active(self.sim_time),
            "emotion_regime": self._last_expressive_regime,
            "expression_style_id": self._last_expressive_style,
            "organic_dominant": self.organic_emotions.last_snapshot.dominant_regime,
            "organic_secondary": self.organic_emotions.last_snapshot.secondary_regime,
            "organic_intersections": [
                [k, round(v, 2)] for k, v in self.organic_emotions.last_snapshot.active_intersections(thresh=0.22)[:3]
            ],
            "command_stance": self.organic_emotions.last_snapshot.command_stance,
            "showcase_caption": self._showcase_caption,
            "life_satisfaction": round(self.organic_emotions.last_snapshot.life_satisfaction, 3),
            "attention_deficit": round(self.organic_emotions.last_snapshot.attention_deficit, 3),
            "owner_call_stage": self._owner_call_stage,
            "owner_call_resumed_explore": self._owner_call_resumed_explore,
            "is_stranger": is_stranger_perceived,
            "caution": round(self.caution, 3),
            "env_familiarity": round(self.env_familiarity, 3),
            "activity_confidence": round(self.last_activity_confidence, 3),
            "social_buffer": round(self.affective.last_snapshot.social_buffer, 3),
            "explore_epsilon": round(self.affective.last_snapshot.explore_epsilon, 3),
            "patrol_mode": self._last_patrol_mode,
            "gaze_behavior": self._last_gaze_behavior,
            "companion_glance_count": self._companion_glance_count,
            "wm_surprise": round(self.wm_surprise, 3),
            "motion_style": self.last_motion_style,
            "esp32_expression": self._last_esp32_expression,
            "emotion_mood": self._last_emotion_mood,
            "robot_gesture": self._last_robot_gesture,
            "cover_eyes": self._last_cover_eyes,
            "tremble_intensity": round(self._last_tremble_intensity, 3),
            "extreme_fear": bool(self.organic_emotions.last_snapshot.extreme_fear),
            "extreme_fear_severity": round(self._last_severe_fear_context, 3),
            "extreme_peek_active": bool(self._extreme_peek_active),
            "extreme_peek_count": int(self._extreme_peek_count),
            "courage_burst_active": bool(self._courage_burst_active),
            "courage_burst_count": int(self._courage_burst_count),
            "stranger_unfound_sec": round(self._stranger_unfound_sec, 2),
            "owner_beside_safe": bool(self._owner_beside_safe),
            "owner_visible": bool(perc.owner_visible if perc is not None else False),
            "owner_pred_xy": (
                [round(perc.owner_pred_xy[0], 2), round(perc.owner_pred_xy[1], 2)]
                if (perc is not None and perc.owner_pred_xy is not None)
                else None
            ),
            "unendorsed_strangers": int(perc.unendorsed_stranger_count if perc is not None else 0),
            "endorsed_visitors": int(perc.endorsed_visitor_count if perc is not None else 0),
            "people_map": list(perc.people_map) if perc is not None else [],
            "neck_yaw_deg": round(math.degrees(neck_yaw_eff), 1),
            "neck_pitch_deg": round(math.degrees(neck_pitch_eff), 1),
            "arm_pose_deg": [round(math.degrees(a), 1) for a in self._last_arm_pose],
            "d435_low_obs_m": round(telem.d435_low_obstacle_m, 3),
            "intimacy": round(self.intimacy, 3),
            "person_familiarity": round(self.person_familiarity, 3),
            "social_event": self._last_social_event,
            "visited_cells": len(self._visited_cells),
            "inplace_spin_ticks": self._inplace_spin_ticks,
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

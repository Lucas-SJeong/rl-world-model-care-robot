"""통합 낙상 대응 시뮬레이션 Launch 파일 (Gazebo + TurtleBot3 Waffle + STORM/A* 제어기).

실행 예시:
  # 기본 실행 (plan_home.world + STORM 플러그앤플레이 제어기, 모델 없으면 자동으로 A* 제어기 실행)
  ros2 launch lidar_wander fall_sim.launch.py

  # STORM 모델 파일 직접 지정 실행
  ros2 launch lidar_wander fall_sim.launch.py world_model_file:=world_model.pth agent_file:=agent.pth

  # C++ 경량 care_node로 실행
  ros2 launch lidar_wander fall_sim.launch.py controller:=cpp

  # custom_home.world로 실행
  ros2 launch lidar_wander fall_sim.launch.py world:=custom_home x_pose:=-2.0 y_pose:=-2.7
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *_args, **_kwargs):
    pkg_dir = get_package_share_directory("lidar_wander")
    tb3_pkg_dir = get_package_share_directory("turtlebot3_gazebo")
    ros_gz_sim_dir = os.path.join(get_package_share_directory("ros_gz_sim"), "launch")

    world_arg = LaunchConfiguration("world").perform(context)
    world_filename = world_arg if world_arg.endswith(".world") else f"{world_arg}.world"
    world_path = (
        world_filename
        if os.path.isabs(world_filename)
        else os.path.join(pkg_dir, "worlds", world_filename)
    )

    controller = LaunchConfiguration("controller").perform(context).lower()
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    x_pose = LaunchConfiguration("x_pose").perform(context)
    y_pose = LaunchConfiguration("y_pose").perform(context)
    control_mode = LaunchConfiguration("control_mode").perform(context)
    model_dir = LaunchConfiguration("model_dir").perform(context)
    if not model_dir:
        model_dir = os.environ.get("STORM_MODEL_DIR") or os.path.join(pkg_dir, "models", "storm")
    world_model_file = LaunchConfiguration("world_model_file").perform(context)
    agent_file = LaunchConfiguration("agent_file").perform(context)
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"

    gz_args = f"-r -s {world_path}" if headless else f"-r {world_path}"
    storm_cfg = os.path.join(pkg_dir, "config", "storm_config.yaml")
    waffle_sdf = os.path.join(pkg_dir, "models", "turtlebot3_waffle_care", "model.sdf")
    bridge_cfg = os.path.join(pkg_dir, "config", "waffle_bridge.yaml")
    model_name = os.environ.get("TURTLEBOT3_MODEL", "waffle")

    urdf_path = os.path.join(tb3_pkg_dir, "urdf", f"turtlebot3_{model_name}.urdf")
    if not os.path.isfile(urdf_path):
        urdf_path = os.path.join(tb3_pkg_dir, "urdf", "turtlebot3_waffle.urdf")
    with open(urdf_path, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_dir, "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "robot_description": robot_desc,
                    "frame_prefix": "",
                }
            ],
        ),
        Node(
            package="ros_gz_sim",
            executable="create",
            arguments=[
                "-name", model_name,
                "-file", waffle_sdf,
                "-x", x_pose,
                "-y", y_pose,
                "-z", "0.01",
            ],
            output="screen",
        ),
        TimerAction(
            period=3.5,
            actions=[
                ExecuteProcess(
                    cmd=["gz", "model", "-m", model_name, "-l", "base_scan"],
                    output="log",
                )
            ],
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            arguments=["--ros-args", "-p", f"config_file:={bridge_cfg}"],
            output="screen",
        ),
        Node(
            package="ros_gz_image",
            executable="image_bridge",
            arguments=["/camera/image_raw"],
            output="screen",
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="lidar_frame_align",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "base_scan",
                "--child-frame-id", f"{model_name}/base_scan/hls_lfcd_lds",
            ],
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="camera_frame_align",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "camera_rgb_frame",
                "--child-frame-id", f"{model_name}/gaze_head_link/camera",
            ],
        ),
    ]

    if controller == "cpp":
        actions.append(
            Node(
                package="lidar_wander",
                executable="care_node",
                name="care_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "world_file": world_path,
                        "spawn_x": float(x_pose),
                        "spawn_y": float(y_pose),
                    }
                ],
            )
        )
    else:
        actions.append(
            Node(
                package="lidar_wander",
                executable="storm_care_node",
                name="storm_care_node",
                output="screen",
                parameters=[
                    storm_cfg,
                    {
                        "use_sim_time": use_sim_time,
                        "world_file": world_path,
                        "spawn_x": float(x_pose),
                        "spawn_y": float(y_pose),
                        "control_mode": control_mode,
                        "model_dir": model_dir,
                        "world_model_file": world_model_file,
                        "agent_file": agent_file,
                    },
                ],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="plan_home", description="World name or path"),
        DeclareLaunchArgument("controller", default_value="storm", description="'storm' (Python+STORM) or 'cpp'"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("x_pose", default_value="0.90"),
        DeclareLaunchArgument("y_pose", default_value="-4.20"),
        DeclareLaunchArgument("control_mode", default_value="auto", description="auto | storm_hybrid | storm_e2e | classical"),
        DeclareLaunchArgument(
            "model_dir",
            default_value="",
            description="STORM model drop-in directory (empty = auto-detect lidar_wander/models/storm)",
        ),
        DeclareLaunchArgument("world_model_file", default_value="auto"),
        DeclareLaunchArgument("agent_file", default_value="auto"),
        DeclareLaunchArgument("headless", default_value="false"),
        OpaqueFunction(function=_launch_setup),
    ])

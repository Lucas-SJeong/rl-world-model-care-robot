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
    waffle_sdf = os.path.join(pkg_dir, "models", "turtlebot3_waffle_care", "model.sdf")
    bridge_cfg = os.path.join(pkg_dir, "config", "waffle_bridge.yaml")

    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    x_pose = LaunchConfiguration("x_pose").perform(context)
    y_pose = LaunchConfiguration("y_pose").perform(context)
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    model_name = os.environ.get("TURTLEBOT3_MODEL", "waffle")

    urdf_path = os.path.join(tb3_pkg_dir, "urdf", f"turtlebot3_{model_name}.urdf")
    if not os.path.isfile(urdf_path):
        urdf_path = os.path.join(tb3_pkg_dir, "urdf", "turtlebot3_waffle.urdf")
    with open(urdf_path, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    gz_args = f"-r -s {world_path}" if headless else f"-r {world_path}"

    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_dir, "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
        ),
        # Run robot_state_publisher directly with frame_prefix="" (fixes ROBOTIS '/' prefix TF disconnect!)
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
        # Force Gazebo Harmonic ECM entity refresh for base_scan so VisualizeLidar snaps cleanly onto Waffle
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
            arguments=["/camera/image_raw", "/camera/depth_image"],
            output="screen",
        ),
        # Connect Gazebo scoped sensor frames cleanly onto connected ROS 2 TF tree (odom->base_footprint->base_link->base_scan)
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


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="plan_home", description="World preset: plan_home | unseen_studio"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("x_pose", default_value="0.90"),
        DeclareLaunchArgument("y_pose", default_value="-4.20"),
        DeclareLaunchArgument("headless", default_value="false"),
        OpaqueFunction(function=_launch_setup),
    ])

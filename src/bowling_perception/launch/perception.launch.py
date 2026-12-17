"""All perception for the game: robot pose from the lane marker + pin states.

  ros2 launch bowling_perception perception.launch.py

Starts localize_robot.launch.py (robot model, joint states, IMU, ArUco detector,
robot_localizer) and pin_detector with config/pin_detector.yaml (pins in the
lane frame on /perception/pins, services /perception/capture_rack and
/perception/count_fallen) and head_look_at (services /perception/look_at_marker,
/perception/look_at_pins, topic /perception/look_at).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory('bowling_perception'))
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('pin_params',
                              default_value=str(share / 'config' / 'pin_detector.yaml'),
                              description='pin_detector parameters (colors, rack pose)'),
        DeclareLaunchArgument('lane_config', default_value=str(share / 'config' / 'lane.yaml')),
        DeclareLaunchArgument('layout', default_value=str(share / 'config' / 'rack_layout.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / 'launch' / 'localize_robot.launch.py')),
            launch_arguments={'lane_config': arg('lane_config')}.items()),
        Node(package='bowling_perception', executable='head_look_at', output='screen',
             parameters=[arg('lane_config')]),
        Node(package='bowling_perception', executable='pin_detector', name='pin_detector',
             output='screen',
             parameters=[arg('pin_params'), {'layout_path': arg('layout')}]),
    ])

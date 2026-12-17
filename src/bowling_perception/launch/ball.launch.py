"""Ball only: robot pose from the lane marker + ball detector (no pin detector).

  ros2 launch bowling_perception ball.launch.py

Starts localize_robot.launch.py, head_look_at and ball_detector with
config/ball_detector.yaml. The ball comes out on /perception/ball in the lane frame.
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
        DeclareLaunchArgument('ball_params',
                              default_value=str(share / 'config' / 'ball_detector.yaml')),
        DeclareLaunchArgument('lane_config', default_value=str(share / 'config' / 'lane.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / 'launch' / 'localize_robot.launch.py')),
            launch_arguments={'lane_config': arg('lane_config')}.items()),
        Node(package='bowling_perception', executable='head_look_at', output='screen',
             parameters=[arg('lane_config')]),
        Node(package='bowling_perception', executable='ball_detector', name='ball_detector',
             output='screen', parameters=[arg('ball_params')]),
    ])

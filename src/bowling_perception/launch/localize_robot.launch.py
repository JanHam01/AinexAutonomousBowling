"""Robot pose in the lane frame.

Starts ainex_sensing/robot_visualization.launch.py (robot model, real joint
states, IMU world -> base_link, ArUco detector, RViz) plus
bowling_perception/robot_localizer with config/lane.yaml.

  ros2 launch bowling_perception localize_robot.launch.py

The marker size is set in robot_visualization.launch.py (0.10 m).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    sensing = Path(get_package_share_directory('ainex_sensing')) / 'launch'
    config = Path(get_package_share_directory('bowling_perception')) / 'config'
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sensing / 'robot_visualization.launch.py'))),
        Node(package='bowling_perception', executable='robot_localizer', output='screen',
             parameters=[str(config / 'lane.yaml')]),
    ])

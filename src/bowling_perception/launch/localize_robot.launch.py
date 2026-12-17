"""Robot pose in the lane frame.

Starts the robot model + RViz (ainex_description/display.launch.py), real joint
states, IMU (world -> base_link), the ArUco detector restricted to the lane
marker, and bowling_perception/robot_localizer with config/lane.yaml.

  ros2 launch bowling_perception localize_robot.launch.py
  ros2 launch bowling_perception localize_robot.launch.py marker_ids:='[16, 17]'
  ros2 launch bowling_perception localize_robot.launch.py \
      lane_config:=src/bowling_perception/config/lane.yaml   # edit without rebuilding
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    description = Path(get_package_share_directory('ainex_description'))
    sensing = Path(get_package_share_directory('ainex_sensing'))
    config = Path(get_package_share_directory('bowling_perception')) / 'config'
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('marker_size', default_value='0.08',
                              description='Black square side of the lane marker [m]'),
        DeclareLaunchArgument('marker_ids', default_value='[16]',
                              description='Marker ids the detector uses ([-1] = all)'),
        DeclareLaunchArgument('lane_config', default_value=str(config / 'lane.yaml'),
                              description='Marker placement file (default: installed copy)'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(description / 'launch' / 'display.launch.py')),
            launch_arguments={'gui': 'false', 'rviz_config': str(
                sensing / 'rviz' / 'robot_visualization.rviz')}.items()),
        Node(package='ainex_sensing', executable='joint_state_reader', output='screen',
             parameters=[{'rate': 5.0}]),
        Node(package='ainex_sensing', executable='imu_orientation', output='screen'),
        Node(package='ainex_sensing', executable='aruco_detector', output='screen',
             parameters=[{
                 'marker_size': ParameterValue(arg('marker_size'), value_type=float),
                 'marker_ids': ParameterValue(arg('marker_ids'), value_type=None),
             }]),
        Node(package='bowling_perception', executable='robot_localizer', output='screen',
             parameters=[arg('lane_config')]),
    ])

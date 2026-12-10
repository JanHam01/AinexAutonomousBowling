import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    urdf = os.path.join(get_package_share_directory('ainex_description'), 'urdf', 'ainex.urdf')
    with open(urdf, 'r') as f:
        robot_description = f.read()

    return LaunchDescription([
        DeclareLaunchArgument('marker_size', default_value='0.027'),
        DeclareLaunchArgument('marker_id', default_value='3'),
        DeclareLaunchArgument('target_x', default_value='0.18'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='ainex_sensing',
            executable='aruco_detector',
            output='screen',
            parameters=[{
                'marker_size': ParameterValue(LaunchConfiguration('marker_size'), value_type=float),
                'target_marker_id': ParameterValue(LaunchConfiguration('marker_id'), value_type=int),
            }],
        ),
        Node(
            package='ainex_skills',
            executable='target_tracker',
            output='screen',
            remappings=[('target_box', '/aruco_detector/box')],
        ),
        Node(
            package='ainex_skills',
            executable='walk_to_target',
            output='screen',
            parameters=[{
                'marker_id': ParameterValue(LaunchConfiguration('marker_id'), value_type=int),
                'target_x': ParameterValue(LaunchConfiguration('target_x'), value_type=float),
            }],
        ),
    ])
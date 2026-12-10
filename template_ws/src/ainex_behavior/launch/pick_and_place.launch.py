"""Exercise 3: Launch all existing nodes orchestrated by pick_and_place BT."""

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

    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('cube_id', default_value='3'),
        DeclareLaunchArgument('cube_size', default_value='0.027'),
        DeclareLaunchArgument('dest_id', default_value='4'),
        DeclareLaunchArgument('dest_size', default_value='0.10'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='ainex_walking', executable='walking_node', output='screen'),
        Node(package='ainex_sensing', executable='aruco_detector', output='screen',
             parameters=[{
                 'marker_size': ParameterValue(arg('cube_size'), value_type=float),
                 'target_marker_id': ParameterValue(arg('cube_id'), value_type=int),
                 'dest_marker_id': ParameterValue(arg('dest_id'), value_type=int),
                 'dest_marker_size': ParameterValue(arg('dest_size'), value_type=float),
             }]),
        Node(package='ainex_skills', executable='target_tracker', output='screen',
             parameters=[{'start_enabled': False}],
             remappings=[('target_box', '/aruco_detector/box')]),
        Node(package='ainex_skills', executable='walk_to_target', output='screen',
             parameters=[{'start_enabled': False}]),
        Node(package='ainex_wholebody_control', executable='grasp', output='screen',
             parameters=[{
                 'sim': False,
                 'posture': 'walk_ready',
                 'hand_dof': 5,
                 'wait_for_trigger': True,
                 'marker_id': ParameterValue(arg('cube_id'), value_type=int),
             }]),
        Node(package='ainex_behavior', executable='pick_and_place', output='screen',
             parameters=[{
                 'cube_id': ParameterValue(arg('cube_id'), value_type=int),
                 'dest_id': ParameterValue(arg('dest_id'), value_type=int),
             }]),
    ])

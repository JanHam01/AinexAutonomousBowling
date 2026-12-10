"""Exercises 2 and 3: wholebody_controller, robot_state_publisher and RViz (fixed frame world).

    ros2 launch ainex_wholebody_control wholebody_controller.launch.py              # simulation
    ros2 launch ainex_wholebody_control wholebody_controller.launch.py sim:=false   # real robot
"""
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
    rviz_config = os.path.join(get_package_share_directory('ainex_wholebody_control'),
                               'rviz', 'wholebody.rviz')

    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='true',
                              description='false: also stream the joints to the robot'),
        DeclareLaunchArgument('side', default_value='left',
                              description="the hand that moves: 'left' or 'right'"),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='ainex_wholebody_control', executable='wholebody_controller', output='screen',
             parameters=[{'sim': ParameterValue(LaunchConfiguration('sim'), value_type=bool),
                          'side': ParameterValue(LaunchConfiguration('side'), value_type=str)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config]),
    ])

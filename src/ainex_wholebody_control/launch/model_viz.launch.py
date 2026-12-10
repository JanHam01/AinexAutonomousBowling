"""Exercise 1: model_viz, robot_state_publisher and RViz (fixed frame world)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    urdf = os.path.join(get_package_share_directory('ainex_description'), 'urdf', 'ainex.urdf')
    with open(urdf, 'r') as f:
        robot_description = f.read()
    rviz_config = os.path.join(get_package_share_directory('ainex_wholebody_control'),
                               'rviz', 'wholebody.rviz')

    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='ainex_wholebody_control', executable='model_viz', output='screen'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config]),
    ])

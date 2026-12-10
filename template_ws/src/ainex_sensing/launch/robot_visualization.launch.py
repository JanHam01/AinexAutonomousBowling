from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    description_dir = Path(get_package_share_directory('ainex_description'))
    display_launch = description_dir / 'launch' / 'display.launch.py'
    
    sensing_dir = Path(get_package_share_directory('ainex_sensing'))
    rviz_config = sensing_dir / 'rviz' / 'robot_visualization.rviz'


    return LaunchDescription([
        # Reuse the existing robot model, joint-state setup and RViz.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(display_launch)),
            launch_arguments={
                'gui': 'false',
                'rviz_config': str(rviz_config),
            }.items(),
        ),

        # Ex 1: real joint positions -> /ainex_joint_states
        Node(
            package='ainex_sensing',
            executable='joint_state_reader',
            output='screen',
            parameters=[{'rate': 5.0}],
        ),

        # Ex 2: IMU -> /imu/rpy, /fall_state and TF world -> base_link
        Node(
            package='ainex_sensing',
            executable='imu_orientation',
            output='screen',
        ),

        Node(
            package='ainex_sensing',
            executable='aruco_detector',
            output='screen',
            parameters=[{
                'marker_size': 0.10,
                'use_sim_time': False,
            }],
        ),

        Node(
            package='tf2_ros', executable='static_transform_publisher', name='l_sole_tf',
            arguments=['--x', '0.023', '--y', '0.016', '--z', '-0.02',      
                        '--frame-id', 'l_ank_roll_link', '--child-frame-id', 'l_sole']),
        
        Node(
            package='tf2_ros', executable='static_transform_publisher', name='r_sole_tf',
            arguments=['--x', '0.023', '--y', '-0.016', '--z', '-0.02',      
                        '--frame-id', 'r_ank_roll_link', '--child-frame-id', 'r_sole']),
    ])

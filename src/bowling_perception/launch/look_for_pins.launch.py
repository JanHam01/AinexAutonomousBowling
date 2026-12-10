"""Stand the robot first, then:

    ros2 launch bowling_perception look_for_pins.launch.py
    ros2 launch bowling_perception look_for_pins.launch.py use_band:=false show_window:=false

Starts pin_image_detector, ainex_skills/target_tracker (fed with the box around
all pins) and pin_search (sweeps the head until pins are seen).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_band = LaunchConfiguration('use_band')
    show = LaunchConfiguration('show_window')
    return LaunchDescription([
        DeclareLaunchArgument('use_band', default_value='false'),
        DeclareLaunchArgument('show_window', default_value='true'),
        DeclareLaunchArgument('n_pins', default_value='3'),
        Node(package='bowling_perception', executable='pin_image_detector',
             name='pin_image_detector', output='screen',
             parameters=[{'use_band': ParameterValue(use_band, value_type=bool),
                          'show_window': ParameterValue(show, value_type=bool),
                          'n_pins': ParameterValue(LaunchConfiguration('n_pins'),
                                                   value_type=int)}]),
        Node(package='ainex_skills', executable='target_tracker', name='target_tracker',
             output='screen', remappings=[('target_box', '/pin_image_detector/pins_box')],
             parameters=[{'start_enabled': False, 'gain': 0.15,
                          'tilt_min': -0.9, 'tilt_max': 0.3}]),
        Node(package='bowling_perception', executable='pin_search', name='pin_search',
             output='screen', remappings=[('pins_box', '/pin_image_detector/pins_box')]),
    ])

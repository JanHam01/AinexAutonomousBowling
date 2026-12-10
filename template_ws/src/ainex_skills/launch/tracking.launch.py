"""
Start the target tracker of Exercise 2.

    ros2 launch ainex_skills tracking.launch.py               # face
    ros2 launch ainex_skills tracking.launch.py target:=yolo  # YOLO object
    ros2 launch ainex_skills tracking.launch.py target:=flow  # optical flow

The detector itself runs in its own terminal, as in Tutorial 3.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

TOPICS = {
    'face': '/human_detector/face_box',
    'yolo': '/yolo_detector/box',
    'flow': '/flow_tracker/box',
}


def _tracker(context):
    target = LaunchConfiguration('target').perform(context)
    if target not in TOPICS:
        raise ValueError(f'target must be one of {list(TOPICS)}, not {target!r}')
    return [Node(
        package='ainex_skills',
        executable='target_tracker',
        output='screen',
        remappings=[('target_box', TOPICS[target])],
    )]


def generate_launch_description():
    """Launch the tracker with the box topic chosen by target."""
    return LaunchDescription([
        DeclareLaunchArgument('target', default_value='face',
                              description='face, yolo or flow'),
        OpaqueFunction(function=_tracker),
    ])

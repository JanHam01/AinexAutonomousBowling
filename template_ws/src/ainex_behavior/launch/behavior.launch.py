"""
Start the interactive behavior of Exercise 4.

    ros2 launch ainex_behavior behavior.launch.py

Starts the human_detector, the target_tracker with the face as target
(switched off until the behavior enables it) and the behavior node.
Run it from the workspace root, the model paths are relative to it, or
pass models_dir:=/absolute/path/to/models.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    models = LaunchConfiguration('models_dir').perform(context)
    return [
        Node(
            package='human_detector',
            executable='human_detector',
            output='screen',
            parameters=[{
                'face_model_path': os.path.join(models, 'blaze_face_short_range.tflite'),
                'gesture_model_path': os.path.join(models, 'gesture_recognizer.task'),
                'pose_model_path': os.path.join(models, 'pose_landmarker_lite.task'),
            }],
        ),
        Node(
            package='ainex_skills',
            executable='target_tracker',
            output='screen',
            remappings=[('target_box', '/human_detector/face_box')],
            parameters=[{'start_enabled': False}],
        ),
        Node(
            package='ainex_behavior',
            executable='behavior',
            output='screen',
        ),
    ]


def generate_launch_description():
    """Launch detector, tracker and behavior."""
    return LaunchDescription([
        DeclareLaunchArgument('models_dir', default_value='models',
                              description='folder with the MediaPipe models'),
        OpaqueFunction(function=_nodes),
    ])

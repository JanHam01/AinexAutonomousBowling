"""Exercise 4: grasp node, ArUco detector, robot_state_publisher and RViz (fixed frame world).

    ros2 launch ainex_wholebody_control grasp.launch.py                       # robot sits and looks, arms stay
    ros2 launch ainex_wholebody_control grasp.launch.py sim:=false            # real robot
    ros2 launch ainex_wholebody_control grasp.launch.py fake_cube:='0.16,0.085,0.10'   # RViz cube
    ros2 launch ainex_wholebody_control grasp.launch.py measure_only:=true   # measure, no grasp
    ros2 launch ainex_wholebody_control grasp.launch.py fake_cube:='0.15,0.11,0.12' posture:=walk_ready
    ros2 launch ainex_wholebody_control grasp.launch.py fake_cube:='0.16,0.10,0.10' l_grasp_offset:='0,-0.01,0'
    ros2 launch ainex_wholebody_control grasp.launch.py fake_cube:='0.16,0.10,0.10' plot:=true

fake_cube set: no detector, and cube_sim shows the cube in RViz. Drag it (Interact tool) and the
grasp restarts from the start posture; after `close` the cube follows the hand.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    urdf = os.path.join(get_package_share_directory('ainex_description'), 'urdf', 'ainex.urdf')
    with open(urdf, 'r') as f:
        robot_description = f.read()
    rviz_config = os.path.join(get_package_share_directory('ainex_wholebody_control'),
                               'rviz', 'wholebody.rviz')
    camera_file = os.path.join(get_package_share_directory('ainex_sensing'),
                               'config', 'camera_ainex07.yaml')

    def arg(name):
        return LaunchConfiguration(name)

    fake = PythonExpression(["'", arg('fake_cube'), "' != ''"])
    detector = PythonExpression(["'", arg('detector'), "'.lower() == 'true' and '",
                                 arg('fake_cube'), "' == ''"])

    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='true'),
        DeclareLaunchArgument('side', default_value='auto'),
        DeclareLaunchArgument('fake_cube', default_value=''),
        DeclareLaunchArgument('measure_only', default_value='false',
                              description='true: only measure the cube (repeatedly), no grasp'),
        DeclareLaunchArgument('marker_height', default_value='-1.0',
                              description='[m] measured height of the top of the cube, > 0: use it'),
        DeclareLaunchArgument('posture', default_value='seated',
                              description="start posture: seated, walk_ready or a postures.yaml name"),
        DeclareLaunchArgument('body_height', default_value='-1.0',
                              description='[m] walk_ready: init_z_offset of the gait, < 0: from the yaml'),
        DeclareLaunchArgument('l_grasp_offset', default_value='',
                              description="left hand: 'dx,dy,dz' [m] hand - cube center at the "
                                          'grasp (world), empty: GRASP_OFFSETS of grasp_node'),
        DeclareLaunchArgument('r_grasp_offset', default_value='',
                              description="right hand: 'dx,dy,dz' [m] hand - cube center at the "
                                          'grasp (world), empty: GRASP_OFFSETS of grasp_node'),
        DeclareLaunchArgument('plot', default_value='false',
                              description='true: save a plot of the hand vs the cube after each grasp'),
        DeclareLaunchArgument('plot_dir', default_value='~/grasp_plots'),
        DeclareLaunchArgument('hand_dof', default_value='5',
                              description='5: free turn about the gripper closing axis, 6: full pose'),
        DeclareLaunchArgument('detector', default_value='true',
                              description='ArUco detector (always off with fake_cube)'),
        DeclareLaunchArgument('marker_size', default_value='0.03'),
        DeclareLaunchArgument('camera_info_file', default_value=camera_file),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='ainex_sensing', executable='aruco_detector', output='screen',
             condition=IfCondition(detector),
             parameters=[{'marker_size': ParameterValue(arg('marker_size'), value_type=float),
                          'camera_info_file': arg('camera_info_file')}]),
        Node(package='ainex_wholebody_control', executable='grasp', output='screen',
             parameters=[{'sim': ParameterValue(arg('sim'), value_type=bool),
                          'side': ParameterValue(arg('side'), value_type=str),
                          'fake_cube': ParameterValue(arg('fake_cube'), value_type=str),
                          'measure_only': ParameterValue(arg('measure_only'), value_type=bool),
                          'marker_height': ParameterValue(arg('marker_height'),
                                                          value_type=float),
                          'posture': ParameterValue(arg('posture'), value_type=str),
                          'body_height': ParameterValue(arg('body_height'), value_type=float),
                          'hand_dof': ParameterValue(arg('hand_dof'), value_type=int),
                          'l_grasp_offset': ParameterValue(arg('l_grasp_offset'), value_type=str),
                          'r_grasp_offset': ParameterValue(arg('r_grasp_offset'), value_type=str),
                          'plot': ParameterValue(arg('plot'), value_type=bool),
                          'plot_dir': ParameterValue(arg('plot_dir'), value_type=str)}]),
        Node(package='ainex_wholebody_control', executable='cube_sim', output='screen',
             condition=IfCondition(fake),
             parameters=[{'initial_pose': ParameterValue(arg('fake_cube'), value_type=str)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config]),
    ])

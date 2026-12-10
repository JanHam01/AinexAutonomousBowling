"""Find the open and closed angles of a gripper on the real robot.

    ros2 run ainex_wholebody_control gripper_test --ros-args -p side:=left -p angle:=-0.5

Sends ONE command to the gripper of `side`: go to `angle` [rad] within `duration` [s] (the servo
moves there smoothly), then exits. Nothing else moves. Start near 0 and change the angle in small
steps (0.1-0.2 rad). For `closed`, put the cube between the jaws and take the angle where they just
press it a little: closing further only makes the servo stall.
URDF limits: l_gripper [-1.340, 0.418], r_gripper [-0.418, 1.172].
"""
import time

import rclpy
from rclpy.node import Node

from ainex_motion.joint_commander import JointCommander

LIMITS = {'left': (-1.340, 0.418), 'right': (-0.418, 1.172)}


def main():
    rclpy.init()
    node = Node('gripper_test')
    side = node.declare_parameter('side', 'left').value
    angle = float(node.declare_parameter('angle', 0.0).value)
    duration = float(node.declare_parameter('duration', 1.5).value)
    lo, hi = LIMITS[side]
    if not lo <= angle <= hi:
        node.get_logger().error(f'{side} gripper: {angle} rad is outside [{lo}, {hi}]')
        return
    commander = JointCommander(node)
    deadline = time.monotonic() + 5.0
    while node.count_subscribers('/set_joint_positions') == 0:
        if time.monotonic() > deadline:
            node.get_logger().error('no subscriber on /set_joint_positions: robot stack running?')
            return
        time.sleep(0.1)
    commander.set_positions({side[0] + '_gripper': angle}, duration)
    node.get_logger().info(f'{side} gripper -> {angle} rad in {duration} s')
    time.sleep(0.5)          # let the message go out
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

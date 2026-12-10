"""
Test node of Tutorial 6, Exercise 4, Step 1: plays one fall recovery motion.

Lay the robot on the ground in the matching pose before starting:

    face down -> lie_to_stand      face up -> recline_to_stand

    ros2 run ainex_motion recovery_test --ros-args -p motion:=lie_to_stand

The node locks the body joints, plays the recovery motion, then moves to your
stand posture in about 1 s and shuts down. The joints stay locked. The motion is
fast: keep the area around the robot clear.
"""

import os

from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
import yaml


BODY_JOINTS = [
    'l_hip_yaw', 'l_hip_roll', 'l_hip_pitch', 'l_knee', 'l_ank_pitch', 'l_ank_roll',
    'r_hip_yaw', 'r_hip_roll', 'r_hip_pitch', 'r_knee', 'r_ank_pitch', 'r_ank_roll',
    'l_sho_pitch', 'l_sho_roll', 'l_el_pitch', 'l_el_yaw',
    'r_sho_pitch', 'r_sho_roll', 'r_el_pitch', 'r_el_yaw',
]

# Hiwonder's last keyframe has bent knees: move to our stand afterwards.
STAND_AFTER = 1.0


def load_postures_and_recovery() -> tuple[dict, dict]:
    """
    Load postures.yaml and fall_recovery.yaml of ainex_motion.

    Returns ({posture: {joint: rad}}, {motion: [(posture, duration)]}), where
    the postures contain your postures and the recovery keyframes.
    """
    config = os.path.join(get_package_share_directory('ainex_motion'),
                            'config')
    with open(os.path.join(config, 'postures.yaml'), 'r') as f:
        postures = yaml.safe_load(f)
    with open(os.path.join(config, 'fall_recovery.yaml'), 'r') as f:
        recovery = yaml.safe_load(f)

    postures.update(recovery['postures'])
    motions = {name: [tuple(step) for step in steps]
               for name, steps in recovery['motions'].items()}
    return postures, motions


class RecoveryTest(Node):
    """Plays one recovery motion and the stand posture from a 50 Hz timer."""

    def __init__(self) -> None:
        """Create the commander, the player and the timer."""
        super().__init__('recovery_test')
        self._motion = self.declare_parameter('motion', 'lie_to_stand').value

        postures, self._motions = load_postures_and_recovery()
        if self._motion not in self._motions:
            raise ValueError(f'Unknown motion {self._motion}, '
                             f'choose one of {list(self._motions)}')

        self._commander = JointCommander(self)
        self._player = MotionPlayer(self._commander, postures)

        self._started = False
        self.finished = False
        self._timer = self.create_timer(0.02, self._on_timer)  # 50 Hz

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_timer(self) -> None:
        if not self._started:
            # Messages published before discovery would be lost.
            if (self.count_subscribers('/set_joint_positions') == 0
                    or self.count_subscribers('/lock_joint') == 0):
                self.get_logger().info(
                    'Waiting for /motor_interface...', throttle_duration_sec=2.0)
                return
            self._commander.lock(BODY_JOINTS)
            steps = self._motions[self._motion] + [('stand', STAND_AFTER)]
            self.get_logger().info(f'Playing {self._motion}, then stand')
            self._player.play(steps)
            self._started = True

        self._player.update(self._now())
        if self._player.is_done():
            self.get_logger().info(f'{self._motion} done')
            self._timer.cancel()
            self.finished = True


def main(args=None) -> None:
    """Run the test until the motion is done."""
    rclpy.init(args=args)
    node = RecoveryTest()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
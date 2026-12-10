"""
Test node of Exercise 1, Step 3: plays motions with the MotionPlayer.

Place the robot in its seated posture before starting. The node plays

    1. seated -> stand -> seated
    2. stand up, swing the left arm a few times, sit down again

and shuts down afterwards. The joints stay locked, unlock them when you are
done (the robot is seated then):

    ros2 service call /unlock_all_joints std_srvs/srv/Empty "{}"
"""

import os

from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
import yaml


# The first move after startup must be slow (rule 3 of Section 2).
SLOW = 3.0

# Motions as (steps, repeat), played one after the other.
MOTIONS = [
    # seated -> stand -> seated
    ([('seated', SLOW), ('stand', SLOW), ('seated', SLOW)], 0),
    # stand up
    ([('stand', SLOW)], 0),
    # one swing cycle of the left arm, played three times
    ([('l_arm_swing_a', 1.0), ('l_arm_swing_b', 1.5)], 2),
    # back to the arm of stand, then sit down
    ([('l_arm_stand', 1.0), ('seated', SLOW)], 0),
]

BODY_JOINTS = [
    'l_hip_yaw', 'l_hip_roll', 'l_hip_pitch', 'l_knee', 'l_ank_pitch', 'l_ank_roll',
    'r_hip_yaw', 'r_hip_roll', 'r_hip_pitch', 'r_knee', 'r_ank_pitch', 'r_ank_roll',
    'l_sho_pitch', 'l_sho_roll', 'l_el_pitch', 'l_el_yaw',
    'r_sho_pitch', 'r_sho_roll', 'r_el_pitch', 'r_el_yaw',
]


def load_postures() -> dict:
    """Load {posture: {joint: rad}} from config/postures.yaml of ainex_motion."""
    path = os.path.join(get_package_share_directory('ainex_motion'),
                        'config', 'postures.yaml')
    with open(path, 'r') as f:
        return yaml.safe_load(f)


class MotionTest(Node):
    """Plays the test motions one after the other from a timer."""

    def __init__(self) -> None:
        """Create the commander, the player and the timer."""
        super().__init__('motion_test')
        self._commander = JointCommander(self)
        self._player = MotionPlayer(self._commander, load_postures())

        self._started = False  # joints locked, motions may start
        self._next = 0  # index of the next motion in MOTIONS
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
            self._started = True
            return

        self._player.update(self._now())
        if not self._player.is_done():
            return

        if self._next == len(MOTIONS):
            self.get_logger().info('All motions done')
            self._timer.cancel()
            self.finished = True
            return

        steps, repeat = MOTIONS[self._next]
        self.get_logger().info(
            f'Playing {[posture for posture, _ in steps]} (repeat={repeat})')
        self._player.play(steps, repeat)
        self._player.update(self._now())  # send the first posture right away
        self._next += 1


def main(args=None) -> None:
    """Run the test until all motions are done."""
    rclpy.init(args=args)
    node = MotionTest()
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

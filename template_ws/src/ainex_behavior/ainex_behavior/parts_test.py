"""
Test node for the building blocks of Exercise 4, Step 2.

At startup it slowly sits the robot down and centers the head. Then it only
logs what the PersonMonitor sees and runs the blocks you trigger by hand:

    ros2 topic pub -1 /parts_test/command std_msgs/msg/String "{data: stand}"

Commands: sit, stand, unlock, center_head, track_on, track_off,
          wave_left, wave_right, wave_both, lower, abort

Nothing reacts to the person on its own. That is the job of the behavior.
"""

from ainex_behavior.perception import PersonMonitor
from ainex_behavior.skills import Body, Head, SLOW, TrackingSwitch, Wave, load_postures
from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class PartsTest(Node):
    """Owns the commander and player, runs the blocks on command."""

    def __init__(self) -> None:
        """Create the blocks and the timer."""
        super().__init__('parts_test')
        commander = JointCommander(self)
        player = MotionPlayer(commander, load_postures())
        self.body = Body(self, commander, player)
        self.wave = Wave(self, player)
        self.head = Head(commander)
        self.tracking = TrackingSwitch(self)
        self.person = PersonMonitor(self)

        self._started = False
        self.create_subscription(String, '/parts_test/command', self._on_command, 10)
        self.create_timer(0.02, self._on_timer)  # 50 Hz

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
            # Start: sit slowly and center the head, positions are unknown.
            self.body.sit(SLOW)
            self.head.center(SLOW)
            self._started = True

        now = self._now()
        self.person.update(now)
        self.body.update(now)
        self.wave.update()
        self.tracking.update(now)

    def _on_command(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        if not self._started:
            self.get_logger().warn(f"Ignoring '{cmd}': robot not started yet")
            return
        if cmd in ('stand', 'sit') and self.wave.running:
            self.get_logger().warn(f"Ignoring '{cmd}': wave running (lower or abort)")
            return
        if cmd.startswith('wave_') and (self.body.posture != 'standing'
                                        or self.wave.running):
            self.get_logger().warn(f"Ignoring '{cmd}': stand first, one wave at a time")
            return

        actions = {
            'sit': self.body.sit,
            'stand': self.body.stand,
            'unlock': self.body.unlock,
            'center_head': self.head.center,
            'track_on': lambda: self.tracking.set_enabled(True),
            'track_off': lambda: self.tracking.set_enabled(False),
            'wave_left': lambda: self.wave.start('left'),
            'wave_right': lambda: self.wave.start('right'),
            'wave_both': lambda: self.wave.start('both'),
            'lower': self.wave.lower,
            'abort': self.wave.abort,
        }
        if cmd not in actions:
            self.get_logger().error(f"Unknown command '{cmd}', expected {list(actions)}")
            return
        if cmd == 'center_head' and self.tracking.enabled:
            self.get_logger().warn("Ignoring 'center_head': tracking is on")
            return
        actions[cmd]()


def main(args=None) -> None:
    """Run until Ctrl+C."""
    rclpy.init(args=args)
    node = PartsTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

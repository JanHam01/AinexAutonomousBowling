"""
Streaming test of Exercise 1, Step 4: a sine wave on head_pan.

On every timer tick the node sends the current value of
    head_pan(t) = amplitude * sin(2 pi frequency t)
with a duration equal to the timer period. Run it at 5 Hz and at 50 Hz:

    ros2 run ainex_motion head_sine --ros-args -p rate:=5.0
    ros2 run ainex_motion head_sine --ros-args -p rate:=50.0

The head position is unknown at startup, so the node first moves head_pan
slowly to the start of the sine (rule 3 of Section 2) and starts streaming
after that. Stop it with Ctrl+C before you unlock the head.
"""

import math

from ainex_motion.joint_commander import JointCommander
import rclpy
from rclpy.node import Node

JOINT = 'head_pan'
START_DURATION = 2.5  # s, slow first move to the start of the sine


class HeadSine(Node):
    """Streams a sine wave to head_pan from a timer."""

    def __init__(self) -> None:
        """Read the parameters and create the commander and the timer."""
        super().__init__('head_sine')
        self._rate = self.declare_parameter('rate', 50.0).value          # Hz
        self._amplitude = self.declare_parameter('amplitude', 0.5).value  # rad
        self._frequency = self.declare_parameter('frequency', 0.2).value  # Hz
        if self._rate <= 0.0:
            raise ValueError('rate must be > 0')
        self._period = 1.0 / self._rate

        self._commander = JointCommander(self)
        self._started = False       # head locked, start move sent
        self._t0: float | None = None  # start time of the sine
        self._timer = self.create_timer(self._period, self._on_timer)
        self.get_logger().info(
            f'Streaming {JOINT}: {self._amplitude} rad, {self._frequency} Hz, '
            f'timer at {self._rate} Hz (duration {self._period:.3f} s)')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_timer(self) -> None:
        now = self._now()

        if not self._started:
            # Messages published before discovery would be lost.
            if (self.count_subscribers('/set_joint_positions') == 0
                    or self.count_subscribers('/lock_joint') == 0):
                self.get_logger().info(
                    'Waiting for /motor_interface...', throttle_duration_sec=2.0)
                return
            self._commander.lock([JOINT])
            self._commander.set_positions({JOINT: 0.0}, START_DURATION)  # sin(0)
            self._started = True
            self._t0 = now + START_DURATION
            return

        if now < self._t0:
            return  # still moving to the start of the sine

        t = now - self._t0
        value = self._amplitude * math.sin(2.0 * math.pi * self._frequency * t)
        self._commander.set_positions({JOINT: value}, self._period)


def main(args=None) -> None:
    """Stream until Ctrl+C."""
    rclpy.init(args=args)
    node = HeadSine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

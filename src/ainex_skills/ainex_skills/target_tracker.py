r"""
Target tracker of Exercise 2: keeps a box in the middle of the camera image.

The node subscribes to target_box (sensor_msgs/RegionOfInterest), so the
target is chosen by a remapping, e.g.

    ros2 run ainex_skills target_tracker --ros-args \\
        -r target_box:=/human_detector/face_box

It commands only head_pan and head_tilt, and only while it is enabled
(/target_tracker/enable, std_msgs/Bool).

How it works:
  * Every new box gives the angle between the target and the optical axis,
    atan(pixel error / focal length). The head goal becomes the commanded
    position plus gain * this angle (gain < 1 against overshoot, because the
    image is older than the last command).
  * A 50 Hz timer streams the head towards the goal, as in Exercise 1,
    Step 4: each tick moves by at most max_speed * period, with a duration of
    one period.
  * No box for lost_timeout seconds means the target is lost: the goal is
    set to the commanded position, so the head holds still.
  * On enable, the head is locked and its two joints are read once, because
    their positions may be unknown. If the read fails, the head moves slowly
    to the center instead. There are no joint reads while tracking.
  * All goals are clamped to the joint range from /get_joint_range,
    intersected with the limits of the parameters.
"""

import math

from ainex_motion.joint_commander import JointCommander
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import RegionOfInterest, JointState
from servo_interfaces.srv import GetJointRange
from std_msgs.msg import Bool

PAN, TILT = 'head_pan', 'head_tilt'
HEAD = [PAN, TILT]
SLOW = 2.5  # s, duration of a move from an unknown position


class TargetTracker(Node):
    """Moves the head so that the target box stays in the image center."""

    def __init__(self) -> None:
        """Declare the parameters, create the interfaces and the timer."""
        super().__init__('target_tracker')
        p = self.declare_parameter
        self._rate = p('rate', 50.0).value                  # Hz, stream rate
        self._img_w = p('image_width', 640).value           # px
        self._img_h = p('image_height', 480).value          # px
        self._fx = p('fx', 549.0).value                     # px, focal length
        self._fy = p('fy', 551.0).value                     # px
        self._gain = p('gain', 0.2).value                   # share of the error per box
        self._max_speed = p('max_speed', 1.5).value         # rad/s
        self._deadband = p('deadband', 0.03).value          # rad, ignore smaller errors
        self._lost_timeout = p('lost_timeout', 0.5).value   # s without box = lost
        self._pan_sign = p('pan_sign', -1.0).value
        self._tilt_sign = p('tilt_sign', 1.0).value
        self._limits = {                                    # rad, own safety limits
            PAN: (p('pan_min', -1.5).value, p('pan_max', 1.5).value),
            TILT: (p('tilt_min', -0.8).value, p('tilt_max', 0.8).value),
        }
        start_enabled = p('start_enabled', True).value
        self._period = 1.0 / self._rate

        self._commander = JointCommander(self)
        self._range_cli = self.create_client(GetJointRange, '/get_joint_range')
        self.create_subscription(RegionOfInterest, 'target_box', self._on_box, 10)
        self.create_subscription(Bool, '/target_tracker/enable', self._on_enable, 10)
        self._js_pub = self.create_publisher(JointState, '/joint_states', 10)

        self._enabled = False     # tracking switched on
        self._ready = False       # head locked and position known
        self._preparing = False   # enable in progress (read or slow move)
        self._ready_at = 0.0      # end of the slow centering move
        self._range_requested = False
        self._goal: dict[str, float] = {}
        self._last_box = -math.inf
        self._want_enabled = start_enabled  # applied once the robot is there

        self.create_timer(self._period, self._on_timer)
        self.get_logger().info(
            f'Tracking target_box, enabled={start_enabled}, stream at {self._rate} Hz')

    # ---------------------------------------------------------------- helpers

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _robot_ready(self) -> bool:
        """Return True if /motor_interface subscribes, else messages get lost."""
        return (self.count_subscribers('/set_joint_positions') > 0
                and self.count_subscribers('/lock_joint') > 0)

    def _clamp(self, name: str, value: float) -> float:
        lo, hi = self._limits[name]
        return min(max(value, lo), hi)

    # ------------------------------------------------------------- callbacks

    def _on_enable(self, msg: Bool) -> None:
        self._want_enabled = msg.data

    def _on_box(self, box: RegionOfInterest) -> None:
        if box.width == 0 or box.height == 0:
            return
        self._last_box = self._now()
        if not (self._enabled and self._ready):
            return

        # Angle between the target and the optical axis (pinhole model).
        u = box.x_offset + box.width / 2.0 - self._img_w / 2.0   # > 0: right
        v = self._img_h / 2.0 - (box.y_offset + box.height / 2.0)  # > 0: up
        errors = {
            PAN: self._pan_sign * math.atan2(u, self._fx),
            TILT: self._tilt_sign * math.atan2(v, self._fy),
        }
        for name, err in errors.items():
            current = self._commander.commanded(name)
            if abs(err) < self._deadband:
                self._goal[name] = current
            else:
                self._goal[name] = self._clamp(name, current + self._gain * err)

    def _on_timer(self) -> None:
        if not self._robot_ready():
            self.get_logger().info(
                'Waiting for /motor_interface...', throttle_duration_sec=2.0)
            return
        self._request_range()

        if self._want_enabled and not self._enabled:
            self._enable()
        elif not self._want_enabled and self._enabled:
            self._disable()
        if not self._enabled:
            return

        now = self._now()
        if not self._ready:
            if not self._preparing and now >= self._ready_at:
                self._set_ready()
            return
        
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = HEAD
        js.position = [float(self._commander.commanded(n)) for n in HEAD]
        self._js_pub.publish(js)

        if now - self._last_box > self._lost_timeout:
            self._hold()
            return
        self._stream()

    # -------------------------------------------------------------- tracking

    def _enable(self) -> None:
        """Lock the head and read its position once."""
        self._enabled = True
        self._ready = False
        self._preparing = True
        self._commander.lock(HEAD)
        future = self._commander.read(HEAD)
        if future is None:
            self._center_slowly()
        else:
            future.add_done_callback(self._on_read)
        self.get_logger().info('Tracking enabled')

    def _on_read(self, future) -> None:
        if not self._enabled:
            return  # disabled while reading
        if future.result() is None:
            self._center_slowly()
            return
        self._preparing = False  # position known, ready on the next tick

    def _center_slowly(self) -> None:
        """Fallback if the read fails: move to the center from anywhere."""
        self.get_logger().warn('Head position unknown, centering slowly')
        self._commander.set_positions({PAN: 0.0, TILT: 0.0}, SLOW)
        self._ready_at = self._now() + SLOW
        self._preparing = False

    def _set_ready(self) -> None:
        self._ready = True
        self._hold()
        self.get_logger().info(
            f'Head at pan={self._commander.commanded(PAN):.2f}, '
            f'tilt={self._commander.commanded(TILT):.2f}, tracking')

    def _disable(self) -> None:
        """Stop streaming, the head stays at its last target."""
        self._enabled = False
        self._ready = False
        self._preparing = False
        self._goal = {}
        self.get_logger().info('Tracking disabled')

    def _hold(self) -> None:
        self._goal = {name: self._commander.commanded(name) for name in HEAD}

    def _stream(self) -> None:
        """Send one step towards the goal, limited to max_speed."""
        max_step = self._max_speed * self._period
        targets = {}
        for name in HEAD:
            current = self._commander.commanded(name)
            delta = self._goal[name] - current
            if abs(delta) > 1e-4:
                step = min(max(delta, -max_step), max_step)
                targets[name] = self._clamp(name, current + step)
        if targets:  # nothing is sent while the head is at its goal
            self._commander.set_positions(targets, self._period)

    # ---------------------------------------------------------- joint range

    def _request_range(self) -> None:
        """Ask once for the servo range of the head, to narrow the limits."""
        if self._range_requested or not self._range_cli.service_is_ready():
            return
        self._range_requested = True
        request = GetJointRange.Request()
        request.ids = self._commander.servo_ids(HEAD)
        self._range_cli.call_async(request).add_done_callback(self._on_range)

    def _on_range(self, future) -> None:
        try:
            response = future.result()
            for name, lo, hi in zip(HEAD, response.angle_min, response.angle_max):
                own_lo, own_hi = self._limits[name]
                self._limits[name] = (max(own_lo, lo), min(own_hi, hi))
            self.get_logger().info(f'Head limits: {self._limits}')
        except Exception as e:
            self.get_logger().warn(f'No joint range, using parameters: {e}')


def main(args=None) -> None:
    """Track until Ctrl+C."""
    rclpy.init(args=args)
    node = TargetTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

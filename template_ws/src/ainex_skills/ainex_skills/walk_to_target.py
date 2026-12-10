import math

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener


def clip(val: float, limit: float) -> float:
    return max(-limit, min(limit, val))


class WalkToTarget(Node):
    def __init__(self) -> None:
        super().__init__('walk_to_target')
        p = self.declare_parameter
        self.marker_frame = f"aruco_{p('marker_id', 3).value}"
        self.target_x = p('target_x', 0.18).value      # [m] stop distance in front of body_link
        self.target_y = p('target_y', 0.0).value       # [m] lateral target (0 = centered)
        self.kx = p('kx', 1.5).value
        self.ky = p('ky', 1.5).value
        self.kyaw = p('kyaw', 1.0).value
        self.max_vx = p('max_vx', 0.5).value           # scaled in [-1, 1]
        self.max_vy = p('max_vy', 0.35).value
        self.max_vz = p('max_vz', 0.5).value
        self.tol_x = p('tol_x', 0.03).value            # [m]
        self.tol_y = p('tol_y', 0.025).value           # [m]
        self.tol_yaw = p('tol_yaw', 0.15).value        # [rad]
        self.lost_timeout = p('lost_timeout', 1.8).value
        self.alpha = p('filter_alpha', 0.4).value      # EMA smoothing against walking sway

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.enabled = p('start_enabled', True).value
        self.reached_pub = self.create_publisher(Bool, '/walk_to_target/reached', 10)
        self.create_subscription(String, '/walk_to_target/goal', self._on_goal, 10)

        self.last_tf_stamp = None
        self.last_seen = None
        self.filt_x = None
        self.filt_y = None
        self.reached = False

        self.create_timer(0.1, self.on_timer)          # 10 Hz
        self.get_logger().info(
            f'Walking towards {self.marker_frame} (target x={self.target_x:.2f} m, y={self.target_y:.2f} m)'
        )

    def stop(self) -> None:
        self.cmd_pub.publish(Twist())

    def update_detection(self, now: float) -> None:
        try:
            tf = self.tf_buffer.lookup_transform('body_link', self.marker_frame, Time())
        except TransformException:
            return
        stamp = Time.from_msg(tf.header.stamp)
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if stamp == self.last_tf_stamp or age > 0.3:
            return

        self.last_tf_stamp = stamp
        self.last_seen = now
        x = float(tf.transform.translation.x)
        y = float(tf.transform.translation.y)
        if self.filt_x is None:
            self.filt_x, self.filt_y = x, y
        else:
            self.filt_x = self.alpha * x + (1.0 - self.alpha) * self.filt_x
            self.filt_y = self.alpha * y + (1.0 - self.alpha) * self.filt_y

    def _on_goal(self, msg: String) -> None:
        text = msg.data.strip()
        if not text:
            self.enabled = False
            self.stop()
            return
        mid, tx, ty = text.split(',')
        self.marker_frame = f'aruco_{int(mid)}'
        self.target_x, self.target_y = float(tx), float(ty)
        self.filt_x = self.filt_y = self.last_seen = self.last_tf_stamp = None
        self.reached = False
        self.enabled = True
        self.get_logger().info(f'New walk goal: {self.marker_frame} -> ({tx}, {ty})')

    def on_timer(self) -> None:
        if not self.enabled or self.reached:
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        self.update_detection(now)

        if self.last_seen is None:
            self.stop()
            self.get_logger().info(
                f'Waiting for {self.marker_frame}...', throttle_duration_sec=1.5
            )
            return

        dt_lost = now - self.last_seen
        if dt_lost > self.lost_timeout:
            self.stop()
            self.get_logger().info(
                f'Lost {self.marker_frame} ({dt_lost:.1f} s), pausing to re-detect...',
                throttle_duration_sec=1.5,
            )
            return

        ex = self.filt_x - self.target_x
        ey = self.filt_y - self.target_y
        yaw_err = math.atan2(ey, max(self.filt_x, 0.05))

        if abs(ex) < self.tol_x and abs(ey) < self.tol_y and abs(yaw_err) < self.tol_yaw:
            self.stop()
            self.reached = True
            self.enabled = False
            self.reached_pub.publish(Bool(data=True))
            self.get_logger().info(
                f'Target reached! Cube at x={self.filt_x:.3f} m, y={self.filt_y:.3f} m'
            )
            return

        scale = 0.5 if dt_lost > 0.6 else 1.0
        cmd = Twist()
        cmd.linear.x = scale * clip(self.kx * ex, self.max_vx)
        cmd.linear.y = scale * clip(self.ky * ey, self.max_vy)
        cmd.angular.z = scale * clip(self.kyaw * yaw_err, self.max_vz)
        self.cmd_pub.publish(cmd)
        self.get_logger().info(
            f'cube=({self.filt_x:.2f}, {self.filt_y:.2f}) m -> '
            f'cmd=({cmd.linear.x:+.2f}, {cmd.linear.y:+.2f}, {cmd.angular.z:+.2f})',
            throttle_duration_sec=0.5,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WalkToTarget()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
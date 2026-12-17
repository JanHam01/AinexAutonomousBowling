"""Point the robot's head at a point on the lane (or anywhere TF knows).

  sub  /perception/look_at          geometry_msgs/PointStamped  look at this point once
  srv  /perception/look_at_marker   std_srvs/Trigger  look at the lane-start marker
                                    (from the lane pose if known, else start_pan/start_tilt)
  srv  /perception/look_at_pins     std_srvs/Trigger  look at the pin holder (pins_x/_y)

Parameters
  marker_x, marker_y     lane-start marker in the lane frame [m] (read from lane.yaml)
  pins_x, pins_y         middle of the pin holder in the lane frame [m]
  start_pan, start_tilt  head pose that sees the marker from the start spot [rad]
  move_time              seconds for the head move
  tilt_offset            added to every tilt [rad] (+ = look higher)

Example:
  ros2 service call /perception/look_at_pins std_srvs/srv/Trigger
  ros2 topic pub --once /perception/look_at geometry_msgs/msg/PointStamped \\
      "{header: {frame_id: lane}, point: {x: 1.0, y: 0.0, z: 0.04}}"
"""

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from ainex_motion.joint_commander import JointCommander
from bowling_perception.head_aim import head_angles


class HeadLookAt(Node):
    """Turns lane points into head_pan / head_tilt commands."""

    def __init__(self):
        super().__init__('head_look_at')
        p = self.declare_parameter
        self.marker = (float(p('marker_x', 0.0).value), float(p('marker_y', -0.25).value))
        self.pins = (float(p('pins_x', 1.0).value), float(p('pins_y', 0.0).value))
        self.start = (float(p('start_pan', -0.79).value), float(p('start_tilt', -0.46).value))
        self.move_time = float(p('move_time', 0.8).value)
        self.tilt_offset = float(p('tilt_offset', 0.0).value)
        self.body = p('body_frame', 'body_link').value
        self.lane = p('lane_frame', 'lane').value
        self.joints = JointCommander(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PointStamped, '/perception/look_at', self.on_point, 10)
        self.create_service(Trigger, '/perception/look_at_marker', self.on_marker)
        self.create_service(Trigger, '/perception/look_at_pins', self.on_pins)

    def look(self, frame, x, y, z):
        """Turn the head to (x, y, z) in `frame`. Returns (ok, message)."""
        try:
            tf = self.tf_buffer.lookup_transform(self.body, frame, Time())
        except Exception as ex:  # noqa: BLE001  (tf2 raises several exception types)
            return False, f'no TF {self.body} <- {frame}: {ex}'
        t, q = tf.transform.translation, tf.transform.rotation
        # rotate (x, y, z) by the quaternion, then translate
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        ux = 2 * (qy * z - qz * y)
        uy = 2 * (qz * x - qx * z)
        uz = 2 * (qx * y - qy * x)
        px = x + qw * ux + (qy * uz - qz * uy) + t.x
        py = y + qw * uy + (qz * ux - qx * uz) + t.y
        pz = z + qw * uz + (qx * uy - qy * ux) + t.z
        pan, tilt = head_angles((px, py, pz))
        tilt += self.tilt_offset
        self.joints.set_positions({'head_pan': pan, 'head_tilt': tilt}, self.move_time)
        msg = f'head_pan {pan:+.2f} head_tilt {tilt:+.2f} rad'
        self.get_logger().info(f'look at ({x:.2f}, {y:.2f}, {z:.2f}) in {frame}: {msg}')
        return True, msg

    def on_point(self, msg):
        p = msg.point
        ok, text = self.look(msg.header.frame_id or self.lane, p.x, p.y, p.z)
        if not ok:
            self.get_logger().warn(text)

    def on_marker(self, _req, res):
        res.success, res.message = self.look(self.lane, self.marker[0], self.marker[1], 0.0)
        if not res.success:                 # lane pose unknown yet: start pose
            self.joints.set_positions({'head_pan': self.start[0],
                                       'head_tilt': self.start[1]}, self.move_time)
            res.success, res.message = True, 'lane pose unknown, moved to start_pan/start_tilt'
        return res

    def on_pins(self, _req, res):
        res.success, res.message = self.look(self.lane, self.pins[0], self.pins[1], 0.04)
        return res


def main(args=None):
    rclpy.init(args=args)
    node = HeadLookAt()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

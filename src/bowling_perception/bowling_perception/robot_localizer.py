"""Robot pose in the lane frame from the lane-start ArUco marker.

Runs on top of ``ainex_sensing/aruco_detector`` (which publishes TF
``camera_optical_link -> aruco_<id>``) and ``ainex_sensing/imu_orientation``
(which publishes TF ``world -> base_link``). The math lives in lane_pose.py.

TF tree after this node:

    lane -> world -> base_link -> ... -> camera_optical_link -> aruco_<id>
    lane -> base_footprint

  pub  /perception/robot_pose      geometry_msgs/PoseStamped  (frame lane, base_footprint)
                                    header.stamp = time of the last marker sighting,
                                    so the game logic can see how old the pose is
  pub  /perception/marker_visible  std_msgs/Bool
  tf   lane -> world, lane -> base_footprint

When the marker is out of view the last ``lane -> world`` is held. That is only
correct while the robot stands still: once it walks, look at the marker again
(check ``marker_visible`` or the age of ``robot_pose``).

Parameters (measure the marker placement once with a ruler):
  marker_id        16
  marker_x/_y      marker centre in the lane frame [m]
  marker_yaw_deg   angle from the lane x axis to the marker's x axis (its right edge) [deg]
  marker_z         height of the marker surface above the table [m]
"""

import math

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from bowling_perception.geometry import quat_to_matrix
from bowling_perception.lane_pose import (PoseFilter, footprint, lane_T_marker, lane_T_world,
                                          make_T, yaw_of)


def _tf_to_T(tf):
    """geometry_msgs/TransformStamped -> 4x4 matrix."""
    t, q = tf.transform.translation, tf.transform.rotation
    return quat_to_matrix(t.x, t.y, t.z, q.x, q.y, q.z, q.w)


def _T_to_tf(T, parent, child, stamp):
    """4x4 matrix (yaw only rotation) -> geometry_msgs/TransformStamped."""
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x = float(T[0, 3])
    tf.transform.translation.y = float(T[1, 3])
    tf.transform.translation.z = float(T[2, 3])
    yaw = yaw_of(T)
    tf.transform.rotation.z = math.sin(yaw / 2)
    tf.transform.rotation.w = math.cos(yaw / 2)
    return tf


class RobotLocalizer(Node):
    """Turns the marker seen by the camera into the robot pose in the lane frame."""

    def __init__(self):
        super().__init__('robot_localizer')
        p = self.declare_parameter
        self.marker_frame = f"aruco_{p('marker_id', 16).value}"
        self.T_lane_marker = lane_T_marker(
            p('marker_x', 0.0).value, p('marker_y', -0.25).value,
            math.radians(p('marker_yaw_deg', 0.0).value), p('marker_z', 0.0).value)
        self.lane = p('lane_frame', 'lane').value
        self.world = p('world_frame', 'world').value
        self.body = p('body_frame', 'body_link').value
        self.feet = (p('left_foot_frame', 'l_ank_roll_link').value,
                     p('right_foot_frame', 'r_ank_roll_link').value)
        self.max_age = p('max_marker_age', 0.3).value          # [s] older marker TF = not seen
        self.filter = PoseFilter(p('filter_size', 5).value)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(PoseStamped, '/perception/robot_pose', 10)
        self.visible_pub = self.create_publisher(Bool, '/perception/marker_visible', 10)

        self.T_lane_world = None        # last estimate, held while the marker is not seen
        self.last_seen = None
        self.was_visible = None
        self.create_timer(1.0 / p('rate', 10.0).value, self.tick)
        self.get_logger().info(f'waiting for {self.marker_frame} on TF')

    def lookup(self, parent, child):
        """Latest TF parent -> child as a 4x4 matrix and its stamp, or (None, None)."""
        try:
            tf = self.tf_buffer.lookup_transform(parent, child, Time())
        except Exception:  # noqa: BLE001  (tf2 raises several exception types)
            return None, None
        return _tf_to_T(tf), Time.from_msg(tf.header.stamp)

    def tick(self):
        now = self.get_clock().now()
        T_world_marker, stamp = self.lookup(self.world, self.marker_frame)
        visible = (T_world_marker is not None
                   and now - stamp < Duration(seconds=self.max_age))
        if visible:
            T = lane_T_world(self.T_lane_marker, T_world_marker)
            x, y, yaw = self.filter.add(T[0, 3], T[1, 3], yaw_of(T))
            self.T_lane_world = make_T(x, y, T[2, 3], yaw)
            self.last_seen = stamp
        if visible != self.was_visible:
            self.get_logger().info(f'{self.marker_frame} {"visible" if visible else "lost"}')
            if not visible:
                self.filter.reset()
            self.was_visible = visible
        self.visible_pub.publish(Bool(data=bool(visible)))
        if self.T_lane_world is None:
            return

        msg_now = now.to_msg()
        self.tf_pub.sendTransform(_T_to_tf(self.T_lane_world, self.lane, self.world, msg_now))

        T_world_body, _ = self.lookup(self.world, self.body)
        left, _ = self.lookup(self.world, self.feet[0])
        right, _ = self.lookup(self.world, self.feet[1])
        if T_world_body is None or left is None or right is None:
            self.get_logger().warn('robot TF (body/ankles) missing', throttle_duration_sec=5.0)
            return
        fx, fy, fyaw = footprint(self.T_lane_world, left[:3, 3], right[:3, 3], T_world_body)
        T_fp = make_T(fx, fy, 0.0, fyaw)
        self.tf_pub.sendTransform(_T_to_tf(T_fp, self.lane, 'base_footprint', msg_now))

        pose = PoseStamped()
        pose.header.stamp = self.last_seen.to_msg()
        pose.header.frame_id = self.lane
        pose.pose.position.x, pose.pose.position.y = fx, fy
        pose.pose.orientation.z = math.sin(fyaw / 2)
        pose.pose.orientation.w = math.cos(fyaw / 2)
        self.pose_pub.publish(pose)
        self.get_logger().info(
            f'robot in lane: x {100 * fx:+6.1f} cm  y {100 * fy:+6.1f} cm  '
            f'yaw {math.degrees(fyaw):+6.1f} deg', throttle_duration_sec=1.0)


def main(args=None):
    rclpy.init(args=args)
    node = RobotLocalizer()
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

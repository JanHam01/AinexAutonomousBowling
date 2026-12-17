"""Robot pose in the lane frame from the lane-start ArUco marker.

Runs on top of ``ainex_sensing/aruco_detector`` (which publishes TF
``camera_optical_link -> aruco_<id>``) and ``ainex_sensing/imu_orientation``
(which publishes TF ``world -> base_link``). The math lives in lane_pose.py.

The marker lies flat, so its PnP pose alone gives where the camera is above the
table and where it looks. From the robot model only the camera's horizontal
offset and heading in body_link are used (head pan); the head tilt and the leg
angles are not, so a crouched or walking posture cannot bias the result.
base_footprint is body_link projected straight down onto the table.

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

Calibration instead of a ruler: stand the robot facing down the lane at a
known lane pose (start_x/_y/_yaw_deg; e.g. on the centreline, start_x = minus
the distance from the middle of its feet to the start line), with the marker in view, then

  ros2 service call /robot_localizer/calibrate std_srvs/srv/Trigger

The node then uses the measured placement and prints the lines for lane.yaml.
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from bowling_perception.lane_pose import (PoseFilter, calibrate_marker2d, camera_in_body2d,
                                          camera_in_marker2d, compose2d, inv2d, make_T,
                                          robot_in_lane2d, wrap, yaw_of)


def _tf_to_T(tf):
    """geometry_msgs/TransformStamped -> 4x4 matrix."""
    t, q = tf.transform.translation, tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = (t.x, t.y, t.z)
    return T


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
        self.marker = (float(p('marker_x', 0.0).value), float(p('marker_y', -0.25).value),
                       math.radians(float(p('marker_yaw_deg', 0.0).value)))
        p('marker_z', 0.0)              # kept so old lane.yaml files still load; not used
        self.lane = p('lane_frame', 'lane').value
        self.world = p('world_frame', 'world').value
        self.body = p('body_frame', 'body_link').value
        self.camera = p('camera_frame', 'camera_optical_link').value
        self.max_age = p('max_marker_age', 0.3).value          # [s] older marker TF = not seen
        self.filter = PoseFilter(p('filter_size', 5).value)
        self.start = (float(p('start_x', 0.0).value), float(p('start_y', 0.0).value),
                      math.radians(float(p('start_yaw_deg', 0.0).value)))
        self.calib = []                 # recent (camera in marker, camera in body) samples
        self.create_service(Trigger, '~/calibrate', self.on_calibrate)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(PoseStamped, '/perception/robot_pose', 10)
        self.visible_pub = self.create_publisher(Bool, '/perception/marker_visible', 10)

        self.robot = None               # last (x, y, yaw) in the lane, held while not seen
        self.body_z = 0.2               # body_link height above the table [m], from the marker
        self.last_seen = None
        self.was_visible = None
        self.create_timer(1.0 / p('rate', 10.0).value, self.tick)
        m = self.marker
        self.get_logger().info(
            f'marker {self.marker_frame} at lane x {m[0]:+.3f} y {m[1]:+.3f} m, '
            f'yaw {math.degrees(m[2]):+.1f} deg; calibration start x {self.start[0]:+.3f} '
            f'y {self.start[1]:+.3f} m (from lane.yaml, or defaults if the launch warned '
            f'that the file is missing)')
        self.get_logger().info(f'waiting for {self.marker_frame} on TF')

    def lookup(self, parent, child):
        """Latest TF parent -> child as a 4x4 matrix and its stamp, or (None, None)."""
        try:
            tf = self.tf_buffer.lookup_transform(parent, child, Time())
        except Exception:  # noqa: BLE001  (tf2 raises several exception types)
            return None, None
        return _tf_to_T(tf), Time.from_msg(tf.header.stamp)

    def tick(self):
        """Update the robot pose from the marker (if seen) and publish pose and TF."""
        now = self.get_clock().now()
        T_cam_marker, stamp = self.lookup(self.camera, self.marker_frame)
        T_body_cam, _ = self.lookup(self.body, self.camera)
        visible = (T_cam_marker is not None and T_body_cam is not None
                   and now - stamp < Duration(seconds=self.max_age))
        if visible:
            cam_marker, cam_h = camera_in_marker2d(T_cam_marker)
            cam_body = camera_in_body2d(T_body_cam)
            self.calib = (self.calib + [(cam_marker, cam_body)])[-20:]
            x, y, yaw = robot_in_lane2d(self.marker, cam_marker, cam_body)
            self.robot = self.filter.add(x, y, yaw)
            self.body_z = cam_h - float(T_body_cam[2, 3])
            self.last_seen = stamp
            rel = compose2d(cam_body, inv2d(cam_marker))        # marker seen from the body
            self.get_logger().info(
                f'marker from body: {100 * rel[0]:5.1f} cm ahead  {-100 * rel[1]:5.1f} cm right'
                f' | camera {100 * cam_h:4.1f} cm above the table', throttle_duration_sec=1.0)
        if visible != self.was_visible and (visible or self.was_visible is not None):
            self.get_logger().info(f'{self.marker_frame} {"visible" if visible else "lost"}')
            if not visible:
                self.filter.reset()
                self.calib = []
        self.was_visible = visible
        self.visible_pub.publish(Bool(data=bool(visible)))
        if self.robot is None:
            return

        x, y, yaw = self.robot
        msg_now = now.to_msg()
        # world = base_link origin (= body_link), levelled by the IMU, x along the body heading
        self.tf_pub.sendTransform(_T_to_tf(make_T(x, y, self.body_z, yaw),
                                           self.lane, self.world, msg_now))
        self.tf_pub.sendTransform(_T_to_tf(make_T(x, y, 0.0, yaw),
                                           self.lane, 'base_footprint', msg_now))
        pose = PoseStamped()
        pose.header.stamp = self.last_seen.to_msg()
        pose.header.frame_id = self.lane
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)
        self.pose_pub.publish(pose)
        self.get_logger().info(
            f'robot in lane: x {100 * x:+6.1f} cm  y {100 * y:+6.1f} cm  '
            f'yaw {math.degrees(yaw):+6.1f} deg', throttle_duration_sec=1.0)

    def on_calibrate(self, _req, res):
        """Measure where the marker lies, with the robot standing at the start pose."""
        if len(self.calib) < 5:
            res.success = False
            res.message = f'need the marker in view for a moment ({len(self.calib)}/5 samples)'
            return res
        est = np.array([calibrate_marker2d(self.start, cm, cb) for cm, cb in self.calib])
        yaw0 = est[-1, 2]
        myaw = wrap(yaw0 + float(np.median([wrap(a - yaw0) for a in est[:, 2]])))
        mx, my = (float(v) for v in np.median(est[:, :2], axis=0))
        self.marker = (mx, my, myaw)
        self.filter.reset()
        yaml = f'marker_x: {mx:.3f}\nmarker_y: {my:.3f}\nmarker_yaw_deg: {math.degrees(myaw):.1f}'
        self.get_logger().info('calibrated, put this into config/lane.yaml:\n' + yaml)
        res.success, res.message = True, yaml
        return res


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

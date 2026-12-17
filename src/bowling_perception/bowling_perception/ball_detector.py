"""ROS 2 node: find the ball, locate it on the lane and track its motion.

Per camera frame: strongly saturated orange mask -> largest inscribed circle per blob ->
its centre ray is intersected with the plane z = ball radius in `target_frame` (TF +
calibration) -> a size check against the expected image size of the ball there -> best
candidate. The published position is the median of the last frames at rest, the newest
while rolling; the velocity is a line fit over the last `velocity_window` s and is only
reported (with moving = true) when the ball has also travelled more than `min_travel`.

Topics
  sub  image_topic (sensor_msgs/CompressedImage)
  pub  /perception/ball           bowling_interfaces/BallState, frame target_frame
  pub  ~/debug_image/compressed
  pub  ~/marker                   visualization_msgs/Marker (sphere, for RViz)

Tune the color with the ball in view:  ros2 run bowling_perception hsv_tuner
(the ball needs a much higher s_low than the pins).
"""
import os

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from bowling_interfaces.msg import BallState
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from visualization_msgs.msg import Marker

from bowling_perception import geometry as geo
from bowling_perception.ball_vision import (HSV_KEYS, BallParams, BallTracker, detect_ball,
                                            draw_ball)


class BallDetector(Node):

    def __init__(self):
        super().__init__('ball_detector')
        d = BallParams()
        for name, val in [
            ('image_topic', '/camera_image/compressed'),
            ('camera_info_path', ''),
            ('target_frame', 'lane'),
            ('camera_frame', 'camera_optical_link'),
            ('state_topic', '/perception/ball'),
            ('radius', d.radius),
            ('min_area', d.min_area),
            ('h_wrap', d.h_wrap),
            ('min_core_px', d.min_core_px),
            ('size_tolerance', d.size_tolerance),
            ('kernel_size', d.kernel_size),
            ('velocity_window', 0.5),
            ('moving_speed', 0.08),
            ('min_travel', 0.03),
            ('median_n', 5),
            ('show_window', False),
        ]:
            self.declare_parameter(name, val)
        for k, v in zip(HSV_KEYS, d.hsv):
            self.declare_parameter(f'ball.{k}', v)

        calib = self.p('camera_info_path') or os.path.join(
            get_package_share_directory('ainex_sensing'), 'config', 'camera_ainex07.yaml')
        self.K, self.D, self.model, _ = geo.load_calibration(calib)
        self.tracker = BallTracker(self.p('velocity_window'), self.p('moving_speed'),
                                   median_n=self.p('median_n'), min_travel=self.p('min_travel'))
        self.last = None                 # last published BallState with a position

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(BallState, self.p('state_topic'), 10)
        self.debug_pub = self.create_publisher(CompressedImage, '~/debug_image/compressed', 1)
        self.marker_pub = self.create_publisher(Marker, '~/marker', 1)
        self.create_subscription(CompressedImage, self.p('image_topic'), self.on_image, 1)
        self.get_logger().info(f'ball detector: calibration {calib}, '
                               f'radius {self.p("radius") * 100:.1f} cm')

    def p(self, name):
        return self.get_parameter(name).value

    def params(self):
        return BallParams(hsv=tuple(self.p(f'ball.{k}') for k in HSV_KEYS),
                          radius=self.p('radius'), min_area=self.p('min_area'),
                          h_wrap=self.p('h_wrap'), min_core_px=self.p('min_core_px'),
                          size_tolerance=self.p('size_tolerance'),
                          kernel_size=self.p('kernel_size'))

    def lookup_camera(self):
        try:
            t = self.tf_buffer.lookup_transform(
                self.p('target_frame'), self.p('camera_frame'), rclpy.time.Time())
        except TransformException as ex:
            self.get_logger().warn(f'TF: {ex}', throttle_duration_sec=2.0)
            return None
        tr, q = t.transform.translation, t.transform.rotation
        return geo.quat_to_matrix(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        T_tc = self.lookup_camera()
        balls = detect_ball(img, self.params(), self.K, self.D, self.model, T_tc)
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if t == 0.0:                         # unstamped camera: use the arrival time
            t = self.get_clock().now().nanoseconds * 1e-9

        out = BallState()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.p('target_frame')
        best = balls[0] if balls and balls[0].xy is not None else None
        self.tracker.update(t, best.xy if best else None)
        if best:
            out.detected = True
            out.moving = self.tracker.moving()
            # at rest: median of the last frames (no jitter); rolling: newest (no lag)
            xy = best.xy if out.moving else self.tracker.position()
            out.position.x, out.position.y = float(xy[0]), float(xy[1])
            out.position.z = float(self.p('radius'))
            out.confidence = float(np.clip(best.score, 0.0, 1.0))
            out.velocity.x, out.velocity.y = self.tracker.still_speed()
            self.last = out
            self.publish_marker(out)
        elif self.last is not None:          # not in view: keep the last position
            out.position = self.last.position
        self.pub.publish(out)

        vis = draw_ball(img, balls)
        status = ('no TF' if T_tc is None else
                  f'ball x {out.position.x:.2f} y {out.position.y:.2f} '
                  f'v {np.hypot(out.velocity.x, out.velocity.y):.2f} m/s'
                  f'{" MOVING" if out.moving else ""}' if best else 'no ball')
        cv2.putText(vis, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        dbg = CompressedImage(header=msg.header, format='jpeg')
        dbg.data = cv2.imencode('.jpg', vis)[1].tobytes()
        self.debug_pub.publish(dbg)
        if self.p('show_window'):
            cv2.imshow('ball_detector', vis)
            cv2.waitKey(1)

    def publish_marker(self, s):
        m = Marker()
        m.header = s.header
        m.ns, m.id, m.type, m.action = 'ball', 0, Marker.SPHERE, Marker.ADD
        m.pose.position = s.position
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 2 * float(self.p('radius'))
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.4, 0.0, 1.0
        self.marker_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = BallDetector()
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

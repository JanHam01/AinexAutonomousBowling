from functools import partial
 
import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PointStamped, Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import RegionOfInterest
from tf2_geometry_msgs import do_transform_point, do_transform_vector3
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener


def load_calibration(path):

    with open(path) as f:
        c = yaml.safe_load(f)
    K = np.array(c['camera_matrix']['data'], dtype=np.float64).reshape(3, 3)
    D = np.array(c['distortion_coefficients']['data'], dtype=np.float64).ravel()
    model = c.get('distortion_model', 'plumb_bob')
    return K, D, model

class GroundPorjector(Node):
    def __init__(self):
        super().__init__('ground_projector')
        self.declare_parameter('camera_info_path', '')
        self.declare_parameter('target_frame', 'l_sole')
        self.declare_parameter('camera_frame', 'camera_optical_link')
 
        path = self.get_parameter('camera_info_path').value
        if not path:
            raise RuntimeError('Parameter camera_info_path is empty')
        self.K, self.D, self.dist_model = load_calibration(path)
        self.target_frame = self.get_parameter('target_frame').value
        self.camera_frame = self.get_parameter('camera_frame').value
        self.get_logger().info(f'K=\n{self.K}\nD={self.D} ({self.dist_model})')
 
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
 
        self.flow_pub = self.create_publisher(PointStamped, '/ground_projector/flow_point', 10)
        self.yolo_pub = self.create_publisher(PointStamped, '/ground_projector/yolo_point', 10)
        self.create_subscription(RegionOfInterest, '/flow_tracker/box',
                                 partial(self.on_box, pub=self.flow_pub, name='flow'), 10)
        self.create_subscription(RegionOfInterest, '/yolo_detector/box',
                                 partial(self.on_box, pub=self.yolo_pub, name='yolo'), 10)
        

    def pixel_to_ray(self, u, v):
        """Pixel -> normalized ray (x, y, 1) in the optical frame (z fwd, x right, y down)."""
        pix = np.array([[[u, v]]], dtype=np.float64)
        if self.dist_model in ('fisheye', 'equidistant'):
            n = cv2.fisheye.undistortPoints(pix, self.K, self.D[:4])
        else:
            n = cv2.undistortPoints(pix, self.K, self.D)
        x, y = n[0, 0]
        return float(x), float(y), 1.0
 
    def on_box(self, roi, pub, name):
        if roi.width == 0 or roi.height == 0:
            return
        u = roi.x_offset + roi.width / 2.0
        v = float(roi.y_offset + roi.height)          
        rx, ry, rz = self.pixel_to_ray(u, v)
 
        try:
            t = self.tf_buffer.lookup_transform(
                self.target_frame,      
                self.camera_frame,      
                rclpy.time.Time())
        except TransformException as ex:
            self.get_logger().info(
                f'Could not transform {self.camera_frame} to {self.target_frame}: {ex}',
                throttle_duration_sec=2.0)
            return

        origin_cam = PointStamped()
        origin_cam.header.frame_id = self.camera_frame
        o = do_transform_point(origin_cam, t).point
 
        ray_cam = Vector3Stamped()
        ray_cam.header.frame_id = self.camera_frame
        ray_cam.vector.x, ray_cam.vector.y, ray_cam.vector.z = rx, ry, rz
        d = do_transform_vector3(ray_cam, t).vector
 
        if d.z > -1e-6:
            self.get_logger().warn(f'[{name}] ray does not hit the table plane',
                                   throttle_duration_sec=2.0)
            return
        s = -o.z / d.z
 
        msg = PointStamped()
        msg.header.frame_id = self.target_frame
        msg.header.stamp = rclpy.time.Time().to_msg() 
        msg.point.x = o.x + s * d.x
        msg.point.y = o.y + s * d.y
        msg.point.z = 0.0
        pub.publish(msg)
        self.get_logger().info(
            f'[{name}] px=({u:.0f},{v:.0f}) -> {self.target_frame} '
            f'({msg.point.x*100:.1f}, {msg.point.y*100:.1f}) cm',
            throttle_duration_sec=0.5)

def main(args=None):
    rclpy.init(args=args)
    node = GroundPorjector()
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

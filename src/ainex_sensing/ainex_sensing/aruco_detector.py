from collections import deque

import cv2
import numpy as np
import rclpy
import yaml

from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, RegionOfInterest
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from std_msgs.msg import Int32
from tf2_ros import TransformBroadcaster


class ArucoDetector(Node):
    def __init__(self):
        super().__init__('aruco_detector')

        # Parameters
        package_dir = get_package_share_directory('ainex_sensing')
        default_file = f'{package_dir}/config/camera_ainex07.yaml'

        self.declare_parameter('camera_info_file', default_file)
        self.marker_size = self.declare_parameter('marker_size', 0.10).value
        refine = self.declare_parameter('corner_refinement', True).value
        # Measuring: every log_period s, log the distance of each marker and how stable and how
        # often it is detected over the last log_window frames (0: no log).
        self.log_period = self.declare_parameter('log_period', 1.0).value
        window = self.declare_parameter('log_window', 30).value
        self.frames = deque(maxlen=window)      # per frame: (set of detected ids, sharpness)
        self.poses = {}                         # id -> deque of tvec [m] of the last detections

        camera_file = self.get_parameter('camera_info_file').value
        self.marker_size = self.get_parameter('marker_size').value
        self.tf_broadcaster = TransformBroadcaster(self)
        self.target_marker_id = self.declare_parameter('target_marker_id', 3).value
        self.box_pub = self.create_publisher(RegionOfInterest, '/aruco_detector/box', 10)
        self.dest_marker_id = self.declare_parameter('dest_marker_id', -1).value
        self.dest_marker_size = self.declare_parameter('dest_marker_size', 0.10).value
        self.create_subscription(Int32, '/aruco_detector/target_id', self._on_target_id, 10)
        # Only these marker ids are used (others are ignored, also in the image); [-1] = all.
        ids = list(self.declare_parameter('marker_ids', [-1]).value)
        self.marker_ids = None if -1 in ids else {int(i) for i in ids}

        if not np.isfinite(self.marker_size) or self.marker_size <= 0:
            raise ValueError('Set marker_size to the measured length in meters.')

        # Load calibration
        with open(camera_file) as file:
            calibration = yaml.safe_load(file)

        self.K = np.array(
            calibration['camera_matrix']['data'], dtype=float
        ).reshape(3, 3)
        self.D = np.array(
            calibration['distortion_coefficients']['data'], dtype=float
        )
        self.calib_size = (calibration.get('image_width'), calibration.get('image_height'))
        self.size_checked = False

        # Marker corners in the order required by IPPE_SQUARE
        half = self.marker_size / 2
        self.marker_points = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0],
        ], dtype=float)
        d_half = self.dest_marker_size / 2
        self.dest_marker_points = np.array([
            [-d_half,  d_half, 0],
            [ d_half,  d_half, 0],
            [ d_half, -d_half, 0],
            [-d_half, -d_half, 0],
        ], dtype=float)

        # Works with OpenCV 4.6 (legacy functions) and >= 4.7 (ArucoDetector class)
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_50
        )
        # Sub-pixel corners: a small marker is only ~50 px wide, so whole-pixel corners make the
        # pose jitter by several mm (mostly in depth).
        if hasattr(cv2.aruco, 'DetectorParameters_create'):      # OpenCV <= 4.6
            self.parameters = cv2.aruco.DetectorParameters_create()
        else:                                                    # OpenCV >= 4.7
            self.parameters = cv2.aruco.DetectorParameters()
        self.parameters.minMarkerPerimeterRate = 0.02
        self.parameters.adaptiveThreshWinSizeMin = 3
        self.parameters.adaptiveThreshWinSizeMax = 35
        self.parameters.adaptiveThreshWinSizeStep = 4
        self.parameters.adaptiveThreshConstant = 5
        self.parameters.polygonalApproxAccuracyRate = 0.035
        self.parameters.minOtsuStdDev = 5.0
        self.parameters.perspectiveRemoveIgnoredMarginPerCell = 0.18
        self.parameters.errorCorrectionRate = 0.5
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if refine:
            self.parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.parameters.cornerRefinementWinSize = 3
            self.parameters.cornerRefinementMaxIterations = 50
            self.parameters.cornerRefinementMinAccuracy = 0.01

        if hasattr(cv2.aruco, 'ArucoDetector'):                  # OpenCV >= 4.7
            detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
            self.detect = detector.detectMarkers
        else:                                                    # OpenCV <= 4.6
            self.detect = lambda image: cv2.aruco.detectMarkers(
                image, self.dictionary, parameters=self.parameters)

        if self.log_period > 0:
            self.create_timer(self.log_period, self.log_stats)

        self.subscription = self.create_subscription(
            CompressedImage,
            '/camera_image/compressed',
            self.on_image,
            qos_profile_sensor_data,
        )

        self.get_logger().info(f'OpenCV: {cv2.__version__}')

    def _on_target_id(self, msg: Int32):
        self.target_marker_id = int(msg.data)
        self.get_logger().info(f'Switched target_marker_id to {self.target_marker_id}')

    def on_image(self, msg):
        # Decode the JPEG image
        data = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if image is None:
            return

        # K is only valid for the image size of the calibration
        if not self.size_checked:
            self.size_checked = True
            h, w = image.shape[:2]
            self.get_logger().info(f'image {w}x{h}, calibration {self.calib_size[0]}x'
                                   f'{self.calib_size[1]}')
            if None not in self.calib_size and (w, h) != tuple(self.calib_size):
                sx, sy = w / self.calib_size[0], h / self.calib_size[1]
                self.K = self.K * np.array([[sx], [sy], [1.0]])
                self.get_logger().warn(f'image size differs from the calibration: K scaled by '
                                       f'({sx:.3f}, {sy:.3f})')

        # Detect and draw markers
        # (sharpening the image before the detection was tried: it shifts the corners, biases
        # the depth by ~1 cm and creates false markers)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids = self.keep_wanted(*self.detect(gray)[:2])
        if ids is None:
            corners, ids = self.keep_wanted(
                *self.detect(self.clahe.apply(np.max(image, axis=2)))[:2])
        detected, sharpness = set(), None

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)

            for marker_id, marker_corners in zip(ids.flatten(), corners):
                pts = (self.dest_marker_points
                       if int(marker_id) == self.dest_marker_id else self.marker_points)
                success, rvec, tvec = cv2.solvePnP(
                    pts,
                    marker_corners.reshape(4, 2),
                    self.K,
                    self.D,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )

                if success and tvec[2, 0] > 0:
                    self.broadcast_marker(int(marker_id), rvec, tvec)
                    if int(marker_id) == self.target_marker_id:
                        x, y, w, h = cv2.boundingRect(
                            marker_corners.reshape(4, 2).astype(np.float32)
                        )
                        box = RegionOfInterest()
                        box.x_offset = max(0, int(x))
                        box.y_offset = max(0, int(y))
                        box.width = int(w)
                        box.height = int(h)
                        self.box_pub.publish(box)
                    detected.add(int(marker_id))
                    self.poses.setdefault(int(marker_id),
                                          deque(maxlen=self.frames.maxlen)).append(tvec.ravel())
                    sharpness = self.sharpness(gray, marker_corners)

                    cv2.drawFrameAxes(
                        image, self.K, self.D, rvec, tvec,
                        self.marker_size / 2,
                    )

        self.frames.append((detected, sharpness))
        cv2.imshow('ArUco', image)
        cv2.waitKey(1)

    def keep_wanted(self, corners, ids):
        """Drop markers whose id is not in the marker_ids parameter; (corners, None) if none
        is left."""
        if ids is None or self.marker_ids is None:
            return corners, ids
        keep = [i for i, m in enumerate(ids.flatten()) if int(m) in self.marker_ids]
        if not keep:
            return corners, None
        return [corners[i] for i in keep], ids[keep]

    @staticmethod
    def sharpness(gray, marker_corners) -> float:
        """Focus measure: variance of the Laplacian in the bounding box of the marker. Higher is
        sharper. Compare values of the same marker at the same distance, not between setups."""
        x, y, w, h = cv2.boundingRect(marker_corners.reshape(4, 2).astype(np.float32))
        roi = gray[max(y, 0):y + h, max(x, 0):x + w]
        return float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0

    def log_stats(self):
        """Distance of each marker (camera -> marker center, from tvec), its spread over the
        last detections, and in how many of the last frames it was detected."""
        n = len(self.frames)
        if n == 0:
            self.get_logger().info('no images received')
            return
        for marker_id, poses in self.poses.items():
            seen = sum(marker_id in ids for ids, _ in self.frames)
            if seen == 0:
                continue
            t = np.array(poses)[-seen:]                  # detections inside the window
            d = 100 * np.linalg.norm(t, axis=1)
            sharp = [s for ids, s in self.frames if marker_id in ids and s is not None]
            x, y, z = 100 * t[-1]
            self.get_logger().info(
                f'aruco_{marker_id}: dist {d[-1]:5.1f} cm (x {x:+5.1f}, y {y:+5.1f}, z {z:5.1f}) '
                f'| last {seen}: mean {d.mean():5.1f} cm, std {d.std():4.2f} cm, '
                f'range {np.ptp(d):4.1f} cm | seen in {seen}/{n} frames ({100 * seen / n:3.0f} %) '
                f'| sharpness {np.median(sharp):5.0f} ({min(sharp):.0f}-{max(sharp):.0f})')
        if not any(ids for ids, _ in self.frames):
            self.get_logger().info(f'no marker in the last {n} frames')

    def broadcast_marker(self, marker_id, rvec, tvec):
        transform = TransformStamped()

        # Use the PC clock, not the image timestamp.
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'camera_optical_link'
        transform.child_frame_id = f'aruco_{marker_id}'

        # solvePnP already provides the marker pose in the optical frame.
        transform.transform.translation.x = float(tvec[0, 0])
        transform.transform.translation.y = float(tvec[1, 0])
        transform.transform.translation.z = float(tvec[2, 0])

        # rvec is an axis-angle rotation vector, not Euler angles.
        # SciPy returns the quaternion in ROS order: x, y, z, w.
        q = Rotation.from_rotvec(rvec.flatten()).as_quat()

        transform.transform.rotation.x = float(q[0])
        transform.transform.rotation.y = float(q[1])
        transform.transform.rotation.z = float(q[2])
        transform.transform.rotation.w = float(q[3])

        self.tf_broadcaster.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
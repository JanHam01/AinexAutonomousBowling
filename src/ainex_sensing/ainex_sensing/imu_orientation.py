import numpy as np
import rclpy

from geometry_msgs.msg import TransformStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster


FALL_ANGLE = np.radians(60.0)
FALL_HOLD_TIME = 1.0  # seconds


class ImuOrientation(Node):
    def __init__(self):
        super().__init__('imu_orientation')

        # Rotates a vector from imu_link into base_link: v_base = R * v_imu.
        # From the URDF joint "imu": rpy = (pi/2, 0, -pi/2).
        self.R = np.array([
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])

        # Fall detector: the published state, and the state the current
        # samples point to, which has to hold before it is published.
        self.state = None
        self.candidate = None
        self.candidate_since = self.get_clock().now()

        self.rpy_publisher = self.create_publisher(
            Vector3Stamped, '/imu/rpy', 10
        )
        self.fall_publisher = self.create_publisher(String, '/fall_state', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.subscription = self.create_subscription(
            Imu,
            '/imu/data_raw',
            self.on_imu,
            qos_profile_sensor_data,
        )

    def on_imu(self, msg):
        # Rotate both measurements into base_link.
        acc = msg.linear_acceleration
        gyro = msg.angular_velocity
        ax, ay, az = self.R @ np.array([acc.x, acc.y, acc.z])
        _, _, yaw_rate = self.R @ np.array([gyro.x, gyro.y, gyro.z])

        # At rest the accelerometer measures the reaction to gravity:
        # a = g * (-sin(pitch), cos(pitch)*sin(roll), cos(pitch)*cos(roll))
        roll = float(np.arctan2(ay, az))
        pitch = float(np.arctan2(-ax, np.sqrt(ay**2 + az**2)))

        rpy = Vector3Stamped()
        # Use the PC clock, the robot clock is not synchronized with it.
        rpy.header.stamp = self.get_clock().now().to_msg()
        rpy.header.frame_id = 'base_link'
        rpy.vector.x = roll
        rpy.vector.y = pitch
        rpy.vector.z = float(yaw_rate)
        self.rpy_publisher.publish(rpy)

        self.get_logger().info(
            f'roll: {np.degrees(roll):7.1f} deg  '
            f'pitch: {np.degrees(pitch):7.1f} deg',
            throttle_duration_sec=0.5,
        )

        self.update_fall_state(roll, pitch)
        self.broadcast_orientation(roll, pitch)

    def broadcast_orientation(self, roll, pitch):
        transform = TransformStamped()

        # Use the PC clock, the robot clock is not synchronized with it.
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'world'
        transform.child_frame_id = 'base_link'

        # The translation stays at its default of zero.
        # 'ZYX' applies yaw, pitch, roll about the body axes, the same order
        # as the URDF. SciPy returns the quaternion as x, y, z, w.
        q = Rotation.from_euler('ZYX', [0.0, pitch, roll]).as_quat()

        transform.transform.rotation.x = float(q[0])
        transform.transform.rotation.y = float(q[1])
        transform.transform.rotation.z = float(q[2])
        transform.transform.rotation.w = float(q[3])

        self.tf_broadcaster.sendTransform(transform)

    @staticmethod
    def classify(roll, pitch):
        # Check pitch first: lying on the front or back, the y-z part of the
        # arrow almost vanishes, so roll is mostly noise.
        if pitch > FALL_ANGLE:
            return 'fallen_forward'
        if pitch < -FALL_ANGLE:
            return 'fallen_backward'
        if roll > FALL_ANGLE:
            return 'fallen_right'
        if roll < -FALL_ANGLE:
            return 'fallen_left'
        return 'stand'

    def update_fall_state(self, roll, pitch):
        candidate = self.classify(roll, pitch)
        now = self.get_clock().now()

        # The samples changed their mind, so restart the timer.
        if candidate != self.candidate:
            self.candidate = candidate
            self.candidate_since = now

        # A fall has to hold for FALL_HOLD_TIME, recovery counts immediately.
        held = (now - self.candidate_since).nanoseconds * 1e-9
        confirmed = candidate == 'stand' or held >= FALL_HOLD_TIME

        # Publish only when the confirmed state changes.
        if candidate != self.state and confirmed:
            self.state = candidate
            self.fall_publisher.publish(String(data=candidate))
            self.get_logger().info(f'fall state: {candidate}')


def main(args=None):
    rclpy.init(args=args)
    node = ImuOrientation()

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

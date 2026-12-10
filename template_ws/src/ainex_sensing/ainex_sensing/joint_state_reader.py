#!/usr/bin/env python3
"""
Exercise 1 - joint_state_reader

Requests the joint positions from the service /get_joint_positions
(servo_interfaces/srv/GetJointPosition) with a 5 Hz timer and publishes them
as sensor_msgs/msg/JointState on /ainex_joint_states.

    GetJointPosition.srv:   uint8[] ids  ---  float32[] position

The response contains no IDs, so position[i] belongs to ids[i] of the request.
The servo ID <-> joint name mapping comes from
ainex_description/config/joint_ids.yaml.
"""

import os

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import JointState
from servo_interfaces.srv import GetJointPosition


def load_joint_ids(path):
    """Return {joint_name: servo_id} from joint_ids.yaml.

    Works with a flat mapping (`r_hip_yaw: 12`), a mapping nested under one
    top-level key or a ROS parameter file, and the inverse (`12: r_hip_yaw`).
    """
    with open(path, 'r') as f:
        data = yaml.safe_load(f)

    # Unwrap e.g. {joint_ids: {...}} or {/**: {ros__parameters: {...}}}
    while isinstance(data, dict) and len(data) == 1 and \
            isinstance(next(iter(data.values())), dict):
        data = next(iter(data.values()))

    mapping = {}
    for key, value in data.items():
        if isinstance(key, str) and isinstance(value, int):
            mapping[key] = value
        elif isinstance(key, int) and isinstance(value, str):
            mapping[value] = key
        elif isinstance(value, dict) and 'id' in value:
            mapping[str(key)] = int(value['id'])

    if not mapping:
        raise RuntimeError(f'Could not read the joint/servo mapping from {path}')
    return mapping


class JointStateReader(Node):

    def __init__(self):
        super().__init__('joint_state_reader')

        default_ids_file = os.path.join(
            get_package_share_directory('ainex_description'),
            'config', 'joint_ids.yaml')

        rate = self.declare_parameter('rate', 5.0).value   # servo bus: max 5 Hz
        ids_file = self.declare_parameter(
            'joint_ids_file', default_ids_file).value

        name_to_id = load_joint_ids(ids_file)
        # Fixed request order -> response position[i] belongs to servo_ids[i]
        self.joint_names = sorted(name_to_id, key=name_to_id.get)
        self.servo_ids = [name_to_id[n] for n in self.joint_names]
        self.get_logger().info(
            f'{len(self.servo_ids)} joints from {ids_file}: '
            + ', '.join(f'{n}={i}' for n, i in zip(self.joint_names, self.servo_ids)))

        self.client = self.create_client(GetJointPosition, '/get_joint_positions')
        self.publisher = self.create_publisher(JointState, '/ainex_joint_states', 10)

        self.future = None   # request currently waiting for an answer
        self.timer = self.create_timer(1.0 / rate, self.on_timer)

    def on_timer(self):
        # Do not send a new request while the previous one is not answered yet
        if self.future is not None and not self.future.done():
            return

        if not self.client.service_is_ready():
            self.get_logger().warn('Waiting for /get_joint_positions ...',
                                   throttle_duration_sec=5.0)
            return

        request = GetJointPosition.Request()
        request.ids = self.servo_ids

        # Asynchronous call: never block inside the timer callback
        self.future = self.client.call_async(request)
        self.future.add_done_callback(self.on_response)

    def on_response(self, future):
        try:
            response = future.result()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'/get_joint_positions failed: {e}')
            return

        positions = list(response.position)
        if len(positions) != len(self.servo_ids):
            self.get_logger().warn(
                f'Expected {len(self.servo_ids)} positions, got {len(positions)}',
                throttle_duration_sec=2.0)
            return

        msg = JointState()
        # The response has no timestamp -> use the clock of the PC
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = [float(p) for p in positions]   # already in rad
        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = JointStateReader()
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

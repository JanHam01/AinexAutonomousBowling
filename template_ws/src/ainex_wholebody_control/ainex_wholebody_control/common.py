"""Small helpers for the nodes (given)."""
import os

import pinocchio as pin
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped


def urdf_path() -> str:
    """Path of the URDF of ainex_description."""
    return os.path.join(get_package_share_directory('ainex_description'), 'urdf', 'ainex.urdf')


def load_posture(name: str) -> dict:
    """Posture {joint name: angle in rad} from config/postures.yaml of your ainex_motion
    package (Tutorial 4)."""
    path = os.path.join(get_package_share_directory('ainex_motion'), 'config', 'postures.yaml')
    with open(path, 'r') as f:
        return dict(yaml.safe_load(f)[name])


def transform_msg(stamp, parent: str, child: str, pose: pin.SE3) -> TransformStamped:
    """TransformStamped parent -> child from a pin.SE3."""
    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    x, y, z, qx, qy, qz, qw = pin.SE3ToXYZQUAT(pose)
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = x, y, z
    msg.transform.rotation.x, msg.transform.rotation.y = qx, qy
    msg.transform.rotation.z, msg.transform.rotation.w = qz, qw
    return msg

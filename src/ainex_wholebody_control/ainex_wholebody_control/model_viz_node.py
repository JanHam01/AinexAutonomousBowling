"""Exercise 1: show the state of the model in RViz.

    ros2 launch ainex_wholebody_control model_viz.launch.py

Published:
    /joint_states                   joint angles of the model (-> robot_state_publisher)
    TF world -> base_link           base pose from q
    TF world -> l_hand_link, r_hand_link, l_sole_link, r_sole_link, com
"""
import pinocchio as pin
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory

from ainex_wholebody_control.common import load_posture, transform_msg, urdf_path
from ainex_wholebody_control.model import AiNexModel, EXTRA_FRAMES

def joint_state_msg(model: AiNexModel, stamp) -> JointState:
    msg = JointState()
    msg.header.stamp = stamp
    msg.name = list(model.joint_names)
    msg.position = model.q[7:].tolist()
    return msg


def model_tfs(model: AiNexModel, stamp) -> list:
    tfs = [transform_msg(stamp, 'world', 'base_link', model.base_pose())]
    for name in EXTRA_FRAMES:   # l_hand_link, r_hand_link, l_sole_link, r_sole_link
        tfs.append(transform_msg(stamp, 'world', name, model.frame_pose(name)))
    # CoM: position only, orientation of the world frame
    tfs.append(transform_msg(stamp, 'world', 'com', pin.SE3(np.eye(3), model.com())))
    return tfs

class ModelViz(Node):

    def __init__(self):
        super().__init__('model_viz')
        # : the model, and q0 from the posture `seated` (load_posture, init_configuration).
        #       init_configuration also sets the model to q0.
        urdf_path = os.path.join(get_package_share_directory('ainex_description'),
                                 'urdf', 'ainex.urdf')
        self.model = AiNexModel(urdf_path)
        self.q0 = self.model.init_configuration(load_posture('seated'))

        # : a publisher for /joint_states (JointState) and a TransformBroadcaster
        self.joint_pub =  self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.br = TransformBroadcaster(self)

        # : a timer that calls publish(), for example every 0.1 s
        self.timer =  self.create_timer(0.1, self.publish)

    def publish(self):
        """Publish the joint states and the TFs of the current model state."""
        stamp = self.get_clock().now().to_msg()

        # : a JointState with the 24 joint names (self.model.joint_names) and their angles
        #       q[7:], published on /joint_states.
        self.joint_pub.publish(joint_state_msg(self.model, stamp))

        # : the TFs world -> base_link (self.model.base_pose()), world -> l_hand_link,
        #       r_hand_link, l_sole_link, r_sole_link (self.model.frame_pose()), and world -> com
        #       (the CoM position with the orientation of the world frame). transform_msg() in
        #       common.py builds a TF from a pin.SE3. Send them all with the TransformBroadcaster.
        #       Tip: put this into functions. The controller node of Exercise 2 publishes the same.
        self.br.sendTransform(model_tfs(self.model, stamp))


def main():
    rclpy.init()
    node = ModelViz()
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

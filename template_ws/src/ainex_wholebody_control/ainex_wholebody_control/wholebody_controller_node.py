"""Exercises 2 and 3: hand motions with the whole-body controller.

    ros2 launch ainex_wholebody_control wholebody_controller.launch.py              # simulation
    ros2 launch ainex_wholebody_control wholebody_controller.launch.py sim:=false   # real robot

    ros2 launch ainex_wholebody_control wholebody_controller.launch.py side:=right  # right hand

Parameters:
    sim       true: model only. false: also stream the joints to the robot.
    side      'left' (default) or 'right': the hand that moves.

Published: as model_viz, and the TF world -> l_hand_target or r_hand_target (desired hand pose).
"""
import time

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster

from ainex_wholebody_control.collision import SelfCollisionChecker
from ainex_wholebody_control.common import load_posture, transform_msg, urdf_path
from ainex_wholebody_control.controller import (HAND_FRAMES, SOLES, WholeBodyController,
                                                integrate, pose_error)
from ainex_wholebody_control.model import AiNexModel
from ainex_wholebody_control.model_viz_node import joint_state_msg, model_tfs

from ainex_motion.joint_commander import JointCommander    # Tutorial 4, for sim:=false

DT = 0.05          # control time step [s], 20 Hz
DURATION = 3.0     # duration of the motion [s]
START_TIME = 10.0  # [s] the motion starts at this time (time for RViz to come up and to zoom in)

# The hand motion, relative to the start pose of the hand, in the world frame:
TARGET_OFFSET = (0.03, 0.0, 0.03)                    # [m] 3 cm forward (x), 3 cm up (z)
TARGET_ROTATION = (0.0, np.radians(-20.0), 0.0)      # rotation vector [rad]: 20 deg about world y
# Joints that the controller does not send to the robot: other nodes own them (head tracking,
# gripper commands). They hardly move in the model.
NOT_SENT = ['head_pan', 'head_tilt', 'l_gripper', 'r_gripper']
SEATED_DURATION = 3.0   # [s] the slow move to `seated` at startup (sim:=false)
WAIT_ROBOT = 10.0       # [s] max. wait for the robot driver to subscribe (sim:=false)


class WholeBodyControllerNode(Node):

    def __init__(self):
        super().__init__('wholebody_controller')
        self.declare_parameter('sim', True)
        self.declare_parameter('side', 'left')          # the hand that moves: 'left' or 'right'
        self.sim = self.get_parameter('sim').value
        self.setup_model()
        if not self.sim:
            self.setup_robot()
        self.timer = self.create_timer(DT, self.step)

    def setup_model(self):
        """The model, q0 from `seated`, the controller, the self-collision checker,
        and the publishers as in model_viz."""
        # the model, and q0 from `seated`. init_configuration also sets the model to q0.
        self.model = AiNexModel(urdf_path())
        self.q0 = self.model.init_configuration(load_posture('seated'))
        self.q = self.q0.copy()

        # the controller and the self-collision checker
        self.controller = WholeBodyController(self.model, self.q0)
        self.checker = SelfCollisionChecker()

        # the hand motion: relative to the start pose of the hand, in the world frame
        self.side = self.get_parameter('side').value
        if self.side not in HAND_FRAMES:
            raise ValueError(f"parameter side must be 'left' or 'right', not {self.side!r}")
        self.hand_frame = HAND_FRAMES[self.side]
        self.target_frame = self.side[0] + '_hand_target'      # l_hand_target / r_hand_target
        self.target = self.relative_target(self.model.frame_pose(self.hand_frame))

        # publishers, as in model_viz
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.br = TransformBroadcaster(self)

        start = self.model.frame_pose(self.hand_frame)
        self.get_logger().info(
            f'{self.side} hand: start {np.round(start.translation, 4)} -> target '
            f'{np.round(self.target.translation, 4)}, rotation '
            f'{np.degrees(np.linalg.norm(pin.log3(self.target.rotation @ start.rotation.T))):.1f} deg, '
            f'motion starts at t = {START_TIME} s')

        self.t = 0.0            # time since the start of the control loop [s], step() counts it
        self.started = False    # True once the motion has started
        self.stopped = False    # True after a step with a collision
        self.finished = False   # True once the end of the motion has been logged

    @staticmethod
    def relative_target(T_start: pin.SE3) -> pin.SE3:
        """Target pose of the hand: the start pose shifted by TARGET_OFFSET and turned by
        TARGET_ROTATION, both in the world frame (so 'forward' and 'up' are the world x and z)."""
        R_delta = pin.exp3(np.asarray(TARGET_ROTATION, dtype=float))
        return pin.SE3(R_delta @ T_start.rotation,
                       T_start.translation + np.asarray(TARGET_OFFSET, dtype=float))

    def setup_robot(self):
        """sim:=false (Exercise 3): a JointCommander that sends `seated` once, slowly."""
        self.commander = JointCommander(self)

        # Wait until the robot driver listens. A message published before discovery is
        # done is lost, and then the robot would never get `seated` before the streaming.
        deadline = time.monotonic() + WAIT_ROBOT
        while self.count_subscribers('/set_joint_positions') == 0:
            if time.monotonic() > deadline:
                raise RuntimeError('no subscriber on /set_joint_positions: is the robot '
                                   'stack running (robot_launch.sh start)?')
            time.sleep(0.1)

        # `seated` from the model's q0 (same angles as postures.yaml), so the robot starts
        # exactly in the configuration the model starts from.
        self.get_logger().info(f'sending seated, waiting {SEATED_DURATION} s for the robot')
        self.commander.set_positions(self.sent_joints(self.q0), SEATED_DURATION)
        time.sleep(SEATED_DURATION + 0.5)
        self.get_logger().info('robot seated, streaming starts')

    def sent_joints(self, q: np.ndarray) -> dict:
        """{joint name: angle} of q[7:] for all joints except NOT_SENT."""
        return {name: float(q[self.model.q_index(name)])
                for name in self.model.joint_names if name not in NOT_SENT}

    def is_safe(self) -> bool:
        """Check the current model state (the model updated with the new q). False if the
        self-collision checker reports a collision."""
        pairs = self.checker.colliding_pairs(self.model.joint_positions())
        if pairs:
            self.get_logger().error(f'self-collision at t = {self.t:.2f} s: {pairs}')
            return False
        return True

    def step(self):
        """One control step, called by the timer at DT."""
        self.control_step()
        if not self.sim:
            self.send()
        self.publish()
        self.t += DT

    def control_step(self):
        """Start the motion at START_TIME, then the controller and the integration.
        Use the new q only if is_safe() passes. Otherwise stop the motion and keep the last
        good q, so that the model and the robot stay where they are."""
        # 1: wait until START_TIME, then start the motion once
        if self.t < START_TIME - 1e-9:
            return
        if not self.started:
            self.model.update(self.q)
            self.controller.set_target(self.target, DURATION, self.t, self.side)
            self.started = True
            self.get_logger().info(f'motion of the {self.side} hand started')

        # 2: after a collision, hold the last good configuration
        if self.stopped:
            return

        # 3: one controller step on the model
        self.model.update(self.q)
        v = self.controller.update(self.t)
        q_new = integrate(self.model, self.q, v, DT)
        self.model.update(q_new)

        # 4: use q_new only if it is free of self-collisions
        if self.is_safe():
            self.q = q_new
        else:
            self.model.update(self.q)
            self.stopped = True
            self.get_logger().error('motion stopped, keeping the last collision-free configuration')
            return

        # once, at the end of the motion: how well the tasks were met
        if not self.finished and self.t >= self.controller.t_start + DURATION:
            self.finished = True
            self.log_errors()

    def log_errors(self):
        """Hand error to the target and drift of the soles and the CoM from the start."""
        T = self.model.frame_pose(self.hand_frame)
        e_hand = pose_error(self.target, T)
        sole_drift = max(np.linalg.norm(pose_error(self.controller.sole_ref[s],
                                                   self.model.frame_pose(s))[:3])
                         for s in SOLES)
        com_drift = np.linalg.norm(self.controller.com_ref - self.model.com()[:2])
        self.get_logger().info(
            f'motion done: hand error {1000 * np.linalg.norm(e_hand[:3]):.2f} mm, '
            f'{np.degrees(np.linalg.norm(e_hand[3:])):.2f} deg | sole drift '
            f'{1000 * sole_drift:.3f} mm | CoM xy drift {1000 * com_drift:.3f} mm')

    def send(self):
        """sim:=false (Exercise 3): send the joint angles q[7:] except NOT_SENT with the
        JointCommander, with a duration of DT. The base pose is not sent."""
        self.commander.set_positions(self.sent_joints(self.q), DT)

    def publish(self):
        """Joint states and TFs as in model_viz, and the TF world -> l_hand_target or
        r_hand_target (the target of the moving hand)."""
        stamp = self.get_clock().now().to_msg()
        self.joint_pub.publish(joint_state_msg(self.model, stamp))
        # before the start, the controller's T_d is not the moving hand yet: show its start pose
        T_target = self.controller.T_d if self.started else self.model.frame_pose(self.hand_frame)
        self.br.sendTransform(model_tfs(self.model, stamp)
                              + [transform_msg(stamp, 'world', self.target_frame, T_target)])


def main():
    rclpy.init()
    node = WholeBodyControllerNode()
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

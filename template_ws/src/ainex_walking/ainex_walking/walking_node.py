#!/usr/bin/env python3
"""
ROS 2 walking node of AiNex (gait: walking_engine.WalkingEngine).

    sub  cmd_vel (geometry_msgs/Twist)        x, y, yaw in [-1, 1] -> step x/y (max_step_xy m),
                                              turn (max_step_angle deg); all zero: stop
                                              (command settings: see COMMAND_PARAM)
    sub  increase_/decrease_body_height, increase_/decrease_step_height (std_msgs/Empty)
    srv  activate_walking, deactivate_walking (std_srvs/Empty)
    pub  /set_joint_positions (servo_interfaces/SetServoPositions), every control period
         while walking or changing the body height, duration = control period; on
         activate_walking the walking ready pose
    pub  walking/is_walking (std_msgs/Bool), on change, latched (transient local)

Behaviour:
- the gait runs in a fixed-period timer (control_period, 20 ms), the gait time
  advances trajectory_step_s (8 ms) per cycle;
- activate_walking moves all joints to the walking ready pose (gait standing pose +
  init_posture of the parameter file) within init_posture_duration (parameter file) over
  /set_joint_positions; walking commands are ignored until then;
- body/step height changes keep the current step command; the body height moves to the
  new value at body_height_rate (walking or standing), the step height changes at the
  next foot apex;
- optional gyro feedback (imu_topic, balance_* in the parameter file), untested on the robot.
"""

import math
import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu
from servo_interfaces.msg import SetServoPositions
from std_msgs.msg import Bool, Empty
from std_srvs.srv import Empty as EmptySrv

from .leg_ik import rpy_to_matrix
from .walking_engine import DEFAULT_PARAM, JOINT_NAMES, WalkingEngine

# Servo IDs (as ainex_description/config/joint_ids.yaml)
JOINT_ID = {'r_hip_yaw': 12, 'r_hip_roll': 10, 'r_hip_pitch': 8, 'r_knee': 6, 'r_ank_pitch': 4,
            'r_ank_roll': 2, 'l_hip_yaw': 11, 'l_hip_roll': 9, 'l_hip_pitch': 7, 'l_knee': 5,
            'l_ank_pitch': 3, 'l_ank_roll': 1, 'r_sho_pitch': 14, 'l_sho_pitch': 13,
            # not moved by the gait, only set by init_posture
            'l_sho_roll': 15, 'r_sho_roll': 16, 'l_el_pitch': 17, 'r_el_pitch': 18,
            'l_el_yaw': 19, 'r_el_yaw': 20, 'l_gripper': 21, 'r_gripper': 22,
            'head_pan': 23, 'head_tilt': 24}


# Command settings: how cmd_vel and the height topics change the gait. They are in the
# walking parameter file together with the gait parameters, but the node uses them and does
# not pass them to the engine. Defaults for a file without them:
COMMAND_PARAM = {
    'max_step_xy': 0.03,                 # x_/y_move_amplitude at a cmd_vel of 1.0 [m]
    'max_step_angle': 5.0,               # angle_move_amplitude at a cmd_vel of 1.0 [deg]
    'body_height_step': 0.01,            # init_z_offset change per body height message [m]
    'body_height_range': [0.015, 0.06],  # limits of init_z_offset [m]
    'step_height_step': 0.005,           # z_move_amplitude change per step height message [m]
    'step_height_range': [0.0, 0.03],    # limits of z_move_amplitude [m]
}


class WalkingNode(Node):
    def __init__(self):
        super().__init__('walking_node')
        default_param_file = os.path.join(get_package_share_directory('ainex_walking'), 'config', 'walking_param.yaml')
        self.declare_parameter('walking_param_file', default_param_file)
        self.declare_parameter('control_period', 0.02)
        self.declare_parameter('min_publish_change_deg', 0.24)
        self.declare_parameter('body_height_rate', 0.02)   # m/s, body height changes are ramped
        # added to the shoulder pitch commands (+-0.649 rad: arms down)
        self.declare_parameter('arm_offset', [-0.649, 0.649])     # r_sho_pitch, l_sho_pitch
        self.declare_parameter('imu_topic', '/imu/data_raw')
        self.declare_parameter('imu_rpy', [math.pi / 2, 0.0, -math.pi / 2])   # imu_link in body_link (URDF)

        gp = lambda name: self.get_parameter(name).value
        with open(gp('walking_param_file')) as f:
            self.param = yaml.safe_load(f)
        # walking ready posture of the non-gait joints (arms, head), not a gait parameter
        self.init_posture = {k: float(v) for k, v in (self.param.pop('init_posture', None) or {}).items()}
        # time to move there on activate_walking (<= 0: no move, walking at once)
        self.init_posture_duration = float(self.param.pop('init_posture_duration', 3.0))
        # command settings, used by the node only
        self.cmd = {k: self.param.pop(k, v) for k, v in COMMAND_PARAM.items()}
        for k in ('max_step_xy', 'max_step_angle', 'body_height_step', 'step_height_step'):
            self.cmd[k] = float(self.cmd[k])
        for k in ('body_height_range', 'step_height_range'):
            lo, hi = (float(v) for v in self.cmd[k])
            if lo > hi:
                raise ValueError(f'{k}: lower limit {lo} above upper limit {hi}')
            self.cmd[k] = (lo, hi)
        unknown = set(self.init_posture) - set(JOINT_ID)
        if unknown:
            raise ValueError(f'init_posture: unknown joints {sorted(unknown)}')
        overlap = set(self.init_posture) & set(JOINT_NAMES)
        if overlap:
            raise ValueError(f'init_posture: {sorted(overlap)} are set by the gait, remove them')
        ignored = set(self.param) - set(DEFAULT_PARAM)
        if ignored:
            self.get_logger().warn(f'{gp("walking_param_file")}: unknown parameters {sorted(ignored)} are ignored')
        self.param.update({'x_move_amplitude': 0.0, 'y_move_amplitude': 0.0, 'angle_move_amplitude': 0.0})
        self.engine = WalkingEngine(self.param)
        self.period = gp('control_period')
        self.min_change = gp('min_publish_change_deg')
        self.arm_offset = dict(zip(('r_sho_pitch', 'l_sho_pitch'), gp('arm_offset')))
        self.present = self.engine.standing_pose()
        self.activated = False
        self.init_timer = None
        self.walking = False
        self.body_height_target = self.param['init_z_offset']
        self.gyro = (0.0, 0.0)
        self.R_body_imu = rpy_to_matrix(*gp('imu_rpy'))

        # absolute topic, as motor_interface subscribes it
        self.joint_pub = self.create_publisher(SetServoPositions, '/set_joint_positions', 10)
        # latched: a node that subscribes later (with transient local) still gets the state
        self.state_pub = self.create_publisher(
            Bool, 'walking/is_walking', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.state_pub.publish(Bool(data=False))
        self.create_subscription(Twist, 'cmd_vel', self.cmd_vel_cb, 10)
        for topic, key, sign in (('increase_body_height', 'init_z_offset', -1), ('decrease_body_height', 'init_z_offset', 1),
                                 ('increase_step_height', 'z_move_amplitude', 1), ('decrease_step_height', 'z_move_amplitude', -1)):
            self.create_subscription(Empty, topic, lambda msg, k=key, s=sign: self.height_cb(k, s), 10)
        self.create_service(EmptySrv, 'activate_walking', self.activate_cb)
        self.create_service(EmptySrv, 'deactivate_walking', self.deactivate_cb)
        if gp('imu_topic'):
            self.create_subscription(Imu, gp('imu_topic'), self.imu_cb, 10)
        self.create_timer(self.period, self.control_cycle)
        self.get_logger().info(
            f"Walking node: {self.period * 1000:.0f} ms cycle, "
            f"gait time {self.param['trajectory_step_s'] * 1000:.0f} ms per cycle, params {gp('walking_param_file')}")

    # ---------------------------------------------------------------- commands
    def cmd_vel_cb(self, msg: Twist):
        clamp = lambda v: max(min(v, 1.0), -1.0)
        x = clamp(msg.linear.x) * self.cmd['max_step_xy']
        y = clamp(msg.linear.y) * self.cmd['max_step_xy']
        a = clamp(msg.angular.z) * self.cmd['max_step_angle']
        if not self.activated:
            if x != 0.0 or y != 0.0 or a != 0.0:
                self.warn_not_ready('cmd_vel')
            return
        if x == 0.0 and y == 0.0 and a == 0.0:
            self.stop_walking()
            return
        self.param.update({'x_move_amplitude': x, 'y_move_amplitude': y, 'angle_move_amplitude': a})
        self.engine.set_walking_param(self.param)
        self.engine.start()

    def height_cb(self, key, sign):
        if not self.activated:
            self.warn_not_ready('height change')
            return
        if key == 'init_z_offset':
            # ramped in control_cycle, a jump of the body height within one cycle would
            # jerk both legs (1 cm: about 12 deg at the knees in 20 ms)
            step, (lo, hi) = self.cmd['body_height_step'], self.cmd['body_height_range']
            self.body_height_target = max(lo, min(hi, self.body_height_target + sign * step))
            self.get_logger().info(f'{key} -> {self.body_height_target:.3f} m')
            return
        # step height: the gait takes it over at the next foot apex (foot in the air)
        step, (lo, hi) = self.cmd['step_height_step'], self.cmd['step_height_range']
        self.param[key] = max(lo, min(hi, self.param[key] + sign * step))
        self.engine.set_walking_param(self.param)
        self.get_logger().info(f'{key} = {self.param[key]:.3f} m')
        if not self.walking:
            self.send(self.engine.standing_pose(), 0.5)

    def warn_not_ready(self, what):
        if self.init_timer is not None:
            self.get_logger().warning(f'{what} ignored: still moving to the walking ready pose, '
                                   'wait for "Walking activated"', throttle_duration_sec=1.0)
        else:
            self.get_logger().warning(f'{what} ignored: walking is not activated, '
                                   'call the service activate_walking first', throttle_duration_sec=1.0)

    def stop_walking(self):
        # the stored step command must be zero too, otherwise the next set_walking_param
        # (height change) gives the gait its old step amplitudes back and it keeps walking
        self.param.update({'x_move_amplitude': 0.0, 'y_move_amplitude': 0.0, 'angle_move_amplitude': 0.0})
        self.engine.stop()

    def activate_cb(self, request, response):
        if self.activated or self.init_timer is not None:
            return response
        duration = self.init_posture_duration
        if duration > 0.0:
            # one command for all joints; motor_interface only keeps the latest command,
            # so walking commands are ignored until the pose is reached
            self.send(self.engine.standing_pose(), duration, self.init_posture)
            self.init_timer = self.create_timer(duration, self.init_posture_reached)
            self.get_logger().info(f'Moving to the walking ready pose ({duration:.1f} s), '
                                   'wait for "Walking activated" before sending commands')
        else:
            self.enable_walking()
        return response

    def init_posture_reached(self):
        self.cancel_init_timer()
        self.enable_walking()

    def cancel_init_timer(self):
        if self.init_timer is not None:
            self.destroy_timer(self.init_timer)
            self.init_timer = None

    def enable_walking(self):
        self.activated = True
        self.get_logger().info('Walking activated, ready for cmd_vel')

    def deactivate_cb(self, request, response):
        self.cancel_init_timer()
        if self.activated:
            self.activated = False
            self.stop_walking()
            self.body_height_target = self.param['init_z_offset']    # no ramp after deactivation
            self.get_logger().info('Walking deactivated (finishing the current step)')
        return response

    def imu_cb(self, msg: Imu):
        w = self.R_body_imu @ np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        self.gyro = (float(w[0]), float(w[1]))

    # ---------------------------------------------------------------- control
    def control_cycle(self):
        ramping = self.ramp_body_height()
        if self.engine.walk_finish():
            self.set_walking(False)
            if ramping:
                # standing: stream the standing pose at the new height
                self.send(self.engine.standing_pose(), self.period)
            return
        max_move, _, js = self.engine.run(self.present, gyro=self.gyro)
        if max_move >= self.min_change:
            goals = {name: js[name].goal_position for name in JOINT_NAMES}
            self.send(goals, self.period)
            self.set_walking(True)

    def ramp_body_height(self) -> bool:
        """Move init_z_offset one cycle towards body_height_target. True if it moved."""
        z, target = self.param['init_z_offset'], self.body_height_target
        if not self.activated or z == target:
            return False
        dz = self.get_parameter('body_height_rate').value * self.period
        self.param['init_z_offset'] = target if abs(target - z) <= dz else z + math.copysign(dz, target - z)
        self.engine.set_walking_param(self.param)
        return True

    def send(self, goals: dict, duration: float, extra: dict = None):
        """Gait joints `goals` (+ arm_offset on the shoulder pitches) and `extra` non-gait
        joints as they are."""
        self.present.update(goals)
        extra = extra or {}
        msg = SetServoPositions()
        msg.ids = [JOINT_ID[n] for n in JOINT_NAMES] + [JOINT_ID[n] for n in extra]
        msg.positions = ([float(goals[n] + self.arm_offset.get(n, 0.0)) for n in JOINT_NAMES]
                         + [float(v) for v in extra.values()])
        msg.duration = float(duration)
        self.joint_pub.publish(msg)

    def set_walking(self, walking: bool):
        if walking != self.walking:
            self.walking = walking
            self.state_pub.publish(Bool(data=walking))
            self.get_logger().info('Walking' if walking else 'Stopped')


def main(args=None):
    rclpy.init(args=args)
    node = WalkingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

"""Exercise 4: grasp the cube that the robot finds with its camera (ArUco marker on its top face).

    ros2 launch ainex_wholebody_control grasp.launch.py                      # robot looks, arms stay
    ros2 launch ainex_wholebody_control grasp.launch.py sim:=false           # robot grasps
    ros2 launch ainex_wholebody_control grasp.launch.py fake_cube:='0.16,0.085,0.10' detector:=false
    ros2 launch ainex_wholebody_control grasp.launch.py measure_only:=true   # only measure the cube

Sequence (one grasp per start of the node):
    startup     the robot goes to the start posture (`posture`, grippers at rest, head at the first
                search spot), sent once, slowly. Also with sim:=true if the robot is connected: the camera only
                sees what the model thinks it sees if the real robot sits and looks like the model.
    search      the head looks at the spot of one side, then (side:=auto) of the other: move
                (at most HEAD_SPEED), settle, look. It stops where the marker is seen N_SEEN times.
    measure     the head stays there, the robot is still: N_DETECTIONS marker poses, median ->
                6D cube pose (position of the center, yaw), frozen in the world frame, published.
    pregrasp    hand PREGRASP_BACK behind the cube, at its height
    open        gripper rest -> open (cubic time scaling)
    approach    straight to the cube center
    close       gripper open -> closed (cubic time scaling)
    lift        hand LIFT up
    done        hold

The head moves only while nothing else does, and every head pose is also set in the model, so the
camera pose of the model (used to put the marker into the world frame) matches the robot. The cube
is measured once and then frozen: the controller is open loop and the camera moves with the body.

Parameters:
    sim           true: arms and legs are not streamed (the head and the start posture are, if a
                  robot is connected). false: the robot grasps.
    posture       start posture: 'seated' (default), 'walk_ready' (standing, as the walking node
                  leaves the robot, T6 Ex3) or any posture of postures.yaml.
    body_height   [m] walk_ready only: init_z_offset of the gait (body lowered), < 0: from
                  walking_param.yaml.
    side          'auto' (default: the hand on the side of the cube), 'left' or 'right'.
    fake_cube     'x,y,z[,yaw_deg]' in the world frame: no camera, no head search. With the
                  launch file, cube_sim shows the cube in RViz: drag it and the grasp restarts
                  from the start posture (only without a robot), and the cube follows the hand
                  from the end of `close` on.
    measure_only  true: sit, search, measure the cube and log it (world frame and as ruler values),
                  then measure again every MEASURE_PAUSE s. No grasp, nothing but the head moves
                  after sitting down (with sim:=true and sim:=false).
    marker_height [m] height of the marker (top face of the cube) above the floor the feet stand
                  on, measured. > 0: position from the camera ray and this plane (robust),
                  otherwise from the PnP depth of the marker (noisy, biased by marker_size).
    marker_id     ArUco id of the marker on the cube.
    l_grasp_offset, r_grasp_offset   'dx,dy,dz' [m] in the world frame: hand frame - cube center
                  at the grasp, for the left and the right hand. Empty: GRASP_OFFSETS.
    plot          true: after each grasp (end of `close`, or a self-collision), save a plot of the
                  hand relative to the cube grasp pose (position actual/planned, tilt and twist,
                  tracking error) and its data to plot_dir (see grasp_plot.py).
    plot_dir      folder of the plots, default ~/grasp_plots.
    hand_dof      5 (default): the hand may turn about its closing axis (jaws stay parallel to the
                  cube faces) when the full pose is out of reach; 6: full hand pose (T5).
    l_gripper_rest/open/closed, r_gripper_rest/open/closed   [rad]

Published: as wholebody_controller, plus the TF world -> cube and /cube_pose (PoseStamped, world)
once the cube is measured. With fake_cube: /fake_cube/attached (String, the hand frame that holds
the cube, '' if none).
Subscribed with fake_cube: /fake_cube/pose (PoseStamped, world), a new cube pose from cube_sim.
"""
import time

import numpy as np
import pinocchio as pin
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from ainex_wholebody_control.collision import SelfCollisionChecker
from ainex_wholebody_control.common import transform_msg, urdf_path
from ainex_wholebody_control.controller import (HAND_FRAMES, SOLES, WholeBodyController,
                                                integrate, pose_error)
from ainex_wholebody_control.model import AiNexModel
from ainex_wholebody_control.grasp_plot import GraspRecorder
from ainex_wholebody_control.postures import get_posture
from ainex_wholebody_control.model_viz_node import joint_state_msg, model_tfs

from ainex_motion.joint_commander import JointCommander    # Tutorial 4

DT = 0.05               # control time step [s], 20 Hz
START_TIME = 3.0        # [s] the search starts at this time (RViz and the detector come up)

# camera / cube
CAMERA_FRAME = 'camera_optical_link'
CUBE_SIZE = 0.032       # [m] edge of the cube (sponge, a bit more than 3 cm)
MARKER_SIZE = 0.027      # [m] marker_size given to the detector (grasp.launch.py), for the log
MAX_AGE = 0.3           # [s] older marker TFs are not used

# head search: one spot per side, (pan, tilt) [rad], tilt < 0 looks down. The mildest head pose
# that keeps the whole WORKSPACE of that hand (marker corners) in the image with ~55 px margin.
# The cube is ~20 cm below the camera and only ~9 cm in front of it, so the head must look down
# this much. No single pose sees both sides.
SEARCH_SPOTS = {'left': (0.4, -0.6), 'right': (-0.4, -0.6)}
HEAD_SPEED = 0.4        # [rad/s] largest head speed (the slower joint sets the duration)
HEAD_MIN_MOVE = 0.5     # [s]
HEAD_SETTLE = 0.5       # [s] wait after a head motion before images count (motion blur, latency)
HEAD_LOOK = 2.0         # [s] look at one spot
N_SEEN = 3              # detections at a spot that count as "found"
N_DETECTIONS = 25       # detections for the measurement (median)
MEASURE_TIMEOUT = 5.0   # [s]
MEASURE_PAUSE = 2.0     # [s] measure_only: pause between two measurements (move the cube)
TOE_X = 0.097           # [m] x of the toe line of the feet in the world frame (seated, foot meshes)

# The hand does NOT turn to the cube yaw: in simulation, turning a 4-DoF hand about z by 5-15 deg
# makes the body twist, the soles slide 4-17 mm or the idle hand hits the thigh. Place the cube
# square to the robot (the sponge forgives a few degrees). Its yaw is measured and checked.
MAX_YAW = 0.0           # [rad] largest turn of the hand towards the cube yaw
WARN_YAW = np.radians(10.0)
# Cube positions that worked in simulation (world frame, per hand; y mirrored for the right hand)
WORKSPACE = {'x': (0.15, 0.17), '|y|': (0.08, 0.09), 'z': (0.08, 0.12)}

# grasp geometry, in the world frame
PREGRASP_BACK = 0.06    # [m] the pre-grasp pose lies this far behind the cube (along the approach)
# [m] hand frame - cube center at the grasp, world frame, per hand (tune them). Right = left
# mirrored in y (towards the middle of the robot).
GRASP_OFFSETS = {'left': np.array([0.0, 0.015, 0.0]), 'right': np.array([0.0, -0.015, 0.0])}
GRASP_OFFSET = GRASP_OFFSETS['left']     # old name (left hand)


def parse_offset(text: str, default: np.ndarray) -> np.ndarray:
    """'dx,dy,dz' [m] -> array (3,); empty -> a copy of default."""
    if not text.strip():
        return default.copy()
    v = np.array([float(x) for x in text.split(',')])
    if v.shape != (3,):
        raise ValueError(f"grasp offset must be 'dx,dy,dz', not {text!r}")
    return v
LIFT = 0.05             # [m] lift after the grasp
MAX_REACH = 0.18        # [m] largest distance of the grasp from the start pose of the hand

# phase durations [s]
T_PREGRASP, T_OPEN, T_APPROACH, T_CLOSE, T_LIFT = 3.0, 1.5, 2.5, 1.5, 2.0

# Gripper angles [rad]. NOT CALIBRATED YET: find them with `ros2 run ainex_wholebody_control
# gripper_test` and set them here or as parameters. Closed = jaws touch the cube + a small squeeze,
# never the joint limit (the servo would stall). URDF limits: l [-1.340, 0.418], r [-0.418, 1.172].
# In the model, l_gripper < -0.6 (r_gripper > 0.6) hits the thigh in the seated pose.
GRIPPER_DEFAULTS = {'l_gripper_rest': 0.0, 'l_gripper_open': -0.8, 'l_gripper_closed': -0.2,
                    'r_gripper_rest': 0.0, 'r_gripper_open': 1.0, 'r_gripper_closed': 0.3}

HEAD = ['head_pan', 'head_tilt']
GRIPPER_PHASES = ('open', 'close')
MOTION_PHASES = ('pregrasp', 'open', 'approach', 'close', 'lift')
NOT_SENT = HEAD + ['l_gripper', 'r_gripper']    # not streamed with the legs and arms
SEATED_DURATION = 3.0
WAIT_ROBOT = 10.0       # [s] sim:=false: max. wait for the robot driver
PROBE_ROBOT = 3.0       # [s] sim:=true: wait this long for a robot to look with


def cubic(t: float, duration: float) -> float:
    """Cubic time scaling s(t) = 3 (t/T)^2 - 2 (t/T)^3, clamped to [0, 1]."""
    x = min(max(t / duration, 0.0), 1.0)
    return 3 * x ** 2 - 2 * x ** 3


def rot_z(angle: float) -> np.ndarray:
    return pin.exp3(np.array([0.0, 0.0, angle]))


def wrap_quarter(angle: float) -> float:
    """Wrap an angle to [-45, 45) deg: a cube looks the same after a quarter turn."""
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


class GraspNode(Node):

    def __init__(self):
        super().__init__('grasp')
        self.sim = self.declare_parameter('sim', True).value
        self.side_param = self.declare_parameter('side', 'auto').value
        self.fake_cube = self.declare_parameter('fake_cube', '').value
        self.marker_height = self.declare_parameter('marker_height', -1.0).value
        self.measure_only = self.declare_parameter('measure_only', False).value
        self.wait_for_trigger = self.declare_parameter('wait_for_trigger', False).value
        self.status_pub = self.create_publisher(String, '/grasp/status', 10)
        self.create_subscription(String, '/grasp/trigger', self._on_trigger, 10)
        self.hand_dof = self.declare_parameter('hand_dof', 5).value
        plot = self.declare_parameter('plot', False).value
        plot_dir = self.declare_parameter('plot_dir', '~/grasp_plots').value
        self.recorder = GraspRecorder(plot_dir) if plot else None
        self.posture_name = self.declare_parameter('posture', 'seated').value
        self.grasp_offset = {
            side: parse_offset(self.declare_parameter(f'{side[0]}_grasp_offset', '').value,
                               GRASP_OFFSETS[side]) for side in ('left', 'right')}
        body_height = self.declare_parameter('body_height', -1.0).value
        self.marker_frame = f"aruco_{self.declare_parameter('marker_id', 3).value}"
        self.gripper = {name: self.declare_parameter(name, value).value
                        for name, value in GRIPPER_DEFAULTS.items()}
        if self.side_param not in ('auto', 'left', 'right'):
            raise ValueError(f"side must be 'auto', 'left' or 'right', not {self.side_param!r}")

        # the head spots to search, the preferred side first
        sides = ['left', 'right'] if self.side_param != 'right' else ['right', 'left']
        if self.side_param != 'auto':
            sides = sides[:1]
        self.spots = [SEARCH_SPOTS[s] for s in sides]

        # model, q0 = start posture + grippers at rest + head at the first search spot
        self.model = AiNexModel(urdf_path())
        posture = get_posture(self.posture_name, body_height if body_height > 0 else None)
        posture['l_gripper'] = self.gripper['l_gripper_rest']
        posture['r_gripper'] = self.gripper['r_gripper_rest']
        posture['head_pan'], posture['head_tilt'] = self.spots[0]
        self.q = self.model.init_configuration(posture)
        self.q_start = self.q.copy()    # fake_cube: every restart begins here
        self.head_idx = [self.model.q_index(n) for n in HEAD]
        self.controller = None      # made once the head stops for good (see start_grasp)
        self.checker = SelfCollisionChecker()

        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.cube_pub = self.create_publisher(PoseStamped, '/cube_pose', 10)
        self.new_cube = None        # fake_cube: a pose from cube_sim, not used yet
        if self.fake_cube:
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.attached_pub = self.create_publisher(String, '/fake_cube/attached', latched)
            self.attached_pub.publish(String(data=''))
            self.create_subscription(PoseStamped, '/fake_cube/pose', self.on_fake_cube, latched)
        self.br = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.t = 0.0
        self.phase = 'idle' if self.wait_for_trigger else 'wait'
        self.phase_start = 0.0
        self.phase_duration = 0.0
        self.spot = 0               # index of the current search spot
        self.head_from = self.head_to = np.array(self.spots[0])
        self.head_move = HEAD_MIN_MOVE
        self.look_since = None      # ROS time from which marker detections count
        self.samples = []           # [(cube center (3), yaw)] in the world frame
        self.last_stamp = None
        self.cube = None            # pin.SE3 of the cube center (yaw only) in the world frame
        self.side = None
        self.plan = []              # remaining phases: (name, argument, duration)
        self.grip_from = self.grip_to = 0.0
        self.gripper_active = False  # True from the `open` phase on: the gripper is streamed

        self.robot = self.connect_robot()
        if self.robot and not self.wait_for_trigger:
            self.sit_down()
        self.timer = self.create_timer(DT, self.step)
        self.get_logger().info(
            f"grasp node: sim={self.sim}, robot={'yes' if self.robot else 'no'}, posture "
            f"{self.posture_name}, {self.hand_dof}D hand, grasp offsets l {self.grasp_offset['left']} r {self.grasp_offset['right']} m, cube from "
            f"{'fake_cube' if self.fake_cube else self.marker_frame}, search spots {self.spots}")

    # ---------------------------------------------------------------- robot
    def connect_robot(self) -> bool:
        """sim:=false: the robot is required. sim:=true: use it to sit and look if it is there."""
        if self.sim and self.fake_cube:
            return False
        self.commander = JointCommander(self)
        deadline = time.monotonic() + (PROBE_ROBOT if self.sim else WAIT_ROBOT)
        while self.count_subscribers('/set_joint_positions') == 0:
            if time.monotonic() > deadline:
                if not self.sim:
                    raise RuntimeError('no subscriber on /set_joint_positions: is the robot '
                                       'stack running (robot_launch.sh start)?')
                self.get_logger().warn('no robot: model only. The camera view will not match '
                                       'the model unless the robot sits and looks like it.')
                return False
            time.sleep(0.1)
        return True

    def sit_down(self):
        """Send q0 (start posture, grippers at rest, head at the first spot) once, slowly."""
        self.get_logger().info(f'moving to {self.posture_name}, waiting {SEATED_DURATION} s '
                               'for the robot')
        self.commander.set_positions(self.joints(self.q, not_sent=[]), SEATED_DURATION)
        time.sleep(SEATED_DURATION + 0.5)

    def joints(self, q, not_sent=NOT_SENT) -> dict:
        return {n: float(q[self.model.q_index(n)])
                for n in self.model.joint_names if n not in not_sent}

    def send(self):
        """Stream the legs and arms, and after `open` also the gripper of the grasping hand
        (it keeps its last angle, so resending it is harmless)."""
        joints = self.joints(self.q)
        if self.gripper_active:
            g = self.gripper_joint
            joints[g] = float(self.q[self.model.q_index(g)])
        self.commander.set_positions(joints, DT)

    # ---------------------------------------------------------------- head
    def move_head(self, pan: float, tilt: float, phase: str):
        """Start a head motion to (pan, tilt): one command to the robot, a cubic profile in the
        model. Detections count only after the motion and HEAD_SETTLE."""
        self.head_from = self.q[self.head_idx].copy()
        self.head_to = np.array([pan, tilt])
        self.head_move = max(HEAD_MIN_MOVE,
                             np.max(np.abs(self.head_to - self.head_from)) / HEAD_SPEED)
        self.phase, self.phase_start, self.look_since = phase, self.t, None
        self.samples, self.last_stamp = [], None
        if self.robot:
            self.commander.set_positions({'head_pan': pan, 'head_tilt': tilt}, self.head_move)

    def head_step(self) -> bool:
        """Head motion in the model. True once the head has moved and settled."""
        s = cubic(self.t + DT - self.phase_start, self.head_move)
        self.q[self.head_idx] = self.head_from + s * (self.head_to - self.head_from)
        self.model.update(self.q)
        if self.look_since is None and \
                self.t + DT >= self.phase_start + self.head_move + HEAD_SETTLE:
            self.look_since = self.get_clock().now()
            self.look_start = self.t
        return self.look_since is not None

    # ---------------------------------------------------------------- detection
    def lookup_marker(self):
        """Newest marker pose in the camera frame, if it was detected after the head stopped and
        is not used yet. pin.SE3 or None."""
        try:
            tf = self.tf_buffer.lookup_transform(CAMERA_FRAME, self.marker_frame, Time())
        except TransformException:
            return None
        stamp = Time.from_msg(tf.header.stamp)
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if stamp == self.last_stamp or age > MAX_AGE or stamp < self.look_since:
            return None
        self.last_stamp = stamp
        tr, ro = tf.transform.translation, tf.transform.rotation
        return pin.XYZQUATToSE3(np.array([tr.x, tr.y, tr.z, ro.x, ro.y, ro.z, ro.w]))

    def sample_marker(self):
        """Add the newest marker detection as a cube center (world frame) to the samples.

        With marker_height > 0 only the DIRECTION from the camera to the marker is used: the ray
        through the marker center is intersected with the horizontal plane z = marker_height.
        The direction of the PnP translation does not depend on the marker size, but its length
        (the depth) does, and on a ~50 px marker it is the noisy, biased part. Without
        marker_height the full PnP pose is used.
        Each sample: (center (3), yaw, depth scale = plane depth / PnP depth)."""
        T_cam_marker = self.lookup_marker()
        if T_cam_marker is None:
            return
        # the camera pose comes from our model (head included), not from robot_state_publisher
        T_cam = self.model.frame_pose(CAMERA_FRAME)
        T = T_cam * T_cam_marker
        x = T.rotation[:, 0]
        yaw = wrap_quarter(np.arctan2(x[1], x[0]))
        if self.marker_height > 0:
            d = T.translation - T_cam.translation           # ray to the marker center (world)
            if d[2] > -1e-3:
                return                                      # ray does not go down
            scale = (self.marker_height - T_cam.translation[2]) / d[2]
            top = T_cam.translation + scale * d
            self.samples.append((top - np.array([0.0, 0.0, CUBE_SIZE / 2]), yaw, scale))
            return
        n = T.rotation[:, 2]                     # marker normal (out of the top face)
        if n[2] < 0.8:
            self.get_logger().warn(f'marker normal {np.round(n, 2)} is not up: is the marker '
                                   'on the top face?', throttle_duration_sec=2.0)
            return
        self.samples.append((T.translation - CUBE_SIZE / 2 * n, yaw, 1.0))

    def cube_from_samples(self) -> pin.SE3:
        P = np.array([s[0] for s in self.samples])
        yaws = np.array([s[1] for s in self.samples])
        spread = 1000 * np.max(np.linalg.norm(P - np.median(P, axis=0), axis=1))
        self.get_logger().info(f'{len(P)} detections, largest deviation from the median '
                               f'{spread:.1f} mm, yaw spread {np.degrees(np.ptp(yaws)):.1f} deg')
        if self.marker_height > 0:
            scale = np.median([s[2] for s in self.samples])
            self.get_logger().info(
                f'position from the plane z = {self.marker_height:.3f} m. PnP depth was '
                f'{100 * (1 / scale - 1):+.1f} % off. If the calibration is right, '
                f'marker_size:={MARKER_SIZE * scale:.4f} would make PnP agree')
        return pin.SE3(rot_z(np.median(yaws)), np.median(P, axis=0))

    def on_fake_cube(self, msg: PoseStamped):
        """A cube pose from cube_sim (world frame): used at the start, or restarts the grasp."""
        p, o = msg.pose.position, msg.pose.orientation
        T = pin.XYZQUATToSE3(np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w]))
        x = T.rotation[:, 0]
        T = pin.SE3(rot_z(np.arctan2(x[1], x[0])), T.translation)    # the cube lies flat
        if self.cube is not None and \
                np.linalg.norm(T.translation - self.cube.translation) < 1e-3 and \
                np.linalg.norm(pin.log3(T.rotation.T @ self.cube.rotation)) < np.radians(0.5):
            return                          # the pose in use (e.g. the latched first message)
        self.new_cube = T

    def restart(self):
        """fake_cube: back to the start posture and grasp the cube at self.new_cube."""
        if self.robot:
            self.get_logger().warn('new cube pose ignored: restarting jumps the model back to '
                                   'the start posture, only without a robot')
            self.new_cube = None
            return
        self.get_logger().info('new cube pose: restarting from the start posture')
        self.q = self.q_start.copy()
        self.model.update(self.q)
        self.controller, self.side, self.plan = None, None, []
        if self.recorder:
            self.recorder.reset()
        self.gripper_active = False
        self.attached_pub.publish(String(data=''))
        self.cube, self.new_cube = self.new_cube, None
        self.start_grasp()

    def fake_cube_pose(self) -> pin.SE3:
        v = [float(x) for x in self.fake_cube.split(',')]
        return pin.SE3(rot_z(np.radians(v[3]) if len(v) > 3 else 0.0), np.array(v[:3]))

    # ---------------------------------------------------------------- planning
    def start_grasp(self):
        """The cube is measured and the head stays: controller from the current configuration
        (head included, so the posture task holds the head where it is), plan, first phase."""
        c = self.cube
        self.get_logger().info(
            f'cube pose (world): position {np.round(c.translation, 4)} m, yaw '
            f'{np.degrees(pin.log3(c.rotation)[2]):.1f} deg')
        if self.measure_only:
            self.log_ruler()
            if self.fake_cube:
                self.phase = 'done'
            else:                                   # measure again after a pause
                self.phase, self.phase_start = 'pause', self.t
                self.get_logger().info(f'measure_only: next measurement in {MEASURE_PAUSE} s')
            return
        self.model.update(self.q)
        self.controller = WholeBodyController(self.model, self.q, hand_dof=self.hand_dof)
        if self.make_plan():
            self.next_phase()
        else:
            self.phase = 'failed'

    def log_ruler(self):
        """The cube pose as the values to measure with a ruler (see the README)."""
        x, y, z = self.cube.translation
        self.get_logger().info(
            f'ruler: cube center {100 * (x - TOE_X):.1f} cm in front of the toe line, '
            f'{100 * abs(y):.1f} cm {"left" if y >= 0 else "right"} of the middle between the '
            f'feet, top face {100 * (z + CUBE_SIZE / 2):.1f} cm above the table')

    def make_plan(self) -> bool:
        """Side, hand targets and the phases from the cube pose. False if out of reach."""
        c = self.cube.translation
        self.side = self.side_param if self.side_param != 'auto' else \
            ('left' if c[1] >= 0 else 'right')
        hand = HAND_FRAMES[self.side]
        self.gripper_joint = self.side[0] + '_gripper'
        self.target_frame = self.side[0] + '_hand_target'

        cube_yaw = float(pin.log3(self.cube.rotation)[2])
        if abs(cube_yaw) > WARN_YAW:
            self.get_logger().warn(f'cube is turned {np.degrees(cube_yaw):.0f} deg: '
                                   'turn it square to the robot')
        yaw = float(np.clip(cube_yaw, -MAX_YAW, MAX_YAW))
        T_start = self.model.frame_pose(hand)
        R = rot_z(yaw) @ T_start.rotation             # start orientation, turned to the cube
        approach = rot_z(yaw) @ np.array([1.0, 0.0, 0.0])  # horizontal, forward
        p_grasp = c + self.grasp_offset[self.side]
        T_pre = pin.SE3(R, p_grasp - PREGRASP_BACK * approach)
        T_grasp = pin.SE3(R, p_grasp)
        T_lift = pin.SE3(R, p_grasp + np.array([0.0, 0.0, LIFT]))

        dist = np.linalg.norm(p_grasp - T_start.translation)
        self.get_logger().info(f'-> {self.side} hand, {100 * dist:.1f} cm from its start pose')
        if dist > MAX_REACH:
            self.get_logger().error(f'cube is more than {100 * MAX_REACH:.0f} cm from the hand: '
                                    'not grasping, move it closer')
            return False
        if (c[1] >= 0) != (self.side == 'left'):
            self.get_logger().warn('the cube is on the other side of the grasping hand')
        for key, value in (('x', c[0]), ('|y|', abs(c[1])), ('z', c[2])):
            lo, hi = WORKSPACE[key]
            if not lo - 0.005 <= value <= hi + 0.005:
                self.get_logger().warn(f'cube {key} = {value:.3f} m is outside {lo}-{hi} m, '
                                       'where the grasp worked in simulation')

        g_open = self.gripper[self.gripper_joint + '_open']
        g_closed = self.gripper[self.gripper_joint + '_closed']
        self.plan = [('pregrasp', T_pre, T_PREGRASP), ('open', g_open, T_OPEN),
                     ('approach', T_grasp, T_APPROACH), ('close', g_closed, T_CLOSE),
                     ('lift', T_lift, T_LIFT)]
        if self.recorder:
            self.recorder.start(T_grasp, self.side)
        return True

    def log_errors(self, name: str):
        """Hand error to the end pose of the finished phase, sole and CoM drift."""
        e = pose_error(self.controller.T1, self.model.frame_pose(HAND_FRAMES[self.side]))
        sole = max(np.linalg.norm(pose_error(self.controller.sole_ref[s],
                                             self.model.frame_pose(s))[:3]) for s in SOLES)
        com = np.linalg.norm(self.controller.com_ref - self.model.com()[:2])
        self.get_logger().info(
            f'end of {name}: hand error {1000 * np.linalg.norm(e[:3]):.1f} mm, '
            f'{np.degrees(np.linalg.norm(e[3:])):.1f} deg | sole drift {1000 * sole:.2f} mm | '
            f'CoM drift {1000 * com:.2f} mm')

    def next_phase(self):
        if self.phase == 'close' and self.fake_cube:     # the jaws are closed: the hand holds it
            self.attached_pub.publish(String(data=HAND_FRAMES[self.side]))
        if self.phase == 'close':
            self.save_plot('grasped')
        if self.phase in ('pregrasp', 'approach', 'lift'):
            self.model.update(self.q)
            self.log_errors(self.phase)
        if not self.plan:
            self.phase = 'done'
            self.get_logger().info('grasp done, holding')
            return
        name, arg, duration = self.plan.pop(0)
        self.phase, self.phase_start, self.phase_duration = name, self.t, duration
        if name in GRIPPER_PHASES:
            self.gripper_active = True
            self.grip_from = float(self.q[self.model.q_index(self.gripper_joint)])
            self.grip_to = arg
        else:
            self.model.update(self.q)
            self.controller.set_target(arg, duration, self.t, self.side)
        self.get_logger().info(f'phase {name} ({duration} s)')

    # ---------------------------------------------------------------- control loop
    def _on_trigger(self, msg: String):
        side = msg.data.strip() or 'auto'
        self.side_param = side
        sides = ['left', 'right'] if side != 'right' else ['right', 'left']
        if side != 'auto':
            sides = sides[:1]
        self.spots = [SEARCH_SPOTS[s] for s in sides]
        self.spot = 0
        self.q = self.q_start.copy()
        self.q[self.head_idx] = self.spots[0]
        self.model.update(self.q)
        self.samples, self.last_stamp, self.look_since = [], None, None
        self.cube, self.new_cube, self.plan = None, None, []
        self.controller, self.side, self.gripper_active = None, None, False
        if self.robot:
            self.commander.set_positions(self.joints(self.q, not_sent=[]), 1.5)
        self.t = 0.0
        self.phase = 'wait'
        self.get_logger().info(f'Grasp triggered (side={side})')

    def step(self):
        prev_phase = self.phase
        self.control_step()
        if not self.sim and self.phase in MOTION_PHASES:
            self.send()
        if prev_phase != self.phase and self.phase in ('done', 'failed'):
            if self.phase == 'done' and self.robot and self.wait_for_trigger:
                self.commander.set_positions({'head_pan': 0.0, 'head_tilt': -0.35}, 1.0)
            self.status_pub.publish(String(data=self.phase))
        if not (self.wait_for_trigger and self.phase in ('idle', 'done', 'failed')):
            self.publish()
        self.t += DT

    def control_step(self):
        if self.new_cube is not None and self.phase != 'wait':
            self.restart()
            return
        if self.phase == 'wait':
            if self.t >= START_TIME - 1e-9:
                if self.fake_cube:
                    self.cube = self.new_cube if self.new_cube is not None \
                        else self.fake_cube_pose()
                    self.new_cube = None
                    self.start_grasp()
                else:
                    self.get_logger().info(f'searching, spot 1/{len(self.spots)}: '
                                           f'head {self.spots[0]}')
                    self.move_head(*self.spots[0], 'search')
            return

        if self.phase == 'search':
            if not self.head_step():
                return
            self.sample_marker()
            if len(self.samples) >= N_SEEN:
                rough = np.median([s[0] for s in self.samples], axis=0)
                self.get_logger().info(f'cube seen near {np.round(rough, 3)}, measuring')
                self.phase, self.measure_start = 'measure', self.t
            elif self.t - self.look_start >= HEAD_LOOK:
                self.spot += 1
                if self.spot == len(self.spots):
                    self.get_logger().error(f'{self.marker_frame} not found: is the cube in front '
                                            'of a hand, marker up and lit?')
                    if not self.measure_only:
                        self.phase = 'failed'
                        return
                    self.spot = 0                   # measure_only: keep searching
                self.get_logger().info(f'searching, spot {self.spot + 1}/{len(self.spots)}: '
                                       f'head {self.spots[self.spot]}')
                self.move_head(*self.spots[self.spot], 'search')
            return

        if self.phase == 'measure':             # the head stays where it found the cube
            self.sample_marker()
            if len(self.samples) >= N_DETECTIONS:
                self.cube = self.cube_from_samples()
                self.start_grasp()
            elif self.t - self.measure_start >= MEASURE_TIMEOUT:
                self.get_logger().error(f'only {len(self.samples)} detections in '
                                        f'{MEASURE_TIMEOUT} s, giving up')
                if self.measure_only:               # keep trying from the current spot
                    self.move_head(*self.spots[self.spot], 'search')
                else:
                    self.phase = 'failed'
            return

        if self.phase == 'pause':               # measure_only: between two measurements
            if self.t - self.phase_start >= MEASURE_PAUSE - 1e-9:
                self.move_head(*self.spots[self.spot], 'search')
            return

        if self.phase not in MOTION_PHASES:     # done, failed
            return

        # one controller step; in a gripper phase the gripper follows its cubic profile
        self.model.update(self.q)
        v = self.controller.update(self.t)
        q_new = integrate(self.model, self.q, v, DT)
        if self.phase in GRIPPER_PHASES:
            i = self.model.q_index(self.gripper_joint)
            s = cubic(self.t + DT - self.phase_start, self.phase_duration)
            q_new[i] = self.grip_from + s * (self.grip_to - self.grip_from)
            self.controller.q0[i] = q_new[i]      # the posture task must not pull it back
        self.model.update(q_new)

        pairs = self.checker.colliding_pairs(self.model.joint_positions())
        if pairs:
            self.model.update(self.q)
            self.phase = 'failed'
            self.get_logger().error(f'self-collision at t = {self.t:.2f} s: {pairs}, stopped')
            self.save_plot('collision')
            return
        self.q = q_new
        if self.recorder and self.recorder.active:
            self.recorder.record(self.t + DT, self.phase,
                                 self.model.frame_pose(HAND_FRAMES[self.side]),
                                 self.controller.T_d)

        if self.t + DT >= self.phase_start + self.phase_duration - 1e-9:
            self.next_phase()

    def save_plot(self, status: str):
        if self.recorder and self.recorder.active:
            path = self.recorder.save(status)
            if path:
                self.get_logger().info(f'plot saved: {path}')

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        self.joint_pub.publish(joint_state_msg(self.model, stamp))
        tfs = model_tfs(self.model, stamp)
        if self.cube is not None:
            tfs.append(transform_msg(stamp, 'world', 'cube', self.cube))
            msg = PoseStamped()
            msg.header.stamp, msg.header.frame_id = stamp, 'world'
            x, y, z, qx, qy, qz, qw = pin.SE3ToXYZQUAT(self.cube)
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, z
            (msg.pose.orientation.x, msg.pose.orientation.y,
             msg.pose.orientation.z, msg.pose.orientation.w) = qx, qy, qz, qw
            self.cube_pub.publish(msg)
        if self.side is not None:
            tfs.append(transform_msg(stamp, 'world', self.target_frame, self.controller.T_d))
        self.br.sendTransform(tfs)


def main():
    rclpy.init()
    node = GraspNode()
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

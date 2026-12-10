"""Exercise 3: Compact py_trees Behavior Tree orchestrating existing nodes."""

from ainex_motion.joint_commander import JointCommander
from ainex_wholebody_control.postures import get_posture
from geometry_msgs.msg import Twist
import py_trees
from py_trees.common import Status
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Bool, Int32, String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener

WALK_STOP_Y = {'left': 0.075, 'right': -0.070}
DEST_STOP_Y = {'left': 0.09, 'right': -0.09}
GRIPPER_OPEN = {'left': ('l_gripper', -0.8), 'right': ('r_gripper', 1.0)}


class MoveOnce(py_trees.behaviour.Behaviour):
    """Send one or more timed joint commands via JointCommander (startup or drop)."""

    def __init__(self, name: str, node: 'PickAndPlaceBT', steps_fn):
        super().__init__(name)
        self.node, self.steps_fn = node, steps_fn

    def initialise(self):
        self.node.set_tracker(self.node.cube_id, False)
        self.steps = self.steps_fn()
        self.idx, self.deadline = -1, self.node.now() + 0.4

    def update(self) -> Status:
        if self.node.count_subscribers('/set_joint_positions') == 0:
            self.node.get_logger().info('Waiting for /motor_interface...',
                                        throttle_duration_sec=2.0)
            return Status.RUNNING
        if self.node.now() < self.deadline:
            return Status.RUNNING
        self.idx += 1
        if self.idx >= len(self.steps):
            return Status.SUCCESS
        targets, dur = self.steps[self.idx]
        self.node.commander.set_positions(targets, dur)
        self.deadline = self.node.now() + dur + 0.3
        return Status.RUNNING


class DetectCube(py_trees.behaviour.Behaviour):
    def __init__(self, node: 'PickAndPlaceBT'):
        super().__init__('DetectCube')
        self.node = node

    def initialise(self):
        self.node.set_tracker(self.node.cube_id, True)

    def update(self) -> Status:
        pos = self.node.lookup_cube()
        if pos is None:
            self.node.get_logger().info(
                f'Waiting for cube aruco_{self.node.cube_id}...', throttle_duration_sec=1.5)
            return Status.RUNNING
        self.node.cube_pos = pos
        self.node.side = 'left' if pos[1] >= 0.0 else 'right'
        self.node.get_logger().info(
            f'Cube at x={pos[0]:.3f} m, y={pos[1]:.3f} m -> side={self.node.side}')
        return Status.SUCCESS


class CubeInReach(py_trees.behaviour.Behaviour):
    def __init__(self, node: 'PickAndPlaceBT'):
        super().__init__('CubeInReach')
        self.node = node

    def update(self) -> Status:
        x, y = self.node.cube_pos
        y_ok = (0.055 <= y <= 0.105) if self.node.side == 'left' else (-0.095 <= y <= -0.050)
        ok = (0.11 <= x <= 0.18) and y_ok
        self.node.get_logger().info(f'Cube in reach? {ok} (x={x:.3f}, y={y:.3f})')
        return Status.SUCCESS if ok else Status.FAILURE


class WalkPhase(py_trees.behaviour.Behaviour):
    """Activate walking -> delegate to walk_to_target node -> deactivate walking."""

    def __init__(self, name: str, node: 'PickAndPlaceBT', kind: str):
        super().__init__(name)
        self.node, self.kind = node, kind

    def initialise(self):
        self.sub, self.t0 = 'wait_srv', self.node.now()
        self.node.walk_reached = False
        self.marker = self.node.cube_id if self.kind == 'cube' else self.node.dest_id

    def update(self) -> Status:
        now = self.node.now()
        if self.sub == 'wait_srv':
            if not (self.node.act_cli.service_is_ready()
                    and self.node.deact_cli.service_is_ready()):
                self.node.get_logger().info('Waiting for walking_node...',
                                            throttle_duration_sec=2.0)
                return Status.RUNNING
            self.node.act_cli.call_async(Empty.Request())
            self.t0, self.sub = now, 'activate'
            self.node.get_logger().info(f'[{self.name}] Activating walking (3.5 s)...')
        elif self.sub == 'activate':
            if now - self.t0 < 3.5:
                return Status.RUNNING
            self.node.set_tracker(self.marker, True)
            tx = 0.13 if self.kind == 'cube' else 0.21
            ty = WALK_STOP_Y[self.node.side] if self.kind == 'cube' else DEST_STOP_Y[self.node.side]
            self.node.walk_goal_pub.publish(String(data=f'{self.marker},{tx},{ty}'))
            self.sub = 'walking'
        elif self.sub == 'walking':
            if self.node.walk_reached:
                self.node.walk_goal_pub.publish(String(data=''))
                self.node.cmd_pub.publish(Twist())
                self.node.deact_cli.call_async(Empty.Request())
                self.t0, self.sub = now, 'deactivate'
        elif self.sub == 'deactivate':
            if not self.node.is_walking and (now - self.t0) >= 0.4:
                return Status.SUCCESS
        return Status.RUNNING


class TriggerGrasp(py_trees.behaviour.Behaviour):
    """Disable tracker and trigger grasp_node (walk_ready, 5-DoF)."""

    def __init__(self, node: 'PickAndPlaceBT'):
        super().__init__('TriggerGrasp')
        self.node = node

    def initialise(self):
        self.node.set_tracker(self.node.cube_id, False)
        self.node.grasp_status = None
        self.sent, self.t0 = False, self.node.now()

    def update(self) -> Status:
        if not self.sent:
            if self.node.now() - self.t0 < 0.4:
                return Status.RUNNING
            self.node.grasp_pub.publish(String(data=self.node.side))
            self.sent = True
            self.node.get_logger().info(f'Triggered grasp (side={self.node.side})')
            return Status.RUNNING
        if self.node.grasp_status == 'done':
            return Status.SUCCESS
        if self.node.grasp_status == 'failed':
            return Status.FAILURE
        return Status.RUNNING


class PickAndPlaceBT(Node):
    def __init__(self):
        super().__init__('pick_and_place')
        self.cube_id = self.declare_parameter('cube_id', 3).value
        self.dest_id = self.declare_parameter('dest_id', 4).value
        self.cube_pos, self.side = (0.0, 0.0), 'left'
        self.is_walking = self.walk_reached = False
        self.grasp_status = None

        self.commander = JointCommander(self)
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tracker_pub = self.create_publisher(Bool, '/target_tracker/enable', 10)
        self.tid_pub = self.create_publisher(Int32, '/aruco_detector/target_id', 10)
        self.walk_goal_pub = self.create_publisher(String, '/walk_to_target/goal', 10)
        self.grasp_pub = self.create_publisher(String, '/grasp/trigger', 10)
        self.act_cli = self.create_client(Empty, '/activate_walking')
        self.deact_cli = self.create_client(Empty, '/deactivate_walking')

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Bool, 'walking/is_walking', lambda m: setattr(self, 'is_walking', m.data), latched)
        self.create_subscription(
            Bool, '/walk_to_target/reached', lambda m: setattr(self, 'walk_reached', m.data), 10)
        self.create_subscription(
            String, '/grasp/status', lambda m: setattr(self, 'grasp_status', m.data), 10)

        def startup_steps():
            p = get_posture('walk_ready')
            p.update({'l_gripper': 0.0, 'r_gripper': 0.0, 'head_pan': 0.0, 'head_tilt': -0.35})
            return [(p, 3.0)]

        def drop_steps():
            s, sign = ('l', 1.0) if self.side == 'left' else ('r', -1.0)
            g_name, g_open = GRIPPER_OPEN[self.side]
            seated = get_posture('seated')
            return [
                (seated, 2.5),
                ({f'{s}_sho_pitch': -0.15 * sign, f'{s}_sho_roll': -0.20 * sign,
                  f'{s}_el_pitch': 0.0, f'{s}_el_yaw': -0.55 * sign}, 2.0),
                ({g_name: g_open}, 1.0),
                ({f'{s}_sho_pitch': 0.611 * sign, f'{s}_sho_roll': -0.262 * sign,
                  f'{s}_el_pitch': 0.087 * sign, f'{s}_el_yaw': -1.833 * sign, g_name: 0.0}, 2.0),
            ]

        approach = py_trees.composites.Selector('ApproachCube', memory=True)
        approach.add_children([CubeInReach(self), WalkPhase('WalkToCube', self, 'cube')])

        root = py_trees.composites.Sequence('PickAndPlace', memory=True)
        root.add_children([
            MoveOnce('PrepareWalkReady', self, startup_steps),
            DetectCube(self),
            approach,
            TriggerGrasp(self),
            WalkPhase('WalkToDest', self, 'dest'),
            MoveOnce('DropCube', self, drop_steps),
        ])
        self.tree = py_trees.trees.BehaviourTree(root)
        self.done = False
        self.create_timer(0.05, self._tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def set_tracker(self, marker_id: int, enable: bool):
        self.tid_pub.publish(Int32(data=int(marker_id)))
        self.tracker_pub.publish(Bool(data=bool(enable)))

    def lookup_cube(self):
        try:
            tf = self.tf_buffer.lookup_transform('body_link', f'aruco_{self.cube_id}', Time())
        except TransformException:
            return None
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        return None if age > 0.3 else (float(tf.transform.translation.x), float(tf.transform.translation.y))

    def _tick(self):
        if self.done:
            return
        self.tree.tick()
        if self.tree.root.status in (Status.SUCCESS, Status.FAILURE):
            self.get_logger().info(f'PickAndPlace finished: {self.tree.root.status}')
            self.done = True


def main(args=None):
    rclpy.init(args=args)
    node = PickAndPlaceBT()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

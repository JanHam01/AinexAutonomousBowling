"""Simulated cube for testing the grasp in RViz, without the camera and the real cube.

    ros2 launch ainex_wholebody_control grasp.launch.py fake_cube:='0.16,0.085,0.10'

The cube is an interactive marker in the world frame: in RViz (Interact tool, the default) drag the
cube itself to move it in x/y, the arrows to move it in z and the ring to turn it about z. When the mouse is
released, its pose is published on /fake_cube/pose and the grasp node plans and runs the grasp
again from the start posture.

A stand from the table (world z = 0, the plane of the soles) up to the bottom of the cube shows its
height. Once the grasp node reports on /fake_cube/attached that a hand holds the cube (end of the
`close` phase), the cube follows that hand frame (TF from the grasp node) with the offset it had at
that moment, so the lift shows where the cube really is in the hand. The stand stays where the cube
was. An empty string detaches the cube, which then stays where it is.

Parameters:
    initial_pose  'x,y,z[,yaw_deg]' in the world frame (center of the cube). Empty: the default.
    cube_size     [m] edge of the cube.

Published:  /fake_cube/pose (PoseStamped, world, transient local): the pose the user set.
            /fake_cube/scene (MarkerArray, transient local): the stand.
            interactive marker server 'fake_cube'.
Subscribed: /fake_cube/attached (std_msgs/String, transient local): hand frame or ''.
"""
import numpy as np
import pinocchio as pin
import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from interactive_markers import InteractiveMarkerServer
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import (InteractiveMarker, InteractiveMarkerControl,
                                    InteractiveMarkerFeedback, Marker, MarkerArray)

DEFAULT_POSE = '0.16,0.085,0.10'
NAME = 'fake_cube'
RATE = 20.0             # [Hz] update of the attached cube

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def parse_pose(text: str) -> pin.SE3:
    """'x,y,z[,yaw_deg]' -> pin.SE3 (yaw about z only)."""
    v = [float(x) for x in text.split(',')]
    if len(v) not in (3, 4):
        raise ValueError(f"cube pose must be 'x,y,z[,yaw_deg]', not {text!r}")
    yaw = np.radians(v[3]) if len(v) == 4 else 0.0
    return pin.SE3(pin.utils.rpyToMatrix(0.0, 0.0, yaw), np.array(v[:3]))


def se3_to_pose(T: pin.SE3) -> Pose:
    x, y, z, qx, qy, qz, qw = pin.SE3ToXYZQUAT(T)
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.x, p.orientation.y = float(qx), float(qy)
    p.orientation.z, p.orientation.w = float(qz), float(qw)
    return p


def pose_to_se3(p: Pose) -> pin.SE3:
    return pin.XYZQUATToSE3(np.array([p.position.x, p.position.y, p.position.z, p.orientation.x,
                                      p.orientation.y, p.orientation.z, p.orientation.w]))


def yaw_only(T: pin.SE3) -> pin.SE3:
    """Keep the position and the rotation about z (the cube lies flat on its support)."""
    x = T.rotation[:, 0]
    return pin.SE3(pin.utils.rpyToMatrix(0.0, 0.0, np.arctan2(x[1], x[0])), T.translation.copy())


class CubeSim(Node):

    def __init__(self):
        super().__init__('cube_sim')
        text = self.declare_parameter('initial_pose', '').value or DEFAULT_POSE
        self.size = self.declare_parameter('cube_size', 0.032).value

        self.cube = parse_pose(text)        # current pose of the cube (world)
        self.support = self.cube.copy()     # where the stand is (the last pose set by the user)
        self.hand = ''                      # frame of the hand that holds the cube, '' if none
        self.hand_cube = None               # pose of the cube in the hand frame while attached

        self.pose_pub = self.create_publisher(PoseStamped, '/fake_cube/pose', LATCHED)
        self.scene_pub = self.create_publisher(MarkerArray, '/fake_cube/scene', LATCHED)
        self.create_subscription(String, '/fake_cube/attached', self.on_attached, LATCHED)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.server = InteractiveMarkerServer(self, NAME)
        self.server.insert(self.make_marker(), feedback_callback=self.on_feedback)
        self.server.applyChanges()
        self.publish_pose()
        self.publish_scene()
        self.create_timer(1.0 / RATE, self.follow_hand)

        x, y, z = self.cube.translation
        self.get_logger().info(f'fake cube at ({x:.3f}, {y:.3f}, {z:.3f}) m: drag it in RViz, '
                               'the grasp restarts when you release it')

    # ---------------------------------------------------------------- markers
    def make_marker(self) -> InteractiveMarker:
        im = InteractiveMarker()
        im.header.frame_id = 'world'
        im.name = NAME
        im.description = 'cube'
        im.scale = 0.08
        im.pose = se3_to_pose(self.cube)

        box = Marker()
        box.type = Marker.CUBE
        box.scale.x = box.scale.y = box.scale.z = float(self.size)
        box.color.r, box.color.g, box.color.b, box.color.a = 0.1, 0.8, 0.2, 0.9
        visual = InteractiveMarkerControl()
        visual.always_visible = True
        visual.interaction_mode = InteractiveMarkerControl.MOVE_PLANE   # drag the box itself in x/y
        visual.orientation.w = visual.orientation.y = float(np.sqrt(0.5))  # axis vertical
        visual.markers.append(box)
        im.controls.append(visual)

        # the axis of a control is its x axis: the orientation (1/sqrt2, 0, 1/sqrt2, 0) turns it
        # onto the vertical, so MOVE_PLANE moves in x/y, MOVE_AXIS in z, ROTATE_AXIS about z
        for name, mode in (('move_z', InteractiveMarkerControl.MOVE_AXIS),
                           ('rotate_z', InteractiveMarkerControl.ROTATE_AXIS)):
            c = InteractiveMarkerControl()
            c.name = name
            c.orientation.w = c.orientation.y = float(np.sqrt(0.5))
            c.interaction_mode = mode
            c.orientation_mode = InteractiveMarkerControl.FIXED
            im.controls.append(c)
        return im

    def publish_scene(self):
        """The stand from the table to the bottom of the cube at the user's pose."""
        x, y, z = self.support.translation
        height = max(z - self.size / 2, 0.0)
        stand = Marker()
        stand.header.frame_id = 'world'
        stand.ns, stand.id = 'stand', 0
        if height < 1e-3:
            stand.action = Marker.DELETE
        else:
            stand.type = Marker.CYLINDER
            stand.pose.position.x, stand.pose.position.y = float(x), float(y)
            stand.pose.position.z = float(height / 2)
            stand.pose.orientation.w = 1.0
            stand.scale.x = stand.scale.y = float(1.5 * self.size)
            stand.scale.z = float(height)
            stand.color.r, stand.color.g, stand.color.b, stand.color.a = 0.8, 0.2, 0.2, 0.5
        self.scene_pub.publish(MarkerArray(markers=[stand]))

    def publish_pose(self):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.pose = se3_to_pose(self.cube)
        self.pose_pub.publish(msg)

    # ---------------------------------------------------------------- callbacks
    def on_feedback(self, feedback: InteractiveMarkerFeedback):
        if feedback.event_type != InteractiveMarkerFeedback.MOUSE_UP:
            return
        self.cube = yaw_only(pose_to_se3(feedback.pose))
        self.support = self.cube.copy()
        self.hand, self.hand_cube = '', None    # the grasp node restarts and detaches anyway
        self.server.setPose(NAME, se3_to_pose(self.cube))
        self.server.applyChanges()
        self.publish_pose()
        self.publish_scene()
        x, y, z = self.cube.translation
        yaw = np.degrees(pin.log3(self.cube.rotation)[2])
        self.get_logger().info(f'cube set to ({x:.3f}, {y:.3f}, {z:.3f}) m, yaw {yaw:.0f} deg '
                               f"(fake_cube:='{x:.3f},{y:.3f},{z:.3f},{yaw:.0f}')")

    def on_attached(self, msg: String):
        if not msg.data:
            if self.hand:
                self.get_logger().info(f'cube released by {self.hand}')
            self.hand, self.hand_cube = '', None
            return
        T_hand = self.lookup(msg.data)
        if T_hand is None:
            self.get_logger().warn(f'cannot attach the cube: no TF world -> {msg.data}')
            return
        self.hand, self.hand_cube = msg.data, T_hand.inverse() * self.cube
        d = 1000 * np.linalg.norm(self.hand_cube.translation)
        self.get_logger().info(f'cube attached to {self.hand}, {d:.1f} mm from the hand frame')

    def follow_hand(self):
        if not self.hand:
            return
        T_hand = self.lookup(self.hand)
        if T_hand is None:
            return
        self.cube = T_hand * self.hand_cube
        self.server.setPose(NAME, se3_to_pose(self.cube), Header(frame_id='world'))
        self.server.applyChanges()

    def lookup(self, frame: str):
        try:
            tf = self.tf_buffer.lookup_transform('world', frame, Time())
        except TransformException:
            return None
        t, r = tf.transform.translation, tf.transform.rotation
        return pin.XYZQUATToSE3(np.array([t.x, t.y, t.z, r.x, r.y, r.z, r.w]))


def main():
    rclpy.init()
    node = CubeSim()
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

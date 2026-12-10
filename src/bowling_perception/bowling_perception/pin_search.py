r"""
Look for the pins with the head, for the standing robot.

  * SEARCH: the head steps through a list of (pan, tilt) spots and waits
    `dwell` seconds at each, until the pin detector reports pins.
  * TRACK: as soon as pins are seen, the search stops and
    ainex_skills/target_tracker is enabled (/target_tracker/enable). It keeps
    the box around all pins (pin_image_detector ~/pins_box) in the middle of
    the image.
  * When no pins are seen for `lost_timeout` seconds, the tracker is disabled
    and the search continues from the spot nearest to where the head is.
  * COUNT: once the pins stayed centred for `settle` s, the tracker is
    disabled and the head holds still, so pin_image_detector can tell which
    pins stand. Call ~/restart (std_srvs/Trigger) to search again.

The state (SEARCH / TRACK / COUNT) is published on ~/state twice a second.

Only the head moves. Make the robot stand first (e.g. the walking node's
walk_ready pose); the default spots are tilted for a standing robot.

    ros2 launch bowling_perception look_for_pins.launch.py

Head angles: head_tilt < 0 looks down, head_pan > 0 looks left (as in
target_tracker and grasp_node).
"""

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, RegionOfInterest
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from bowling_perception.search_planner import DEFAULT_SPOTS, SearchPlanner

PAN, TILT = 'head_pan', 'head_tilt'
HEAD = [PAN, TILT]


class PinSearch(Node):

    def __init__(self):
        super().__init__('pin_search')
        from ainex_motion.joint_commander import JointCommander   # robot-side dependency
        p = self.declare_parameter
        spots = list(p('spots', DEFAULT_SPOTS).value)
        if len(spots) < 2 or len(spots) % 2:
            raise ValueError('spots must be a flat list [pan, tilt, pan, tilt, ...]')
        self.planner = SearchPlanner(
            [spots[i:i + 2] for i in range(0, len(spots), 2)],
            dwell=p('dwell', 1.5).value, move_time=p('move_time', 0.8).value,
            lost_timeout=p('lost_timeout', 1.0).value, confirm=p('confirm', 0.3).value,
            settle=p('settle', 0.6).value, track_timeout=p('track_timeout', 4.0).value)
        self.img_w = p('image_width', 640).value
        self.img_h = p('image_height', 480).value
        self.center_tol = p('center_tolerance', 0.12).value   # fraction of the image size
        self.centered = False
        self.last_state_pub = 0.0
        self.create_service(Trigger, '~/restart', self.on_restart)
        self.min_box_area = p('min_box_area', 100).value
        self.commander = JointCommander(self)
        self.enable_pub = self.create_publisher(Bool, '/target_tracker/enable', 10)
        self.state_pub = self.create_publisher(String, '~/state', 10)
        self.create_subscription(RegionOfInterest, 'pins_box', self.on_box, 10)
        # target_tracker publishes the head position it commands while tracking
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.head = {}
        self.pins_seen = False
        self.last_box = -math.inf
        self.locked = False
        self.create_timer(0.05, self.on_timer)
        self.get_logger().info(f'Searching {len(self.planner.spots)} head spots for pins')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_box(self, box):
        if box.width * box.height >= self.min_box_area:
            self.last_box = self.now()
            cx = box.x_offset + box.width / 2.0
            cy = box.y_offset + box.height / 2.0
            self.centered = (abs(cx - self.img_w / 2.0) <= self.center_tol * self.img_w and
                             abs(cy - self.img_h / 2.0) <= self.center_tol * self.img_h)

    def on_restart(self, _req, res):
        self.planner.restart(self.now())
        self.enable_pub.publish(Bool(data=False))
        res.success, res.message = True, 'searching for pins again'
        return res

    def on_joints(self, msg):
        for name, pos in zip(msg.name, msg.position):
            if name in HEAD:
                self.head[name] = pos

    def on_timer(self):
        if self.count_subscribers('/set_joint_positions') == 0:
            self.get_logger().info('Waiting for /motor_interface...', throttle_duration_sec=2.0)
            return
        if not self.locked:
            self.commander.lock(HEAD)
            self.enable_pub.publish(Bool(data=False))   # we move the head first
            self.locked = True
        now = self.now()
        seen = now - self.last_box < 0.3
        head = (self.head.get(PAN), self.head.get(TILT))
        action = self.planner.update(now, seen, None if None in head else head,
                                     seen and self.centered)
        if now - self.last_state_pub >= 0.5:
            self.last_state_pub = now
            self.state_pub.publish(String(data=self.planner.state))
        if action is None:
            return
        kind, target, duration = action
        if kind == 'move':
            self.commander.set_positions({PAN: target[0], TILT: target[1]}, duration)
        elif kind == 'track':
            self.get_logger().info('Pins found, tracking')
            self.enable_pub.publish(Bool(data=True))
        elif kind == 'search':
            self.get_logger().info('Pins lost, searching')
            self.enable_pub.publish(Bool(data=False))
        elif kind == 'count':
            self.get_logger().info('Pins centred, head holds still: counting')
            self.enable_pub.publish(Bool(data=False))
        self.state_pub.publish(String(data=self.planner.state))


def main(args=None):
    rclpy.init(args=args)
    node = PinSearch()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

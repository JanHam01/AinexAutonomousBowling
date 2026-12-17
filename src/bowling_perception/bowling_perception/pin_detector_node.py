"""ROS 2 node: detect bowling pins and report which rack positions stand.

Pipeline per camera frame
  1. HSV masks for pin body + top band -> blobs -> standing / fallen (pin_vision)
  2. Blob floor-contact pixel -> floor point in `target_frame` via TF + calibration
  3. 3D height check: a standing pin must look roughly `pin_height` tall
  4. Rack pose: fitted to the standing pins once all are visible (auto_lock) or
     via the ~/lock_rack service, or fixed from parameters
  5. Standing detections are matched to rack positions; unmatched positions are
     DOWN, or UNKNOWN if hidden behind a standing pin / out of view
  6. Majority filter over the last frames -> ~/rack_state

Topics
  sub  image_topic (sensor_msgs/CompressedImage)
  pub  state_topic (/perception/pins)   bowling_interfaces/PinRackState, frame target_frame
  pub  ~/debug_image/compressed
  pub  ~/markers            visualization_msgs/MarkerArray
Services
  ~/lock_rack   std_srvs/Trigger  fit the rack to the pins currently seen standing
  ~/unlock_rack std_srvs/Trigger  forget the rack pose
  /perception/capture_rack  bowling_interfaces/CaptureRack  store the pin states before a throw
  /perception/count_fallen  bowling_interfaces/CountFallen  compare the current states with them

With target_frame = lane (robot_localizer running) the rack pose is a fixed spot
on the lane: lock it once with all pins standing, copy the logged rack_x/_y/_yaw
into the yaml and set use_fixed_rack_pose: true. The robot may then move and look
from anywhere; the slots stay where they are.

Typical use by the game logic: look at the pins until the state has enough
frames, capture_rack, kick, wait for the ball to stop, look at the pins again,
count_fallen. A service answers success=false (with a reason) instead of
waiting, so call it again a moment later.
"""

import os

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from bowling_interfaces.msg import PinRackState, PinState
from bowling_interfaces.srv import CaptureRack, CountFallen
from geometry_msgs.msg import Pose2D
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_srvs.srv import Trigger
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from bowling_perception import geometry as geo
from bowling_perception.pin_vision import HSV_KEYS, VisionParams, draw_pins
from bowling_perception.pipeline import analyze_frame, classify_positions
from bowling_perception.rack import (DOWN, STANDING, UNKNOWN, StateFilter, compare_states,
                                     fit_rack, load_layout, transform)

STATE_NAMES = {STANDING: 'UP', DOWN: 'DOWN', UNKNOWN: '?'}
STATE_BGR = {STANDING: (0, 220, 0), DOWN: (0, 0, 255), UNKNOWN: (160, 160, 160)}


class PinDetector(Node):

    def __init__(self):
        super().__init__('pin_detector')
        share = get_package_share_directory('bowling_perception')
        d = VisionParams()
        params = [
            ('image_topic', '/camera_image/compressed'),
            ('camera_info_path', ''),
            ('target_frame', 'lane'),
            ('state_topic', '/perception/pins'),
            ('min_frames', 5),
            ('camera_frame', 'camera_optical_link'),
            ('layout_path', os.path.join(share, 'config', 'rack_layout.yaml')),
            ('pin_height', 0.075),
            ('pin_radius', 0.012),
            ('band_height', 0.06),
            ('min_height_ratio', 0.75),
            ('match_gate_fraction', 0.45),
            ('auto_lock', True),
            ('lock_rms_max', 0.02),
            ('use_fixed_rack_pose', False),
            ('rack_x', 1.0), ('rack_y', 0.0), ('rack_yaw', 0.0),
            ('filter_window', 8),
            ('show_window', False),
        ]
        for name, val in params:
            self.declare_parameter(name, val)
        # every VisionParams field (colors handled below) is a parameter too
        self.vision_fields = [k for k in d.__dict__ if not k.endswith('_hsv')]
        for k in self.vision_fields:
            self.declare_parameter(k, getattr(d, k))
        for prefix, vals in (('body', d.body_hsv), ('band', d.band_hsv)):
            for k, v in zip(HSV_KEYS, vals):
                self.declare_parameter(f'{prefix}.{k}', v)

        calib = self.p('camera_info_path')
        if not calib:
            calib = os.path.join(get_package_share_directory('ainex_sensing'),
                                 'config', 'camera_ainex07.yaml')
        self.K, self.D, self.model, self.img_size = geo.load_calibration(calib)
        self.layout = load_layout(self.p('layout_path'))
        self.filter = StateFilter(self.layout.ids, self.p('filter_window'))
        self.get_logger().info(
            f'Calibration {calib}; layout {len(self.layout.ids)} pins, '
            f'spacing {self.layout.spacing * 100:.1f} cm')

        self.rack_pose = None
        self.last_standing_xy = np.zeros((0, 2))

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.state_pub = self.create_publisher(PinRackState, self.p('state_topic'), 10)
        self.frames = 0                 # frames in the state filter since the last reset
        self.latest = None              # last published PinRackState (with a locked rack)
        self.before = None              # PinRackState stored by capture_rack
        self.create_service(CaptureRack, '/perception/capture_rack', self.on_capture)
        self.create_service(CountFallen, '/perception/count_fallen', self.on_count)
        self.debug_pub = self.create_publisher(CompressedImage, '~/debug_image/compressed', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '~/markers', 1)
        self.create_service(Trigger, '~/lock_rack', self.on_lock)
        self.create_service(Trigger, '~/unlock_rack', self.on_unlock)
        self.create_subscription(CompressedImage, self.p('image_topic'), self.on_image, 1)

    def p(self, name):
        return self.get_parameter(name).value

    def vision_params(self):
        vp = VisionParams(**{k: self.p(k) for k in self.vision_fields})
        vp.body_hsv = tuple(self.p(f'body.{k}') for k in HSV_KEYS)
        vp.band_hsv = tuple(self.p(f'band.{k}') for k in HSV_KEYS)
        return vp

    # ------------------------------------------------------------------ services
    def _lock(self):
        pose, rms = fit_rack(self.last_standing_xy, self.layout)
        if pose is None:
            return False, f'need >= 3 standing pins, see {len(self.last_standing_xy)}'
        if rms > self.p('lock_rms_max'):
            return False, f'fit rms {rms * 100:.1f} cm too large'
        self.rack_pose = pose
        self.reset_filter()
        msg = (f'rack locked at x={pose[0]:.3f} y={pose[1]:.3f} '
               f'yaw={np.degrees(pose[2]):.1f}deg (rms {rms * 100:.1f} cm, '
               f'{len(self.last_standing_xy)} pins). To keep it, put into the yaml: '
               f'use_fixed_rack_pose: true, rack_x: {pose[0]:.3f}, rack_y: {pose[1]:.3f}, '
               f'rack_yaw: {np.degrees(pose[2]):.1f}')
        self.get_logger().info(msg)
        return True, msg

    def on_lock(self, _req, res):
        res.success, res.message = self._lock()
        return res

    def on_unlock(self, _req, res):
        self.rack_pose = None
        self.reset_filter()
        res.success, res.message = True, 'rack pose cleared'
        return res

    def reset_filter(self):
        self.filter.reset()
        self.frames = 0
        self.latest = None

    def _ready(self, min_frames):
        """None if the current state can be used, else the reason why not."""
        need = min_frames or self.p('min_frames')
        if self.rack_pose is None:
            return 'rack not locked (all pins standing in view, or use_fixed_rack_pose)'
        if self.latest is None or self.frames < need:
            return f'pins in view for {self.frames}/{need} frames, look at them a bit longer'
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(self.latest.header.stamp))
        if age.nanoseconds > 1e9:
            return 'no pin image for more than 1 s (are the pins in view?)'
        return None

    def on_capture(self, req, res):
        """Store the current pin states as the reference before a throw."""
        why = self._ready(req.min_frames)
        res.success = why is None
        if why:
            res.message = why
            return res
        self.before = self.latest
        res.rack = self.before
        res.message = (f'{len(self.before.standing_ids)} standing '
                       f'{list(self.before.standing_ids)}, unknown '
                       f'{list(self.before.unknown_ids)}')
        self.get_logger().info('capture_rack: ' + res.message)
        return res

    def on_count(self, req, res):
        """Pins that stood in the captured state and are down now."""
        why = 'no reference: call capture_rack before the throw' if self.before is None \
            else self._ready(req.min_frames)
        res.success = why is None
        if why:
            res.message = why
            return res
        before = {ps.id: ps.state for ps in self.before.pins}
        now = {ps.id: ps.state for ps in self.latest.pins}
        fallen, standing, unknown = compare_states(before, now)
        res.fallen_ids, res.standing_ids, res.unknown_ids = fallen, standing, unknown
        res.num_fallen, res.num_standing = len(res.fallen_ids), len(res.standing_ids)
        res.before, res.after = self.before, self.latest
        res.message = (f'{res.num_fallen} fell {list(res.fallen_ids)}, standing '
                       f'{list(res.standing_ids)}, unknown {list(res.unknown_ids)}')
        self.get_logger().info('count_fallen: ' + res.message)
        return res

    # --------------------------------------------------------------- per frame
    def lookup_camera(self):
        try:
            t = self.tf_buffer.lookup_transform(
                self.p('target_frame'), self.p('camera_frame'), rclpy.time.Time())
        except TransformException as ex:
            self.get_logger().warn(f'TF: {ex}', throttle_duration_sec=2.0)
            return None
        tr, q = t.transform.translation, t.transform.rotation
        return geo.quat_to_matrix(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        T_tc = self.lookup_camera()
        pins, standing_xy, standing_blobs, n_fallen = analyze_frame(
            img, self.vision_params(), self.K, self.D, self.model, T_tc,
            self.p('pin_height'), self.p('min_height_ratio'),
            self.p('band_height'), self.p('pin_radius'))
        self.last_standing_xy = np.array(standing_xy).reshape(-1, 2)

        if self.p('use_fixed_rack_pose'):
            self.rack_pose = (self.p('rack_x'), self.p('rack_y'),
                              np.radians(self.p('rack_yaw')))
        elif (self.rack_pose is None and self.p('auto_lock')
              and len(standing_xy) >= len(self.layout.ids)):
            self._lock()

        out = PinRackState()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.p('target_frame')
        out.num_standing_blobs = len(standing_xy)
        out.num_fallen_blobs = n_fallen
        out.rack_locked = self.rack_pose is not None

        vis = draw_pins(img, pins)
        if self.rack_pose is not None and T_tc is not None:
            world = transform(self.layout.xy, self.rack_pose)
            raw = self.classify(world, standing_xy, standing_blobs, T_tc)
            if all(st == UNKNOWN for st in raw.values()):
                self.reset_filter()             # rack out of view: start the vote afresh
            filtered = self.filter.update(raw)
            self.frames += 1
            out.rack_pose = Pose2D(x=float(self.rack_pose[0]), y=float(self.rack_pose[1]),
                                   theta=float(self.rack_pose[2]))
            for (pid, (st, conf)), (x, y) in zip(filtered.items(), world):
                ps = PinState(id=pid, state=st, confidence=float(conf))
                ps.position.x, ps.position.y = float(x), float(y)
                out.pins.append(ps)
                if st == STANDING:
                    out.standing_ids.append(pid)
                elif st == UNKNOWN:
                    out.unknown_ids.append(pid)
            out.num_standing = len(out.standing_ids)
            self.latest = out
            self.draw_rack(vis, world, filtered, T_tc)
            self.publish_markers(out)
        else:
            cv2.putText(vis, 'rack not locked' if T_tc is not None else 'no TF',
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        self.state_pub.publish(out)

        dbg = CompressedImage(header=msg.header, format='jpeg')
        dbg.data = cv2.imencode('.jpg', vis)[1].tobytes()
        self.debug_pub.publish(dbg)
        if self.p('show_window'):
            cv2.imshow('pin_detector', vis)
            cv2.waitKey(1)

    def classify(self, world, standing_xy, standing_blobs, T_tc):
        return classify_positions(
            self.layout.ids, world, standing_xy, standing_blobs, self.K, self.D,
            self.model, T_tc, self.p('pin_height'), self.img_size,
            self.p('match_gate_fraction') * self.layout.spacing)

    def draw_rack(self, vis, world, filtered, T_tc):
        pts = np.c_[world, np.zeros(len(world))]
        px, front = geo.project_points(pts, self.K, self.D, T_tc, self.model)
        for (pid, (st, _)), (u, v), ok in zip(filtered.items(), px, front):
            if not ok:
                continue
            cv2.circle(vis, (int(u), int(v)), 6, STATE_BGR[st], 2)
            cv2.putText(vis, f'{pid}:{STATE_NAMES[st]}', (int(u) + 6, int(v) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, STATE_BGR[st], 1, cv2.LINE_AA)

    def publish_markers(self, state):
        arr = MarkerArray()
        H = self.p('pin_height')
        for ps in state.pins:
            m = Marker()
            m.header = state.header
            m.ns, m.id, m.type = 'pins', ps.id, Marker.CYLINDER
            m.pose.position.x, m.pose.position.y = ps.position.x, ps.position.y
            m.pose.position.z = H / 2.0
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = self.layout.spacing * 0.4
            m.scale.z = H if ps.state != DOWN else 0.005
            b, g, r = STATE_BGR[ps.state]
            m.color.r, m.color.g, m.color.b, m.color.a = r / 255, g / 255, b / 255, 0.8
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = PinDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

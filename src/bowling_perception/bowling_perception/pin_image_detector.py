"""Simplest pin detector: camera image in, pins drawn and logged out.

No TF, no rack, no calibration needed. Good for a first test with one pin and
for checking the colors. Shows a window with every pin found (green = UP,
red = DOWN) and publishes the annotated image.

  ros2 run bowling_perception pin_image_detector
  ros2 run bowling_perception pin_image_detector --ros-args -p use_band:=false
  ros2 run bowling_perception pin_image_detector --ros-args \
      --params-file src/bowling_perception/config/pin_detector.yaml -r __node:=pin_detector

Colors and thresholds are the same parameters as in pin_detector.yaml.

Counting which pins stand (head must hold still): while /pin_search/state is
COUNT (or always, with count_always:=true) the node waits until it sees all
`n_pins` standing, remembers where each one is (1 front, then rows left to
right) and from then on publishes
  ~/standing_ids  std_msgs/UInt8MultiArray  e.g. [1, 3]
  ~/rack_state    std_msgs/String           e.g. {"locked": true, "standing": [1, 3],
                                                  "down": [2], "num_standing": 2}
It forgets the positions as soon as the search moves the head again.

Also publishes ~/pins_box (sensor_msgs/RegionOfInterest): one box around all
pins found (all zeros when none). Feed it to ainex_skills/target_tracker to
keep the pins in view, see launch/look_for_pins.launch.py.
"""

import json

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, RegionOfInterest
from std_msgs.msg import String, UInt8MultiArray

from bowling_perception.image_rack import DOWN, STANDING, ImageRack
from bowling_perception.pin_vision import HSV_KEYS, VisionParams, compute_masks, \
    detect_pins, draw_pins


def pins_box(pins):
    """One RegionOfInterest around all pins (all zeros if there are none)."""
    box = RegionOfInterest()
    if pins:
        x0 = min(q.bbox[0] for q in pins)
        y0 = min(q.bbox[1] for q in pins)
        x1 = max(q.bbox[0] + q.bbox[2] for q in pins)
        y1 = max(q.bbox[1] + q.bbox[3] for q in pins)
        box.x_offset, box.y_offset = int(max(x0, 0)), int(max(y0, 0))
        box.width, box.height = int(x1 - box.x_offset), int(y1 - box.y_offset)
    return box


class PinImageDetector(Node):

    def __init__(self):
        super().__init__('pin_image_detector')
        d = VisionParams()
        self.declare_parameter('image_topic', '/camera_image/compressed')
        self.declare_parameter('show_window', True)
        self.fields = [k for k in d.__dict__ if not k.endswith('_hsv')]
        for k in self.fields:
            self.declare_parameter(k, getattr(d, k))
        for prefix, vals in (('body', d.body_hsv), ('band', d.band_hsv)):
            for k, v in zip(HSV_KEYS, vals):
                self.declare_parameter(f'{prefix}.{k}', v)
        self.pub = self.create_publisher(CompressedImage, '~/debug_image/compressed', 1)
        self.box_pub = self.create_publisher(RegionOfInterest, '~/pins_box', 10)
        self.declare_parameter('n_pins', 3)
        self.declare_parameter('count_always', False)
        self.declare_parameter('state_topic', '/pin_search/state')
        self.rack = ImageRack(self.get_parameter('n_pins').value)
        self.search_state = ''
        self.last_report = None
        self.ids_pub = self.create_publisher(UInt8MultiArray, '~/standing_ids', 10)
        self.rack_pub = self.create_publisher(String, '~/rack_state', 10)
        self.create_subscription(String, self.get_parameter('state_topic').value,
                                 self.on_state, 10)
        self.create_subscription(CompressedImage, self.get_parameter('image_topic').value,
                                 self.on_image, 1)

    def on_state(self, msg):
        if msg.data != 'COUNT' and self.rack.locked:
            self.get_logger().info('Head moves again: forgetting pin positions')
            self.rack.unlock()
        elif msg.data == 'COUNT' and self.search_state != 'COUNT':
            self.get_logger().info(f'Head still: waiting to see all '
                                   f'{self.rack.n_pins} pins standing to number them')
        self.search_state = msg.data

    def count(self, pins, vis):
        """Lock the pin positions / report which pins stand. Draws onto vis."""
        if not (self.get_parameter('count_always').value or self.search_state == 'COUNT'):
            return
        standing = [q.base_px for q in pins if q.standing]
        if not self.rack.locked:
            if self.rack.try_lock(standing):
                self.get_logger().info(
                    'Pins numbered: ' + ', '.join(f'{i} at ({u:.0f},{v:.0f})'
                                                  for i, (u, v) in self.rack.spots.items()))
            else:
                cv2.putText(vis, f'numbering: need all {self.rack.n_pins} standing',
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                return
        states = self.rack.classify(standing)
        up = [i for i, (st, _) in states.items() if st == STANDING]
        down = [i for i, (st, _) in states.items() if st == DOWN]
        self.ids_pub.publish(UInt8MultiArray(data=up))
        self.rack_pub.publish(String(data=json.dumps(
            {'locked': True, 'standing': up, 'down': down, 'num_standing': len(up)})))
        if (up, down) != self.last_report:
            self.last_report = (up, down)
            self.get_logger().info(f'{len(up)} standing: {up}   down: {down}')
        for i, (u, v) in self.rack.spots.items():
            color = (0, 220, 0) if i in up else (0, 0, 255)
            cv2.circle(vis, (int(u), int(v)), 9, color, 2)
            cv2.putText(vis, str(i), (int(u) + 10, int(v) + 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)
        cv2.putText(vis, f'{len(up)} standing: {up}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)

    def params(self):
        p = VisionParams(**{k: self.get_parameter(k).value for k in self.fields})
        p.body_hsv = tuple(self.get_parameter(f'body.{k}').value for k in HSV_KEYS)
        p.band_hsv = tuple(self.get_parameter(f'band.{k}').value for k in HSV_KEYS)
        return p

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        p = self.params()
        body, band = compute_masks(img, p)
        pins = detect_pins(img, p, masks=(body, band))
        n_up = sum(pin.standing for pin in pins)
        self.get_logger().info(
            f'{len(pins)} pin(s): {n_up} up, {len(pins) - n_up} down  ' +
            ' '.join(f'[{"UP" if q.standing else "DOWN"} px=({q.base_px[0]:.0f},'
                     f'{q.base_px[1]:.0f}) h={q.bbox[3]}px {q.reason}]' for q in pins),
            throttle_duration_sec=0.5)
        self.box_pub.publish(pins_box(pins))
        vis = draw_pins(img, pins)
        self.count(pins, vis)
        out = CompressedImage(header=msg.header, format='jpeg')
        out.data = cv2.imencode('.jpg', vis)[1].tobytes()
        self.pub.publish(out)
        if self.get_parameter('show_window').value:
            mask = np.maximum(body, (band > 0).astype(np.uint8) * 128)
            cv2.imshow('pins', vis)
            cv2.imshow('mask (body white, band gray)', mask)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = PinImageDetector()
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

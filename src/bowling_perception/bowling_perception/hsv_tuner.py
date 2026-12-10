"""Interactive HSV tuner for the pin body and band colors.

  ros2 run bowling_perception hsv_tuner                     # live camera topic
  ros2 run bowling_perception hsv_tuner --image pins.jpg    # saved image
  ros2 run bowling_perception hsv_tuner --params pin_detector.yaml   # start values

Keys:  b = edit body / band (toggle)   c = click-pick mode info
       s = save + print YAML snippet    q / ESC = quit
Left-click on the "camera" window prints the HSV value under the cursor and
centres the current color's hue range on it.
"""

import argparse
import sys

import cv2
import numpy as np
import yaml

from bowling_perception.pin_vision import (HSV_KEYS, VisionParams, compute_masks,
                                           detect_pins, draw_pins)

WIN_CTRL, WIN_CAM, WIN_MASK = 'controls', 'camera', 'mask (body=white, band=gray)'
MAX = {'h': 179, 's': 255, 'v': 255}


class Tuner:

    def __init__(self, start: VisionParams, out_path):
        self.vals = {'body': list(start.body_hsv), 'band': list(start.band_hsv)}
        self.base = start
        self.current = 'body'
        self.out_path = out_path
        self.hsv = None
        cv2.namedWindow(WIN_CTRL, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WIN_CAM)
        cv2.namedWindow(WIN_MASK)
        cv2.setMouseCallback(WIN_CAM, self.on_click)
        for k in HSV_KEYS:
            cv2.createTrackbar(k, WIN_CTRL, 0, MAX[k[0]], lambda _v: None)
        self.load_trackbars()

    def load_trackbars(self):
        for k, v in zip(HSV_KEYS, self.vals[self.current]):
            cv2.setTrackbarPos(k, WIN_CTRL, int(v))
        cv2.setWindowTitle(WIN_CTRL, f'controls: editing {self.current.upper()} (b toggles)')

    def read_trackbars(self):
        self.vals[self.current] = [cv2.getTrackbarPos(k, WIN_CTRL) for k in HSV_KEYS]

    def on_click(self, event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN or self.hsv is None:
            return
        h, s, v = (int(c) for c in self.hsv[y, x])
        print(f'HSV at ({x},{y}) = {h} {s} {v}')
        lo, hi = (h - 8) % 180, (h + 8) % 180
        vals = self.vals[self.current]
        vals[0], vals[1] = lo, hi
        vals[2] = max(0, min(vals[2], s - 40))
        vals[4] = max(0, min(vals[4], v - 60))
        self.load_trackbars()

    def params(self):
        p = VisionParams(**{**self.base.__dict__})
        p.body_hsv = tuple(self.vals['body'])
        p.band_hsv = tuple(self.vals['band'])
        return p

    def yaml_snippet(self):
        return yaml.safe_dump({
            'body': dict(zip(HSV_KEYS, self.vals['body'])),
            'band': dict(zip(HSV_KEYS, self.vals['band']))}, sort_keys=False)

    def step(self, bgr):
        self.read_trackbars()
        self.hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        p = self.params()
        body, band = compute_masks(bgr, p)
        pins = detect_pins(bgr, p, masks=(body, band))
        mask_vis = np.maximum(body, (band > 0).astype(np.uint8) * 128)
        vis = draw_pins(bgr, pins)
        n_up = sum(pin.standing for pin in pins)
        cv2.putText(vis, f'{n_up} up / {len(pins) - n_up} down  [{self.current}]',
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WIN_CAM, vis)
        cv2.imshow(WIN_MASK, mask_vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('b'):
            self.current = 'band' if self.current == 'body' else 'body'
            self.load_trackbars()
        elif key == ord('s'):
            snippet = self.yaml_snippet()
            print('\n# --- paste into pin_detector.yaml (ros__parameters) ---\n' + snippet)
            if self.out_path:
                with open(self.out_path, 'w') as f:
                    f.write(snippet)
                print(f'saved to {self.out_path}')
        return key not in (ord('q'), 27)


def start_params(path):
    p = VisionParams()
    if not path:
        return p
    with open(path) as f:
        cfg = yaml.safe_load(f)
    rp = next(iter(cfg.values()))['ros__parameters']
    for name in ('body', 'band'):
        if name in rp:
            setattr(p, f'{name}_hsv', tuple(int(rp[name][k]) for k in HSV_KEYS))
    for k in ('min_area', 'min_band_area', 'kernel_size', 'min_aspect',
              'max_tilt_deg', 'band_top_fraction'):
        if k in rp:
            setattr(p, k, type(getattr(p, k))(rp[k]))
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', help='tune on a saved image instead of the camera topic')
    ap.add_argument('--topic', default='/camera_image/compressed')
    ap.add_argument('--params', help='pin_detector.yaml to take start values from')
    ap.add_argument('--out', default='pin_colors.yaml', help='where "s" saves the colors')
    args, _ros_args = ap.parse_known_args(argv if argv is not None else sys.argv[1:])

    tuner = Tuner(start_params(args.params), args.out)
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f'cannot read {args.image}')
        while tuner.step(img):
            pass
        cv2.destroyAllWindows()
        return

    import rclpy
    from sensor_msgs.msg import CompressedImage
    rclpy.init()
    node = rclpy.create_node('hsv_tuner')
    latest = {'img': None}

    def on_img(msg):
        latest['img'] = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)

    node.create_subscription(CompressedImage, args.topic, on_img, 1)
    try:
        running = True
        while running and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            if latest['img'] is not None:
                running = tuner.step(latest['img'])
            else:
                cv2.waitKey(30)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

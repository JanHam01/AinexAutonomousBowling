import math
import time

import cv2
import mediapipe as mp
import numpy as np
import rclpy
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, RegionOfInterest
from std_msgs.msg import Int32, String

# 21 hand landmarks 
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            
    (0, 5), (5, 6), (6, 7), (7, 8),            
    (5, 9), (9, 10), (10, 11), (11, 12),       
    (9, 13), (13, 14), (14, 15), (15, 16),     
    (13, 17), (17, 18), (18, 19), (19, 20),    
    (0, 17),                                    
]
# upper body + legs landmarks
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),   
    (11, 23), (12, 24), (23, 24),                       
    (23, 25), (25, 27), (24, 26), (26, 28),             
]

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 11, 12, 13, 14, 15, 16, 23, 24

FACE_COLOR = (0, 255, 0)
HAND_COLOR = (255, 0, 255)
POSE_COLOR = (0, 200, 255)


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def finger_extended(pts):
    """[thumb, index, middle, ring, pinky] -> True if extended.
    pts: 21x2 landmark positions in pixels."""
    wrist = pts[0]
    # thumb: tip farther away from the pinky base (17) than the thumb IP joint (3)
    ext = [dist(pts[4], pts[17]) > 1.15 * dist(pts[3], pts[17])]
    # other fingers: tip farther from the wrist than the PIP joint
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        ext.append(dist(pts[tip], wrist) > 1.15 * dist(pts[pip], wrist))
    return ext


def own_gesture(pts):
    """Returns 'OK_Sign', 'Three' or None.
    palm = wrist (0) to middle-finger base (9): reference length of the hand,
    so the rules work at any distance from the camera."""
    palm = dist(pts[0], pts[9])
    if palm < 1e-3:
        return None
    thumb, idx, mid, ring, pinky = finger_extended(pts)
    # OK sign: thumb tip and index tip touch, middle/ring/pinky extended
    if dist(pts[4], pts[8]) / palm < 0.25 and mid and ring and pinky:
        return 'OK'
    # Three: index, middle, ring extended, pinky folded (thumb ignored)
    if thumb and pinky and not ring and not idx and not mid:
        return 'Relax'
    return None


# An arm counts as raised when its wrist is this many shoulder widths above
# its shoulder. Relative to the shoulder width, so it works at any distance.
RAISE_THR = 0.3


def classify_posture(lm, w, h, vis_thr=0.5):
    """Classify the posture of one body from its pose landmarks.

    Returns 'left_arm_raised', 'right_arm_raised', 'both_arms_raised',
    'arms_to_side', 'leaning_left', 'leaning_right' or 'neutral'.
    Left and right are the sides of the person, as in MediaPipe. Raised arms
    are checked first, so they win over the other postures.
    """
    def P(i):
        return np.array([lm[i].x * w, lm[i].y * h])

    def visible(*ids):
        return all(lm[i].visibility > vis_thr for i in ids)

    if not visible(L_SH, R_SH):
        return 'neutral'
    ls, rs = P(L_SH), P(R_SH)
    sw = dist(ls, rs)
    if sw < 1e-3:
        return 'neutral'
    sh_mid = (ls + rs) / 2

    # Each arm on its own, so that one hidden wrist does not hide the other arm.
    # Image y points down: "above" means a smaller y.
    left_up = visible(L_WR) and P(L_WR)[1] < ls[1] - RAISE_THR * sw
    right_up = visible(R_WR) and P(R_WR)[1] < rs[1] - RAISE_THR * sw
    if left_up and right_up:
        return 'both_arms_raised'
    if left_up:
        return 'left_arm_raised'
    if right_up:
        return 'right_arm_raised'

    if visible(L_WR, R_WR):
        lw, rw = P(L_WR), P(R_WR)
        if visible(L_EL, R_EL):
            le, re = P(L_EL), P(R_EL)
            level = all(abs(p[1] - sh_mid[1]) < 0.4 * sw for p in (le, re, lw, rw))
            out = (abs(lw[0] - sh_mid[0]) > 1.2 * sw and abs(rw[0] - sh_mid[0]) > 1.2 * sw)
            if level and out:
                return 'arms_to_side'
    if visible(L_HIP, R_HIP):
        hip_mid = (P(L_HIP) + P(R_HIP)) / 2
        v = sh_mid - hip_mid
        angle = math.degrees(math.atan2(v[0], -v[1]))
        thr = 15.0
    else:
        angle = math.degrees(math.atan2(ls[1] - rs[1], abs(ls[0] - rs[0])))
        thr = 10.0
    if angle > thr:
        return 'leaning_left'
    if angle < -thr:
        return 'leaning_right'
    return 'neutral'


class HumanDetector(Node):
    def __init__(self):
        super().__init__('human_detector')
        self.declare_parameter('face_model_path', '')
        self.declare_parameter('gesture_model_path', '')
        self.declare_parameter('pose_model_path', '')
        self.declare_parameter('num_hands', 2)
        self.declare_parameter('num_poses', 2)

        face_path = self.get_parameter('face_model_path').value
        gesture_path = self.get_parameter('gesture_model_path').value
        pose_path = self.get_parameter('pose_model_path').value
        for name, p in (('face_model_path', face_path), ('gesture_model_path', gesture_path),
                        ('pose_model_path', pose_path)):
            if not p:
                raise RuntimeError(f'Parameter {name} is empty')

        BaseOptions = mp_python.BaseOptions
        VIDEO = vision.RunningMode.VIDEO
        self.face_det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=face_path),
            running_mode=VIDEO, min_detection_confidence=0.5))
        self.gesture_rec = vision.GestureRecognizer.create_from_options(
            vision.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=gesture_path),
                running_mode=VIDEO, num_hands=int(self.get_parameter('num_hands').value)))
        self.pose_det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_path),
            running_mode=VIDEO, num_poses=int(self.get_parameter('num_poses').value)))

        self.active = {'face': True, 'gesture': True, 'posture': True}
        self.last_gesture = None
        self.last_posture = None
        self.last_ts_ms = -1

        self.latest_frame = None
        self.new_frame = False

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage, '/camera_image/compressed',
                                 self.image_callback, qos)
        self.face_count_pub = self.create_publisher(Int32, '/human_detector/face_count', 10)
        self.face_box_pub = self.create_publisher(RegionOfInterest, '/human_detector/face_box', 10)
        self.gesture_pub = self.create_publisher(String, '/human_detector/gesture', 10)
        self.posture_pub = self.create_publisher(String, '/human_detector/posture', 10)

        self.timer = self.create_timer(1.0 / 30.0, self.process)
        self.get_logger().info('human_detector ready. Keys: 1 face, 2 gesture, 3 posture')


    def image_callback(self, msg):
        """Only decode and store."""
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            self.latest_frame = frame
            self.new_frame = True

    def timestamp_ms(self):
        """VIDEO mode needs strictly increasing timestamps."""
        ts = int(time.monotonic() * 1000)
        if ts <= self.last_ts_ms:
            ts = self.last_ts_ms + 1
        self.last_ts_ms = ts
        return ts


    def process(self):
        if self.new_frame:
            self.new_frame = False
            frame = self.latest_frame
            vis = frame.copy()
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)          
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = self.timestamp_ms()

            if self.active['face']:
                self.run_face(mp_image, ts, vis)
            if self.active['gesture']:
                self.run_gesture(mp_image, ts, vis, w, h)
            if self.active['posture']:
                self.run_posture(mp_image, ts, vis, w, h)

            on = [k for k, v in self.active.items() if v]
            cv2.putText(vis, 'active: ' + (', '.join(on) if on else 'none') +
                        '   [1] face [2] gesture [3] posture',
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.imshow('MediaPipe', vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('1'), ord('2'), ord('3')):
            name = {ord('1'): 'face', ord('2'): 'gesture', ord('3'): 'posture'}[key]
            self.active[name] = not self.active[name]
            if name == 'gesture':
                self.last_gesture = None      
            if name == 'posture':
                self.last_posture = None
            self.get_logger().info(f'{name}: {"on" if self.active[name] else "off"}')


    def run_face(self, mp_image, ts, vis):
        result = self.face_det.detect_for_video(mp_image, ts)
        h, w = vis.shape[:2]
        largest = None
        for det in result.detections:
            bb = det.bounding_box                         
            x, y, bw, bh = bb.origin_x, bb.origin_y, bb.width, bb.height
            score = det.categories[0].score if det.categories else 0.0
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), FACE_COLOR, 2)
            cv2.putText(vis, f'face {score:.2f}', (x, max(y - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, FACE_COLOR, 2)
            for kp in det.keypoints:                      
                cv2.circle(vis, (int(kp.x * w), int(kp.y * h)), 3, FACE_COLOR, -1)
            if largest is None or bw * bh > largest[2] * largest[3]:
                largest = (x, y, bw, bh)

        self.face_count_pub.publish(Int32(data=len(result.detections)))
        if largest is not None:
            x, y, bw, bh = largest
            x0, y0 = max(0, x), max(0, y)
            roi = RegionOfInterest()
            roi.x_offset, roi.y_offset = x0, y0
            roi.width = max(0, min(w, x + bw) - x0)
            roi.height = max(0, min(h, y + bh) - y0)
            self.face_box_pub.publish(roi)

    def run_gesture(self, mp_image, ts, vis, w, h):
        result = self.gesture_rec.recognize_for_video(mp_image, ts)
        current = 'None'
        best_score = -1.0
        for i, hand in enumerate(result.hand_landmarks):
            pts = np.array([[lm.x * w, lm.y * h] for lm in hand])   
            for a, b in HAND_CONNECTIONS:
                cv2.line(vis, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), HAND_COLOR, 2)
            for p in pts:
                cv2.circle(vis, tuple(p.astype(int)), 3, (255, 255, 255), -1)


            name, score = 'None', 0.0
            if i < len(result.gestures) and result.gestures[i]:
                name = result.gestures[i][0].category_name
                score = result.gestures[i][0].score
            own = own_gesture(pts)
            if own is not None:
                name, score = own, 1.0

            label = f'{name} {score:.2f}' if own is None else f'{name} (own rule)'
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.putText(vis, label, (int(x), max(int(y) - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, HAND_COLOR, 2)
            if name != 'None' and score > best_score:
                current, best_score = name, score

        if current != self.last_gesture:                  
            self.gesture_pub.publish(String(data=current))
            self.get_logger().info(f'gesture: {current}')
            self.last_gesture = current


    def run_posture(self, mp_image, ts, vis, w, h):
        result = self.pose_det.detect_for_video(mp_image, ts)
        posture = 'none'          
        main_person = None
        largest_sw = -1.0
        for lm in result.pose_landmarks:
            for a, b in POSE_CONNECTIONS:
                if lm[a].visibility > 0.5 and lm[b].visibility > 0.5:
                    cv2.line(vis, (int(lm[a].x * w), int(lm[a].y * h)),
                             (int(lm[b].x * w), int(lm[b].y * h)), POSE_COLOR, 2)
            for i in (NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP):
                if lm[i].visibility > 0.5:
                    cv2.circle(vis, (int(lm[i].x * w), int(lm[i].y * h)), 4, POSE_COLOR, -1)
            sw = abs(lm[L_SH].x - lm[R_SH].x) * w
            if sw > largest_sw:
                largest_sw, main_person = sw, lm

        if main_person is not None:
            posture = classify_posture(main_person, w, h)
        cv2.putText(vis, f'posture: {posture}', (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, POSE_COLOR, 2)

        if posture != self.last_posture:                  
            self.posture_pub.publish(String(data=posture))
            self.get_logger().info(f'posture: {posture}')
            self.last_posture = posture


    def close(self):
        for det in (self.face_det, self.gesture_rec, self.pose_det):
            det.close()


def main(args=None):
    rclpy.init(args=args)
    node = HumanDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()


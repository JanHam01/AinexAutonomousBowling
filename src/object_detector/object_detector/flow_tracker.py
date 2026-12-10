import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, RegionOfInterest


class FlowTracker(Node):
    def __init__(self):
        super().__init__('flow_tracker')
        self.latest_frame = None
        self.processed_frame = None
        self.lk = dict(winSize=(21, 21), maxLevel=3)
        self.reset()

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(
            CompressedImage, '/camera_image/compressed', self.on_image, qos)
        self.publisher = self.create_publisher(
            RegionOfInterest, '/flow_tracker/box', 1)
        cv2.namedWindow('Flow')
        self.timer = self.create_timer(1 / 30, self.process_frame)

    def reset(self):
        self.state = 'IDLE'
        self.box = None
        self.points = None
        self.prev_gray = None

    def lose(self):
        self.state = 'LOST'
        self.points = None

    def add_points(self, gray):
        x, y, w, h = map(int, self.box)
        mask = np.zeros_like(gray)
        mask[y:y + h, x:x + w] = 255
        count = 0 if self.points is None else len(self.points)

        if self.points is not None:
            for px, py in self.points.reshape(-1, 2):
                cv2.circle(mask, (int(px), int(py)), 7, 0, -1)

        new = cv2.goodFeaturesToTrack(
            gray, maxCorners=80 - count, qualityLevel=0.01,
            minDistance=7, mask=mask)
        if new is not None:
            self.points = (new if self.points is None else
                           np.concatenate((self.points, new)))

    def select_object(self, frame):
        if self.state != 'IDLE':
            return  # Press r before making another selection.
        roi = cv2.selectROI('Flow', frame, fromCenter=False)
        if roi[2] == 0 or roi[3] == 0:
            return

        self.box = np.array(roi, dtype=float)
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.add_points(self.prev_gray)
        if self.points is None or len(self.points) < 6:
            self.lose()
        else:
            self.state = 'TRACKING'

    def track(self, gray):
        if gray.shape != self.prev_gray.shape:
            self.lose()
            return

        try:
            # Forward: previous image -> current image.
            new, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.points, None, **self.lk)
            if new is None or status is None:
                self.lose()
                return

            height, width = gray.shape
            xy = new.reshape(-1, 2)
            good = ((status.ravel() == 1) & np.isfinite(xy).all(axis=1)
                    & (xy[:, 0] >= 0) & (xy[:, 0] < width)
                    & (xy[:, 1] >= 0) & (xy[:, 1] < height))
            old, new = self.points[good], new[good]
            if len(new) < 6:
                self.lose()
                return

            # Backward: current image -> previous image.
            back, status, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, new, None, **self.lk)
        except cv2.error:
            self.lose()
            return

        if back is None or status is None:
            self.lose()
            return
        error = np.linalg.norm((old - back).reshape(-1, 2), axis=1)
        good = (status.ravel() == 1) & (error < 1.5)
        old, new = old[good], new[good]
        if len(new) < 6:
            self.lose()
            return

        # Median motion is robust against individual incorrect points.
        movement = np.median((new - old).reshape(-1, 2), axis=0)
        self.box[:2] += movement
        self.box[0] = np.clip(self.box[0], 0, width - self.box[2])
        self.box[1] = np.clip(self.box[1], 0, height - self.box[3])

        x, y, w, h = self.box
        xy = new.reshape(-1, 2)
        inside = ((xy[:, 0] >= x) & (xy[:, 0] < x + w)
                  & (xy[:, 1] >= y) & (xy[:, 1] < y + h))
                  
        remaining = new[inside]

        # Require at least 6 points and 40% of the previous points.
        if len(remaining) < 6 or len(remaining) < 0.4 * len(self.points):
            self.lose()
            return

        self.points = remaining

        self.prev_gray = gray
        if len(self.points) < 40:
            self.add_points(gray)

    def publish_box(self):
        x, y, w, h = map(int, self.box)
        msg = RegionOfInterest()
        msg.x_offset, msg.y_offset = x, y
        msg.width, msg.height = w, h
        msg.do_rectify = False
        self.publisher.publish(msg)

    def on_image(self, msg):
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if data.size == 0:
            return
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is not None:
            self.latest_frame = frame

    def process_frame(self):
        frame = self.latest_frame
        if frame is None:
            cv2.waitKey(1)
            return

        if frame is not self.processed_frame:
            if self.state == 'TRACKING':
                self.track(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                if self.state == 'TRACKING':
                    self.publish_box()
            self.processed_frame = frame

        display = frame.copy()
        color = (0, 0, 255) if self.state == 'LOST' else (0, 255, 0)
        if self.box is not None:
            x, y, w, h = map(int, self.box)
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
        if self.points is not None:
            for px, py in self.points.reshape(-1, 2):
                cv2.circle(display, (int(px), int(py)), 3, (0, 255, 255), -1)
        controls = 's: select' if self.state == 'IDLE' else 'r: reset'
        cv2.putText(display, f'{self.state} | {controls}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imshow('Flow', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            self.reset()
        elif key == ord('s'):
            self.select_object(frame.copy())


def main(args=None):
    rclpy.init(args=args)
    node = FlowTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
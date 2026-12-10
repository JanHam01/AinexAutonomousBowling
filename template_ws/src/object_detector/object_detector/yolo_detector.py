import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, RegionOfInterest
from ultralytics import YOLO
from collections import deque
from rcl_interfaces.msg import ParameterDescriptor   


TARGET_COLOR = (0, 0, 255)   
OTHER_COLOR = (255, 170, 0)  


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        self.declare_parameter('model_path', '')
        self.declare_parameter('target_class', 'cup')
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('device', '0',
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter('warmup_frames', 10)

        model_path = self.get_parameter('model_path').value
        self.target_class = self.get_parameter('target_class').value
        self.conf = float(self.get_parameter('conf').value)
        self.device = str(self.get_parameter('device').value)
        self.warmup_frames = int(self.get_parameter('warmup_frames').value)
        self.model = YOLO(model_path)
        if self.target_class not in self.model.names.values():
            self.get_logger().warn(
                f"target_class '{self.target_class}' is not a COCO class of this model")
        self.get_logger().info(
            f'Loaded {model_path} on device={self.device}, target={self.target_class}')

        self.latest_frame = None
        self.new_frame = False
        self.n_processed = 0
        self.inference_ms = deque(maxlen=30)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(
            CompressedImage, '/camera_image/compressed', self.image_callback, qos)
        self.box_pub = self.create_publisher(RegionOfInterest, '/yolo_detector/box', 10)

        self.timer = self.create_timer(1.0 / 30.0, self.process)
        self.stats_timer = self.create_timer(1.0, self.print_stats)

    def image_callback(self, msg):
        """Only decode and store. Nothing else."""
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            self.latest_frame = frame
            self.new_frame = True

    def process(self):
        if not self.new_frame:         
            cv2.waitKey(1)             
            return
        self.new_frame = False
        frame = self.latest_frame
        h, w = frame.shape[:2]

        result = self.model.predict(frame, conf=self.conf, device=self.device,
                                    verbose=False)[0]

        self.n_processed += 1
        if self.n_processed > self.warmup_frames:
            self.inference_ms.append(result.speed['inference'])

        vis = frame.copy()
        best = None 

        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        scores = boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), cls_id, score in zip(xyxy, cls_ids, scores):
            name = result.names[cls_id]
            x1, y1 = int(max(0, x1)), int(max(0, y1))
            x2, y2 = int(min(w - 1, x2)), int(min(h - 1, y2))
            is_target = (name == self.target_class)
            color = TARGET_COLOR if is_target else OTHER_COLOR
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3 if is_target else 1)
            cv2.putText(vis, f'{name} {score:.2f}', (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2 if is_target else 1)
            if is_target and (best is None or score > best[4]):
                best = (x1, y1, x2, y2, score)


        if best is not None:
            x1, y1, x2, y2, _ = best
            roi = RegionOfInterest()
            roi.x_offset = x1
            roi.y_offset = y1
            roi.width = x2 - x1
            roi.height = y2 - y1
            roi.do_rectify = False
            self.box_pub.publish(roi)
            cv2.circle(vis, ((x1 + x2) // 2, y2), 4, TARGET_COLOR, -1)  



        cv2.imshow('YOLO',vis)
        cv2.waitKey(1)

    def print_stats(self):
        if not self.inference_ms:
            return
        mean = float(np.mean(self.inference_ms))
        self.get_logger().info(
            f'mean inference: {mean:.1f} ms over last {len(self.inference_ms)} frames '
            f'(~{1000.0 / mean:.0f} FPS network only)')



def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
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
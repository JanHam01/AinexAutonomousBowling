import rclpy
from rclpy.node import Node
import cv2
import numpy as np

from sensor_msgs.msg import CompressedImage
from vision_lib.color_detection import (to_hsv, color_mask, clean_mask,
                                        find_largest_blob, find_circles)
from rcl_interfaces.msg import ParameterDescriptor, IntegerRange
from tutorial_interfaces.msg import Detection
from tutorial_interfaces.srv import SetTarget



class ColorDetector(Node):

    def __init__(self):
        super().__init__('color_detector')

        self.objects = ['red_cube', 'green_cube', 'purple_ball']
        self.keys = ['h_low', 'h_high', 's_low', 's_high', 'v_low', 'v_high']
        self.target = 'green_cube'

        default_thresholds = {
            'red_cube':    (170, 10, 100, 255, 50, 255),
            'green_cube':  (35, 85, 50, 255, 50, 255),
            'purple_ball': (125, 160, 50, 255, 50, 255),
        }

        for obj, values in default_thresholds.items():
            for key, value in zip(self.keys, values):
                max_value = 179 if key.startswith('h') else 255
                self.declare_param_range(f'{obj}.{key}', value, max_value)

        self.declare_param_range('min_area', 500, 50000)
        self.declare_param_range('hough_param2', 30, 200)
        self.declare_param_range('hough_min_radius', 10, 300)
        self.declare_param_range('hough_max_radius', 150, 300)

        self.subscription = self.create_subscription(
            CompressedImage, '/camera_image/compressed', self.image_callback, 10)
        self.detection_pub = self.create_publisher(Detection, 'detection', 10)
        self.target_service = self.create_service(SetTarget, 'set_target', self.set_target_callback)

    
    def image_callback(self, msg):
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            self.get_logger().warn('Could not decode image')
            return
        
        hsv = to_hsv(image)
        masks = {}
        for name in self.objects:
            masks[name] = clean_mask(color_mask(hsv, *self.get_thresholds(name)))
        
        min_area = self.get_parameter('min_area').value
        blob = find_largest_blob(masks[self.target], min_area)

        circle = None
        if self.target == 'purple_ball':
            circles = find_circles(masks['purple_ball'],
                                   self.get_parameter('hough_param2').value,
                                   self.get_parameter('hough_min_radius').value,
                                   self.get_parameter('hough_max_radius').value)
            self.get_logger().info('Circles found: %d' % len(circles),
                                   throttle_duration_sec=1.0)
            if circles:
                circle = circles[0]

        detection_msg = Detection()
        detection_msg.target = self.target
        detection_msg.found = blob is not None
        detection_msg.radius = -1.0

        if blob is not None:
            cx, cy, area = blob
            detection_msg.x = float(cx)
            detection_msg.y = float(cy)
            detection_msg.area = float(area)
        if circle is not None:
            detection_msg.radius = float(circle[2])
        self.detection_pub.publish(detection_msg)


        detection = image.copy()
        if blob is not None:
            cv2.drawMarker(detection, (int(cx), int(cy)), (0, 255, 255),
                           cv2.MARKER_CROSS, 20, 2)
        if circle is not None:
            x, y, r = circle
            cv2.circle(detection, (int(x), int(y)), int(r), (255, 255, 0), 2)

        cv2.imshow('Camera', image)
        cv2.imshow('Mask', masks[self.target])
        cv2.imshow('Detection', detection)
        cv2.waitKey(1)
        # self.get_logger().info('Decoded image: %s' % str(image.shape))

    def set_target_callback(self, request, response):
        if request.target in self.objects:
            self.target = request.target
            response.success = True
            self.get_logger().info('Target set to "%s"' % self.target)
        else:
            response.success = False
            self.get_logger().warn(
                'Unknown target "%s", keeping "%s"' % (request.target, self.target))
        return response

    def declare_param_range(self, name, default, max_value):
        descriptor = ParameterDescriptor(
            integer_range=[IntegerRange(from_value=0, to_value=max_value, step=1)])
        self.declare_parameter(name, default, descriptor)

    def get_thresholds(self, obj):
        return tuple(self.get_parameter(f'{obj}.{key}').value for key in self.keys)
        
        
def main(args=None):
    rclpy.init(args=args)
        
    color_detector = ColorDetector()
        
    try:
        rclpy.spin(color_detector)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        color_detector.destroy_node()
        rclpy.try_shutdown()
        
        
if __name__ == '__main__':
    main()
import cv2
import numpy as np

def to_hsv(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def color_mask(hsv, h_low, h_high, s_low, s_high, v_low, v_high):
    if h_low > h_high:
        upper_part = cv2.inRange(
            hsv,
            np.array([h_low, s_low, v_low], dtype=np.uint8),
            np.array([179, s_high, v_high], dtype=np.uint8))
        lower_part = cv2.inRange(
            hsv,
            np.array([0, s_low, v_low], dtype=np.uint8),
            np.array([h_high, s_high, v_high], dtype=np.uint8))
        return cv2.bitwise_or(upper_part, lower_part)
    else:
        lower = np.array([h_low, s_low, v_low], dtype=np.uint8)
        upper = np.array([h_high, s_high, v_high], dtype=np.uint8)
        return cv2.inRange(hsv, lower, upper)

def clean_mask(mask, kernel_size=5):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

def find_largest_blob(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    m = cv2.moments(largest)
    if m['m00'] == 0:
        return None
    cx = m['m10'] / m['m00']
    cy = m['m01'] / m['m00']
    return cx, cy, m['m00']


def find_circles(mask, param2, min_radius, max_radius):
    blurred = cv2.GaussianBlur(mask, (9, 9), 2)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=mask.shape[0] // 2,
                               param1=100, param2=param2,
                               minRadius=min_radius, maxRadius=max_radius)
    if circles is None:
        return []
    return [tuple(c) for c in circles[0]]


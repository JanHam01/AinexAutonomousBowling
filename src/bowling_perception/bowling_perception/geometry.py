"""Camera <-> floor geometry (no ROS).

`T_tc` is the 4x4 transform of the camera optical frame expressed in the
target frame (e.g. l_sole / base_link), i.e. p_target = T_tc @ p_cam.
The floor is the plane z = 0 of the target frame.
"""

import cv2
import numpy as np
import yaml


def load_calibration(path):
    with open(path) as f:
        c = yaml.safe_load(f)
    K = np.array(c['camera_matrix']['data'], dtype=np.float64).reshape(3, 3)
    D = np.array(c['distortion_coefficients']['data'], dtype=np.float64).ravel()
    return K, D, c.get('distortion_model', 'plumb_bob'), \
        (int(c.get('image_width', 640)), int(c.get('image_height', 480)))


def quat_to_matrix(tx, ty, tz, qx, qy, qz, qw):
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 2.0 / n if n > 0 else 0.0
    R = np.array([
        [1 - s * (qy * qy + qz * qz), s * (qx * qy - qz * qw), s * (qx * qz + qy * qw)],
        [s * (qx * qy + qz * qw), 1 - s * (qx * qx + qz * qz), s * (qy * qz - qx * qw)],
        [s * (qx * qz - qy * qw), s * (qy * qz + qx * qw), 1 - s * (qx * qx + qy * qy)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (tx, ty, tz)
    return T


def pixel_to_ray(u, v, K, D, model='plumb_bob'):
    pix = np.array([[[u, v]]], dtype=np.float64)
    if model in ('fisheye', 'equidistant'):
        n = cv2.fisheye.undistortPoints(pix, K, D[:4])
    else:
        n = cv2.undistortPoints(pix, K, D)
    return np.array([n[0, 0, 0], n[0, 0, 1], 1.0])


def pixel_to_floor(u, v, K, D, T_tc, model='plumb_bob', plane_z=0.0):
    """Intersect the pixel ray with the plane z = plane_z. Returns (x, y) or None."""
    ray = T_tc[:3, :3] @ pixel_to_ray(u, v, K, D, model)
    o = T_tc[:3, 3]
    if ray[2] > -1e-6:
        return None
    s = (plane_z - o[2]) / ray[2]
    p = o + s * ray
    return float(p[0]), float(p[1])


def project_points(points_target, K, D, T_tc, model='plumb_bob'):
    """Project Nx3 target-frame points into the image. Returns Nx2 pixels and
    a boolean mask of points in front of the camera."""
    pts = np.asarray(points_target, dtype=np.float64).reshape(-1, 3)
    T_ct = np.linalg.inv(T_tc)
    cam = (T_ct[:3, :3] @ pts.T).T + T_ct[:3, 3]
    in_front = cam[:, 2] > 1e-3
    rvec, _ = cv2.Rodrigues(T_ct[:3, :3])
    tvec = T_ct[:3, 3]
    if model in ('fisheye', 'equidistant'):
        px, _ = cv2.fisheye.projectPoints(pts.reshape(-1, 1, 3), rvec, tvec, K, D[:4])
    else:
        px, _ = cv2.projectPoints(pts, rvec, tvec, K, D)
    return px.reshape(-1, 2), in_front

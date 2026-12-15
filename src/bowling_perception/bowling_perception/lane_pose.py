"""Robot pose in the lane frame from the lane-start ArUco marker (no ROS).

Frames (REP 103, metres, x forward / y left / z up):

* ``lane``: on the table, on the lane centreline at the lane start. x points
  down the lane towards the pins. Fixed in the room.
* ``aruco_<id>``: published by ``ainex_sensing/aruco_detector`` as a child of
  ``camera_optical_link``. OpenCV marker convention: x to the marker's right,
  y towards the marker's top edge, z out of the printed side. A marker lying
  flat on the table therefore has z pointing up.
* ``world``: published by ``ainex_sensing/imu_orientation`` as the parent of
  ``base_link``. Same origin as ``base_link``, levelled by the IMU (no yaw).
* ``base_footprint``: floor point between the ankles, x along the robot's
  heading, z = 0 on the table.

All transforms are 4x4 homogeneous matrices. ``T_ab`` maps points from frame
``b`` into frame ``a``: ``p_a = T_ab @ p_b``.
"""

import math

import numpy as np


def make_T(x=0.0, y=0.0, z=0.0, yaw=0.0):
    """4x4 transform from a translation and a rotation about z [rad]."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = (x, y, z)
    return T


def inv_T(T):
    """Inverse of a rigid 4x4 transform."""
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def yaw_of(T):
    """Heading of the transform's x axis, projected onto the xy plane [rad]."""
    return math.atan2(T[1, 0], T[0, 0])


def flatten(T):
    """Keep x, y, z and the yaw of T; drop roll and pitch.

    Used where both frames have z pointing up (lane and the IMU-levelled
    world), so any roll or pitch between them is marker-pose noise.
    """
    return make_T(T[0, 3], T[1, 3], T[2, 3], yaw_of(T))


def lane_T_marker(marker_x, marker_y, marker_yaw, marker_z=0.0):
    """Where the marker lies in the lane frame (measured once with a ruler).

    marker_x, marker_y: marker centre in the lane frame [m]
                        (e.g. y = -0.25 means 25 cm right of the lane centre)
    marker_yaw:         angle from the lane x axis to the marker's x axis [rad]
                        (marker's x = towards its right edge when you read it)
    marker_z:           height of the printed side above the table [m]
    """
    return make_T(marker_x, marker_y, marker_z, marker_yaw)


def lane_T_world(T_lane_marker, T_world_marker):
    """Pose of the robot's levelled ``world`` frame in the lane frame.

    T_world_marker comes from TF (world -> aruco_<id>, through the camera).
    The marker lies flat and ``world`` is levelled by the IMU, so only the
    marker's position and heading are used. Its roll and pitch from PnP are
    the noisiest part of the pose, and a few degrees of tilt error would
    otherwise move the robot by several centimetres (lever arm).
    """
    return flatten(T_lane_marker @ inv_T(flatten(T_world_marker)))


def footprint(T_lane_world, p_world_left, p_world_right, T_world_body):
    """Robot footprint in the lane frame: (x, y, yaw).

    p_world_left / p_world_right: ankle positions in ``world`` (3-vectors).
    T_world_body:                 body_link pose in ``world`` (its x = heading).
    The position is the midpoint between the ankles projected onto the
    table; the heading is the body's x axis projected onto the table.
    """
    mid = 0.5 * (np.asarray(p_world_left, float) + np.asarray(p_world_right, float))
    p = T_lane_world @ np.append(mid, 1.0)
    yaw = yaw_of(T_lane_world @ T_world_body)
    return float(p[0]), float(p[1]), yaw


def wrap(a):
    """Angle wrapped into [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class PoseFilter:
    """Median over the last ``n`` (x, y, yaw) estimates to suppress marker jitter.

    Yaw is averaged relative to the newest sample, so the wrap at +-pi is safe.
    """

    def __init__(self, n=5):
        self.n = max(1, int(n))
        self.samples = []

    def reset(self):
        self.samples = []

    def add(self, x, y, yaw):
        self.samples.append((x, y, yaw))
        self.samples = self.samples[-self.n:]
        ref = self.samples[-1][2]
        xs = [s[0] for s in self.samples]
        ys = [s[1] for s in self.samples]
        dyaw = [wrap(s[2] - ref) for s in self.samples]
        return float(np.median(xs)), float(np.median(ys)), wrap(ref + float(np.median(dyaw)))

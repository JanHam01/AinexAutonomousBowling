"""
Closed-form inverse kinematics of the AiNex legs (no ROS, numpy only).

Leg chain (URDF ainex_description/urdf/ainex.urdf, same for both legs with the
side sign s = +1 left, -1 right):

    body_link --hip_yaw (-z)--> --hip_roll (-x)--> --hip_pitch (s*y)--> --knee (s*y)-->
              --ank_pitch (-s*y)--> --ank_roll (+x)--> ank_roll_link

- Hip roll and hip pitch axes intersect in the hip centre H. The hip yaw axis
  misses H by 0.5 mm in x (hip_yaw_to_center), which is solved exactly by a short
  fixed-point iteration on the yaw angle.
- Ankle pitch and ankle roll axes intersect in the ankle centre A.
- Between H and A the chain is planar (thigh and calf vectors in the x-z plane of
  the hip pitch link) plus a constant offset `delta` along the pitch axes
  (0.05 mm in the URDF).

Interface (same as ROBOTIS OP3 calcInverseKinematicsForLeg): target = position of
the foot point F (`ankle_depth` below A along the foot's z axis) relative to the hip
centre H0 of that leg (H at hip yaw = 0), and the foot orientation as roll, pitch,
yaw (R = Rz(yaw) Ry(pitch) Rx(roll)), both in body_link axes. With all joints at zero, F = (0, 0, -leg_length).

The returned angles are URDF joint angles, which are also the servo angles
(ainex_description's URDF follows the robot's joint convention).
"""

import math
from dataclasses import dataclass

import numpy as np

LEG_JOINTS = ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ank_pitch', 'ank_roll')


@dataclass(frozen=True)
class LegGeometry:
    """Leg dimensions [m]. Positions of the left leg; the right leg is the mirror image."""
    hip_yaw_origin: tuple          # hip yaw joint in body_link
    hip_yaw_to_center: tuple       # hip centre H relative to the hip yaw joint (yaw frame)
    thigh: tuple                   # hip pitch axis -> knee axis (x, z)
    calf: tuple                    # knee axis -> ankle pitch axis (x, z)
    delta: float                   # offset along the pitch axes from H to A (left leg)
    ankle_to_roll_origin: tuple    # ank_roll_link origin relative to A (x, z)
    ankle_depth: float             # foot point F below A

    @property
    def leg_length(self) -> float:
        """Distance H -> F with all joints at zero (z only, OP3's thigh + calf + ankle)."""
        return -(self.thigh[1] + self.calf[1]) + self.ankle_depth


# Exact URDF geometry (ainex.urdf joint origins). ankle_depth = sole below the
# ankle axes, from the foot mesh (same value as the whole-body model).
URDF_GEOMETRY = LegGeometry(
    hip_yaw_origin=(0.0, 0.029, 0.0),
    hip_yaw_to_center=(-0.01955 + 0.0190366011774447, 0.0, -0.0255),
    thigh=(-0.000372039419212393, -0.0968862318156413),
    calf=(0.0010369887037887, -0.0890765640232094),
    delta=0.02 - 4.99999999942422e-05 - 0.0199999999998644,
    ankle_to_roll_origin=(-0.0190366011761311, 0.0),
    ankle_depth=0.0231,
)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_to_matrix(roll, pitch, yaw):
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def xz_angle(v):
    """Angle of an x-z vector such that rot_y(a) adds a to it."""
    return math.atan2(v[0], v[1])


class LegIK:
    """Closed-form IK and FK of both legs."""

    def __init__(self, geometry: LegGeometry = URDF_GEOMETRY, yaw_tol: float = 1e-12, max_iter: int = 10):
        self.g = geometry
        self.yaw_tol = yaw_tol
        self.max_iter = max_iter
        self.t = np.array(geometry.thigh)
        self.c = np.array(geometry.calf)
        self.lt = float(np.linalg.norm(self.t))
        self.lc = float(np.linalg.norm(self.c))
        self.knee_zero = wrap(xz_angle(self.t) - xz_angle(self.c))
        self.h_xy = np.array([geometry.hip_yaw_to_center[0], geometry.hip_yaw_to_center[1], 0.0])

    @property
    def leg_length(self) -> float:
        return self.g.leg_length

    # ------------------------------------------------------------------ IK
    def solve(self, side: str, x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
        """Joint angles [hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll] (URDF),
        and a flag that is False if the target was out of reach (leg then fully stretched)."""
        s = 1.0 if side == 'l' else -1.0
        R = rpy_to_matrix(roll, pitch, yaw)
        p = np.array([x, y, z], dtype=float)
        a = p + self.g.ankle_depth * R[:, 2]            # ankle centre A relative to H0
        delta = s * self.g.delta
        h_xy = self.h_xy * np.array([1.0, s, 1.0])

        psi = math.atan2(R[1, 0], R[0, 0])              # first guess: foot yaw
        reachable = True
        for _ in range(self.max_iter):
            hip = (rot_z(psi) - np.eye(3)) @ h_xy        # H(psi) - H0
            w = R.T @ (a - hip)                          # H -> A in the foot frame
            # ankle roll: rotating w about x by q6 must leave `delta` along y
            rho = math.hypot(w[1], w[2])
            beta = math.atan2(w[2], w[1])
            q6 = -beta - math.acos(max(-1.0, min(1.0, delta / rho)))
            uz = math.sin(q6) * w[1] + math.cos(q6) * w[2]
            v = np.array([w[0], uz])                     # H -> A in the pitch plane
            length = float(np.linalg.norm(v))
            # knee from the planar 2-link chain
            k = (length ** 2 - self.lt ** 2 - self.lc ** 2) / (2.0 * self.lt * self.lc)
            if k > 1.0:
                reachable = False
            th4 = self.knee_zero + math.acos(max(-1.0, min(1.0, k)))
            m = rot_y(-th4)[[0, 2]][:, [0, 2]] @ self.t + self.c
            th5 = wrap(xz_angle(m) - xz_angle(v))
            # hip from the remaining rotation Rz(psi) Rx(phi) Ry(th3)
            M = R @ rot_x(-q6) @ rot_y(-(th4 + th5))
            psi_new = math.atan2(-M[0, 1], M[1, 1])
            phi = math.atan2(M[2, 1], math.hypot(M[0, 1], M[1, 1]))
            th3 = math.atan2(-M[2, 0], M[2, 2])
            done = abs(wrap(psi_new - psi)) < self.yaw_tol or not self.h_xy.any()
            psi = psi_new
            if done:
                break
        q = [-psi, -phi, s * th3, s * th4, -s * th5, q6]
        return q, reachable

    # ------------------------------------------------------------------ FK
    def forward(self, side: str, q):
        """Pose of the foot point F relative to H0: position (3,) and rotation (3, 3)."""
        s = 1.0 if side == 'l' else -1.0
        psi, phi = -q[0], -q[1]
        th3, th4, th5, q6 = s * q[2], s * q[3], -s * q[4], q[5]
        h_xy = self.h_xy * np.array([1.0, s, 1.0])
        t = np.array([self.t[0], 0.0, self.t[1]])
        c = np.array([self.c[0], 0.0, self.c[1]])
        Rh = rot_z(psi) @ rot_x(phi)
        a = (rot_z(psi) - np.eye(3)) @ h_xy + Rh @ (
            np.array([0.0, s * self.g.delta, 0.0]) + rot_y(th3) @ (t + rot_y(th4) @ c))
        R = Rh @ rot_y(th3 + th4 + th5) @ rot_x(q6)
        return a - self.g.ankle_depth * R[:, 2], R

    def hip_center(self, side: str) -> np.ndarray:
        """H0 in body_link."""
        s = 1.0 if side == 'l' else -1.0
        o, h = self.g.hip_yaw_origin, self.g.hip_yaw_to_center
        return np.array([o[0] + h[0], s * (o[1] + h[1]), o[2] + h[2]])

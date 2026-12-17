"""Head pan/tilt that points the camera at a point (no ROS).

Geometry from ainex_description/urdf/ainex.urdf: head_pan turns about body z
(positive = left), head_tilt about -y of the pan link (positive = up).
"""

import math

PAN_ORIGIN = (-0.0041, 0.0, 0.1078)       # head_pan joint in body_link [m]
TILT_ORIGIN = (0.0090, -0.0186, 0.0282)   # head_tilt joint in head_pan_link [m]
CAMERA_UP = 0.0164                        # camera above the tilt axis [m]
PAN_LIMITS = (-1.005, 1.612)
TILT_LIMITS = (-0.963, 1.403)


def head_angles(p_body):
    """(pan, tilt) [rad] that point the camera at p_body = (x, y, z) in body_link,
    clamped to the joint limits."""
    x, y, z = (p_body[i] - PAN_ORIGIN[i] for i in range(3))
    pan = math.atan2(y, x)
    fwd = math.cos(pan) * x + math.sin(pan) * y - TILT_ORIGIN[0]
    up = z - TILT_ORIGIN[2]
    dist = math.hypot(fwd, up)
    # the camera sits CAMERA_UP above the tilt axis: aim its optical axis, not the axis
    tilt = math.atan2(up, fwd) - (math.asin(min(1.0, CAMERA_UP / dist)) if dist > 0 else 0.0)
    pan = min(max(pan, PAN_LIMITS[0]), PAN_LIMITS[1])
    tilt = min(max(tilt, TILT_LIMITS[0]), TILT_LIMITS[1])
    return pan, tilt

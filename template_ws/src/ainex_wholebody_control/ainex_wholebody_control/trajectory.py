"""Hand trajectory (given, do not change).

A motion from the pose T0 to the pose T1 in `duration` seconds, starting and ending at rest:
a straight line for the position, the shortest rotation for the orientation, and a cubic time
scaling. interpolate_pose() gives the desired pose and its velocity, the feedforward of the
hand task.
"""
import numpy as np
import pinocchio as pin


def cubic_time_scaling(t: float, duration: float):
    """Path parameter s in [0, 1] and its time derivative."""
    tau = np.clip(t / duration, 0.0, 1.0)
    s = 3 * tau**2 - 2 * tau**3
    s_dot = 6 * tau * (1 - tau) / duration
    return s, s_dot


def interpolate_pose(T0: pin.SE3, T1: pin.SE3, t: float, duration: float):
    """Desired pose and velocity at time t since the start of the motion.

    Returns (T_d, v_d): T_d is a pin.SE3, v_d = [linear (3), angular (3)] in the world frame.
    Before the start T_d = T0, after the end T_d = T1, and v_d = 0 in both cases.
    """
    s, s_dot = cubic_time_scaling(t, duration)
    dp = T1.translation - T0.translation
    theta = pin.log3(T0.rotation.T @ T1.rotation)  # rotation T0 -> T1, in the frame of T0
    T_d = pin.SE3(T0.rotation @ pin.exp3(s * theta), T0.translation + s * dp)
    v_d = np.concatenate([s_dot * dp, s_dot * T0.rotation @ theta])
    return T_d, v_d

"""Whole-body controller (Exercise 2). You implement tasks() and solve(), the rest is given.

Kinematic and quasi-static: in every control step the controller computes the velocity v of the
base and the joints from a stack of tasks with strict priorities, solved with successive
null-space projections:

    1. both soles stay where they are (12 rows) and the CoM stays where it is in x, y (2 rows)
    2. pose of the moving hand, left or right (6 rows)
    3. joint angles back to q0 (24 rows: only the actuated joints, not the base)

With hand_dof=5 (added, for grasping), level 2 becomes the position of the hand and the
direction of its closing axis (hand z: the gripper joint turns about hand x, so the moving jaw
swings along z) = 5 rows. The turn of the hand about that axis keeps both jaws parallel to the
faces of a cube, so it gets its own level 2b (1 row) below the hand: the hand still holds its
orientation when it can, and gives that turn up first when it cannot.

The stack is solved for all 30 velocities: floating base and all 24 joints.

Joint limits (added): the solver itself respects them. A joint that would run into a limit is
saturated at its largest allowed velocity, taken out of the solve, and the stack is solved again
with the remaining joints (saturate and re-solve). The other joints then make up for it, so the
higher levels (soles, CoM) stay intact as long as the remaining joints can do it. Before this,
integrate() just clipped the joint at the limit after the solve, which broke whatever task the
joint was needed for, usually the soles.
"""
import numpy as np
import pinocchio as pin

from ainex_wholebody_control.model import AiNexModel
from ainex_wholebody_control.trajectory import interpolate_pose

HAND_FRAMES = {'left': 'l_hand_link', 'right': 'r_hand_link'}

SOLES = ['l_sole_link', 'r_sole_link']


def damped_pinv(A: np.ndarray, damping: float) -> np.ndarray:
    """A^T (A A^T + lambda I)^-1"""
    return A.T @ np.linalg.inv(A @ A.T + damping * np.eye(A.shape[0]))


def pose_error(T_d: pin.SE3, T: pin.SE3) -> np.ndarray:
    """Error from the pose T to the desired pose T_d, [position (3); rotation (3)], world axes.

    Position: p_d - p. Rotation: log3(R_d R^T), the rotation vector (axis * angle) that turns R
    into R_d, expressed in the world frame, so that it matches the angular velocity of a
    LOCAL_WORLD_ALIGNED Jacobian."""
    return np.concatenate([T_d.translation - T.translation,
                           pin.log3(T_d.rotation @ T.rotation.T)])


class WholeBodyController:

    def __init__(self, model: AiNexModel, q0: np.ndarray,
                 K_c: float = 20.0, K_com: float = 5.0, K_p: float = 5.0, K_r: float = 5.0,
                 K_q: float = 1.0, damping=(1e-8, 1e-4, 1e-4), v_max: float = 3.0,
                 K_lim: float = 10.0, hand_dof: int = 6, damping_twist: float = 1.0):
        """Store the gains and the references of the tasks.

        The references of level 1 (sole poses, CoM) and of the posture task are taken from q0.
        Until the first set_target(), the left hand holds its pose in q0.
        damping: lambda of the damped pseudo-inverse for levels 1, 2 and 3.
        v_max: largest joint velocity [rad/s].
        K_lim: joint limit gain [1/s]: a joint may move towards a limit at most with
               K_lim * (distance to the limit), so it slows down before the limit and never
               jumps past it in one step (needs K_lim * dt <= 1). 0 turns the limits off
               (the old behaviour: only clipped in integrate()).
        hand_dof: 6 = full hand pose in level 2 (T5). 5 = the turn about the closing axis (hand
               z) moves to its own level 2b below, see the module docstring.
        damping_twist: lambda of level 2b. Larger than for the other levels: the twist often
               has almost no DoF left below the soles and the hand, and a nearly singular level
               with a small lambda asks for huge joint velocities.
        """
        self.damping_twist = damping_twist
        if hand_dof not in (5, 6):
            raise ValueError(f'hand_dof must be 5 or 6, not {hand_dof}')
        self.hand_dof = hand_dof
        self.model = model
        self.K_c, self.K_com, self.K_p, self.K_r, self.K_q = K_c, K_com, K_p, K_r, K_q
        self.damping = damping
        self.v_max = v_max
        self.K_lim = K_lim
        self.saturated = []                 # joints saturated at a limit in the last update()

        self._set_side('left')

        # references from q0 (the model state is restored afterwards)
        q_saved = model.q.copy()
        model.update(q0)
        self.q0 = q0.copy()
        self.sole_ref = {s: model.frame_pose(s) for s in SOLES}
        self.com_ref = model.com()[:2]
        T_hand = model.frame_pose(self.hand)
        model.update(q_saved)

        # hand motion: at rest at the start pose until set_target()
        self.T0, self.T1 = T_hand, T_hand.copy()
        self.t_start, self.duration = 0.0, 1.0
        self.T_d = T_hand.copy()            # desired hand pose of the last tasks() call

    def set_target(self, T_target: pin.SE3, duration: float, t_now: float, side: str = 'left'):
        """Start a motion of one hand from its current pose to T_target (world frame).

        side: 'left' or 'right', the hand that moves.
        Use interpolate_pose() for the desired pose and velocity along the motion."""
        self._set_side(side)
        self.T0 = self.model.frame_pose(self.hand)
        self.T1 = T_target.copy()
        self.t_start, self.duration = t_now, duration

    def _set_side(self, side: str):
        """The moving hand."""
        if side not in HAND_FRAMES:
            raise ValueError(f"side must be 'left' or 'right', not {side!r}")
        self.side = side
        self.hand = HAND_FRAMES[side]

    def tasks(self, t: float) -> list:
        """The stack of tasks at time t, highest priority first (Table 1 of the sheet).

        Returns a list of levels (J, xd, damping): J is the Jacobian of the level (rows x nv),
        xd the desired task velocity (rows,). The Jacobian and the desired velocity of a task
        must be expressed in the same frame.

        Available: self.model (updated with the current q), the gains self.K_c, self.K_com,
        self.K_p, self.K_r, self.K_q, self.damping, the references self.sole_ref (start pose of
        each sole), self.com_ref (start CoM x, y), self.q0, the moving hand self.hand and its
        motion self.T0, self.T1, self.t_start, self.duration.
        """
        m = self.model
        nv = m.model.nv

        # level 1: both soles stay where they are (6 rows each) and the CoM stays in x, y (2 rows)
        J_rows, xd_rows = [], []
        for sole in SOLES:
            J_rows.append(m.frame_jacobian(sole))
            xd_rows.append(self.K_c * pose_error(self.sole_ref[sole], m.frame_pose(sole)))
        J_rows.append(m.com_jacobian()[:2])
        xd_rows.append(self.K_com * (self.com_ref - m.com()[:2]))
        J1, xd1 = np.vstack(J_rows), np.concatenate(xd_rows)            # (14 x nv), (14,)

        # level 2: the hand follows the trajectory, feedforward + P on the pose error
        self.T_d, v_d = interpolate_pose(self.T0, self.T1, t - self.t_start, self.duration)
        e = pose_error(self.T_d, m.frame_pose(self.hand))
        J2 = m.frame_jacobian(self.hand)                                 # (6 x nv)
        xd2 = v_d + np.concatenate([self.K_p * e[:3], self.K_r * e[3:]])  # (6,)
        hand_levels = [(J2, xd2, self.damping[1])]
        if self.hand_dof == 5:
            # closing axis: desired z_d, current z. Level 2: position + the 2 rotations
            # perpendicular to z_d (basis a, b), with the error that turns z onto z_d (swing).
            # Level 2b: the rotation about z_d, with the full orientation error.
            z_d = self.T_d.rotation[:, 2]
            z = m.frame_pose(self.hand).rotation[:, 2]
            a = np.cross(z_d, [1.0, 0.0, 0.0] if abs(z_d[0]) < 0.9 else [0.0, 1.0, 0.0])
            a /= np.linalg.norm(a)
            S = np.vstack([a, np.cross(z_d, a)])                         # (2 x 3)
            c = np.cross(z, z_d)
            swing = c / max(np.linalg.norm(c), 1e-12) * np.arctan2(np.linalg.norm(c), z @ z_d)
            J_rot, w_d = J2[3:], v_d[3:]
            hand_levels = [
                (np.vstack([J2[:3], S @ J_rot]),
                 np.concatenate([xd2[:3], S @ (w_d + self.K_r * swing)]), self.damping[1]),
                (z_d[None, :] @ J_rot, np.array([z_d @ xd2[3:]]), self.damping_twist)]

        # level 3: the actuated joints back to q0, J3 = [0 I]; the base is not part of this task
        J3 = np.hstack([np.zeros((nv - 6, 6)), np.eye(nv - 6)])         # (24 x nv)
        xd3 = self.K_q * (self.q0[7:] - m.q[7:])                         # (24,)

        return [(J1, xd1, self.damping[0]), *hand_levels, (J3, xd3, self.damping[2])]

    def solve(self, levels: list, fixed: np.ndarray = None) -> np.ndarray:
        """Successive null-space projection over the levels of tasks().

        fixed: (nv,) array, NaN for a free velocity, otherwise the velocity that this entry is
        fixed to (a saturated joint). The fixed velocities are moved to the right-hand side,
        x_d - J_fixed v_fixed, and the stack is solved for the free ones only.

        Returns the velocity command v (nv,).
        """
        nv = self.model.model.nv
        if fixed is None:
            fixed = np.full(nv, np.nan)
        free = np.isnan(fixed)
        v_fixed = np.where(free, 0.0, fixed)
        n = int(free.sum())
        v = np.zeros(n)
        N = np.eye(n)
        for J_all, xd_all, damping in levels:
            J = J_all[:, free]
            xd = xd_all - J_all @ v_fixed
            # this level's Jacobian, restricted to the motions that leave the levels above unchanged
            JN = J @ N
            # add only what is missing: v of the levels above already moves this task by J v
            v = v + damped_pinv(JN, damping) @ (xd - J @ v)
            # shrink the null space by the directions this level now uses (exact pinv, not
            # damped, so that N stays a true projector and lower levels cannot disturb this one)
            N = N - np.linalg.pinv(JN) @ JN
        out = v_fixed.copy()
        out[free] = v
        return out

    def velocity_bounds(self) -> tuple:
        """Allowed velocities (lo, hi) of the actuated joints (nv - 6,) for the current q:
        towards a limit at most K_lim * (distance to it), and never faster than v_max."""
        m = self.model.model
        q = self.model.q[7:]
        lo = self.K_lim * np.minimum(m.lowerPositionLimit[7:] - q, 0.0)
        hi = self.K_lim * np.maximum(m.upperPositionLimit[7:] - q, 0.0)
        return np.maximum(lo, -self.v_max), np.minimum(hi, self.v_max)

    def solve_with_limits(self, levels: list) -> np.ndarray:
        """solve(), then saturate and re-solve: while a joint velocity is outside its bounds,
        fix the joint that is furthest out at its bound and solve again for the rest."""
        nv = self.model.model.nv
        fixed = np.full(nv, np.nan)
        v = self.solve(levels, fixed)
        if self.K_lim <= 0:
            self.saturated = []
            return v
        lo, hi = self.velocity_bounds()
        for _ in range(nv - 6):
            vj = v[6:]
            over = np.maximum(vj - hi, 0.0) + np.maximum(lo - vj, 0.0)
            over[~np.isnan(fixed[6:])] = 0.0                # already fixed
            j = int(np.argmax(over))
            if over[j] < 1e-9:
                break
            fixed[6 + j] = np.clip(vj[j], lo[j], hi[j])
            v = self.solve(levels, fixed)
        self.saturated = [self.model.joint_names[j] for j in np.flatnonzero(~np.isnan(fixed[6:]))]
        return v

    def update(self, t: float) -> np.ndarray:
        """Velocity command v (nv,) for the current model state, after the velocity limit.
        The model must be updated with the current q before this call."""
        v = self.solve_with_limits(self.tasks(t))
        # scaling down keeps the joints within their bounds: the bounds always contain 0
        peak = np.max(np.abs(v[6:]))
        if peak > self.v_max:               # scale all, so that the task directions are kept
            v *= self.v_max / peak
        return v


def integrate(model: AiNexModel, q: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
    """Next configuration: pin.integrate(), then the joint angles q[7:] clipped to the joint
    limits of the model. The solver does not know the limits."""
    m = model.model
    q = pin.integrate(m, q, v * dt)
    q[7:] = np.clip(q[7:], m.lowerPositionLimit[7:], m.upperPositionLimit[7:])
    return q


def joints_at_limit(model: AiNexModel, q: np.ndarray, tol: float = 1e-6) -> list:
    """Names of the joints that are at a limit in q."""
    m = model.model
    lo, hi = m.lowerPositionLimit[7:], m.upperPositionLimit[7:]
    return [name for name, x, a, b in zip(model.joint_names, q[7:], lo, hi)
            if x <= a + tol or x >= b - tol]

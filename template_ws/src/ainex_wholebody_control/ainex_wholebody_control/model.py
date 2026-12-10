"""Floating-base model of the AiNex (Exercise 1).

base_link is attached to the world with a free-flyer joint:
    q = [base position (3), base quaternion x, y, z, w (4), joint angles (24)]       nq = 31
    v = [base linear (3), base angular (3), joint velocities (24)]                 nv = 30
The base velocities are expressed in the base frame. Update q with pin.integrate().

The world frame lies between the soles of the start posture: on the floor, midway between the two
sole frames, with the axes of the sole frames (x forward, y to the left, z up).
"""
import os
import numpy as np
import pinocchio as pin
from ament_index_python.packages import get_package_share_directory

# Frames to add to the model: name -> (parent frame, offset in the parent frame [m]).
# All offsets have no rotation. The hand frames hang on the elbow yaw link, not on the gripper,
# so that opening or closing the gripper does not move them. They lie between the gripper jaws
# (where they are with the gripper joint at 0).
EXTRA_FRAMES = {
    'l_hand_link': ('l_el_yaw_link', [-0.0001, 0.1142, -0.0191]),
    'r_hand_link': ('r_el_yaw_link', [-0.0001, -0.1142, -0.0191]),
    'l_sole_link': ('l_ank_roll_link', [0.0, 0.0, -0.0231]),
    'r_sole_link': ('r_ank_roll_link', [0.0, 0.0, -0.0231]),
}


class AiNexModel:

    def __init__(self, urdf_path: str):
        """Load the URDF with a free-flyer joint and add the frames of EXTRA_FRAMES.

        Store the Pinocchio model in self.model and its data in self.data; the given helpers
        at the end of the class use self.model.
        The joint limits come with the URDF (model.lowerPositionLimit, model.upperPositionLimit).
        """
        urdf_path = os.path.join(get_package_share_directory('ainex_description'),
                         'urdf', 'ainex.urdf')
        self.model = pin.buildModelFromUrdf( urdf_path, pin.JointModelFreeFlyer())

        for name, (parent_link, xyz) in EXTRA_FRAMES.items():
            parent_id = self.model.getFrameId(parent_link, pin.FrameType.BODY)
            assert parent_id < self.model.nframes, f"frame '{parent_link}' not found"
            parent = self.model.frames[parent_id]

            # offset is a pure translation in the parent link's frame
            offset = pin.SE3(np.eye(3), np.array(xyz))

            # Frame placements are relative to the parent *joint*, so compose
            placement = parent.placement * offset

            self.model.addFrame(pin.Frame(
                name,
                parent.parentJoint,   # Pinocchio 2.x: parent.parent
                parent_id,
                placement,
                pin.FrameType.OP_FRAME,
            ))

        # create the data after adding the frames, so that it has room for them
        self.data = self.model.createData()

        self.q = pin.neutral(self.model)
        self.update(self.q)

    def update(self, q: np.ndarray):
        """: Store q in self.q and compute the frame placements, the frame Jacobians, the CoM
        and the CoM Jacobian for it. This function updates the forward kinematics for the new q.
        Call it after every change of q."""

        # own copy: in-place changes of the caller's array must not desync self.q from self.data
        self.q = q.copy()
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        pin.jacobianCenterOfMass(self.model, self.data, self.q)

    def frame_pose(self, name: str) -> pin.SE3:
        """: Pose of a frame in the world frame."""
        fid = self.model.getFrameId(name)
        assert fid < self.model.nframes, f"frame '{name}' not found"
        return self.data.oMf[fid].copy()

    def frame_jacobian(self, name: str) -> np.ndarray:
        """: Jacobian (6 x nv) of a frame, [linear; angular], in pin.LOCAL_WORLD_ALIGNED: the
        velocity of the frame origin and the angular velocity, both in the world frame."""
        return pin.getFrameJacobian(self.model, self.data, self.model.getFrameId(name),
                                pin.LOCAL_WORLD_ALIGNED)

    def com(self) -> np.ndarray:
        """ Position of the CoM in the world frame (3,)."""
        return self.data.com[0].copy()

    def com_jacobian(self) -> np.ndarray:
        """: Jacobian (3 x nv) of the CoM in the world frame."""
        return self.data.Jcom.copy()
    
    def init_configuration(self, joint_angles: dict) -> np.ndarray:
        """Initial configuration q0. Also sets the model to it (self.q = q0, updated), so the
        getters give the initial state.

        joint_angles: {joint name: angle in rad}, joints that are not given are 0.
        The base pose is chosen so that the world frame lies midway between the two sole frames.
        """
        # : neutral gives a valid q (base at the origin, unit quaternion, all joints 0).
        #       Write the given joint angles into it by name (use self.q_index).
        q = pin.neutral(self.model)
        for name, angle in joint_angles.items():
            q[self.q_index(name)] = angle

        # : update the model with q and get the poses of both sole frames.
        #       The base is at the origin, so these are the sole poses relative to the base.
        self.update(q)
        T_l_sole = self.frame_pose('l_sole_link')
        T_r_sole = self.frame_pose('r_sole_link')

        # : pose of the world frame relative to the base: the rotation of the soles
        #       (both are flat, so they have the same rotation) and the midpoint of their positions
        T_w = pin.SE3(T_l_sole.rotation,
            0.5 * (T_l_sole.translation + T_r_sole.translation))

        # : the base pose in the world is T_w^-1. Write it into q[:7] (pin.SE3ToXYZQUAT)
        q[:7] = pin.SE3ToXYZQUAT(T_w.inverse())
        # update the model with the final q
        self.update(q)
        return q.copy()


    # ------------------------------------------------------------ given helpers
    @property
    def joint_names(self) -> list:
        """The 24 joint names in the order of q[7:]."""
        # names[0] is 'universe', names[1] the free-flyer 'root_joint'
        return list(self.model.names[2:])

    def q_index(self, joint_name: str) -> int:
        """Index of a joint in q."""
        return self.model.joints[self._joint_id(joint_name)].idx_q

    def v_index(self, joint_name: str) -> int:
        """Index of a joint in v."""
        return self.model.joints[self._joint_id(joint_name)].idx_v

    def base_pose(self) -> pin.SE3:
        """Pose of base_link in the world frame."""
        return pin.XYZQUATToSE3(self.q[:7])

    def joint_positions(self) -> dict:
        """{joint name: angle} of all 24 joints (for the self-collision checker)."""
        return dict(zip(self.joint_names, self.q[7:].tolist()))

    def _joint_id(self, joint_name: str) -> int:
        if joint_name not in self.joint_names:
            raise ValueError(f'Unknown joint {joint_name!r}')
        return self.model.getJointId(joint_name)

    def _frame_id(self, name: str) -> int:
        if not self.model.existFrame(name):
            raise ValueError(f'Unknown frame {name!r}')
        return self.model.getFrameId(name)

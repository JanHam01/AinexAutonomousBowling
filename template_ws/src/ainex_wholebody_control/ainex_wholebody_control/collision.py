"""Self-collision checker for the AiNex (given, do not change).

Uses the collision meshes of the URDF (coal through Pinocchio). Detection only: it tells whether
links touch in a configuration, it does not change a motion.

Not checked:
  - links connected by a joint (they always touch at the joint),
  - the pairs in config/excluded_pairs.yaml (in contact or almost in contact in the seated
    posture, where the real robot sits without problems).

Example:
    checker = SelfCollisionChecker()
    pairs = checker.colliding_pairs({'l_hip_yaw': 0.0, ..., 'head_tilt': 0.0})   # all 24 joints
    if pairs:
        print('collision:', pairs)
"""
import os

import pinocchio as pin
import yaml


class SelfCollisionChecker:

    def __init__(self, urdf_path: str = None, excluded_pairs_path: str = None):
        """Load the robot and the excluded pairs.

        Both paths are optional. By default the URDF of ainex_description and
        config/excluded_pairs.yaml of this package are used.
        """
        if urdf_path is None or excluded_pairs_path is None:
            from ament_index_python.packages import get_package_share_directory
            if urdf_path is None:
                urdf_path = os.path.join(get_package_share_directory('ainex_description'),
                                         'urdf', 'ainex.urdf')
            if excluded_pairs_path is None:
                excluded_pairs_path = os.path.join(
                    get_package_share_directory('ainex_wholebody_control'),
                    'config', 'excluded_pairs.yaml')

        # Fixed-base model: self-collision does not depend on the base pose
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        # The meshes are referenced as package://ainex_description/meshes/...
        package_dirs = [os.path.dirname(os.path.dirname(os.path.dirname(urdf_path)))]
        self.geom = pin.buildGeomFromUrdf(self.model, urdf_path, pin.GeometryType.COLLISION,
                                          package_dirs=package_dirs)
        self.geom.addAllCollisionPairs()

        with open(excluded_pairs_path, 'r') as f:
            config = yaml.safe_load(f)
        self.margin = float(config.get('margin', 0.0))
        excluded = {frozenset(entry['links']) for entry in config.get('excluded_pairs', [])}

        # Copy the indices first: the elements of geom.collisionPairs change while pairs are removed
        for first, second in [(p.first, p.second) for p in self.geom.collisionPairs]:
            pair = pin.CollisionPair(first, second)
            a, b = self._parent_joint(first), self._parent_joint(second)
            adjacent = a == b or self.model.parents[a] == b or self.model.parents[b] == a
            if adjacent or frozenset(self._pair_names(pair)) in excluded:
                self.geom.removeCollisionPair(pair)

        self.geom_data = pin.GeometryData(self.geom)
        for request in self.geom_data.collisionRequests:
            request.security_margin = self.margin

        self.joint_names = list(self.model.names[1:])

    def colliding_pairs(self, joint_positions: dict) -> list:
        """Link pairs that collide in the given configuration.

        joint_positions: {joint name: angle in rad} for all 24 joints of the URDF.
        Returns a list of (link_a, link_b), empty if there is no collision.
        """
        missing = set(self.joint_names) - set(joint_positions)
        unknown = set(joint_positions) - set(self.joint_names)
        if missing or unknown:
            raise ValueError(f'colliding_pairs needs all joints of the URDF. '
                             f'Missing: {sorted(missing)}, unknown: {sorted(unknown)}')
        q = pin.neutral(self.model)
        for name, value in joint_positions.items():
            q[self.model.joints[self.model.getJointId(name)].idx_q] = value

        pin.computeCollisions(self.model, self.data, self.geom, self.geom_data, q, False)
        return [self._pair_names(pair) for k, pair in enumerate(self.geom.collisionPairs)
                if self.geom_data.collisionResults[k].isCollision()]

    def _parent_joint(self, geometry_id: int) -> int:
        return self.geom.geometryObjects[geometry_id].parentJoint

    def _pair_names(self, pair) -> tuple:
        frames = self.model.frames
        return tuple(frames[self.geom.geometryObjects[i].parentFrame].name
                     for i in (pair.first, pair.second))

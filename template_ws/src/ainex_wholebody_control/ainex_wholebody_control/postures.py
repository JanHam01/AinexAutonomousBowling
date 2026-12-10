"""Start postures of the whole-body controller: `walk_ready` or any posture of postures.yaml.

walk_ready is the pose the walking node leaves the robot in when it stops (T6 Ex3): the gait's
standing pose for walking_param.yaml (body lowered by init_z_offset, or by body_height if given),
the arm offset on the shoulder pitches and init_posture for the rest of the arms.
"""
import os

import yaml

from ainex_wholebody_control.common import load_posture

# walking_node default arm_offset, added to the gait's shoulder pitches
ARM_OFFSET = {'r_sho_pitch': -0.649, 'l_sho_pitch': 0.649}


def walk_ready_posture(body_height: float = None) -> dict:
    """Joint angles the walking node commands on activate_walking (and holds when it stops)."""
    from ament_index_python.packages import get_package_share_directory
    from ainex_walking.walking_engine import DEFAULT_PARAM, WalkingEngine
    path = os.path.join(get_package_share_directory('ainex_walking'), 'config',
                        'walking_param.yaml')
    with open(path) as f:
        p = yaml.safe_load(f)
    param = {k: v for k, v in p.items() if k in DEFAULT_PARAM}
    if body_height is not None:
        param['init_z_offset'] = body_height
    posture = WalkingEngine(param).standing_pose()
    for joint, offset in ARM_OFFSET.items():
        posture[joint] += offset
    posture.update(p.get('init_posture', {}))
    return posture


def get_posture(name: str, body_height: float = None) -> dict:
    """'walk_ready' (body_height: init_z_offset [m], None = from the yaml) or a posture name of
    ainex_motion/config/postures.yaml."""
    return walk_ready_posture(body_height) if name == 'walk_ready' else load_posture(name)

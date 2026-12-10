"""Reach map: which cube positions can the grasp plan of grasp_node reach, and what stops the rest?

No ROS graph, no RViz, no robot: for every cube position on a grid it runs the same plan as
grasp_node (pregrasp -> open -> approach -> close -> lift, same geometry, gains and time step)
through the WholeBodyController and the self-collision checker, from a chosen start posture.

    ros2 run ainex_wholebody_control reach_map                          # walk-ready, left hand
    ros2 run ainex_wholebody_control reach_map --posture seated
    ros2 run ainex_wholebody_control reach_map --side right --x 0.08,0.22,8 --z 0.10,0.20,3
    ros2 run ainex_wholebody_control reach_map --body-height 0.05       # walking crouched lower
    ros2 run ainex_wholebody_control reach_map --k-lim 0                # old solver: limits clipped
    ros2 run ainex_wholebody_control reach_map --hand-dof 6             # full 6D hand pose (T5)

Start postures:
    walk_ready  the pose the walking node leaves the robot in when it stops (T6 Ex3): the gait's
                standing pose for walking_param.yaml (init_z_offset = --body-height), the arm
                offset on the shoulder pitches and init_posture for the rest of the arms.
    <name>      any posture of ainex_motion/config/postures.yaml, e.g. seated.
    The head is at the search spot of the grasping hand, the grippers at rest, as in grasp_node.

Each cube position gets one status (the first that applies):
    collision   the self-collision checker fired (grasp_node stops there)
    drift       a sole moved more than SOLE_TOL or the CoM more than COM_TOL in the model: the
                real robot cannot follow (its feet stay on the floor), so model and robot split
    miss        the hand is more than HAND_TOL from the grasp pose at the end of `approach`, or
                its closing axis is tilted more than TILT_TOL (the twist about the closing axis
                is reported, not judged: it is free with --hand-dof 5, the default)
    ok          none of the above
Joints that reached a limit during the run are listed too: clipping at a limit is what usually
makes the soles drift, because the solver does not know the limits.

Output: a table on the terminal, and in --out (default ./reach_map): <name>.csv and <name>.png,
one panel per cube height, x forward and y sideways in the world frame (between the soles).
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
import pinocchio as pin

from ainex_wholebody_control.collision import SelfCollisionChecker
from ainex_wholebody_control.common import urdf_path
from ainex_wholebody_control.controller import (HAND_FRAMES, SOLES, WholeBodyController,
                                                integrate, joints_at_limit, pose_error)
from ainex_wholebody_control.grasp_node import (DT, GRASP_OFFSETS, GRIPPER_DEFAULTS, LIFT,
                                                MAX_REACH, PREGRASP_BACK, SEARCH_SPOTS,
                                                T_APPROACH, T_CLOSE, T_LIFT, T_OPEN,
                                                T_PREGRASP, cubic, parse_offset)
from ainex_wholebody_control.model import AiNexModel
from ainex_wholebody_control.postures import get_posture

SOLE_TOL = 0.002        # [m] largest sole drift that still counts as "the feet stay"
COM_TOL = 0.005         # [m] largest CoM xy drift
HAND_TOL = 0.005        # [m] largest hand position error at the end of `approach`
TILT_TOL = 5.0          # [deg] largest tilt of the closing axis at the end of `approach`

# order = severity, worst first; colors = status palette (good/warning/serious/critical)
STATUS = {'collision': ('#dc3c3d', 'X'), 'drift': ('#f18a59', 's'),
          'miss': ('#fbb315', '^'), 'ok': ('#0aac23', 'o')}

_worker = {}            # per-process model and checker (built once, they are slow to load)


# ---------------------------------------------------------------- start posture
def start_posture(name: str, side: str, body_height: float = None) -> dict:
    posture = get_posture(name, body_height)
    posture['l_gripper'] = GRIPPER_DEFAULTS['l_gripper_rest']
    posture['r_gripper'] = GRIPPER_DEFAULTS['r_gripper_rest']
    posture['head_pan'], posture['head_tilt'] = SEARCH_SPOTS[side]
    return posture


# ---------------------------------------------------------------- one grasp
def _init_worker(posture: dict, k_lim: float, grasp_offset: np.ndarray, hand_dof: int,
                 damping_twist: float = 1.0):
    _worker['damping_twist'] = damping_twist
    _worker['hand_dof'] = hand_dof
    _worker['k_lim'] = k_lim
    _worker['grasp_offset'] = grasp_offset
    _worker['model'] = AiNexModel(urdf_path())
    _worker['checker'] = SelfCollisionChecker()
    _worker['q0'] = _worker['model'].init_configuration(posture)


def simulate(args) -> dict:
    """Run the grasp plan of grasp_node for one cube center (world frame) and one hand."""
    cube, side = args
    model, checker, q = _worker['model'], _worker['checker'], _worker['q0'].copy()
    model.update(q)
    ctl = WholeBodyController(model, q, K_lim=_worker['k_lim'],
                              hand_dof=_worker['hand_dof'],
                              damping_twist=_worker['damping_twist'])
    hand = HAND_FRAMES[side]
    gripper = side[0] + '_gripper'
    gi = model.q_index(gripper)

    # targets as in GraspNode.make_plan (MAX_YAW = 0: the hand keeps its start orientation)
    T_start = model.frame_pose(hand)
    R = T_start.rotation
    p_grasp = cube + _worker['grasp_offset']   # of the hand that grasps (--side)
    approach = np.array([1.0, 0.0, 0.0])
    T_grasp = pin.SE3(R, p_grasp)
    plan = [('pregrasp', pin.SE3(R, p_grasp - PREGRASP_BACK * approach), T_PREGRASP),
            ('open', GRIPPER_DEFAULTS[gripper + '_open'], T_OPEN),
            ('approach', T_grasp, T_APPROACH),
            ('close', GRIPPER_DEFAULTS[gripper + '_closed'], T_CLOSE),
            ('lift', pin.SE3(R, p_grasp + np.array([0.0, 0.0, LIFT])), T_LIFT)]

    res = {'x': cube[0], 'y': cube[1], 'z': cube[2], 'side': side,
           'dist': float(np.linalg.norm(p_grasp - T_start.translation)),
           'collision': '', 'phase': '', 'hand_err': np.nan, 'tilt': np.nan, 'twist': np.nan, 'sole': 0.0, 'com': 0.0,
           'limits': set()}
    t = 0.0
    for name, arg, duration in plan:
        res['phase'] = name
        grip_from = float(q[gi])
        if name not in ('open', 'close'):
            model.update(q)
            ctl.set_target(arg, duration, t, side)
        t_phase = t
        for _ in range(int(round(duration / DT))):
            model.update(q)
            v = ctl.update(t)
            q_new = integrate(model, q, v, DT)
            if name in ('open', 'close'):
                q_new[gi] = grip_from + cubic(t + DT - t_phase, duration) * (arg - grip_from)
                ctl.q0[gi] = q_new[gi]
            model.update(q_new)
            pairs = checker.colliding_pairs(model.joint_positions())
            if pairs:
                res['collision'] = '/'.join(pairs[0])
                return _finish(res)
            q = q_new
            t += DT
            res['sole'] = max(res['sole'], max(np.linalg.norm(
                pose_error(ctl.sole_ref[s], model.frame_pose(s))[:3]) for s in SOLES))
            res['com'] = max(res['com'], float(np.linalg.norm(ctl.com_ref - model.com()[:2])))
            res['limits'] |= set(joints_at_limit(model, q))
        if name == 'approach':
            T_hand = model.frame_pose(hand)
            res['hand_err'] = float(np.linalg.norm(pose_error(T_grasp, T_hand)[:3]))
            # tilt: angle between the closing axes (hand z), must be small for the jaws to sit
            # flat on the cube; twist: turn about the closing axis (free with --hand-dof 5)
            z, z_d = T_hand.rotation[:, 2], T_grasp.rotation[:, 2]
            res['tilt'] = float(np.degrees(np.arccos(np.clip(z @ z_d, -1.0, 1.0))))
            res['twist'] = float(np.degrees(z_d @ pin.log3(T_grasp.rotation @ T_hand.rotation.T)))
    res['phase'] = 'done'
    return _finish(res)


def _finish(res: dict) -> dict:
    res['limits'] = ' '.join(sorted(res['limits'] - {'l_gripper', 'r_gripper'}))
    if res['collision']:
        res['status'] = 'collision'
    elif res['sole'] > SOLE_TOL or res['com'] > COM_TOL:
        res['status'] = 'drift'
    elif not (res['hand_err'] <= HAND_TOL and res['tilt'] <= TILT_TOL):
        res['status'] = 'miss'
    else:
        res['status'] = 'ok'
    return res


# ---------------------------------------------------------------- output
def print_table(results: list):
    print(f"{'x':>6} {'y':>6} {'z':>6} | {'status':9} {'phase':9} {'hand':>7} {'sole':>7} "
          f"{'CoM':>6} {'reach':>6} {'twist':>6} | collision / joints at a limit")
    for r in results:
        far = '*' if r['dist'] > MAX_REACH else ' '
        print(f"{r['x']:6.3f} {r['y']:6.3f} {r['z']:6.3f} | {r['status']:9} {r['phase']:9} "
              f"{1000 * r['hand_err']:6.1f}m {1000 * r['sole']:6.1f}m {1000 * r['com']:5.1f}m "
              f"{100 * r['dist']:5.1f}{far} {r['twist']:5.0f}d | {r['collision'] or r['limits']}")
    counts = {s: sum(r['status'] == s for r in results) for s in STATUS}
    print('summary: ' + ', '.join(f'{n} {s}' for s, n in counts.items()) +
          f'  (hand/sole/CoM in mm, reach in cm, * = beyond MAX_REACH = '
          f'{100 * MAX_REACH:.0f} cm, grasp_node refuses it)')


def save_csv(results: list, path: str):
    keys = ['x', 'y', 'z', 'side', 'status', 'phase', 'hand_err', 'tilt', 'twist', 'sole', 'com', 'dist',
            'collision', 'limits']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(results)


def save_plot(results: list, path: str, title: str, hand_start: np.ndarray):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    zs = sorted({r['z'] for r in results})
    fig, axes = plt.subplots(1, len(zs), figsize=(4.2 * len(zs), 4.6), sharex=True, sharey=True,
                             squeeze=False)
    for ax, z in zip(axes[0], zs):
        for r in (r for r in results if r['z'] == z):
            color, marker = STATUS[r['status']]
            ax.scatter(r['y'] * 100, r['x'] * 100, s=150, c=color, marker=marker,
                       edgecolors='white', linewidths=1.5, zorder=3)
            ax.annotate(f"{1000 * r['sole']:.0f}", (r['y'] * 100, r['x'] * 100),
                        xytext=(0, -14), textcoords='offset points', ha='center',
                        fontsize=7, color='#5c5c5c')
        ax.scatter(hand_start[1] * 100, hand_start[0] * 100, s=60, marker='+', c='#0b0b0b',
                   zorder=4)
        ax.set_title(f'cube center z = {100 * z:.1f} cm', fontsize=10)
        ax.set_xlabel('y [cm]  (left +)')
        ax.invert_xaxis()                   # seen from above, robot looking up the page
        ax.grid(color='#e7e7e7', linewidth=0.8, zorder=0)
        for s in ax.spines.values():
            s.set_color('#c2c2c2')
    axes[0][0].set_ylabel('x [cm]  (forward)')
    handles = [Line2D([], [], color='w', marker=m, markerfacecolor=c, markersize=10, label=s)
               for s, (c, m) in STATUS.items()]
    handles.append(Line2D([], [], color='#0b0b0b', marker='+', linestyle='', markersize=8,
                          label='hand at start'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title + '   (numbers: largest sole drift [mm])', y=0.92, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def grid(text: str) -> np.ndarray:
    """'start,stop,n' -> linspace, or one value."""
    v = [float(x) for x in text.split(',')]
    return np.array(v) if len(v) == 1 else np.linspace(v[0], v[1], int(v[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--posture', default='walk_ready',
                    help="walk_ready or a posture of postures.yaml (e.g. seated)")
    ap.add_argument('--body-height', type=float, default=None,
                    help='walk_ready: init_z_offset [m] (body lowered), default from the yaml')
    ap.add_argument('--side', default='left', choices=('left', 'right'))
    ap.add_argument('--x', default=None, help="cube x: 'start,stop,n' [m] (default: around "
                                              "the hand)")
    ap.add_argument('--y', default=None, help="cube y: 'start,stop,n' [m], left hand y > 0")
    ap.add_argument('--z', default=None, help="cube z: 'start,stop,n' [m]")
    ap.add_argument('--k-lim', type=float, default=10.0,
                    help='joint limit gain K_lim of the controller [1/s], 0: limits only clipped '
                         '(the old behaviour)')
    ap.add_argument('--grasp-offset', default=None,
                    help="'dx,dy,dz' [m] hand frame - cube center at the grasp (default: "
                         "GRASP_OFFSETS of grasp_node for --side)")
    ap.add_argument('--hand-dof', type=int, default=5, choices=(5, 6),
                    help='6: full hand pose; 5: the turn about the closing axis is free (lower level)')
    ap.add_argument('--damping-twist', type=float, default=1.0,
                    help='--hand-dof 5: damping of the twist level 2b')
    ap.add_argument('--out', default='reach_map', help='output folder')
    ap.add_argument('--name', default=None, help='file name (default from the posture)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()

    posture = start_posture(a.posture, a.side, a.body_height)
    offset = parse_offset(a.grasp_offset or '', GRASP_OFFSETS[a.side])
    model = AiNexModel(urdf_path())
    model.update(model.init_configuration(posture))
    h = model.frame_pose(HAND_FRAMES[a.side]).translation
    sign = 1.0 if a.side == 'left' else -1.0
    # default grid: the hand start +- a few cm, cube in front of it
    xs = grid(a.x) if a.x else np.round(np.linspace(h[0] + 0.02, h[0] + 0.14, 7), 3)
    ys = grid(a.y) if a.y else np.round(sign * np.linspace(abs(h[1]) - 0.05,
                                                          abs(h[1]) + 0.05, 6), 3)
    zs = grid(a.z) if a.z else np.round(np.linspace(h[2] - 0.08, h[2] + 0.04, 4), 3)
    print(f"posture {a.posture}" + (f" (body height {a.body_height} m)"
                                    if a.body_height is not None else '') +
          f", {a.side} hand starts at {np.round(h, 3)} m, CoM {np.round(model.com(), 3)} m")
    jobs = [(np.array([x, y, z]), a.side) for z in zs for x in xs for y in ys]
    print(f'{len(jobs)} cube positions on {a.jobs} processes ...', flush=True)

    with Pool(a.jobs, initializer=_init_worker, initargs=(posture, a.k_lim, offset, a.hand_dof, a.damping_twist)) as pool:
        results = pool.map(simulate, jobs)

    print_table(results)
    os.makedirs(a.out, exist_ok=True)
    name = a.name or f'{a.posture}_{a.side}' + (f'_h{a.body_height}' if a.body_height else '') + \
        ('_nolim' if a.k_lim <= 0 else '') + ('_5dof' if a.hand_dof == 5 else '')
    save_csv(results, os.path.join(a.out, name + '.csv'))
    save_plot(results, os.path.join(a.out, name + '.png'),
              f'{a.posture}, {a.side} hand, ' +
              ('joint limits clipped only' if a.k_lim <= 0 else f'joint limits in the solver (K_lim {a.k_lim:g})') +
              f', {a.hand_dof}D hand', h)
    print(f'saved {os.path.join(a.out, name)}.csv and .png')


if __name__ == '__main__':
    main()

"""Rack layout, rack pose fitting and per-position matching (no ROS).

Rack frame: origin at the head pin (id 1), +x pointing away from the bowler
down the lane, +y to the bowler's left. Pins in a row are numbered left to
right as seen by the bowler (standard ten-pin numbering: 1 / 2 3 / 4 5 6 /
7 8 9 10).
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

STANDING, DOWN, UNKNOWN = 0, 1, 2


@dataclass
class RackLayout:
    ids: List[int]
    xy: np.ndarray          # Nx2 in rack frame [m]
    spacing: float          # nominal pin-to-pin distance [m]


def triangle_layout(rows: int, spacing: float) -> RackLayout:
    ids, pts = [], []
    pid = 1
    row_dx = spacing * np.sqrt(3.0) / 2.0
    for r in range(rows):
        for k in range(r + 1):
            ids.append(pid)
            pts.append((r * row_dx, (r / 2.0 - k) * spacing))
            pid += 1
    return RackLayout(ids, np.array(pts, dtype=np.float64), spacing)


def load_layout(path: str) -> RackLayout:
    """YAML either `{type: triangle, rows: 4, spacing: 0.06}` or
    `{type: custom, spacing: 0.06, pins: [{id: 1, x: 0, y: 0}, ...]}`."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg.get('type', 'triangle') == 'triangle':
        return triangle_layout(int(cfg['rows']), float(cfg['spacing']))
    pins = cfg['pins']
    return RackLayout([int(p['id']) for p in pins],
                      np.array([[float(p['x']), float(p['y'])] for p in pins]),
                      float(cfg['spacing']))


def transform(xy: np.ndarray, pose: Tuple[float, float, float]) -> np.ndarray:
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return xy @ R.T + np.array([x, y])


def _rigid_2d(src: np.ndarray, dst: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares rotation+translation mapping src -> dst (Kabsch in 2D)."""
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    H = (src - sc).T @ (dst - dc)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    c, s = np.cos(yaw), np.sin(yaw)
    t = dc - np.array([[c, -s], [s, c]]) @ sc
    return float(t[0]), float(t[1]), float(yaw)


def fit_rack(observed: np.ndarray, layout: RackLayout, iters: int = 20,
             yaw_prior: Optional[float] = None
             ) -> Tuple[Optional[Tuple[float, float, float]], float]:
    """Fit the layout to observed standing-pin floor positions (target frame,
    robot at the origin). Works with a subset of pins as long as at least
    3 are observed. The initial heading is "rack points away from the robot"
    (or `yaw_prior`), which resolves the triangle's 3-fold symmetry.

    Returns (pose, rms) with pose = (x, y, yaw) of the rack origin."""
    obs = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    if len(obs) < min(3, len(layout.ids)):
        return None, float('inf')
    centroid = obs.mean(axis=0)
    yaw0 = np.arctan2(centroid[1], centroid[0]) if yaw_prior is None else yaw_prior

    best = (None, float('inf'))
    for dyaw in np.radians([-20, -10, 0, 10, 20]):
        yaw = yaw0 + dyaw
        lay_c = layout.xy.mean(axis=0)
        c, s = np.cos(yaw), np.sin(yaw)
        t = centroid - np.array([[c, -s], [s, c]]) @ lay_c
        pose = (t[0], t[1], yaw)
        for _ in range(iters):
            world = transform(layout.xy, pose)
            cost = np.linalg.norm(obs[:, None, :] - world[None, :, :], axis=2)
            r, cidx = linear_sum_assignment(cost)
            new_pose = _rigid_2d(layout.xy[cidx], obs[r])
            if np.allclose(new_pose, pose, atol=1e-6):
                break
            pose = new_pose
        world = transform(layout.xy, pose)
        cost = np.linalg.norm(obs[:, None, :] - world[None, :, :], axis=2)
        r, cidx = linear_sum_assignment(cost)
        rms = float(np.sqrt(np.mean(cost[r, cidx] ** 2)))
        if rms < best[1]:
            best = (pose, rms)
    return best


def match_standing(world_xy: np.ndarray, standing_obs: np.ndarray,
                   gate: float) -> Dict[int, int]:
    """Assign standing detections to layout positions (indices). Returns
    {layout_index: obs_index} for pairs closer than `gate`."""
    obs = np.asarray(standing_obs, dtype=np.float64).reshape(-1, 2)
    if len(obs) == 0:
        return {}
    cost = np.linalg.norm(world_xy[:, None, :] - obs[None, :, :], axis=2)
    r, c = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(r, c) if cost[i, j] <= gate}


class StateFilter:
    """Majority vote over the last `window` frames per position, so a wobbling
    pin is not reported as fallen (or standing) after a single frame."""

    def __init__(self, ids: Sequence[int], window: int = 8):
        self.hist = {i: deque(maxlen=window) for i in ids}

    def reset(self):
        for h in self.hist.values():
            h.clear()

    def update(self, states: Dict[int, int]) -> Dict[int, Tuple[int, float]]:
        out = {}
        for pid, h in self.hist.items():
            h.append(states.get(pid, UNKNOWN))
            known = [s for s in h if s != UNKNOWN]
            if not known:
                out[pid] = (UNKNOWN, 0.0)
                continue
            n_up = known.count(STANDING)
            n_down = len(known) - n_up
            st = STANDING if n_up >= n_down else DOWN
            out[pid] = (st, max(n_up, n_down) / len(h))
        return out


def compare_states(before: Dict[int, int], now: Dict[int, int]):
    """Before/after a throw: (fallen, standing, unknown) id lists.

    fallen   = stood before and is DOWN now (a pin hidden now is not counted as fallen)
    standing = STANDING now
    unknown  = not visible now (hidden behind a standing pin)
    """
    ids = sorted(now)
    fallen = [i for i in ids if before.get(i) == STANDING and now[i] == DOWN]
    standing = [i for i in ids if now[i] == STANDING]
    unknown = [i for i in ids if now[i] == UNKNOWN]
    return fallen, standing, unknown

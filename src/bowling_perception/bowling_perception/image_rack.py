"""Which pins stand, from the image alone, while the head holds still (no ROS).

1. lock(): when all `n_pins` are seen standing, remember each pin's floor
   pixel and give it its rack number. Rows are found by image height (the
   front pin is lowest in the image), and within a row pins are numbered
   left to right, as the bowler sees them:
       3 pins: 1 front, 2 back-left, 3 back-right
       6 pins: 1 / 2 3 / 4 5 6,  10 pins: 1 / 2 3 / 4 5 6 / 7 8 9 10
2. classify(): match the standing pins of a frame to those remembered spots.
   A spot without a standing pin is DOWN. A majority vote over the last
   frames smooths out wobbling pins.

This only works while the camera does not move; unlock() after the head or
the robot moved.
"""

from collections import deque

import numpy as np

# Kept self-contained (no scipy, no rack.py) so the image-only nodes need
# nothing beyond pin_vision.py and this file.
STANDING, DOWN, UNKNOWN = 0, 1, 2


class StateFilter:
    """Majority vote over the last `window` frames per pin."""

    def __init__(self, ids, window=6):
        self.hist = {i: deque(maxlen=window) for i in ids}

    def reset(self):
        for h in self.hist.values():
            h.clear()

    def update(self, states):
        out = {}
        for pid, h in self.hist.items():
            h.append(states.get(pid, UNKNOWN))
            known = [s for s in h if s != UNKNOWN]
            if not known:
                out[pid] = (UNKNOWN, 0.0)
                continue
            n_up = known.count(STANDING)
            n_down = len(known) - n_up
            out[pid] = (STANDING if n_up >= n_down else DOWN, max(n_up, n_down) / len(h))
        return out


def greedy_match(cost, gate):
    """Pairs (row, col) by increasing cost, each used once, cost <= gate."""
    pairs, used_r, used_c = [], set(), set()
    for flat in np.argsort(cost, axis=None):
        r, c = np.unravel_index(flat, cost.shape)
        if cost[r, c] > gate:
            break
        if r not in used_r and c not in used_c:
            pairs.append((int(r), int(c)))
            used_r.add(r)
            used_c.add(c)
    return pairs


def triangle_rows(n):
    """[1, 2, ...] row sizes for a triangle of n pins (3 -> [1, 2])."""
    rows, k = [], 1
    while sum(rows) < n:
        rows.append(min(k, n - sum(rows)))
        k += 1
    return rows


def number_pins(points):
    """Give pins their rack numbers. points: list of (u, v) floor pixels.
    Returns {id: (u, v)}."""
    pts = sorted(points, key=lambda p: -p[1])       # front (lowest in image) first
    out, pid, i = {}, 1, 0
    for size in triangle_rows(len(pts)):
        row = sorted(pts[i:i + size], key=lambda p: p[0])   # left to right
        for p in row:
            out[pid] = (float(p[0]), float(p[1]))
            pid += 1
        i += size
    return out


class ImageRack:

    def __init__(self, n_pins=3, window=6, lock_frames=5):
        self.n_pins = n_pins
        self.window = window
        self.lock_frames = lock_frames
        self.unlock()

    def unlock(self):
        self.spots = None                # {id: (u, v)}
        self.candidates = []             # recent full-rack frames for locking
        self.filter = None

    @property
    def locked(self):
        return self.spots is not None

    def try_lock(self, standing_px):
        """Feed the standing pins of one frame; locks after `lock_frames`
        consecutive frames that show exactly n_pins standing."""
        if len(standing_px) != self.n_pins:
            self.candidates = []
            return False
        self.candidates.append(number_pins(standing_px))
        if len(self.candidates) < self.lock_frames:
            return False
        ids = self.candidates[0].keys()
        self.spots = {i: tuple(np.mean([c[i] for c in self.candidates], axis=0)) for i in ids}
        self.filter = StateFilter(list(self.spots), self.window)
        return True

    def gate(self):
        """Max pixel distance for a match: half the closest spot spacing."""
        pts = np.array(list(self.spots.values()))
        if len(pts) < 2:
            return 50.0
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        d[d == 0] = np.inf
        return 0.5 * d.min()

    def classify(self, standing_px):
        """Returns {id: (state, confidence)} after filtering."""
        ids = list(self.spots)
        spots = np.array([self.spots[i] for i in ids])
        raw = {i: DOWN for i in ids}
        if len(standing_px):
            obs = np.asarray(standing_px, dtype=float).reshape(-1, 2)
            cost = np.linalg.norm(spots[:, None] - obs[None], axis=2)
            for a, _ in greedy_match(cost, self.gate()):
                raw[ids[a]] = STANDING
        return self.filter.update(raw)

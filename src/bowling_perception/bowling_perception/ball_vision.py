"""Ball detection in one camera frame (no ROS).

The ball is a strongly saturated, slightly redder orange sphere (radius 2.5 cm). Parts of
the pins pass the same color threshold and can touch the ball in the image, so the ball is
found by its round core instead of its outline: the distance transform of each blob gives
the largest inscribed circle, and that circle must match the expected image size of a
2.5 cm ball at that spot on the lane. Pins are at most 2.4 cm wide (radius 1.2 cm), so their
cores are half the size and fail the size test.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from bowling_perception import geometry as geo

HSV_KEYS = ('h_low', 'h_high', 's_low', 's_high', 'v_low', 'v_high')


@dataclass
class BallParams:
    hsv: Tuple[int, int, int, int, int, int] = (0, 7, 150, 255, 90, 255)
    h_wrap: int = 172              # red wraps around: also accept hue >= this (180: off)
    radius: float = 0.025          # [m]
    min_area: int = 40             # [px]
    min_core_px: float = 4.0       # smallest inscribed radius worth checking [px]
    size_tolerance: float = 0.35   # observed / expected radius within 1 +- this
    kernel_size: int = 3


@dataclass
class BallBlob:
    u: float                       # centre of the largest inscribed circle [px]
    v: float
    r: float                       # its radius [px]
    area: float                    # blob area [px]
    xy: Optional[Tuple[float, float]] = None   # ball centre on the floor (target frame)
    size_ratio: Optional[float] = None         # observed / expected radius
    score: float = 0.0


def ball_mask(bgr, p: BallParams):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h0, h1, s0, s1, v0, v1 = p.hsv
    m = cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    if p.h_wrap < 180:
        m |= cv2.inRange(hsv, (p.h_wrap, s0, v0), (179, s1, v1))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.kernel_size, p.kernel_size))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)


def find_blobs(mask, p: BallParams) -> List[BallBlob]:
    """One candidate per blob: its largest inscribed circle (distance-transform peak)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < p.min_area:
            continue
        x, y, w, h = stats[i, :4]
        d = np.where(labels[y:y + h, x:x + w] == i, dist[y:y + h, x:x + w], 0)
        r = float(d.max())
        if r < p.min_core_px:
            continue
        # centre of the plateau of near-maximal distance (sub-pixel, stable)
        vs, us = np.nonzero(d >= r - 0.5)
        out.append(BallBlob(x + float(us.mean()), y + float(vs.mean()), r + 0.5, float(area)))
    return out


def expected_radius_px(xy, radius, K, D, T_tc, model):
    """Image radius of a ball resting at xy, measured sideways to the viewing ray."""
    cam = T_tc[:3, 3]
    c = np.array([xy[0], xy[1], radius])
    d = c - cam
    side = np.cross(d, [0.0, 0.0, 1.0])
    n = np.linalg.norm(side)
    side = side / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    px, front = geo.project_points([c, c + radius * side], K, D, T_tc, model)
    if not front.all():
        return None
    return float(np.linalg.norm(px[1] - px[0]))


def detect_ball(bgr, p: BallParams, K=None, D=None, model='plumb_bob', T_tc=None):
    """All candidate blobs, best first. With a camera pose each gets a floor position
    and a size check; candidates failing the size check are dropped."""
    blobs = find_blobs(ball_mask(bgr, p), p)
    if T_tc is None:
        for b in blobs:
            b.score = b.r
    else:
        kept = []
        for b in blobs:
            b.xy = geo.pixel_to_floor(b.u, b.v, K, D, T_tc, model, plane_z=p.radius)
            if b.xy is None:
                continue
            exp = expected_radius_px(b.xy, p.radius, K, D, T_tc, model)
            if not exp:
                continue
            b.size_ratio = b.r / exp
            if abs(b.size_ratio - 1.0) > p.size_tolerance:
                continue
            b.score = 1.0 - abs(b.size_ratio - 1.0)
            kept.append(b)
        blobs = kept
    return sorted(blobs, key=lambda b: -b.score)


class BallTracker:
    """Smoothed position (median of the last `median_n`), velocity from a line fit over
    the last `window` seconds. `moving` needs both the fitted speed above `moving_speed`
    and a net displacement over the window above `min_travel`, so position jitter of a
    resting ball (from the image or the robot pose) does not count as motion.
    A ball not seen for `lost_after` seconds resets the history."""

    def __init__(self, window=0.5, moving_speed=0.08, lost_after=0.5, median_n=5,
                 min_travel=0.03):
        self.window, self.moving_speed, self.lost_after = window, moving_speed, lost_after
        self.median_n, self.min_travel = median_n, min_travel
        self.hist = []                 # (t, x, y)

    def update(self, t, xy):
        if xy is None:
            if self.hist and t - self.hist[-1][0] > self.lost_after:
                self.hist = []
            return None
        self.hist.append((t, xy[0], xy[1]))
        self.hist = [h for h in self.hist if t - h[0] <= self.window]
        return self.velocity()

    def position(self):
        if not self.hist:
            return None
        a = np.array(self.hist[-self.median_n:])
        return float(np.median(a[:, 1])), float(np.median(a[:, 2]))

    def velocity(self):
        if len(self.hist) < 4 or self.hist[-1][0] - self.hist[0][0] < 0.5 * self.window:
            return (0.0, 0.0)
        a = np.array(self.hist)
        tt = a[:, 0] - a[:, 0].mean()
        den = float(tt @ tt)
        if den < 1e-9:
            return (0.0, 0.0)
        return float(tt @ a[:, 1] / den), float(tt @ a[:, 2] / den)

    def moving(self):
        vx, vy = self.velocity()
        if np.hypot(vx, vy) <= self.moving_speed:
            return False
        a = np.array(self.hist)
        k = max(1, len(a) // 3)        # medians of the first and last third of the window
        p0, p1 = np.median(a[:k, 1:], axis=0), np.median(a[-k:, 1:], axis=0)
        return bool(np.hypot(*(p1 - p0)) > self.min_travel)

    def still_speed(self):
        """Speed to report: the fitted speed while moving, else zero."""
        return self.velocity() if self.moving() else (0.0, 0.0)


def draw_ball(img, blobs: List[BallBlob]):
    vis = img.copy()
    for i, b in enumerate(blobs):
        col = (0, 255, 0) if i == 0 else (0, 160, 255)
        cv2.circle(vis, (int(b.u), int(b.v)), int(b.r), col, 2)
        txt = f'r {b.r:.0f}px'
        if b.xy is not None:
            txt = f'x {b.xy[0]:.2f} y {b.xy[1]:.2f}'
        cv2.putText(vis, txt, (int(b.u + b.r) + 3, int(b.v)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, col, 1, cv2.LINE_AA)
    return vis

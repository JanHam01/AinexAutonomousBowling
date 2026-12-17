"""Per-frame pipeline pieces shared by the node and the tests (no ROS)."""

import numpy as np

from bowling_perception import geometry as geo
from bowling_perception.pin_vision import detect_pins
from bowling_perception.rack import DOWN, STANDING, UNKNOWN, match_standing


def _away(xy, cam_xy, dist):
    """Shift a floor point `dist` further away from the camera."""
    d = np.asarray(xy) - cam_xy
    n = np.linalg.norm(d)
    return tuple(np.asarray(xy) + d / n * dist) if n > 1e-6 else tuple(xy)


def analyze_frame(img, vp, K, D, model, T_tc, pin_height, min_height_ratio,
                  band_height=0.06, pin_radius=0.012):
    """Detect pins and locate them on the floor.

    Standing pins with a band are located from the band pixel intersected
    with the plane z = band_height (robust to the pin's lower part being
    hidden); others from their floor-contact pixel. A height check rejects
    "standing" blobs that are too short for an upright pin at that spot.

    Returns (pins, standing_xy, standing_blobs, n_fallen). Without a camera
    transform only `pins` is filled."""
    pins = detect_pins(img, vp)
    standing_xy, standing_blobs, n_fallen = [], [], 0
    if T_tc is None:
        return pins, standing_xy, standing_blobs, n_fallen
    cam_xy = T_tc[:2, 3]
    for pin in pins:
        if pin.standing and pin.band_px is not None:
            xy = geo.pixel_to_floor(*pin.band_px, K, D, T_tc, model, plane_z=band_height)
            if xy is None:
                continue
            # expected pixel length from band centre down to the floor
            px, _ = geo.project_points([[xy[0], xy[1], 0.0], [xy[0], xy[1], band_height]],
                                       K, D, T_tc, model)
            expected = abs(px[0, 1] - px[1, 1])
            observed = pin.base_px[1] - pin.band_px[1]
        elif pin.standing:
            xy = geo.pixel_to_floor(*pin.base_px, K, D, T_tc, model)
            if xy is None:
                continue
            xy = _away(xy, cam_xy, pin_radius)   # bottom pixel = near edge of the base
            px, _ = geo.project_points([[xy[0], xy[1], 0.0], [xy[0], xy[1], pin_height]],
                                       K, D, T_tc, model)
            expected = abs(px[0, 1] - px[1, 1])
            observed = pin.bbox[3]
        else:
            n_fallen += 1
            continue
        ratio = observed / expected if expected > 1 else 1.0
        if ratio < min_height_ratio:
            pin.standing, pin.reason = False, f'short {ratio:.2f}'
            n_fallen += 1
            continue
        standing_xy.append(xy)
        standing_blobs.append(pin)
    return pins, standing_xy, standing_blobs, n_fallen


def classify_positions(ids, world, standing_xy, standing_blobs, K, D, model, T_tc,
                       pin_height, img_size, gate):
    """STANDING if a standing detection is within `gate` of the slot; otherwise
    UNKNOWN if the slot is outside the image or hidden behind a closer standing
    pin, else DOWN."""
    matches = match_standing(world, np.array(standing_xy), gate)
    w_img, h_img = img_size
    cam_xy = T_tc[:2, 3]
    states = {}
    for i, pid in enumerate(ids):
        if i in matches:
            states[pid] = STANDING
            continue
        pts = [[world[i, 0], world[i, 1], 0.0], [world[i, 0], world[i, 1], pin_height]]
        px, front = geo.project_points(pts, K, D, T_tc, model)
        u, v_base, v_top = px[0, 0], px[0, 1], px[1, 1]
        if not front.all() or not (0 <= u < w_img and 0 <= v_top and v_base < h_img):
            states[pid] = UNKNOWN
            continue
        dist = np.linalg.norm(world[i] - cam_xy)
        hidden = False
        for (sx, sy), blob in zip(standing_xy, standing_blobs):
            bx, by, bw, bh = blob.bbox
            closer = np.linalg.norm(np.array([sx, sy]) - cam_xy) < dist - 1e-3
            # slot base lies inside (a slightly widened) image box of that pin
            if closer and bx - 0.25 * bw <= u <= bx + 1.25 * bw and by <= v_base <= by + bh:
                hidden = True
                break
        states[pid] = UNKNOWN if hidden else DOWN
    return states

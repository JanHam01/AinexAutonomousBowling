"""Image-level pin detection (no ROS).

Pins are painted one bright *body* color with a contrasting *band* near the
top. Each pin shows up as a body-colored blob; the band tells us which end is
the top and lets us split blobs where several standing pins overlap in the
image.

Band-first detection (use_band = true, recommended):
  * every band blob is a pin candidate. A STANDING pin has a horizontal band
    (wider than tall) and a long strip of body color directly below it.
    Its position is later computed from the band pixel (the band sits at a
    known height), which keeps working when the lower part of the pin is
    hidden behind a pin in front of it.
  * body pixels not explained by a standing pin form FALLEN blobs.
Shape-only fallback (no band visible / use_band = false): a blob is STANDING
when its major axis is near vertical and it is elongated. The pipeline adds a
3D height check on top, which catches pins lying pointing at the camera.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

HSV_KEYS = ('h_low', 'h_high', 's_low', 's_high', 'v_low', 'v_high')


@dataclass
class VisionParams:
    body_hsv: Tuple[int, int, int, int, int, int] = (0, 14, 104, 255, 117, 255)
    band_hsv: Tuple[int, int, int, int, int, int] = (100, 130, 100, 255, 40, 255)
    use_band: bool = True
    min_area: int = 150                 # px^2, body+band blob
    min_band_area: int = 15             # px^2
    kernel_size: int = 3
    min_aspect: float = 2.0             # major/minor axis ratio for "standing"
    # standing: box height / width (a lying pin pointing at the camera looks
    # upright but stubby)
    min_bbox_aspect: float = 2.2
    min_elongation: float = 1.4         # any pin blob: major/minor >= this (rejects hands)
    min_solidity: float = 0.6           # any pin blob: area / convex hull area
    max_tilt_deg: float = 25.0          # allowed deviation from vertical
    band_top_fraction: float = 0.45     # band centroid must be in this top part
    split_merged: bool = True           # (shape fallback) split blobs with >1 band
    min_band_wh: float = 0.5  # standing band: width/height >= this
    min_strip_ratio: float = 1.0        # standing: body strip below band >= ratio*band width
    strip_width_fraction: float = 0.5   # strip width as fraction of band width
    band_jump_px: int = 2               # split merged bands where the lower edge jumps
    # The thin neck of a real pin shape often drops out of the mask, leaving
    # head and belly as two blobs. Bridge small vertical gaps (px) and join a
    # small blob sitting right above a bigger one.
    vertical_close_px: int = 9
    merge_stacked: bool = True
    split_touching: bool = True         # cut blobs of pins that overlap in the image
    count_stacked: bool = True          # pins right behind each other: count the bellies
    belly_width_frac: float = 0.6       # a belly is >= this * widest row of the blob
    belly_height_frac: float = 0.12     # ... and >= this * blob height
    constriction_frac: float = 0.5      # rows narrower than this * widest row separate parts


@dataclass
class PinBlob:
    standing: bool
    base_px: Tuple[float, float]        # floor contact pixel (bottom centre)
    centroid_px: Tuple[float, float]
    bbox: Tuple[int, int, int, int]     # x, y, w, h
    tilt_deg: float
    aspect: float
    has_band: bool
    reason: str = ''
    band_px: Optional[Tuple[float, float]] = None   # band centroid (band-first only)
    strip_px: float = 0.0               # body length below the band [px]
    contour: Optional[np.ndarray] = field(default=None, repr=False)


def color_mask(hsv, h_low, h_high, s_low, s_high, v_low, v_high):
    """HSV threshold; handles hue wrap-around (h_low > h_high) e.g. for red."""
    lo_sv = (s_low, v_low)
    hi_sv = (s_high, v_high)
    if h_low > h_high:
        a = cv2.inRange(hsv, np.array([h_low, *lo_sv], np.uint8),
                        np.array([179, *hi_sv], np.uint8))
        b = cv2.inRange(hsv, np.array([0, *lo_sv], np.uint8),
                        np.array([h_high, *hi_sv], np.uint8))
        return cv2.bitwise_or(a, b)
    return cv2.inRange(hsv, np.array([h_low, *lo_sv], np.uint8),
                       np.array([h_high, *hi_sv], np.uint8))


def clean_mask(mask, kernel_size=3):
    if kernel_size <= 1:
        return mask
    k = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def close_vertical(mask, px):
    """Join blobs stacked on top of each other (pin head + body)."""
    if px <= 1:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(px)))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def _solidity(c):
    hull = cv2.contourArea(cv2.convexHull(c))
    return cv2.contourArea(c) / hull if hull > 0 else 0.0


def split_touching_blobs(mask, p: VisionParams, max_rounds=4):
    """Pins that overlap in the image form one non-convex blob with notches
    between them, above and below. Cut along the near-vertical line joining
    two deep notches (convexity defects) when that leaves two reasonably
    large parts that are both more convex than the merged blob."""
    out = mask.copy()
    for _ in range(max_rounds):
        changed = False
        contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 2 * p.min_area or _solidity(c) >= 0.9 or len(c) < 10:
                continue
            hull = cv2.convexHull(c, returnPoints=False)
            try:
                defects = cv2.convexityDefects(c, hull)
            except cv2.error:
                continue
            if defects is None:
                continue
            min_depth = 0.1 * np.sqrt(area)
            pts = [tuple(c[d[2]][0]) for d in defects[:, 0] if d[3] / 256.0 >= min_depth]
            best = None
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    dx, dy = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
                    thin_bridge = dx * dx + dy * dy <= 9    # pins touching at one spot
                    if abs(dy) < 1.5 * abs(dx) and not thin_bridge:
                        continue   # near-vertical cuts only: a sideways cut splits a neck
                    trial = np.zeros_like(out)
                    cv2.drawContours(trial, [c], -1, 255, cv2.FILLED)
                    cv2.line(trial, pts[i], pts[j], 0, 2)
                    parts, _ = cv2.findContours(trial, cv2.RETR_EXTERNAL,
                                                cv2.CHAIN_APPROX_NONE)
                    parts = sorted(parts, key=cv2.contourArea, reverse=True)
                    min_part = max(0.2 * area, p.min_area)
                    if len(parts) < 2 or cv2.contourArea(parts[1]) < min_part:
                        continue
                    if max(_axis_stats(q)[1] for q in parts[:2]) < p.min_elongation:
                        continue   # at least one half must look like a pin
                    score = min(_solidity(parts[0]), _solidity(parts[1]))
                    if score > _solidity(c) + 0.05 and (best is None or score > best[0]):
                        best = (score, pts[i], pts[j])
            if best is not None:
                cv2.line(out, best[1], best[2], 0, 2)
                changed = True
        if not changed:
            break
    return out


def merge_stacked_blobs(mask, min_area):
    """Connect a narrower blob sitting directly above a bigger blob (pin head
    above pin belly) when the gap is small relative to the lower blob."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    boxes = [st[i, :4] for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area * 0.1]
    out = mask.copy()
    for ux, uy, uw, uh in boxes:
        for lx, ly, lw, lh in boxes:
            if ly <= uy or uw > lw:
                continue
            gap = ly - (uy + uh)
            ucx, lcx = ux + uw / 2.0, lx + lw / 2.0
            if 0 <= gap <= 0.8 * lh and abs(ucx - lcx) <= 0.5 * lw:
                half = max(int(uw / 3), 1)
                cv2.rectangle(out, (int(ucx) - half, int(uy + uh - 1)),
                              (int(ucx) + half, int(ly + 1)), 255, cv2.FILLED)
    return out


def compute_masks(bgr, p: VisionParams):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    body = clean_mask(color_mask(hsv, *p.body_hsv), p.kernel_size)
    body = close_vertical(body, p.vertical_close_px)
    if p.split_touching:
        body = split_touching_blobs(body, p)
    if p.merge_stacked:
        body = merge_stacked_blobs(body, p.min_area)
    band = clean_mask(color_mask(hsv, *p.band_hsv), p.kernel_size) if p.use_band \
        else np.zeros_like(body)
    return body, band


def _axis_stats(points):
    """Major-axis tilt from vertical [deg] and major/minor ratio via PCA."""
    pts = points.reshape(-1, 2).astype(np.float64)
    if len(pts) < 5:
        return 90.0, 1.0
    cov = np.cov((pts - pts.mean(axis=0)).T)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    minor_var, major_var = max(evals[0], 1e-9), max(evals[1], 1e-9)
    tilt = np.degrees(np.arctan2(abs(major[0]), abs(major[1])))  # 0 = vertical
    return float(tilt), float(np.sqrt(major_var / minor_var))


def _pin_like(contour, p: VisionParams):
    """Reject blobs that cannot be a pin in any pose (hands, clutter)."""
    _, elong = _axis_stats(contour)
    hull = cv2.contourArea(cv2.convexHull(contour))
    solidity = cv2.contourArea(contour) / hull if hull > 0 else 0.0
    return elong >= p.min_elongation and solidity >= p.min_solidity


def _band_blobs(band_mask, min_area):
    n, _, stats, cents = cv2.connectedComponentsWithStats(band_mask)
    return [(float(cents[i][0]), float(cents[i][1]), stats[i])
            for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def _bottom_y(blob_mask, x0, x1):
    cols = blob_mask[:, max(0, int(x0)):max(int(x0) + 1, int(x1))]
    ys = np.nonzero(cols.any(axis=1))[0]
    return float(ys.max()) if len(ys) else None


def _strip_below(body, x0, x1, y_start, max_gap=3):
    """Length of the body-colored strip in columns [x0, x1) starting at y_start."""
    h = body.shape[0]
    x0, x1 = max(0, int(round(x0))), min(body.shape[1], max(int(round(x1)), int(round(x0)) + 1))
    cols = body[:, x0:x1] > 0
    last, gap, y = y_start, 0, y_start
    while y < h and gap <= max_gap:
        if cols[y].mean() >= 0.5:
            last, gap = y, 0
        else:
            gap += 1
        y += 1
    return float(last - y_start), float(last)


def split_bands(band, p: VisionParams):
    """Band blobs, with merged bands of overlapping pins split apart.

    Bands of pins at different depths touch in the image. Each band's lower
    edge is a smooth arc, so we follow the lowest and highest band pixel column by
    column and cut wherever either jumps. Yields (x, y, w, h, area, cx, cy)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(band)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < p.min_band_area:
            continue
        x0, y0, w0, h0 = stats[i, :4]
        sub = labels[y0:y0 + h0, x0:x0 + w0] == i
        has = sub.any(axis=0)
        bottom = np.where(has, h0 - 1 - np.argmax(sub[::-1], axis=0), -1)
        top_edge = np.where(has, np.argmax(sub, axis=0), -1)
        runs, start = [], None
        for c in range(w0 + 1):
            cut = (c == w0 or not has[c] or
                   (start is not None and
                    (abs(int(bottom[c]) - int(bottom[c - 1])) > p.band_jump_px or
                     abs(int(top_edge[c]) - int(top_edge[c - 1])) > p.band_jump_px)))
            if cut and start is not None:
                runs.append((start, c))
                start = None
            if c < w0 and has[c] and start is None:
                start = c
        for a, b in runs:
            seg = sub[:, a:b]
            ys, xs = np.nonzero(seg)
            if len(ys) < p.min_band_area or (b - a) < 3:
                continue
            # only the band pixels above this run's own lower edge
            yb = int(np.median(bottom[a:b]))
            keep = ys <= yb
            ys, xs = ys[keep], xs[keep]
            top = int(ys.min())
            yield (int(x0 + a), int(y0 + top), int(b - a), int(yb - top + 1), len(ys),
                   float(x0 + a + xs.mean()), float(y0 + ys.mean()))


def belly_segments(blob_raw, p: VisionParams):
    """Row-width profile of an upright blob (raw mask, before any gap
    bridging). A pin is [head] neck/band [belly]; pins standing right behind
    each other show several bellies separated by constrictions. Returns the
    (y0, y1) row ranges of the bellies, relative to the blob top."""
    widths = (blob_raw > 0).sum(axis=1)
    if widths.max() == 0:
        return []
    wmax, h = widths.max(), len(widths)
    segs, start = [], None
    for y in range(h + 1):
        narrow = y == h or widths[y] <= p.constriction_frac * wmax
        if not narrow and start is None:
            start = y
        elif narrow and start is not None:
            segs.append((start, y))
            start = None
    if len(segs) > 1 and widths[segs[0][0]:segs[0][1]].max() < 0.75 * wmax:
        segs = segs[1:]          # narrow topmost part above a constriction is a head
    return [(a, b) for a, b in segs
            if widths[a:b].max() >= p.belly_width_frac * wmax
            and (b - a) >= p.belly_height_frac * h]


def split_stacked(pin: 'PinBlob', raw, p: VisionParams) -> List['PinBlob']:
    """Turn one upright blob into one pin per belly (front pin = lowest)."""
    if not (p.count_stacked and pin.standing and pin.contour is not None):
        return [pin]
    x, y, w, h = pin.bbox
    blob = np.zeros_like(raw)
    cv2.drawContours(blob, [pin.contour], -1, 255, cv2.FILLED)
    sub = cv2.bitwise_and(raw, blob)[y:y + h, x:x + w]
    bellies = belly_segments(sub, p)
    if len(bellies) < 2:
        return [pin]
    out, top = [], 0
    for i, (b0, b1) in enumerate(bellies):
        last = i == len(bellies) - 1
        bottom = h - 1 if last else b1
        cols = np.nonzero(sub[b0:b1].any(axis=0))[0]
        cx = x + (cols.mean() if len(cols) else w / 2.0)
        out.append(PinBlob(
            standing=True, base_px=(float(cx), float(y + bottom)),
            centroid_px=(float(cx), float(y + (top + bottom) / 2.0)),
            bbox=(x, y + top, w, bottom - top + 1), tilt_deg=pin.tilt_deg,
            aspect=pin.aspect, has_band=pin.has_band,
            reason='shape' if last else 'behind', contour=None))
        top = b1
    return out


def detect_pins_band_first(body, band, p: VisionParams) -> List[PinBlob]:
    pins: List[PinBlob] = []
    explained = np.zeros_like(body)
    silhouette = cv2.bitwise_or(body, band)
    for x, y, w, h, area, cx, cy in split_bands(band, p):
        if w / max(h, 1) < p.min_band_wh:
            continue           # vertical band -> lying pin, handled as body blob
        half = max(w * p.strip_width_fraction / 2.0, 1.0)
        # body OR band: the band of a pin in front must not cut the strip
        length, y_end = _strip_below(silhouette, cx - half, cx + half, y + h)
        if length < p.min_strip_ratio * w:
            continue
        x0s, x1s = int(max(cx - half, 0)), int(cx + half) + 1
        if cv2.countNonZero(body[int(y + h):int(y_end) + 1, x0s:x1s]) < p.min_area * 0.25:
            continue           # too little pin body under this "band"
        top = int(y)
        pins.append(PinBlob(
            standing=True, base_px=(float(cx), y_end), centroid_px=(float(cx), (top + y_end) / 2),
            bbox=(int(x), top, int(w), int(y_end - top + 1)), tilt_deg=0.0,
            aspect=(y_end - top) / max(w, 1), has_band=True, reason='band',
            band_px=(float(cx), float(cy)), strip_px=length))
        # mark this pin (band + strip, slightly widened) as explained
        head = max(h, int(0.6 * length))   # pin head sits above the band
        cv2.rectangle(explained, (int(x - 0.15 * w), max(top - head, 0)),
                      (int(x + 1.15 * w), int(y_end)), 255, cv2.FILLED)

    # body + band (a lying pin's band would otherwise cut it in two), then
    # split pins that touch again, since band pixels can bridge earlier cuts
    rest = cv2.bitwise_and(cv2.bitwise_or(body, band), cv2.bitwise_not(explained))
    if p.kernel_size > 1:
        rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((p.kernel_size,) * 2, np.uint8))
    if p.split_touching:
        rest = split_touching_blobs(rest, p)
    contours, _ = cv2.findContours(rest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        if cv2.contourArea(c) < p.min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        blob_mask = np.zeros_like(body)
        cv2.drawContours(blob_mask, [c], -1, 255, cv2.FILLED)
        if cv2.countNonZero(cv2.bitwise_and(blob_mask, body)) < p.min_area * 0.5:
            continue           # band-colored clutter without pin body
        if not _pin_like(c, p):
            continue
        m = cv2.moments(c)
        cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
        tilt, aspect = _axis_stats(c)
        blob_band = cv2.countNonZero(band[y:y + h, x:x + w]) > p.min_band_area
        # No usable band found on this blob: shape decides, height check follows.
        upright = (tilt <= p.max_tilt_deg and aspect >= p.min_aspect
                   and h / max(w, 1) >= p.min_bbox_aspect)
        pins.append(PinBlob(
            standing=upright, base_px=(x + w / 2.0, float(y + h - 1)) if upright else (cx, cy),
            centroid_px=(cx, cy), bbox=(x, y, w, h), tilt_deg=tilt, aspect=aspect,
            has_band=blob_band, reason='shape' if upright else 'lying', contour=c))
    return pins


def detect_pins(bgr, p: VisionParams, masks=None) -> List[PinBlob]:
    body, band = masks if masks is not None else compute_masks(bgr, p)
    pins = _detect(body, band, p)
    if not p.count_stacked:
        return pins
    raw = clean_mask(color_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), *p.body_hsv),
                     p.kernel_size)
    return [q for pin in pins for q in split_stacked(pin, raw, p)]


def _detect(body, band, p: VisionParams) -> List[PinBlob]:
    if p.use_band:
        return detect_pins_band_first(body, band, p)
    silhouette = cv2.bitwise_or(body, band)
    if p.split_touching:
        silhouette = split_touching_blobs(silhouette, p)
    bands = _band_blobs(band, p.min_band_area) if p.use_band else []

    contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    pins: List[PinBlob] = []
    for c in contours:
        if cv2.contourArea(c) < p.min_area:
            continue
        # Require some body color; a lone band-colored blob is not a pin.
        blob_mask = np.zeros_like(silhouette)
        cv2.drawContours(blob_mask, [c], -1, 255, cv2.FILLED)
        if cv2.countNonZero(cv2.bitwise_and(blob_mask, body)) < p.min_area * 0.5:
            continue
        if not _pin_like(c, p):
            continue

        x, y, w, h = cv2.boundingRect(c)
        m = cv2.moments(c)
        cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
        tilt, aspect = _axis_stats(c)
        my_bands = [b for b in bands
                    if blob_mask[min(int(b[1]), blob_mask.shape[0] - 1),
                                 min(int(b[0]), blob_mask.shape[1] - 1)]]

        upright_shape = tilt <= p.max_tilt_deg

        # Several standing pins overlapping in the image -> one band each.
        if p.split_merged and upright_shape and len(my_bands) >= 2:
            for bx, by, st in sorted(my_bands, key=lambda b: b[0]):
                half = max(st[cv2.CC_STAT_WIDTH] / 2.0, 2.0)
                by_bottom = _bottom_y(blob_mask, bx - half, bx + half)
                bw = int(2 * half)
                top = int(st[cv2.CC_STAT_TOP])
                bh = int((by_bottom or by) - top)
                pins.append(PinBlob(
                    standing=True, base_px=(bx, by_bottom if by_bottom else by),
                    centroid_px=(bx, (top + (by_bottom or by)) / 2.0),
                    bbox=(int(bx - half), top, bw, max(bh, 1)),
                    tilt_deg=tilt, aspect=bh / max(bw, 1), has_band=True,
                    reason='split', contour=None))
            continue

        standing, reason = True, 'shape'
        if not upright_shape:
            standing, reason = False, f'tilt {tilt:.0f}deg'
        elif aspect < p.min_aspect:
            standing, reason = False, f'aspect {aspect:.1f}'
        elif h / max(w, 1) < p.min_bbox_aspect:
            standing, reason = False, f'stubby {h / max(w, 1):.1f}'
        elif my_bands:
            band_y = min(b[1] for b in my_bands)
            frac = (band_y - y) / max(h, 1)
            if frac > p.band_top_fraction:
                standing, reason = False, f'band low ({frac:.2f})'
            else:
                reason = 'shape+band'

        if standing:
            base = (x + w / 2.0, float(y + h - 1))
        else:
            base = (cx, cy)
        pins.append(PinBlob(standing=standing, base_px=base, centroid_px=(cx, cy),
                            bbox=(x, y, w, h), tilt_deg=tilt, aspect=aspect,
                            has_band=bool(my_bands), reason=reason, contour=c))
    return pins


def draw_pins(img, pins: List[PinBlob]):
    out = img.copy()
    for pin in pins:
        x, y, w, h = pin.bbox
        color = (0, 220, 0) if pin.standing else (0, 0, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.circle(out, (int(pin.base_px[0]), int(pin.base_px[1])), 4, (255, 255, 0), -1)
        label = ('UP behind' if pin.reason == 'behind' else 'UP') if pin.standing \
            else 'DOWN ' + pin.reason
        cv2.putText(out, label, (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1, cv2.LINE_AA)
    return out

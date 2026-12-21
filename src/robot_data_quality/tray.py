"""Count actuators in the destination tray on one top-camera frame.

No learned model: the tray is the large black region, parts are bright spots
on it. Steps:
1. Tray: pixels darker than DARK, closed (gaps of a few pixels bridged, so
   rows of parts do not cut the tray apart). Its thick core (an opening with
   a CORE x CORE square) is the tray body; robot arms, shadows and the source
   box are thinner or not connected to it. Each image row of the tray mask is
   the dark run through the core, limited to the core's width plus a margin.
2. Parts: local brightness peaks (after a light blur) inside the tray that
   are brighter than PEAK, sit on black (at least a quarter of a ring of
   radius RING_R around them is darker than RING_DARK) and stand out from it
   by CONTRAST. A part is about 7 pixels wide at 224 x 224.
"""

import numpy as np
from scipy import ndimage

DARK = 60  # gray level below which a pixel counts as tray
CLOSE = 5  # closing iterations (3x3): bridges gaps up to about 10 pixels
CORE = 21  # opening size that keeps only the thick tray body
MARGIN = 8  # pixels a mask row may extend beyond the core's width
SIGMA = 1.5  # blur before peak finding, so a part's bright ring gives one peak
PEAK, CONTRAST = 85, 45
RING_R, RING_DARK = 5, 80
_ANGLES = np.linspace(0, 2 * np.pi, 16, endpoint=False)


def gray_level(rgb) -> np.ndarray:
    return np.asarray(rgb, dtype=float).mean(axis=2)


def tray_mask(gray) -> np.ndarray:
    """Boolean mask of the destination tray (the largest thick dark region)."""
    gray = np.asarray(gray, dtype=float)
    pad = 2 * CLOSE
    closed = ndimage.binary_closing(np.pad(gray < DARK, pad), structure=np.ones((3, 3)),
                                    iterations=CLOSE)[pad:-pad, pad:-pad]
    core = ndimage.binary_opening(closed, structure=np.ones((CORE, CORE)))
    labels, n = ndimage.label(core)
    if n == 0:
        return np.zeros_like(closed)
    core = labels == (np.argmax(ndimage.sum(core, labels, range(1, n + 1))) + 1)
    rows = np.flatnonzero(core.any(axis=1))
    mask = np.zeros_like(closed)
    for y in range(max(rows[0] - 3, 0), min(rows[-1] + 7, gray.shape[0])):
        ref = np.flatnonzero(core[min(max(y, rows[0]), rows[-1])])
        cx = int(np.median(ref))
        line = closed[y]
        if not line[cx]:
            continue
        left = 0 if line[: cx + 1].all() else cx - int(np.argmin(line[cx::-1])) + 1
        right = gray.shape[1] if line[cx:].all() else cx + int(np.argmin(line[cx:]))
        mask[y, max(left, ref[0] - MARGIN): min(right, ref[-1] + MARGIN + 1)] = True
    mask = ndimage.binary_fill_holes(np.pad(mask, 1))[1:-1, 1:-1]
    return ndimage.binary_erosion(mask, iterations=1)


def find_parts(gray, mask) -> np.ndarray:
    """(row, col) of each part: a bright peak on black inside the mask."""
    gray = np.asarray(gray, dtype=float)
    smooth = ndimage.gaussian_filter(gray, SIGMA)
    is_peak = smooth == ndimage.maximum_filter(smooth, size=5)
    keep = []
    for y, x in np.argwhere(is_peak & (smooth > PEAK) & mask):
        ry = np.clip(np.round(y + RING_R * np.sin(_ANGLES)).astype(int), 0, gray.shape[0] - 1)
        rx = np.clip(np.round(x + RING_R * np.cos(_ANGLES)).astype(int), 0, gray.shape[1] - 1)
        dark_side = np.percentile(gray[ry, rx], 25)
        if dark_side < RING_DARK and smooth[y, x] - dark_side > CONTRAST:
            keep.append((y, x))
    return np.array(keep, dtype=int).reshape(-1, 2)


def count_parts(rgb) -> int:
    gray = gray_level(rgb)
    return len(find_parts(gray, tray_mask(gray)))

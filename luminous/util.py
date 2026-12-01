"""Small numeric helpers shared by the modules."""
from __future__ import annotations

import numpy as np

HAND_LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def splat(field: np.ndarray, x, y, v) -> None:
    """Write points into a float grid, keeping the brightest value per cell."""
    h, w = field.shape
    xi = np.rint(x).astype(np.int32)
    yi = np.rint(y).astype(np.int32)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    if not ok.any():
        return
    idx = yi[ok] * w + xi[ok]
    vals = np.asarray(v, np.float32)
    vals = vals[ok] if vals.ndim else np.full(int(ok.sum()), vals, np.float32)
    flat = field.reshape(-1)
    merged = np.maximum(flat[idx], vals)
    order = np.argsort(merged, kind="stable")  # brightest is written last
    flat[idx[order]] = merged[order]


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)

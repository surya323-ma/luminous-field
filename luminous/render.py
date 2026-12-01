"""Turns the brightness grid into the final glowing dot-matrix image."""
from __future__ import annotations

import numpy as np
import cv2

from .config import PALETTES, build_lut


class Colorizer:
    def __init__(self, gw, gh, palette="electric", seed=4):
        rng = np.random.default_rng(seed)
        n = cv2.resize(rng.random((4, 7)).astype(np.float32), (gw, gh), interpolation=cv2.INTER_CUBIC)
        self.vmap = np.clip(n * 1.3 - 0.55, 0, 0.75)[..., None].astype(np.float32)
        self.set_palette(palette)

    def set_palette(self, key):
        p = PALETTES[key]
        self.la = build_lut(p.a)
        self.ld = build_lut(p.b) - self.la

    def apply(self, field):
        idx = (np.clip(field, 0, 1) * 255).astype(np.uint8)
        return np.clip(self.la[idx] + self.ld[idx] * self.vmap, 0, 255).astype(np.uint8)


class Renderer:
    def __init__(self, gw, gh, cell, seed=3):
        self.gw, self.gh, self.c = gw, gh, cell
        self.W, self.H = gw * cell, gh * cell
        yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
        d = np.hypot(xx - (cell - 1) / 2, yy - (cell - 1) / 2)
        soft = np.clip((cell * 0.42 + 0.7 - d) / 1.4, 0, 1)
        tile = np.tile((0.05 + 0.95 * soft) * 255, (gh, gw)).astype(np.uint8)
        self.dots = np.dstack([tile] * 3)
        Y, X = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        rr = np.hypot((X / self.W - 0.5) * 1.1, (Y / self.H - 0.5) * 1.1)
        vig = (np.clip(1.15 - rr * 1.1, 0.35, 1.0) * 255).astype(np.uint8)
        self.vig = np.dstack([vig] * 3)
        rng = np.random.default_rng(seed)
        self.grain = []
        for _ in range(6):
            n = rng.integers(0, 8, (self.H, self.W), dtype=np.uint8)
            self.grain.append(np.dstack([n, (n * 0.45).astype(np.uint8), (n * 0.6).astype(np.uint8)]))
        self.k = 0

    def draw(self, col):
        W, H = self.W, self.H
        up = cv2.resize(col, (W, H), interpolation=cv2.INTER_NEAREST)
        out = cv2.multiply(up, self.dots, scale=1 / 255.0)
        near = cv2.resize(cv2.GaussianBlur(col, (0, 0), 1.3), (W, H), interpolation=cv2.INTER_LINEAR)
        far = cv2.resize(col, (max(8, self.gw // 3), max(8, self.gh // 3)), interpolation=cv2.INTER_AREA)
        far = cv2.resize(cv2.GaussianBlur(far, (0, 0), 1.6), (W, H), interpolation=cv2.INTER_LINEAR)
        out = cv2.addWeighted(out, 1.0, near, 0.35, 0)
        out = cv2.addWeighted(out, 1.0, far, 0.45, 0)
        out = cv2.multiply(out, self.vig, scale=1 / 255.0)
        out = cv2.add(out, self.grain[self.k % len(self.grain)])
        self.k += 1
        return out

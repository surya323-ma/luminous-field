"""Hand-gesture recognition and the effects each gesture produces."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .util import HAND_LINKS, splat

TIPS = (8, 12, 16, 20)
LABELS = {"open": "GUST", "fist": "GATHER", "pinch": "DRAW", "point": "ORB"}


def classify(pts: np.ndarray):
    """Return (gesture, hand_size, palm_center) from 21 landmarks in grid space."""
    palm = pts[[0, 5, 9, 13, 17]].mean(0)
    size = float(max(np.linalg.norm(pts[9] - pts[0]), 1e-3))
    d = np.linalg.norm(pts[list(TIPS)] - palm, axis=1) / size
    pinch = float(np.linalg.norm(pts[4] - pts[8])) / size
    if pinch < 0.38 and d[1:].mean() > 1.15:
        g = "pinch"
    elif d[0] > 1.35 and d[1:].mean() < 1.1:
        g = "point"
    elif d.mean() < 1.05:
        g = "fist"
    elif d.mean() > 1.3:
        g = "open"
    else:
        g = "none"
    return g, size, palm


class AirTrail:
    """Glowing strokes drawn in the air with a pinch (or the mouse)."""

    def __init__(self, rng, limit=6000, ttl=5.0):
        self.rng, self.limit, self.ttl = rng, limit, ttl
        self.p = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)

    def add_segment(self, a, b):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        n = int(np.linalg.norm(b - a) / 0.6) + 2
        t = np.linspace(0, 1, n)[:, None]
        pts = a + (b - a) * t + self.rng.normal(0, 0.45, (n, 2))
        self.p = np.concatenate([self.p, pts.astype(np.float32)])[-self.limit:]
        self.life = np.concatenate([self.life, np.full(n, self.ttl, np.float32)])[-self.limit:]

    def update(self, dt):
        if not len(self.p):
            return
        self.life -= dt
        keep = self.life > 0
        self.p, self.life = self.p[keep], self.life[keep]
        self.p[:, 1] -= 1.5 * dt
        self.p += self.rng.normal(0, 0.05, self.p.shape).astype(np.float32)

    def clear(self):
        self.p = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)

    def draw(self, field_):
        if len(self.p):
            v = np.clip(self.life / self.ttl, 0, 1) ** 0.7 * 0.95
            splat(field_, self.p[:, 0], self.p[:, 1], v.astype(np.float32))


@dataclass
class GestureOutput:
    forces: list = field(default_factory=list)    # (x, y, strength, radius); + repels, - attracts
    impulses: list = field(default_factory=list)  # (x, y, amplitude, radius) one-shot
    labels: list = field(default_factory=list)    # (x, y, text) for the HUD
    hands: list = field(default_factory=list)     # dicts for the glow layer
    event: str = ""


class GestureEngine:
    def __init__(self, k, rng):
        self.k, self.rng = k, rng
        self.trail = AirTrail(rng)
        self.slots = [["none", "none", 0] for _ in range(2)]  # stable, candidate, count
        self.last_tip = [None, None, None]
        self.hist = []
        self.clock = 0.0
        self.clap_cd = 0.0

    def update(self, dt, hands, pointer=None, enabled=True) -> GestureOutput:
        out = GestureOutput()
        self.clock += dt
        self.clap_cd = max(0.0, self.clap_cd - dt)
        self.trail.update(dt)

        items = []
        for h in hands:
            g, size, c = classify(h.pts)
            items.append(dict(pts=h.pts, g=g, size=size, c=c, conf=h.conf,
                              tip=(h.pts[4] + h.pts[8]) / 2, idx=h.pts[8]))
        items.sort(key=lambda a: a["c"][0])
        items = items[:2]
        for i in range(2):
            slot = self.slots[i]
            if i < len(items):
                g = items[i]["g"]
                slot[2] = slot[2] + 1 if g == slot[1] else 1
                slot[1] = g
                if slot[2] >= 3:
                    slot[0] = g
                items[i]["g"] = slot[0]
            else:
                self.slots[i] = ["none", "none", 0]
                self.last_tip[i] = None
        if pointer is not None:
            px, py, mode = pointer
            c = np.array([px, py], np.float32)
            items.append(dict(pts=None, g="pinch" if mode == "left" else "open", size=8.0 * self.k,
                              c=c, conf=1.0, tip=c, idx=c))
        else:
            self.last_tip[2] = None

        for i, it in enumerate(items):
            g, s, c = it["g"], it["size"], it["c"]
            cx, cy = float(c[0]), float(c[1])
            strength = float(np.clip(it["conf"], 0.4, 1.0))
            if g == "pinch":
                tip = it["tip"]
                if self.last_tip[i] is not None:
                    self.trail.add_segment(self.last_tip[i], tip)
                self.last_tip[i] = np.asarray(tip, np.float32)
            else:
                self.last_tip[i] = None
            if enabled:
                if g == "open":
                    out.forces.append((cx, cy, 1.0 * strength, s * 2.4 + 6))
                elif g == "fist":
                    out.forces.append((cx, cy, -1.5 * strength, s * 3.2 + 10))
                elif g == "point":
                    out.forces.append((float(it["idx"][0]), float(it["idx"][1]), -0.9 * strength, s * 1.6 + 5))
            if g in LABELS:
                out.labels.append((cx, cy - s * 1.7 - 3, LABELS[g]))
            out.hands.append(it)

        # two-hand clap -> shockwave
        if len(items) >= 2:
            d = float(np.linalg.norm(items[0]["c"] - items[1]["c"])) / max(
                1e-3, 0.5 * (items[0]["size"] + items[1]["size"]))
            self.hist.append((self.clock, d))
            self.hist = [h for h in self.hist if self.clock - h[0] < 0.5]
            if enabled and self.clap_cd <= 0 and d < 1.9 and max(h[1] for h in self.hist) > 3.2:
                mid = (items[0]["c"] + items[1]["c"]) / 2
                out.impulses.append((float(mid[0]), float(mid[1]), 95.0, 34.0 * self.k))
                out.event = "CLAP"
                self.clap_cd = 1.0
                self.hist.clear()
        else:
            self.hist.clear()
        return out


def draw_hand_layer(field_, items, t, rng):
    """Draw glowing skeletons for tracked hands and a soft ring for the mouse pointer."""
    for it in items:
        pts = it["pts"]
        base = 0.55 if it["g"] in ("none",) else 0.8
        if pts is None:
            n = 40
            a = rng.uniform(0, 6.28, n)
            r = 2.5 + 0.8 * np.sin(t * 5 + a * 3)
            splat(field_, it["c"][0] + np.cos(a) * r, it["c"][1] + np.sin(a) * r, np.full(n, 0.9, np.float32))
            continue
        for a, b in HAND_LINKS:
            n = int(np.linalg.norm(pts[b] - pts[a]) * 1.4) + 2
            tt = np.linspace(0, 1, n)
            x = pts[a, 0] + (pts[b, 0] - pts[a, 0]) * tt + rng.normal(0, 0.3, n)
            y = pts[a, 1] + (pts[b, 1] - pts[a, 1]) * tt + rng.normal(0, 0.3, n)
            splat(field_, x, y, (base * (0.7 + 0.3 * rng.random(n))).astype(np.float32))
        for k in (4, 8, 12, 16, 20):
            m = 14
            splat(field_, pts[k, 0] + rng.normal(0, 0.8, m), pts[k, 1] + rng.normal(0, 0.8, m),
                  np.full(m, 0.97, np.float32))

"""Spring-driven particle swarm that assembles into the camera silhouette."""
from __future__ import annotations

import numpy as np


class Swarm:
    def __init__(self, gw, gh, n, ground, seed=5):
        self.gw, self.gh, self.n, self.ground = gw, gh, n, ground
        r = self.rng = np.random.default_rng(seed)
        self.pos = np.stack([r.random(n) * gw, gh * (1.0 + 0.5 * r.random(n))], 1).astype(np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        self.tgt = self.pos.copy()
        self.has = np.zeros(n, bool)
        self.alpha = np.zeros(n, np.float32)
        self.energy = np.zeros(n, np.float32)
        self.bright = (0.55 + 0.30 * r.random(n)).astype(np.float32)
        self.ph = r.uniform(0, 6.28, n).astype(np.float32)
        self.cover = 0.0

    def update(self, dt, t, mask, luma=None, forces=(), impulses=()):
        gw, gh, n, r = self.gw, self.gh, self.n, self.rng
        ys, xs = np.nonzero(mask > 0.45)
        present = len(xs) > 20
        self.cover = len(xs) / float(gw * gh)

        if present:
            ti = np.clip(self.tgt.astype(np.int32), 0, [gw - 1, gh - 1])
            valid = self.has & (mask[ti[:, 1], ti[:, 0]] > 0.4)
            redo = ~valid | (r.random(n) < 0.03)
            m = int(redo.sum())
            if m:
                pick = r.integers(0, len(xs), m)
                self.tgt[redo, 0] = xs[pick] + r.random(m) - 0.5
                self.tgt[redo, 1] = ys[pick] + r.random(m) - 0.5
                self.has[redo] = True
            target_alpha = 1.0
        else:
            self.has[:] = False
            target_alpha = 0.0

        # spring towards target, gentle upward drift otherwise
        stiff = np.where(self.has, 30.0, 0.0).astype(np.float32)
        wmax = np.zeros(n, np.float32)
        acc = (self.tgt - self.pos) * stiff[:, None]
        acc[~self.has, 1] -= 3.0

        shimmer = np.stack([np.sin(self.pos[:, 1] * 0.21 + t * 1.3 + self.ph),
                            np.cos(self.pos[:, 0] * 0.19 + t * 1.1 + self.ph)], 1)
        acc += 14.0 * shimmer

        for fx, fy, s, R in forces:
            d = self.pos - np.array([fx, fy], np.float32)
            r2 = (d ** 2).sum(1)
            w = np.exp(-r2 / (2 * R * R)).astype(np.float32)
            acc += d / (np.sqrt(r2)[:, None] + 1e-3) * (w * s * 160.0)[:, None]
            wmax = np.maximum(wmax, w * min(1.0, abs(s)))
        acc -= (self.tgt - self.pos) * (stiff * 0.85 * wmax)[:, None]  # loosen the spring near forces

        for ix, iy, amp, R in impulses:
            d = self.pos - np.array([ix, iy], np.float32)
            dist = np.sqrt((d ** 2).sum(1)) + 1e-3
            fall = np.exp(-dist / R).astype(np.float32)
            self.vel += d / dist[:, None] * (amp * fall)[:, None]
            self.energy = np.maximum(self.energy, fall)

        self.vel += acc * dt
        self.vel *= np.exp(-np.where(self.has, 7.0, 1.5) * dt)[:, None]
        np.clip(self.vel, -140, 140, out=self.vel)
        self.pos += self.vel * dt
        self.alpha += (target_alpha - self.alpha) * min(1.0, dt * 4.0)
        self.energy *= np.exp(-2.0 * dt)

        b = self.bright * (0.8 + 0.2 * np.sin(t * 2.5 + self.ph)) + 0.4 * self.energy
        if luma is not None:
            xi = np.clip(np.rint(self.pos[:, 0]).astype(np.int32), 0, gw - 1)
            yi = np.clip(np.rint(self.pos[:, 1]).astype(np.int32), 0, gh - 1)
            b = b + 0.35 * (luma[yi, xi] - 0.45)
        fade = 1.0 - 0.55 * np.clip((self.pos[:, 1] - self.ground) / max(1, gh - self.ground), 0, 1)
        v = np.clip(b * self.alpha * fade, 0, 0.95).astype(np.float32)
        return self.pos[:, 0], self.pos[:, 1], v

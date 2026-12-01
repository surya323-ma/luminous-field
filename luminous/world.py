"""The generated night landscape: stars, moon, wind-swept tree, grass and weather."""
from __future__ import annotations

import math

import numpy as np
import cv2

from .config import WEATHER_MODES
from .util import splat


def wind_field(x, t, strength=1.0):
    gust = 0.75 + 0.25 * math.sin(t * 0.21)
    base = 0.65 * np.sin(x * 0.04 - t * 1.1) + 0.35 * np.sin(x * 0.11 - t * 2.3 + 1.1)
    return strength * (gust * base + 0.22 * math.sin(t * 0.63))


class Weather:
    """Rain, snow or fireflies drawn on top of the landscape."""

    def __init__(self, gw, gh, ground, seed=21):
        self.gw, self.gh, self.ground = gw, gh, ground
        self.rng = np.random.default_rng(seed)
        self.mode = "clear"
        self.set_mode("clear")

    def set_mode(self, mode):
        if mode not in WEATHER_MODES:
            mode = "clear"
        self.mode = mode
        r, gw, gh = self.rng, self.gw, self.gh
        n = {"clear": 0, "rain": int(gw * gh * 0.004), "snow": int(gw * gh * 0.006),
             "fireflies": max(20, int(gw * 0.3))}[mode]
        self.x = (r.random(n) * gw).astype(np.float32)
        self.y = (r.random(n) * gh).astype(np.float32)
        if mode == "fireflies":
            self.y = (gh * (0.40 + 0.40 * r.random(n))).astype(np.float32)
        self.v = r.random(n).astype(np.float32)
        self.ph = r.uniform(0, 6.28, n).astype(np.float32)

    def step(self, field, t, dt, wind):
        n = len(self.x)
        if n == 0:
            return
        gw, gh = self.gw, self.gh
        if self.mode == "rain":
            sway = wind_field(self.x, t, wind) * 9.0
            self.y += (75 + 60 * self.v) * dt
            self.x += (sway - 5) * dt
            for off, b in ((0, 0.6), (1, 0.42), (2, 0.26)):
                splat(field, self.x - (sway - 5) * 0.02 * off, self.y - off, b)
        elif self.mode == "snow":
            self.y += (6 + 9 * self.v) * dt
            self.x += (np.sin(t * 0.8 + self.ph) * 4 + wind_field(self.x, t, wind) * 8) * dt
            splat(field, self.x, self.y, 0.45 + 0.4 * self.v)
        else:  # fireflies
            self.x += np.sin(t * 0.5 + self.ph * 3) * 7 * dt
            self.y += np.cos(t * 0.4 + self.ph * 2) * 5 * dt
            blink = np.clip(np.sin(t * (1.0 + 2.0 * self.v) + self.ph), 0, 1) ** 2
            splat(field, self.x, self.y, 0.25 + 0.7 * blink)
            self.y = np.clip(self.y, gh * 0.30, self.ground + gh * 0.12)
        if self.mode in ("rain", "snow"):
            off = self.y > gh
            if off.any():
                self.y[off] -= gh + 2
                self.x[off] = self.rng.random(int(off.sum())) * gw
        self.x %= gw


class World:
    def __init__(self, gw, gh, seed=11):
        self.gw, self.gh = gw, gh
        self.ground = int(gh * 0.74)
        self.k = gh / 144.0
        self.weather = Weather(gw, gh, self.ground)
        self.reseed(seed)

    # ---- construction -------------------------------------------------
    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)
        self._stars()
        self._moon()
        self._tree()
        self._grass()

    def _stars(self):
        r, gw = self.rng, self.gw
        n = int(gw * self.ground * 0.010)
        self.s_x = r.integers(0, gw, n).astype(np.float32)
        self.s_y = (r.random(n) ** 1.3 * (self.ground - 6)).astype(np.float32)
        self.s_b = (0.25 + 0.55 * r.random(n)).astype(np.float32)
        self.s_ph = r.uniform(0, 6.28, n).astype(np.float32)
        self.s_sp = r.uniform(0.6, 3.0, n).astype(np.float32)

    def _moon(self):
        r, gw, gh = self.rng, self.gw, self.gh
        cx, cy, R = gw * 0.17, gh * 0.18, gh * 0.075
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        d = np.hypot(xx - cx, yy - cy)
        disc = np.clip((R - d) / 1.5, 0, 1)
        crater = cv2.resize(r.random((5, 5)).astype(np.float32), (gw, gh), interpolation=cv2.INTER_CUBIC)
        dots = (r.random((gh, gw)) < 0.88).astype(np.float32)
        body = disc * (0.50 + 0.35 * np.clip(crater, 0, 1)) * dots
        halo = np.exp(-(np.maximum(d - R, 0) / (R * 0.55)) ** 2) * 0.22 * (d > R)
        halo *= (r.random((gh, gw)) < 0.45)
        self.moon = np.maximum(body, halo).astype(np.float32)

    def _tree(self):
        r, gw, gh, g, k = self.rng, self.gw, self.gh, self.ground, self.k
        tx, height = gw * 0.82, gh * 0.62
        stack = [(tx, float(g), 0.0, height * 0.30, 0, max(3, int(4 * k)))]
        pts, tips = [], []
        max_depth = 5
        while stack:
            x, y, ang, L, depth, wd = stack.pop()
            n = max(3, int(L / 0.7))
            t = np.linspace(0, 1, n)
            bend = r.uniform(-0.2, 0.2) * L
            dx, dy = math.sin(ang), -math.cos(ang)
            px, py = -dy, dx
            cx = x + dx * L * t + px * bend * np.sin(t * math.pi)
            cy = y + dy * L * t + py * bend * np.sin(t * math.pi)
            for o in range(-(wd // 2), wd // 2 + 1):
                pts.append(np.stack([cx + px * o, cy + py * o, 0.55 + 0.35 * r.random(n)], 1))
            ex, ey = cx[-1], cy[-1]
            if depth >= max_depth or L < 4 * k:
                tips.append((ex, ey))
                continue
            if depth >= 2 and r.random() < 0.35:
                tips.append((ex, ey))
            for _ in range(2 if r.random() < 0.6 else 3):
                na = float(np.clip(ang + r.uniform(-0.9, 0.9), -1.8, 1.8))
                stack.append((ex, ey, na, L * r.uniform(0.66, 0.82), depth + 1, max(1, int(wd * 0.7))))
        wood = np.concatenate(pts).astype(np.float32)
        leaves = []
        for ex, ey in tips:
            m = 55
            lx = r.normal(ex, 3.4 * k, m)
            ly = r.normal(ey, 2.6 * k, m) + np.abs(r.normal(0, 1.2 * k, m))
            leaves.append(np.stack([lx, ly, 0.35 + 0.55 * r.random(m)], 1))
        crown = np.stack([r.normal(tx - 0.12 * gw, 0.16 * gw, 700), r.normal(g - 0.62 * gh, 0.07 * gh, 700),
                          0.3 + 0.5 * r.random(700)], 1)
        leaf = np.concatenate(leaves + [crown]).astype(np.float32) if leaves else crown.astype(np.float32)
        P = np.concatenate([wood, leaf])
        is_leaf = np.concatenate([np.zeros(len(wood)), np.ones(len(leaf))]).astype(np.float32)
        ok = (P[:, 0] > -3) & (P[:, 0] < gw + 3) & (P[:, 1] > -3) & (P[:, 1] < g + 4)
        P, is_leaf = P[ok], is_leaf[ok]
        self.t_x, self.t_y, self.t_b, self.t_leaf = P[:, 0], P[:, 1], P[:, 2], is_leaf
        height_f = np.clip((g - P[:, 1]) / g, 0, 1)
        self.t_w = (1.9 * height_f ** 1.8 + 0.5 * is_leaf).astype(np.float32)
        self.t_ph = r.uniform(0, 6.28, len(P)).astype(np.float32)
        self.t_sp = r.uniform(1.5, 4.0, len(P)).astype(np.float32)

    def _grass(self):
        r, gw, gh, g, k = self.rng, self.gw, self.gh, self.ground, self.k
        n = int(gw * (gh - g) * 0.55)
        bx = r.random(n) * gw
        by = g - 4 + r.random(n) ** 0.85 * (gh - g + 4)
        d = np.clip((by - (g - 4)) / (gh - g + 4), 0, 1)
        h = (4 + r.random(n) * 10) * (0.7 + 0.9 * d) * k
        h *= np.where(r.random(n) < 0.08, 1.6, 1.0)
        h = np.maximum(2, h.astype(np.int32))
        patch = cv2.resize(r.random((7, 14)).astype(np.float32), (gw, gh), interpolation=cv2.INTER_CUBIC)
        keep = r.random(n) < np.clip(0.18 + patch[np.clip(by.astype(int), 0, gh - 1),
                                                   np.clip(bx.astype(int), 0, gw - 1)] * 1.1, 0, 1)
        bx, by, d, h = bx[keep], by[keep], d[keep], h[keep]
        n = len(bx)
        bl = np.repeat(np.arange(n), h)
        step = np.arange(len(bl)) - np.repeat(np.cumsum(h) - h, h)
        frac = (step / h[bl]).astype(np.float32)
        base = (0.16 + 0.3 * d) * (0.55 + 0.45 * r.random(n))
        self.g_x = bx[bl].astype(np.float32)
        self.g_y = (by[bl] - step).astype(np.float32)
        self.g_frac = frac
        self.g_b = np.clip(base[bl] + 0.34 * frac ** 1.5, 0, 0.72).astype(np.float32)
        self.g_amp = ((0.8 + 1.4 * r.random(n)) * (0.6 + 0.6 * d))[bl].astype(np.float32)
        self.g_ph = r.uniform(0, 6.28, n)[bl].astype(np.float32)
        self.g_sp = r.uniform(1.0, 3.2, n)[bl].astype(np.float32)

    # ---- per-frame ----------------------------------------------------
    def frame(self, t, dt, forces=(), wind=1.0):
        gw, gh, k = self.gw, self.gh, self.k
        E = np.zeros((gh, gw), np.float32)
        twinkle = 0.3 + 0.7 * (0.5 + 0.5 * np.sin(t * self.s_sp + self.s_ph)) ** 3
        splat(E, self.s_x, self.s_y, self.s_b * twinkle)
        np.maximum(E, self.moon * (0.92 + 0.08 * math.sin(t * 0.5)), out=E)

        dx = wind_field(self.t_x, t, wind) * 2.3 * k * self.t_w \
            + self.t_leaf * 0.7 * k * np.sin(t * self.t_sp + self.t_ph)
        dy = self.t_leaf * 0.5 * np.cos(t * self.t_sp * 0.8 + self.t_ph)
        shimmer = 0.72 + 0.28 * np.sin(t * self.t_sp * 1.7 + self.t_ph * 2)
        wg = wind_field(self.g_x, t, wind) + 0.5 * np.sin(t * self.g_sp + self.g_ph)
        gdx = wg * self.g_amp * 1.6 * k * self.g_frac ** 1.3

        for fx, fy, s, R in forces:
            if s <= 0:
                continue
            ddx = self.g_x - fx
            gdx += np.sign(ddx) * np.exp(-(ddx ** 2 + (self.g_y - fy) ** 2) / (2 * R * R)) * s * 5 * self.g_frac
            tdx = self.t_x - fx
            dx += np.sign(tdx) * np.exp(-(tdx ** 2 + (self.t_y - fy) ** 2) / (2 * R * R)) * s * 4 * (0.3 + 0.5 * self.t_w)

        splat(E, self.t_x + dx, self.t_y + dy, self.t_b * shimmer)
        sparkle = self.g_b * (0.85 + 0.15 * np.sin(t * self.g_sp * 2 + self.g_ph))
        splat(E, self.g_x + gdx, self.g_y, sparkle)
        self.weather.step(E, t, dt, wind)
        return E

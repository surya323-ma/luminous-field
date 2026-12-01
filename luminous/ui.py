"""Heads-up display: status bar, key chips, toasts, camera preview and help sheet."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import APP_NAME, VERSION

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (240, 238, 235)
DIM = (170, 165, 160)
PANEL = (22, 16, 14)


def put(img, s, org, scale=0.45, color=INK, thick=1, shadow=True):
    x, y = int(org[0]), int(org[1])
    if shadow:
        cv2.putText(img, s, (x + 1, y + 1), FONT, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def text_w(s, scale=0.45, thick=1):
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


def rrect(img, p0, p1, color=PANEL, alpha=0.55, r=9, border=None):
    h_img, w_img = img.shape[:2]
    x0, y0 = max(0, int(p0[0])), max(0, int(p0[1]))
    x1, y1 = min(w_img, int(p1[0])), min(h_img, int(p1[1]))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    roi = img[y0:y1, x0:x1]
    h, w = roi.shape[:2]
    r = min(r, h // 2, w // 2)
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    sel = mask > 0
    roi[sel] = (roi[sel] * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)
    if border is not None:
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        roi[edge] = (roi[edge] * 0.4 + np.array(border, np.float32) * 0.6).astype(np.uint8)


def chip(img, x, y, key, label, accent, h=24):
    kw = text_w(key, 0.42, 1) + 12
    lw = text_w(label, 0.42, 1)
    rrect(img, (x, y), (x + kw + lw + 20, y + h), PANEL, 0.6, 8)
    rrect(img, (x + 4, y + 4), (x + 4 + kw, y + h - 4), accent, 0.85, 6)
    put(img, key, (x + 10, y + h - 8), 0.42, (15, 12, 10), 1, shadow=False)
    put(img, label, (x + kw + 12, y + h - 8), 0.42, INK)
    return x + kw + lw + 28


@dataclass
class HudState:
    fps: float = 0.0
    particles: int = 0
    palette: str = ""
    weather: str = ""
    mode: str = "DEMO"
    recording: bool = False
    paused: bool = False
    gestures_on: bool = True
    wind: float = 1.0
    cover: float = 0.0
    labels: list = field(default_factory=list)  # (px, py, text)
    preview: np.ndarray | None = None
    show_preview: bool = True
    show_help: bool = False


HELP_KEYS = [
    ("P", "Next colour palette"), ("W", "Cycle weather"), ("G", "Gestures on / off"),
    ("N", "Grow a new tree"), ("X", "Clear light drawings"), ("+ / -", "Wind strength"),
    ("V", "Camera preview"), ("TAB", "Hide / show interface"), ("SPACE", "Pause"),
    ("S", "Save screenshot"), ("R", "Start / stop recording"), ("C", "Switch camera"),
    ("M", "Mirror camera"), ("F", "Fullscreen"), ("Q / ESC", "Quit"),
]
HELP_GESTURES = [
    ("OPEN palm", "gust - pushes grass, tree and particles away"),
    ("FIST", "gather - pulls particles into your hand"),
    ("PINCH", "draw - leaves a trail of light in the air"),
    ("POINT", "orb - a small attractor at your fingertip"),
    ("CLAP", "shockwave - bursts the silhouette outwards"),
    ("MOUSE", "left drag = draw, right hold = gust"),
]


class HUD:
    def __init__(self, accent):
        self.accent = accent
        self.toasts = []

    def toast(self, msg, dur=2.2):
        self.toasts = [(msg, time.time() + dur, dur)]

    def draw(self, img, st: HudState):
        H, W = img.shape[:2]
        a = self.accent
        for px, py, label in st.labels:
            tw = text_w(label, 0.4, 1)
            rrect(img, (px - tw / 2 - 7, py - 15), (px + tw / 2 + 7, py + 5), PANEL, 0.6, 7, a)
            put(img, label, (px - tw / 2, py), 0.4, INK)

        dot = {"LIVE": (90, 220, 120), "DEMO": (60, 190, 255)}.get(st.mode, (70, 70, 240))
        title = f"{APP_NAME.upper()}"
        w1 = text_w(title, 0.5, 1) + 66 + text_w(st.mode, 0.4, 1)
        rrect(img, (12, 12), (12 + w1, 42), PANEL, 0.6, 10)
        cv2.circle(img, (28, 27), 5, dot, -1, cv2.LINE_AA)
        put(img, title, (42, 32), 0.5, INK)
        put(img, st.mode, (42 + text_w(title, 0.5, 1) + 12, 32), 0.4, DIM)

        info = f"{st.fps:4.0f} fps   {st.particles // 1000}k particles"
        w2 = text_w(info, 0.42, 1) + 24
        rrect(img, (W - 12 - w2, 12), (W - 12, 42), PANEL, 0.6, 10)
        put(img, info, (W - 12 - w2 + 12, 32), 0.42, INK)

        if st.recording and int(time.time() * 2) % 2 == 0:
            cv2.circle(img, (W // 2 - 26, 27), 6, (60, 60, 240), -1, cv2.LINE_AA)
        if st.recording:
            put(img, "REC", (W // 2 - 14, 32), 0.5, (230, 230, 255), 1)
        if st.paused:
            put(img, "PAUSED", (W // 2 - 32, 66), 0.55, (200, 230, 255), 1)

        x, y = 12, H - 36
        x = chip(img, x, y, "P", st.palette, a)
        x = chip(img, x, y, "W", st.weather, a)
        x = chip(img, x, y, "G", "gestures " + ("on" if st.gestures_on else "off"), a)
        chip(img, x, y, "H", "help", a)

        if st.show_preview and st.preview is not None:
            ph, pw = st.preview.shape[:2]
            x0, y0 = W - pw - 14, H - ph - 14
            if x0 > 0 and y0 > 50:
                rrect(img, (x0 - 4, y0 - 24), (x0 + pw + 4, y0 + ph + 4), PANEL, 0.7, 8, a)
                put(img, "CAMERA" if st.mode == "LIVE" else "SIMULATED INPUT", (x0 + 4, y0 - 8), 0.38, DIM)
                img[y0:y0 + ph, x0:x0 + pw] = st.preview

        now = time.time()
        self.toasts = [t for t in self.toasts if t[1] > now]
        for msg, until, dur in self.toasts:
            al = float(np.clip((until - now) / 0.5, 0, 1))
            tw = text_w(msg, 0.55, 1)
            rrect(img, (W / 2 - tw / 2 - 16, H - 84), (W / 2 + tw / 2 + 16, H - 52), PANEL, 0.7 * al, 10)
            put(img, msg, (W / 2 - tw / 2, H - 62), 0.55, tuple(int(c * al) for c in INK))

        if st.show_help:
            self._help(img, W, H)

    def _help(self, img, W, H):
        a = self.accent
        pw = min(W - 40, 640)
        rows = max(len(HELP_KEYS) // 2 + len(HELP_KEYS) % 2, 1)
        ph = 70 + rows * 24 + 36 + len(HELP_GESTURES) * 22 + 20
        x0, y0 = (W - pw) // 2, max(50, (H - ph) // 2)
        rrect(img, (x0, y0), (x0 + pw, y0 + ph), (14, 10, 9), 0.88, 14, a)
        put(img, f"{APP_NAME}  v{VERSION}", (x0 + 22, y0 + 34), 0.65, INK, 1)
        put(img, "KEYBOARD", (x0 + 22, y0 + 62), 0.4, a)
        half = (len(HELP_KEYS) + 1) // 2
        for i, (k, d) in enumerate(HELP_KEYS):
            cx = x0 + 22 + (i // half) * (pw // 2)
            cy = y0 + 88 + (i % half) * 24
            put(img, k, (cx, cy), 0.42, a, 1)
            put(img, d, (cx + 82, cy), 0.42, INK)
        gy = y0 + 88 + half * 24 + 14
        put(img, "GESTURES", (x0 + 22, gy), 0.4, a)
        for i, (k, d) in enumerate(HELP_GESTURES):
            cy = gy + 24 + i * 22
            put(img, k, (x0 + 22, cy), 0.42, a, 1)
            put(img, d, (x0 + 120, cy), 0.42, INK)

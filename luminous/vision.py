"""Observation sources: a threaded webcam pipeline and a scripted demo source."""
from __future__ import annotations

import math
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

from .util import HAND_LINKS

BASE = "https://storage.googleapis.com/mediapipe-models/"
MODEL_FILES = {
    "segmenter": ("selfie_segmenter.tflite",
                  BASE + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
    "hands": ("hand_landmarker.task",
              BASE + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
}
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


@dataclass
class HandObs:
    pts: np.ndarray  # (21, 2) in grid coordinates
    conf: float = 1.0


@dataclass
class Observation:
    mask: np.ndarray
    luma: np.ndarray
    hands: list = field(default_factory=list)
    preview: np.ndarray | None = None
    live: bool = False
    fps: float = 0.0


def fit_geometry(gw, gh, fw, fh):
    """Where the camera frame lands on the particle grid: (ox, oy, width, height)."""
    Hg = gh * 0.88
    Wg = fw * Hg / fh
    return (gw - Wg) / 2.0, gh * 0.05, Wg, Hg


# --------------------------------------------------------------------------
# Demo source
# --------------------------------------------------------------------------
def synth_hand(cx, cy, s, gesture):
    """21 plausible landmarks for open / fist / pinch / point (used by the demo)."""
    p = np.zeros((21, 2), np.float32)
    p[0] = (cx, cy + s)
    fingers = {5: (-0.45, 1.0), 9: (-0.15, 1.1), 13: (0.15, 1.0), 17: (0.42, 0.8)}
    extended = {"open": (1, 1, 1, 1), "fist": (0, 0, 0, 0), "pinch": (0, 1, 1, 1), "point": (1, 0, 0, 0)}[gesture]
    for (base, (ox, length)), ext in zip(fingers.items(), extended):
        b = np.array([cx + ox * s, cy], np.float32)
        d = np.array([ox * 0.3, -1.0], np.float32)
        d /= np.linalg.norm(d)
        seg = 0.55 * s * length
        p[base] = b
        if ext:
            for j in range(1, 4):
                p[base + j] = b + d * seg * j
        else:
            p[base + 1] = b + d * 0.35 * s
            p[base + 2] = b + d * 0.35 * s + np.array([0, 0.3 * s], np.float32)
            p[base + 3] = b + np.array([ox * 0.1 * s, 0.5 * s], np.float32)
    th0 = np.array([cx - 0.55 * s, cy + 0.6 * s], np.float32)
    if gesture == "pinch":
        p[8] = (cx - 0.25 * s, cy - 0.55 * s)
        p[6] = p[5] + (p[8] - p[5]) * 0.4
        p[7] = p[5] + (p[8] - p[5]) * 0.75
        tip = p[8] + np.array([0.04 * s, 0.03 * s], np.float32)
    elif gesture == "fist":
        tip = np.array([cx + 0.1 * s, cy + 0.35 * s], np.float32)
    else:
        tip = np.array([cx - 1.0 * s, cy + 0.1 * s], np.float32)
    for j in range(1, 5):
        p[j] = th0 + (tip - th0) * (j / 4.0)
    return p


class DemoSource:
    """A scripted figure plus hands that cycle through every gesture (period 20 s)."""
    live = False

    def __init__(self, gw, gh, pip=(240, 135)):
        self.gw, self.gh, self.pip = gw, gh, pip
        self.accent = (255, 120, 60)

    def _figure(self, t):
        gw, gh = self.gw, self.gh
        m = np.zeros((gh, gw), np.uint8)
        cx = int(gw * (0.46 + 0.05 * math.sin(t * 0.35)))
        feet = int(gh * 0.86)
        H = int(gh * 0.5)
        neck = (cx, feet - int(H * 0.88))
        hip = (cx, feet - int(H * 0.46))
        cv2.circle(m, (cx, feet - H - int(H * 0.02)), max(3, int(H * 0.105)), 255, -1)
        cv2.line(m, neck, hip, 255, max(4, int(H * 0.14)))
        for sx in (-1, 1):
            cv2.line(m, hip, (cx + sx * int(H * 0.09), feet), 255, max(3, int(H * 0.09)))
        a = 0.7 + 0.5 * math.sin(t * 2.6)
        hand = (neck[0] + int(math.sin(a) * H * 0.38), neck[1] - int(math.cos(a) * H * 0.3))
        cv2.line(m, (neck[0] + int(H * 0.09), neck[1] + 2), hand, 255, max(3, int(H * 0.085)))
        cv2.line(m, (neck[0] - int(H * 0.09), neck[1] + 2), (cx - int(H * 0.15), hip[1]), 255, max(3, int(H * 0.085)))
        return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.8)

    def _hands(self, t):
        gw, gh = self.gw, self.gh
        s = 0.085 * gh
        ph = t % 20.0
        hands = []
        if ph < 5:
            hands.append(synth_hand(gw * 0.26, gh * (0.45 + 0.06 * math.sin(ph * 2)), s, "open"))
        elif ph < 10:
            hands.append(synth_hand(gw * 0.26, gh * 0.5, s, "fist"))
        elif ph < 15:
            a = (ph - 10) * 1.6
            hands.append(synth_hand(gw * 0.66 + math.cos(a) * gh * 0.12, gh * 0.4 + math.sin(a) * gh * 0.12, s, "pinch"))
        else:
            if ph < 17.4:
                f = 1.0
            elif ph < 18.2:
                f = 1.0 - (ph - 17.4) / 0.8 * 0.95
            else:
                f = min(1.0, 0.05 + (ph - 18.2) / 1.2)
            hands.append(synth_hand(gw * (0.5 - 0.24 * f), gh * 0.45, s, "open"))
            hands.append(synth_hand(gw * (0.5 + 0.24 * f), gh * 0.45, s, "open"))
        return [HandObs(h, 1.0) for h in hands]

    def observe(self, t) -> Observation:
        mask = self._figure(t)
        hands = self._hands(t)
        pw, ph = self.pip
        pv = np.full((ph, pw, 3), (28, 22, 20), np.uint8)
        mk = cv2.resize(mask, (pw, ph)) > 0.5
        pv[mk] = np.array(self.accent, np.uint8)
        sx, sy = pw / self.gw, ph / self.gh
        for h in hands:
            for a, b in HAND_LINKS:
                cv2.line(pv, (int(h.pts[a, 0] * sx), int(h.pts[a, 1] * sy)),
                         (int(h.pts[b, 0] * sx), int(h.pts[b, 1] * sy)), (255, 255, 255), 1, cv2.LINE_AA)
        return Observation(mask, 0.45 + 0.1 * mask, hands, pv, live=False, fps=0.0)

    def next_camera(self):
        pass

    def stop(self):
        pass


# --------------------------------------------------------------------------
# Live camera
# --------------------------------------------------------------------------
def _fetch(key):
    name, url = MODEL_FILES[key]
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"[info] downloading {name} (one time)...")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


class CameraSource(threading.Thread):
    """Grabs frames, segments the person and tracks hands on a background thread."""

    def __init__(self, gw, gh, pip, index=0, mirror=True, invert=False):
        super().__init__(daemon=True)
        self.gw, self.gh, self.pip = gw, gh, pip
        self.index, self.mirror, self.invert = index, mirror, invert
        self.accent = (255, 120, 60)
        self.lock = threading.Lock()
        self.obs = None
        self.running = True
        self._switch = False
        self.cap = None
        self.seg = self.hdet = self.bg = self.mp = None
        self.n = 0
        self._fps = 0.0
        self._hands_cache = []
        self._votes = []
        self._warned = set()
        self._init_models()

    # -- models ---------------------------------------------------------
    def _init_models(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            self.mp = mp
        except Exception as e:  # noqa: BLE001
            print("[warn] mediapipe unavailable:", e)
            mp = mpt = vision = None
        if self.mp is not None:
            try:
                opts = vision.ImageSegmenterOptions(
                    base_options=mpt.BaseOptions(model_asset_path=_fetch("segmenter")),
                    running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True,
                    output_category_mask=False)
                self.seg = vision.ImageSegmenter.create_from_options(opts)
                print("[info] person segmentation ready")
            except Exception as e:  # noqa: BLE001
                print("[warn] segmentation unavailable:", e)
            try:
                opts = vision.HandLandmarkerOptions(
                    base_options=mpt.BaseOptions(model_asset_path=_fetch("hands")),
                    running_mode=vision.RunningMode.IMAGE, num_hands=2)
                self.hdet = vision.HandLandmarker.create_from_options(opts)
                print("[info] hand tracking ready")
            except Exception as e:  # noqa: BLE001
                print("[warn] hand tracking unavailable:", e)
        if self.seg is None:
            print("[warn] using background subtraction - step out of frame for ~2 s at start.")
            self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)

    # -- camera ---------------------------------------------------------
    def _open(self, idx):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for be in backends:
            try:
                cap = cv2.VideoCapture(idx, be)
            except Exception:  # noqa: BLE001
                continue
            if not cap.isOpened():
                cap.release()
                continue
            for size in ((1280, 720), (640, 480)):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
                for _ in range(40):  # some webcams need ~2 s to warm up
                    ok, f = cap.read()
                    if ok and f is not None:
                        return cap
                    time.sleep(0.05)
            cap.release()
        return None

    def next_camera(self):
        pass

    def stop(self):
        pass


# --------------------------------------------------------------------------
# Live camera
# --------------------------------------------------------------------------
def _fetch(key):
    name, url = MODEL_FILES[key]
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"[info] downloading {name} (one time)...")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


class CameraSource(threading.Thread):
    """Grabs frames, segments the person and tracks hands on a background thread."""

    def __init__(self, gw, gh, pip, index=0, mirror=True, invert=False):
        super().__init__(daemon=True)
        self.gw, self.gh, self.pip = gw, gh, pip
        self.index, self.mirror, self.invert = index, mirror, invert
        self.accent = (255, 120, 60)
        self.lock = threading.Lock()
        self.obs = None
        self.running = True
        self._switch = False
        self.cap = None
        self.seg = self.hdet = self.bg = self.mp = None
        self.n = 0
        self._fps = 0.0
        self._hands_cache = []
        self._votes = []
        self._warned = set()
        self._init_models()

    # -- models ---------------------------------------------------------
    def _init_models(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            self.mp = mp
        except Exception as e:  # noqa: BLE001
            print("[warn] mediapipe unavailable:", e)
            mp = mpt = vision = None
        if self.mp is not None:
            try:
                opts = vision.ImageSegmenterOptions(
                    base_options=mpt.BaseOptions(model_asset_path=_fetch("segmenter")),
                    running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True,
                    output_category_mask=False)
                self.seg = vision.ImageSegmenter.create_from_options(opts)
                print("[info] person segmentation ready")
            except Exception as e:  # noqa: BLE001
                print("[warn] segmentation unavailable:", e)
            try:
                opts = vision.HandLandmarkerOptions(
                    base_options=mpt.BaseOptions(model_asset_path=_fetch("hands")),
                    running_mode=vision.RunningMode.IMAGE, num_hands=2)
                self.hdet = vision.HandLandmarker.create_from_options(opts)
                print("[info] hand tracking ready")
            except Exception as e:  # noqa: BLE001
                print("[warn] hand tracking unavailable:", e)
        if self.seg is None:
            print("[warn] using background subtraction - step out of frame for ~2 s at start.")
            self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)

    # -- camera ---------------------------------------------------------
    def _open(self, idx):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for be in backends:
            try:
                cap = cv2.VideoCapture(idx, be)
            except Exception:  # noqa: BLE001
                continue
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            for _ in range(10):
                ok, f = cap.read()
                if ok and f is not None and f.mean() > 1:
                    return cap
                time.sleep(0.03)
            cap.release()
        return None

    def next_camera(self):
        self._switch = True

    def latest(self):
        with self.lock:
            return self.obs

    def stop(self):
        self.running = False
        self.join(timeout=1.5)

    def _warn(self, tag, e):
        if tag not in self._warned:
            self._warned.add(tag)
            print(f"[warn] {tag} error: {e}")

    # -- vision ---------------------------------------------------------
    def _segment(self, small):
        if self.seg is not None:
            rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            masks = self.seg.segment(img).confidence_masks
            m = np.array(masks[1 if len(masks) > 1 else 0].numpy_view(), dtype=np.float32)
            m = np.squeeze(m)
            if m.ndim != 2:
                m = m.reshape(small.shape[0], small.shape[1])
            if len(masks) == 1 and len(self._votes) < 12:  # detect an inverted (background) mask
                border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
                self._votes.append(border > 0.7)
                if len(self._votes) == 12 and sum(self._votes) > 8:
                    self.invert = not self.invert
                    print("[info] mask looked inverted - flipped automatically")
            return 1.0 - m if self.invert else m
        fg = self.bg.apply(small)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.dilate(fg, np.ones((5, 5), np.uint8))
        return cv2.GaussianBlur(fg.astype(np.float32) / 255, (0, 0), 2.0)

    def _detect_hands(self, frame):
        if self.hdet is None:
            return []
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(cv2.resize(frame, (320, int(320 * h / w))), cv2.COLOR_BGR2RGB))
        res = self.hdet.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        return [np.array([(l.x, l.y) for l in lm], np.float32) for lm in res.hand_landmarks]

    def _preview(self, frame, mask, hands_n):
        pw, ph = self.pip
        h, w = frame.shape[:2]
        asp = pw / ph
        cw, ch = (h * asp, float(h)) if w / h > asp else (float(w), w / asp)
        x0, y0 = (w - cw) / 2, (h - ch) / 2
        pv = cv2.resize(frame[int(y0):int(y0 + ch), int(x0):int(x0 + cw)], (pw, ph), interpolation=cv2.INTER_AREA)
        mh, mw = mask.shape
        mc = mask[int(y0 / h * mh):max(int((y0 + ch) / h * mh), 1), int(x0 / w * mw):max(int((x0 + cw) / w * mw), 1)]
        fg = cv2.resize(mc, (pw, ph)) > 0.5
        if fg.any():
            pv[fg] = (pv[fg] * 0.55 + np.array(self.accent, np.float32) * 0.45).astype(np.uint8)
        for pts in hands_n:
            q = [(int((p[0] * w - x0) / cw * pw), int((p[1] * h - y0) / ch * ph)) for p in pts]
            for a, b in HAND_LINKS:
                cv2.line(pv, q[a], q[b], (255, 255, 255), 1, cv2.LINE_AA)
        return pv

    # -- main loop ------------------------------------------------------
    def run(self):
        fails, last = 0, time.perf_counter()
        while self.running:
            if self.cap is None or self._switch:
                if self._switch and self.cap is not None:
                    self.cap.release()
                    self.cap = None
                    self.index = (self.index + 1) % 4
                self._switch = False
                for idx in [self.index] + [i for i in range(4) if i != self.index]:
                    cap = self._open(idx)
                    if cap is not None:
                        self.cap, self.index = cap, idx
                        print(f"[info] camera {idx} opened")
                        break
                if self.cap is None:
                    with self.lock:
                        self.obs = None
                    print("[warn] no camera found - retrying (close other apps that use it)")
                    time.sleep(2.0)
                    continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 30:
                    self.cap.release()
                    self.cap = None
                    fails = 0
                    with self.lock:
                        self.obs = None
                time.sleep(0.03)
                continue
            try:
                fails = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                sw = 256
                sh = int(sw * h / w)
                small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
                try:
                    m = self._segment(small)
                except Exception as e:  # noqa: BLE001
                    self._warn("segmentation", e)
                    m = np.zeros((sh, sw), np.float32)
                if self.n % 2 == 0:
                    try:
                        self._hands_cache = self._detect_hands(frame)
                    except Exception as e:  # noqa: BLE001
                        self._warn("hands", e)
                        self._hands_cache = []
                self.n += 1
                ox, oy, Wg, Hg = fit_geometry(self.gw, self.gh, w, h)
                A = np.array([[Wg / sw, 0, ox], [0, Hg / sh, oy]], np.float32)
                grid_mask = cv2.GaussianBlur(cv2.warpAffine(m, A, (self.gw, self.gh)), (0, 0), 0.8)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
                grid_luma = cv2.warpAffine(gray, A, (self.gw, self.gh))
                hands = []
                for p in self._hands_cache:
                    size = float(np.hypot((p[9, 0] - p[0, 0]) * w, (p[9, 1] - p[0, 1]) * h)) / w
                    conf = 0.35 + 0.65 * float(np.clip((size - 0.04) / 0.10, 0, 1))
                    g = np.stack([ox + p[:, 0] * Wg, oy + p[:, 1] * Hg], 1).astype(np.float32)
                    hands.append(HandObs(g, conf))
                now = time.perf_counter()
                self._fps = 0.9 * self._fps + 0.1 / max(1e-3, now - last)
                last = now
                obs = Observation(grid_mask, grid_luma, hands, self._preview(frame, m, self._hands_cache),
                                  live=True, fps=self._fps)
                with self.lock:
                    self.obs = obs
            except Exception as e:  # noqa: BLE001
                self._warn("frame", e)
                time.sleep(0.03)
        if self.cap is not None:
            self.cap.release()

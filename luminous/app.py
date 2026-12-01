"""Main application loop tying vision, simulation, rendering and UI together."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .capture import Capture
from .config import APP_NAME, PALETTES, PALETTE_ORDER, WEATHER_MODES, Settings, accent_bgr, parse_args
from .gestures import GestureEngine, draw_hand_layer
from .particles import Swarm
from .render import Colorizer, Renderer
from .ui import HUD, HudState
from .vision import CameraSource, DemoSource
from .world import World

WIN = APP_NAME


class App:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        gw, gh = cfg.gw, cfg.gh
        self.world = World(gw, gh, cfg.seed)
        self.world.weather.set_mode(cfg.weather)
        self.swarm = Swarm(gw, gh, cfg.particles, self.world.ground)
        self.rng = np.random.default_rng(99)
        self.gest = GestureEngine(self.world.k, self.rng)
        self.colors = Colorizer(gw, gh, cfg.palette)
        self.renderer = Renderer(gw, gh, cfg.cell)
        self.capture = Capture(cfg.out_dir)
        self.palette = cfg.palette
        self.hud = HUD(accent_bgr(self.palette))
        self.hud_on = cfg.hud
        self.preview_on = cfg.preview
        self.help_on = False
        self.gestures_on = True
        self.paused = False
        self.wind = 1.0
        self.fullscreen = cfg.fullscreen
        self.mirror = cfg.mirror
        self.m_ema = np.zeros((gh, gw), np.float32)
        self.field = np.zeros((gh, gw), np.float32)
        self.last_labels = []
        self.last_obs = None
        self.mouse = [0, 0, False, False]
        pw = min(240, int(self.renderer.W * 0.26))
        pip = (pw, int(pw * 9 / 16))
        self.demo = DemoSource(gw, gh, pip)
        self.cam = None
        if not cfg.demo:
            self.cam = CameraSource(gw, gh, pip, cfg.camera, cfg.mirror, cfg.invert)
            self.cam.start()
        self._sync_accent()

    # ------------------------------------------------------------------
    def _sync_accent(self):
        acc = accent_bgr(self.palette)
        self.hud.accent = acc
        self.demo.accent = acc
        if self.cam is not None:
            self.cam.accent = acc

    def _observe(self, t):
        if self.cam is None:
            return self.demo.observe(t), "DEMO"
        obs = self.cam.latest()
        if obs is None:
            return self.demo.observe(t), "NO CAMERA"
        return obs, "LIVE"

    def _pointer(self):
        x, y, left, right = self.mouse
        if left:
            return (x / self.cfg.cell, y / self.cfg.cell, "left")
        if right:
            return (x / self.cfg.cell, y / self.cfg.cell, "right")
        return None

    def compose(self, obs, t, dt):
        gw, gh = self.cfg.gw, self.cfg.gh
        m = obs.mask
        if m.mean() < 0.004:
            self.m_ema *= 0.8
        else:
            self.m_ema = 0.45 * self.m_ema + 0.55 * m
        out = self.gest.update(dt, obs.hands, self._pointer(), self.gestures_on)
        if out.event == "CLAP":
            self.hud.toast("Shockwave!", 1.2)

        E = self.world.frame(t, dt, out.forces, self.wind)
        sx, sy, sv = self.swarm.update(dt, t, self.m_ema, obs.luma, out.forces, out.impulses)
        P = np.zeros((gh, gw), np.float32)
        from .util import splat
        splat(P, sx, sy, sv)
        if self.m_ema.max() > 0.02:
            blur = cv2.GaussianBlur(self.m_ema, (0, 0), 1.2)
            E *= 1 - 0.75 * np.clip(blur * 1.5, 0, 1)
        H = np.zeros((gh, gw), np.float32)
        draw_hand_layer(H, out.hands, t, self.rng)
        T = np.zeros((gh, gw), np.float32)
        self.gest.trail.draw(T)
        field = np.maximum(np.maximum(E * 1.3, P), np.maximum(H, T))
        field *= 0.9 + 0.1 * self.rng.random((gh, gw), dtype=np.float32)
        self.last_labels = out.labels
        return field

    # ------------------------------------------------------------------
    def _on_mouse(self, event, x, y, flags, _):
        self.mouse[0], self.mouse[1] = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse[2] = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.mouse[2] = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.mouse[3] = True
        elif event == cv2.EVENT_RBUTTONUP:
            self.mouse[3] = False

    def _key(self, k, art):
        if k in (27, ord("q")):
            return False
        if k == ord("p"):
            self.palette = PALETTE_ORDER[(PALETTE_ORDER.index(self.palette) + 1) % len(PALETTE_ORDER)]
            self.colors.set_palette(self.palette)
            self._sync_accent()
            self.hud.toast("Palette: " + PALETTES[self.palette].label)
        elif k == ord("w"):
            modes = list(WEATHER_MODES)
            nxt = modes[(modes.index(self.world.weather.mode) + 1) % len(modes)]
            self.world.weather.set_mode(nxt)
            self.hud.toast("Weather: " + nxt)
        elif k == ord("g"):
            self.gestures_on = not self.gestures_on
            self.hud.toast("Gestures " + ("on" if self.gestures_on else "off"))
        elif k == ord("n"):
            self.world.reseed(int(self.rng.integers(0, 10 ** 6)))
            self.hud.toast("A new tree grows")
        elif k == ord("x"):
            self.gest.trail.clear()
            self.hud.toast("Cleared")
        elif k in (ord("+"), ord("=")):
            self.wind = min(2.5, self.wind + 0.2)
            self.hud.toast(f"Wind {self.wind:.1f}x")
        elif k in (ord("-"), ord("_")):
            self.wind = max(0.0, self.wind - 0.2)
            self.hud.toast(f"Wind {self.wind:.1f}x")
        elif k == ord("v"):
            self.preview_on = not self.preview_on
        elif k == 9:
            self.hud_on = not self.hud_on
        elif k == 32:
            self.paused = not self.paused
        elif k == ord("h"):
            self.help_on = not self.help_on
        elif k == ord("s"):
            self.hud.toast("Saved " + self.capture.screenshot(art), 2.6)
        elif k == ord("r"):
            msg, _ = self.capture.toggle_record(art)
            self.hud.toast(msg, 2.6)
        elif k == ord("c") and self.cam is not None:
            self.cam.next_camera()
            self.hud.toast("Switching camera...")
        elif k == ord("m") and self.cam is not None:
            self.mirror = not self.mirror
            self.cam.mirror = self.mirror
            self.hud.toast("Mirror " + ("on" if self.mirror else "off"))
        elif k == ord("f"):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        return True

    def _hud_state(self, mode, fps, obs):
        st = HudState(
            fps=fps, particles=self.swarm.n, palette=PALETTES[self.palette].label,
            weather=self.world.weather.mode, mode=mode, recording=self.capture.recording,
            paused=self.paused, gestures_on=self.gestures_on, wind=self.wind,
            labels=[(x * self.cfg.cell, y * self.cfg.cell, s) for x, y, s in self.last_labels],
            preview=obs.preview, show_preview=self.preview_on, show_help=self.help_on)
        return st

    # ------------------------------------------------------------------
    def run(self):
        cfg = self.cfg
        snap_path, snap_frames = "", 0
        if cfg.snapshot:
            snap_path, _, n = cfg.snapshot.rpartition(":")
            snap_path, snap_frames = (snap_path, int(n)) if snap_path else (cfg.snapshot, 90)
        else:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN, self.renderer.W, self.renderer.H)
            cv2.setMouseCallback(WIN, self._on_mouse)
            if self.fullscreen:
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            self.hud.toast("Press H for help", 3.5)
        t, last, fps, n = 0.0, time.perf_counter(), 30.0, 0
        try:
            while True:
                now = time.perf_counter()
                dt = 1 / 30.0 if snap_path else float(np.clip(now - last, 0.001, 0.05))
                fps = 0.92 * fps + 0.08 / max(1e-3, now - last) if not snap_path else 30.0
                last = now
                if not self.paused:
                    t += dt
                obs, mode = self._observe(t)
                self.last_obs = obs
                if not self.paused:
                    self.field = self.compose(obs, t, dt)
                art = self.renderer.draw(self.colors.apply(self.field))
                self.capture.write(art)
                ui = art.copy() if self.hud_on or self.help_on else art
                if self.hud_on:
                    self.hud.draw(ui, self._hud_state(mode, fps, obs))
                n += 1
                if snap_path:
                    if n >= snap_frames:
                        cv2.imwrite(snap_path, ui)
                        print("saved", snap_path)
                        break
                    continue
                cv2.imshow(WIN, ui)
                if not self._key(cv2.waitKey(1) & 255, art):
                    break
                try:
                    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        finally:
            self.capture.close()
            if self.cam is not None:
                self.cam.stop()
            cv2.destroyAllWindows()


def main(argv=None):
    App(parse_args(argv)).run()

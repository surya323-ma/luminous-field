"""Settings, colour palettes and command-line parsing."""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

APP_NAME = "Luminous Field"
VERSION = "1.0.0"

WEATHER_MODES = ("clear", "rain", "snow", "fireflies")


@dataclass(frozen=True)
class Palette:
    key: str
    label: str
    a: tuple  # (deep, mid, hot) RGB - primary ramp
    b: tuple  # (deep, mid, hot) RGB - secondary ramp mixed in by a noise map


PALETTES = {
    p.key: p
    for p in (
        Palette("electric", "Electric", ((20, 30, 190), (70, 90, 255), (165, 185, 255)),
                ((90, 25, 200), (140, 70, 255), (200, 165, 255))),
        Palette("aurora", "Aurora", ((0, 110, 90), (30, 220, 160), (170, 255, 220)),
                ((20, 80, 170), (60, 170, 230), (170, 230, 255))),
        Palette("ember", "Ember", ((170, 40, 10), (255, 120, 30), (255, 210, 140)),
                ((150, 10, 60), (240, 60, 90), (255, 170, 190))),
        Palette("sakura", "Sakura", ((170, 40, 120), (255, 100, 190), (255, 200, 235)),
                ((110, 50, 190), (190, 120, 255), (230, 200, 255))),
        Palette("mono", "Moonlight", ((60, 70, 90), (150, 170, 200), (235, 242, 255)),
                ((70, 70, 70), (170, 170, 170), (250, 250, 250))),
    )
}
PALETTE_ORDER = list(PALETTES)


def build_lut(trio) -> np.ndarray:
    """256-entry brightness -> BGR colour ramp from a (deep, mid, hot) RGB trio."""
    deep, mid, hot = (np.array(c, np.float32) for c in trio)
    stops = [
        (0.00, np.zeros(3, np.float32)),
        (0.10, deep * 0.2),
        (0.38, deep),
        (0.62, mid),
        (0.84, hot),
        (1.00, np.array([245, 245, 255], np.float32)),
    ]
    xs = [s[0] for s in stops]
    v = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(v, xs, [s[1][c] for s in stops]) for c in range(3)], 1)
    return lut[:, ::-1].astype(np.float32).copy()


def accent_bgr(key: str):
    r, g, b = PALETTES[key].a[1]
    return (int(b), int(g), int(r))


@dataclass
class Settings:
    camera: int = 0
    width: int = 960
    height: int = 600
    cell: int = 4
    fullscreen: bool = False
    demo: bool = False
    hud: bool = True
    preview: bool = True
    palette: str = "electric"
    weather: str = "clear"
    particles: int = 9000
    mirror: bool = True
    invert: bool = False
    seed: int = 11
    snapshot: str = ""
    out_dir: str = "captures"

    @property
    def gw(self) -> int:
        return self.width // self.cell

    @property
    def gh(self) -> int:
        return self.height // self.cell


def parse_args(argv=None) -> Settings:
    ap = argparse.ArgumentParser(prog="luminous-field", description=f"{APP_NAME} {VERSION}")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--cell", type=int, default=4, help="pixels per particle cell (3-6 looks best)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--demo", action="store_true", help="no camera: scripted figure, hands and gestures")
    ap.add_argument("--no-hud", action="store_true", help="start with the interface hidden")
    ap.add_argument("--no-preview", action="store_true", help="hide the camera preview window-in-window")
    ap.add_argument("--palette", choices=PALETTE_ORDER, default="electric")
    ap.add_argument("--weather", choices=WEATHER_MODES, default="clear")
    ap.add_argument("--particles", type=int, default=9000, help="particles forming the silhouette")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--invert", action="store_true", help="flip the person mask if it looks inverted")
    ap.add_argument("--seed", type=int, default=11, help="seed for the generated landscape")
    ap.add_argument("--snapshot", default="", metavar="FILE:FRAMES",
                    help="render offline in demo mode and save, e.g. out.png:120")
    ap.add_argument("--out-dir", default="captures")
    a = ap.parse_args(argv)
    return Settings(
        camera=a.camera, width=a.width, height=a.height, cell=max(2, a.cell),
        fullscreen=a.fullscreen, demo=a.demo or bool(a.snapshot), hud=not a.no_hud,
        preview=not a.no_preview, palette=a.palette, weather=a.weather,
        particles=max(500, a.particles), mirror=not a.no_mirror, invert=a.invert,
        seed=a.seed, snapshot=a.snapshot, out_dir=a.out_dir,
    )

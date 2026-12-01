"""Headless smoke tests: python -m pytest  (or python tests/test_smoke.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from luminous.app import App  # noqa: E402
from luminous.config import parse_args  # noqa: E402
from luminous.gestures import classify  # noqa: E402
from luminous.vision import synth_hand  # noqa: E402


def test_gesture_classifier():
    for g in ("open", "fist", "pinch", "point"):
        assert classify(synth_hand(50, 50, 12, g))[0] == g


def test_frames_render():
    app = App(parse_args(["--demo", "--width", "480", "--height", "300", "--cell", "4"]))
    t = 0.0
    for _ in range(40):
        t += 1 / 30
        obs, _ = app._observe(t)
        f = app.compose(obs, t, 1 / 30)
        img = app.renderer.draw(app.colors.apply(f))
    assert img.shape == (300, 480, 3) and img.max() > 0 and np.isfinite(f).all()


if __name__ == "__main__":
    test_gesture_classifier()
    test_frames_render()
    print("all good")

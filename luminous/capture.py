"""Screenshots and video recording of the clean artwork (no interface)."""
from __future__ import annotations

import os
import time

import cv2


class Capture:
    def __init__(self, out_dir="captures", fps=30):
        self.out_dir, self.fps = out_dir, fps
        self.writer = None
        self.path = ""

    @property
    def recording(self):
        return self.writer is not None

    def _stamp(self, ext):
        os.makedirs(self.out_dir, exist_ok=True)
        return os.path.join(self.out_dir, time.strftime("luminous_%Y%m%d_%H%M%S") + ext)

    def screenshot(self, img):
        path = self._stamp(".png")
        cv2.imwrite(path, img)
        return path

    def toggle_record(self, img):
        """Returns (message, ok)."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            return f"Saved {self.path}", True
        h, w = img.shape[:2]
        self.path = self._stamp(".mp4")
        wr = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not wr.isOpened():
            return "Could not start recording", False
        self.writer = wr
        return "Recording started", True

    def write(self, img):
        if self.writer is not None:
            self.writer.write(img)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

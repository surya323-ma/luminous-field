"""Run: python check_camera.py   - tells you which camera index/backend works."""
import os
import time

import cv2

backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)] if os.name == "nt" \
    else [("ANY", cv2.CAP_ANY)]
found = False
for idx in range(4):
    for name, be in backends:
        cap = cv2.VideoCapture(idx, be)
        opened = cap.isOpened()
        ok = False
        if opened:
            for _ in range(40):
                ok, frame = cap.read()
                if ok:
                    break
                time.sleep(0.05)
        cap.release()
        print(f"camera {idx} via {name}: opened={opened} frame={'OK' if ok else 'no'}")
        found = found or ok
print("\nRESULT:", "camera works - use the index shown as OK (python run.py --camera N)" if found else
      "no camera frames. Close Zoom/Teams/Camera app and check Windows Settings > Privacy > Camera.")

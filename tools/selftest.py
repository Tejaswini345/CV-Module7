"""selftest.py - sanity-check the stereo math on a synthetic pair (no cameras needed).
Run from project root:  python -m tools.selftest"""
import cv2, numpy as np
from stereo_lib import core

rng = np.random.default_rng(0)
L = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (3, 3), 0)
R = np.roll(L, -20, axis=1)                       # true disparity = 20 px
cam = dict(f=800.0, cx=320.0, cy=240.0, B=60.0)   # expected Z = 800*60/20 = 2400 mm
pts = []
for x, y in [(200, 200), (400, 200), (400, 300), (200, 300)]:
    d, s = core.match_point(L, R, x, y)
    pts.append(core.to3d(x, y, d, cam))
    print(f"({x},{y}) d={d:.2f} Z={pts[-1][2]:.1f}")
for n, v in core.measure_shape(pts, "rectangle")[:2]:
    print(n, round(v, 1))                         # expect 600 mm x 300 mm

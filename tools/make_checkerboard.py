"""make_checkerboard.py - makes a 10x7-square checkerboard image (9x6 INNER corners) to show on a screen.
Run: python -m tools.make_checkerboard   -> checkerboard.png
Open it full-screen on a laptop/monitor/tablet (no zoom/stretch), then measure ONE square with a ruler in mm
and pass that value as --square to stereo_lib.calibrate."""
import cv2, numpy as np
sq, cols, rows, pad = 120, 10, 7, 120
img = np.full((rows * sq + 2 * pad, cols * sq + 2 * pad), 255, np.uint8)
for r in range(rows):
    for c in range(cols):
        if (r + c) % 2 == 0:
            img[pad + r * sq:pad + (r + 1) * sq, pad + c * sq:pad + (c + 1) * sq] = 0
cv2.imwrite("checkerboard.png", img)
print("saved checkerboard.png (use --cols 9 --rows 6)")

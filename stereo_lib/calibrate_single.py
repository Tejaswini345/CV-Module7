"""
calibrate_single.py - calibrate ONE phone's lens (intrinsics) from checkerboard photos.
Use this when you have one phone slid sideways (no rigid stereo rig). All photos from BOTH folders are used.
Usage (from project root):
  python -m stereo_lib.calibrate_single --dirs data/calib/left data/calib/right --cols 9 --rows 6 \
         --square 24 --baseline 80 --out calibration/stereo_calibration.npz
--baseline = distance (mm) you slide the phone between the left and right shot (default for the app).
Per-pair rotation/translation direction is estimated automatically from the photos (see core.relative_pose).
"""
import argparse, glob, os
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--cols", type=int, default=9)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--square", type=float, default=24.0, help="square size in mm")
ap.add_argument("--baseline", type=float, default=80.0, help="slide distance in mm")
ap.add_argument("--out", default="calibration/stereo_calibration.npz")
a = ap.parse_args()

files = sorted(sum([glob.glob(os.path.join(d, e)) for d in a.dirs for e in ("*.jpg", "*.jpeg", "*.png")], []))
objp = np.zeros((a.rows * a.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
obj, pts, size = [], [], None
for f in files:
    g = cv2.imread(f, 0)
    size = g.shape[::-1]
    sc = min(1.0, 1600 / max(g.shape))
    ok, c = cv2.findChessboardCornersSB(cv2.resize(g, None, fx=sc, fy=sc), (a.cols, a.rows), cv2.CALIB_CB_EXHAUSTIVE)
    if not ok:
        print("skipped (board not found):", os.path.basename(f)); continue
    c = (np.asarray(c).reshape(-1, 1, 2) / sc).astype(np.float32)
    pts.append(c); obj.append(objp)   # SB corners are already sub-pixel
print(f"Using {len(obj)} of {len(files)} photos")
assert len(obj) >= 10, "Need at least ~10 good photos"
w, h = size
K0 = np.array([[0.9 * w, 0, w / 2], [0, 0.9 * w, h / 2], [0, 0, 1]])
rms, K, D, _, _ = cv2.calibrateCamera(obj, pts, size, K0, None,
                                      flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez(a.out, K=K, D=D, size=np.array(size), rms=rms, baseline_mm=a.baseline)
print(f"RMS reprojection error: {rms:.3f} px (want < 1.0)\nfx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}\nSaved {a.out}")

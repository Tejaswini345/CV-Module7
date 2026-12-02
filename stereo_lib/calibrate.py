"""
calibrate.py - stereo calibration from checkerboard image pairs.
Usage (from project root):
  python -m stereo_lib.calibrate --left data/calib/left --right data/calib/right --cols 9 --rows 6 --square 25 --out calibration/stereo_calibration.npz
--cols/--rows = INNER corners of the printed board; --square = square size in mm.
Left/right folders must hold the same number of images; sorted names must pair up.
"""
import argparse, glob, os
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--left", required=True)
ap.add_argument("--right", required=True)
ap.add_argument("--cols", type=int, default=9)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--square", type=float, default=25.0, help="square size in mm")
ap.add_argument("--out", default="calibration/stereo_calibration.npz")
a = ap.parse_args()


def files(d):
    return sorted(sum([glob.glob(os.path.join(d, e)) for e in ("*.jpg", "*.jpeg", "*.png")], []))


lf, rf = files(a.left), files(a.right)
assert len(lf) == len(rf) and lf, "Left/right folders must have the same, non-zero number of images"
objp = np.zeros((a.rows * a.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
obj, pl, pr, size = [], [], [], None
for l, r in zip(lf, rf):
    gl, gr = cv2.imread(l, 0), cv2.imread(r, 0)
    size = gl.shape[::-1]
    okl, cl = cv2.findChessboardCorners(gl, (a.cols, a.rows))
    okr, cr = cv2.findChessboardCorners(gr, (a.cols, a.rows))
    if okl and okr:
        pl.append(cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), crit))
        pr.append(cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), crit))
        obj.append(objp)
    else:
        print("skipped (corners not found in both):", os.path.basename(l))
print(f"Using {len(obj)} of {len(lf)} pairs")
assert len(obj) >= 10, "Need at least ~10 good pairs"
_, K1, D1, _, _ = cv2.calibrateCamera(obj, pl, size, None, None)
_, K2, D2, _, _ = cv2.calibrateCamera(obj, pr, size, None, None)
rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
    obj, pl, pr, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez(a.out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, size=np.array(size), rms=rms)
print(f"Stereo RMS reprojection error: {rms:.3f} px (want < 1.0)")
print(f"Baseline: {np.linalg.norm(T):.2f} mm\nSaved {a.out}")

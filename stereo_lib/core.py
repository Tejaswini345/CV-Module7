"""
core.py - calibrated-stereo helpers for CSc 8830 Assignment 7.
Pipeline: rectify -> match a clicked point along its epipolar row -> disparity d
-> Z = f*B/d -> X=(x-cx)Z/f, Y=(y-cy)Z/f -> Euclidean distances = object size.
Units follow the checkerboard square size used at calibration (mm by default).
Usage: imported by app.py (see README.md for how to run the app).
"""
import cv2
import numpy as np


def load_calib(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def _scaled(K, s):
    K = np.array(K, dtype=np.float64).copy()
    K[:2] *= s
    return K


def pose_from_board(left, right, K, D, cols, rows, square):
    """Exact relative pose of the two shots from a checkerboard visible in BOTH photos (solvePnP on each)."""
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    rt = []
    for im in (left, right):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCornersSB(g, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE)
        if not ok:
            raise ValueError("Checkerboard not found in both photos - show the full board in each photo, or untick the checkerboard option.")
        _, rv, tv = cv2.solvePnP(objp, np.asarray(c).reshape(-1, 1, 2).astype(np.float32), K, D)
        rt.append((cv2.Rodrigues(rv)[0], tv))
    (R1, t1), (R2, t2) = rt
    R = R2 @ R1.T
    return R, t2 - R @ t1


def relative_pose(left, right, K, D, baseline_mm):
    cv2.setRNGSeed(0)
    """One phone moved sideways: estimate R,T between the two shots from SIFT matches
    (essential matrix + RANSAC). The translation DIRECTION comes from the images; its LENGTH is baseline_mm."""
    g1, g2 = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(5000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
        raise ValueError("Too few features in the photos - use a scene with more texture.")
    good = [m[0] for m in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 30:
        raise ValueError("Not enough matches between left and right photo - check they show the same scene.")
    p1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    p2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    n1, n2 = cv2.undistortPoints(p1, K, D), cv2.undistortPoints(p2, K, D)      # normalised coordinates
    E, mask = cv2.findEssentialMat(n1, n2, focal=1.0, pp=(0, 0), method=cv2.USAC_MAGSAC, prob=0.9999, threshold=1.0 / K[0, 0])
    if E is None:
        raise ValueError("Could not estimate the relative pose of the two photos.")
    E = E[:3]
    _, R, t, _ = cv2.recoverPose(E, n1, n2, focal=1.0, pp=(0, 0), mask=mask)
    return R, t.reshape(3, 1) * float(baseline_mm), int(mask.sum())


def _intrinsics_for(K, calib_size, img_size):
    """Adapt calibrated K to an image of another size (e.g. a video frame). Long sides are assumed to span the
    same field of view; if the aspect ratio differs (16:9 video vs 4:3 photo) the principal point is centred."""
    w0, h0 = calib_size
    W, H = img_size
    if (W > H) != (w0 > h0):
        raise ValueError("Image orientation differs from the calibration photos (portrait). Shoot in the same orientation.")
    sc = max(W, H) / max(w0, h0)
    K2 = np.array(K, dtype=np.float64).copy()
    K2[:2] *= sc
    if abs(W / H - w0 / h0) > 0.02:
        K2[0, 2], K2[1, 2] = W / 2.0, H / 2.0
    return K2


def rectify_pair(left, right, calib, baseline_mm=None, max_dim=1600, pose=None, board=None):
    """Undistort + rectify a stereo pair so epipolar lines are horizontal.
    calib with R,T (two-camera rig)  -> uses them.
    calib with only K,D (one phone slid sideways) -> estimates R,T per pair (or uses pose=(R,T) if known);
    baseline_mm = how far you slid it. Works for photos and video frames of any size (same orientation)."""
    csize = tuple(int(v) for v in calib["size"])
    H, W = left.shape[:2]
    right = cv2.resize(right, (W, H))
    s = min(1.0, max_dim / max(W, H))
    w, h = int(round(W * s)), int(round(H * s))
    left, right = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
    info = "calibrated two-camera rig"
    if "R" in calib:
        K1, K2 = (_scaled(_intrinsics_for(calib[k], csize, (W, H)), s) for k in ("K1", "K2"))
        D1, D2, R, T = calib["D1"], calib["D2"], calib["R"], calib["T"]
        left, right = cv2.undistort(left, K1, D1, None, K1), cv2.undistort(right, K2, D2, None, K2)
        D1 = D2 = np.zeros((5, 1))               # images are now undistorted (avoids polynomial blow-up at the corners)
    else:
        K1 = K2 = _scaled(_intrinsics_for(calib["K"], csize, (W, H)), s)
        left, right = cv2.undistort(left, K1, calib["D"], None, K1), cv2.undistort(right, K2, calib["D"], None, K2)
        D1 = D2 = np.zeros((5, 1))               # images are now undistorted (avoids polynomial blow-up at the corners)
        if pose is None and board:               # board = (cols, rows, square_mm) visible in both photos
            pose = pose_from_board(left, right, K1, D1, *board)
            info = "pose from the checkerboard in the scene"
        elif pose is not None:
            info = "pose known from the checkerboard"
        if pose is not None:
            R, T = np.array(pose[0], float).reshape(3, 3), np.array(pose[1], float).reshape(3, 1)
        else:
            R, T, n_in = relative_pose(left, right, K1, D1, float(baseline_mm or calib["baseline_mm"]))
            info = f"pose estimated from {n_in} feature matches" + (" (WEAK - results may be off by >10%; add a checkerboard to the scene)" if n_in < 80 else "")
    if "R" not in calib and (-R.T @ T)[0, 0] < 0:   # 2nd photo was taken from the LEFT of the 1st: swap so 'left' is the left view
        left, right = right, left
        R, T = R.T, -R.T @ T
        info += " (photos were in right-to-left order: swapped automatically)"
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (w, h), R, T, alpha=1)
    if P1[0, 0] < 0.7 * K1[0, 0]:                # big rotation: alpha=1 warps wildly -> crop to the valid area instead
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (w, h), R, T, alpha=0)
    m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (w, h), cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_32FC1)
    Lr = cv2.remap(left, m1[0], m1[1], cv2.INTER_LINEAR)
    Rr = cv2.remap(right, m2[0], m2[1], cv2.INTER_LINEAR)
    cam = dict(f=float(P1[0, 0]), cx=float(P1[0, 2]), cy=float(P1[1, 2]),
               B=float(-P2[0, 3] / P2[0, 0]), pose_info=info)      # baseline, same units as calibration
    return Lr, Rr, cam


def match_point(Lg, Rg, x, y, half=11, max_disp=400, min_disp=0.5):
    """Find the match of left pixel (x,y) in the right image along row y (NCC)."""
    h, w = Lg.shape
    x, y = int(round(x)), int(round(y))
    if x - half < 0 or y - half < 0 or x + half >= w or y + half >= h:
        raise ValueError("Point too close to the image border.")
    tpl = Lg[y - half:y + half + 1, x - half:x + half + 1]
    x0 = max(0, int(x - max_disp) - half)
    x1 = int(x - np.ceil(min_disp)) + half + 1          # only disparities in [min_disp, max_disp]
    strip = Rg[y - half:y + half + 1, x0:x1]
    if strip.shape[1] <= tpl.shape[1]:
        raise ValueError("No valid search range for this point (too close to the left edge).")
    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)[0]
    i = int(np.argmax(res))
    off = 0.0
    if 0 < i < len(res) - 1:                          # sub-pixel parabola fit
        a, b, c = res[i - 1], res[i], res[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
    xr = x0 + half + i + off
    d = x - xr
    if d < 0.5:
        raise ValueError(f"Bad match at ({x},{y}): disparity {d:.2f}px. Click a textured spot.")
    return d, float(res[i])


def to3d(x, y, d, cam):
    Z = cam["f"] * cam["B"] / d
    return np.array([(x - cam["cx"]) * Z / cam["f"], (y - cam["cy"]) * Z / cam["f"], Z])


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def measure_shape(P, mode):
    """Return list of (name, length) for the clicked 3D points."""
    n, out = len(P), []
    if mode == "rectangle":
        if n != 4:
            raise ValueError("Rectangle needs exactly 4 corner clicks, in order around the shape.")
        e = [dist(P[i], P[(i + 1) % 4]) for i in range(4)]
        out = [("width (avg of edges 1&3)", (e[0] + e[2]) / 2),
               ("length/height (avg of edges 2&4)", (e[1] + e[3]) / 2),
               ("diagonal 1-3", dist(P[0], P[2])), ("diagonal 2-4", dist(P[1], P[3]))]
        out += [(f"edge {i+1}-{(i+1)%4+1}", e[i]) for i in range(4)]
    elif mode == "circle":
        if n == 2:
            out = [("diameter (2 opposite rim points)", dist(P[0], P[1]))]
        elif n >= 3:
            a, b, c = dist(P[0], P[1]), dist(P[1], P[2]), dist(P[0], P[2])
            area = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
            out = [("diameter (circle through first 3 rim points)", 2 * a * b * c / (4 * area))]
        else:
            raise ValueError("Circle needs 2 (opposite) or 3 rim points.")
    elif mode == "polygon":
        if n < 3:
            raise ValueError("Polygon needs at least 3 vertices.")
        out = [(f"edge {i+1}-{(i+1)%n+1}", dist(P[i], P[(i + 1) % n])) for i in range(n)]
    elif mode == "segments":
        if n < 2 or n % 2:
            raise ValueError("Segments need an even number of clicks (2 per measurement).")
        out = [(f"segment {i//2+1}", dist(P[i], P[i + 1])) for i in range(0, n, 2)]
    else:
        raise ValueError("Unknown mode")
    return out


# ---------- Part 3 helpers: video frames, dense depth, plane fitting ----------
def grab_frame(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read a frame at t={t}s from the video.")
    return frame


def disparity_sgbm(Lr, Rr, num_disp=256, block=5):
    g1, g2 = cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                               P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
                               uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                               mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return sg.compute(g1, g2).astype(np.float32) / 16.0


def cloud_from_disp(disp, cam, max_pts=30000, seed=0):
    ys, xs = np.nonzero(disp > 1.0)
    d = disp[ys, xs]
    Z = cam["f"] * cam["B"] / d
    P = np.stack([(xs - cam["cx"]) * Z / cam["f"], (ys - cam["cy"]) * Z / cam["f"], Z], 1)
    if len(P) > max_pts:
        P = P[np.random.default_rng(seed).choice(len(P), max_pts, replace=False)]
    return P


def fit_planes(P, max_planes=6, min_frac=0.04, iters=600):
    """Sequential RANSAC: floor, ceiling, walls."""
    rng = np.random.default_rng(0)
    rest, total, planes = P.copy(), len(P), []
    thr = 0.01 * np.median(P[:, 2])                  # 1% of median depth
    for _ in range(max_planes):
        if len(rest) < min_frac * total:
            break
        best = None
        for _ in range(iters):
            s = rest[rng.choice(len(rest), 3, replace=False)]
            nrm = np.cross(s[1] - s[0], s[2] - s[0])
            l = np.linalg.norm(nrm)
            if l < 1e-9:
                continue
            inl = np.abs((rest - s[0]) @ (nrm / l)) < thr
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), inl)
        if best is None or best[0] < min_frac * total:
            break
        Q = rest[best[1]]
        c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
        planes.append(dict(n=n, c=c, count=best[0]))
        rest = rest[~best[1]]
    return planes


def room_dims(planes):
    """Distances between pairs of (near-)parallel planes. Assumes camera roughly level (Y down)."""
    out = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            a, b = planes[i], planes[j]
            if abs(a["n"] @ b["n"]) > 0.94:
                d = abs(a["n"] @ (b["c"] - a["c"]))
                kind = "height (floor-ceiling)" if abs(a["n"][1]) > 0.7 else "horizontal (wall-wall)"
                out.append((kind, float(d), i, j))
    return out


# ---------- Wall-plane measurement: robust on plain walls where per-point matching is ambiguous ----------
def wall_plane(Lr, Rr, cam, seed=0):
    """Fit the dominant plane (the wall) to triangulated SIFT matches of a rectified pair."""
    g1, g2 = cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    good = [m[0] for m in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    pts = []
    for m in good:
        (xl, yl), (xr, yr) = k1[m.queryIdx].pt, k2[m.trainIdx].pt
        if abs(yl - yr) < 1.5 and xl - xr > 2:
            pts.append(to3d(xl, yl, xl - xr, cam))
    P = np.array(pts)
    if len(P) < 15:
        raise ValueError("Too few reliable feature matches to fit the wall plane.")
    rng = np.random.default_rng(seed)
    thr, best = 0.02 * np.median(P[:, 2]), None
    for _ in range(800):
        q = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(q[1] - q[0], q[2] - q[0])
        l = np.linalg.norm(n)
        if l < 1e-9:
            continue
        n /= l
        inl = np.abs((P - q[0]) @ n) < thr
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), inl)
    Q = P[best[1]]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    if n[2] < 0:
        n = -n
    return dict(n=n, d0=-float(n @ c), inliers=best[0], total=len(P))


def ray_plane(x, y, cam, plane):
    """3D point where the viewing ray through rectified pixel (x,y) meets the plane."""
    r = np.array([(x - cam["cx"]) / cam["f"], (y - cam["cy"]) / cam["f"], 1.0])
    den = plane["n"] @ r
    if abs(den) < 1e-6:
        raise ValueError("Point is parallel to the wall plane.")
    return r * (-plane["d0"] / den)


# ---------- guided matching: use nearby feature matches to limit the disparity search (repetitive patterns) ----------
def match_prior(Lr, Rr):
    """Row-aligned SIFT matches of a rectified pair as an array of (x, y, disparity)."""
    g1, g2 = cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    out = []
    if d1 is not None and d2 is not None:
        for m in cv2.BFMatcher().knnMatch(d1, d2, k=2):
            if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
                (xl, yl), (xr, yr) = k1[m[0].queryIdx].pt, k2[m[0].trainIdx].pt
                if abs(yl - yr) < 1.5 and xl - xr > 2:
                    out.append((xl, yl, xl - xr))
    return np.array(out)


def match_guided(Lg, Rg, x, y, prior, fB, half=11):
    lo, hi = max(0.5, fB / 20000.0), min(fB / 300.0, 0.6 * Lg.shape[1])
    if prior is not None and len(prior):
        dist_ = np.hypot(prior[:, 0] - x, prior[:, 1] - y)
        for rad in (120, 250, 400):
            near = dist_ < rad
            if near.sum() >= 3:
                dp = float(np.median(prior[near, 2]))
                if dp - 35 < hi and dp + 35 > lo:
                    lo, hi = max(lo, dp - 35), min(hi, dp + 35)
                break
    return match_point(Lg, Rg, x, y, half=half, max_disp=hi, min_disp=lo)

"""
part2_numeric_example.py - numbers to CHECK your by-hand Part 2 derivation (this is not the submission).
Shows: 8-point algorithm (Hartley-normalised) -> F -> rank-2 -> epipoles, then metric scale from a
reference length in an (ideally) rectified pair.   Run: python -m tools.part2_numeric_example
"""
import numpy as np
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(1)
K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.]])
th = np.deg2rad(6)
R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
t = np.array([-60., 0., 0.])
X = np.column_stack([rng.uniform(-300, 300, 8), rng.uniform(-200, 200, 8), rng.uniform(1500, 2500, 8)])
proj = lambda P, X: (lambda x: x[:, :2] / x[:, 2:])((P @ np.c_[X, np.ones(len(X))].T).T)
x1 = proj(K @ np.c_[np.eye(3), np.zeros(3)], X)
x2 = proj(K @ np.c_[R, t], X)
print("8 correspondences (x1 | x2):\n", np.c_[x1, x2])

def norm_T(x):
    c = x.mean(0); s = np.sqrt(2) / np.mean(np.linalg.norm(x - c, axis=1))
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
T1, T2 = norm_T(x1), norm_T(x2)
h1 = (T1 @ np.c_[x1, np.ones(8)].T).T
h2 = (T2 @ np.c_[x2, np.ones(8)].T).T
A = np.stack([np.outer(h2[i], h1[i]).ravel() for i in range(8)])      # rows of x2^T F x1 = 0
F = np.linalg.svd(A)[2][-1].reshape(3, 3)
U, S, Vt = np.linalg.svd(F); S[2] = 0; F = U @ np.diag(S) @ Vt        # enforce rank 2
F = T2.T @ F @ T1; F /= np.linalg.norm(F)                             # denormalise
print("\nA (8x9, normalised coords):\n", A, "\nF =\n", F)
res = [abs(np.r_[x2[i], 1] @ F @ np.r_[x1[i], 1]) for i in range(8)]
print("epipolar residuals |x2' F x1|:", np.array(res))
e1 = np.linalg.svd(F)[2][-1]; e2 = np.linalg.svd(F.T)[2][-1]
print("epipole e1 (F e1=0):", e1, " e2 (F' e2=0):", e2)

# Metric scale from a reference object in an ideal rectified pair: X=B(x-cx)/d, Y=B(y-cy)/d, Z=fB/d
f, B, cx, cy = 800., 60., 320., 240.
def rect_obs(Xw):
    return np.array([f * Xw[0] / Xw[2] + cx, f * Xw[1] / Xw[2] + cy, f * B / Xw[2]])
ra, rb = rect_obs([-100, 0, 2000]), rect_obs([0, 0, 2000])            # reference: 100 mm wide
Bu = 100.0 / abs((ra[0] - cx) / ra[2] - (rb[0] - cx) / rb[2])         # unknown baseline recovered
ta, tb = rect_obs([200, -50, 2000]), rect_obs([200, 200, 2000])       # target: 250 mm tall, same depth
Y = lambda o: Bu * (o[1] - cy) / o[2]
print(f"\nrecovered B = {Bu:.2f} mm (true 60); target height = {abs(Y(tb) - Y(ta)):.1f} mm (true 250)")

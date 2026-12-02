"""
==============================================================================
README - app.py
==============================================================================
Description:
  Flask Web Application for CSc 8830 (Module 2 + Assignment 7).
  - "/"        : Module 2 - 2D perspective dimension measurement (fixed Z)
  - "/stereo"  : Assignment 7 - calibrated-stereo size estimation (Part 1)
                 and room dimensions from stereo video (Part 3)

How to Execute:
  1. Open terminal and navigate to the project directory.
  2. Activate the virtual environment (Windows: venv\\Scripts\\activate).
  3. pip install -r requirements.txt
  4. Calibrate the phone lens once (see README_STEREO.md):
       python -m stereo_lib.calibrate_single --dirs data/calib/left data/calib/right \
              --cols 9 --rows 6 --square 24 --baseline 80
  5. python app.py   then open http://127.0.0.1:5001  (stereo page: /stereo)
==============================================================================
"""
import base64, math, os, tempfile, uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect

from stereo_lib import core

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / 'sample_data' / 'images'
STEREO_CALIB = os.environ.get('STEREO_CALIB', str(BASE_DIR / 'calibration' / 'stereo_calibration.npz'))
VIDEO_CALIB = os.environ.get('VIDEO_CALIB', str(BASE_DIR / 'calibration' / 'video_calibration.npz'))
SAMPLES_DIR = BASE_DIR / 'sample_data' / 'stereo_pairs'
SESSIONS = {}          # in-memory stereo sessions (run gunicorn with ONE worker)

# ---------------- Module 2 (unchanged) ----------------
# Smartphone camera calibration parameters
fx = 4488.957541990751
fy = 4488.049733872383
cx = 2885.519112902796
cy = 2136.1111050313025
Z = 2000.0  # Measured distance: 2000 mm (2.0 meters)


@app.route('/')
def index():
    if not (BASE_DIR / 'templates' / 'index.html').exists():      # Module 2 page not part of this repo -> go to the stereo page
        return redirect('/stereo')
    # 20 sample images
    images = sorted([f.name for f in IMAGES_DIR.iterdir() if f.name.lower().endswith(('.jpg', '.jpeg', '.png'))])
    selected_image = request.args.get('image', images[0] if images else None)
    return render_template('index.html', images=images, selected_image=selected_image)


@app.route('/image/<path:filename>')
def get_image(filename):
    return send_from_directory(IMAGES_DIR, filename)


@app.route('/calculate', methods=['POST'])
def calculate():
    data = request.get_json()
    p1 = data['p1']
    p2 = data['p2']
    x1, y1 = float(p1['x']), float(p1['y'])
    x2, y2 = float(p2['x']), float(p2['y'])
    # Perspective projection
    X1 = (x1 - cx) * Z / fx
    Y1 = (y1 - cy) * Z / fy
    X2 = (x2 - cx) * Z / fx
    Y2 = (y2 - cy) * Z / fy
    dX = X2 - X1
    dY = Y2 - Y1
    distance = math.sqrt(dX ** 2 + dY ** 2)
    return jsonify({
        "dX": round(abs(dX), 2),
        "dY": round(abs(dY), 2),
        "distance": round(distance, 2),
        "distance_cm": round(distance / 10.0, 2)
    })


# ---------------- Assignment 7: stereo ----------------
def b64(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def read_upload(f):
    return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)


def _baseline():
    v = request.form.get("baseline")
    return float(v) if v else None


def _board():
    if request.form.get("board") == "1":
        return (9, 6, float(request.form.get("square") or 24))
    return None


def new_session(L, R, baseline=None, pose=None, calib_path=None, board=None):
    calib_path = calib_path or STEREO_CALIB
    if not os.path.exists(calib_path):
        raise ValueError("calibration/stereo_calibration.npz not found - run stereo_lib/calibrate.py first.")
    Lr, Rr, cam = core.rectify_pair(L, R, core.load_calib(calib_path), baseline, pose=pose, board=board)
    sid = uuid.uuid4().hex[:8]
    SESSIONS[sid] = dict(Lr=Lr, Rr=Rr, cam=cam)
    return jsonify(sid=sid, left=b64(Lr), right=b64(Rr), f=cam["f"], baseline=cam["B"], info=cam["pose_info"])


@app.route('/stereo')
def stereo_page():
    return render_template('stereo.html')


@app.post('/api/p1/rectify')
def p1_rectify():
    try:
        return new_session(read_upload(request.files["left"]), read_upload(request.files["right"]), _baseline(), board=_board())
    except Exception as e:
        return jsonify(error=str(e)), 400


def _samples():
    import json
    f = SAMPLES_DIR / 'samples.json'
    return json.loads(f.read_text()) if f.exists() else []


@app.get('/api/samples')
def api_samples():
    return jsonify([dict(id=m['id'], title=m['title'], note=m['note'], thumb='/sample_img/' + m['thumb'], demo=m.get('demo')) for m in _samples()])


@app.post('/api/p1/save_demo')
def p1_save_demo():
    """Store the clicked points as the default (auto-shown) measurement of a sample pair."""
    try:
        import json
        j = request.get_json()
        f = SAMPLES_DIR / 'samples.json'
        data = json.loads(f.read_text())
        m = next((x for x in data if x['id'] == j['id']), None)
        if m is None or not j.get('points'):
            raise ValueError("Unknown sample or no points")
        m.setdefault('demo', {})
        m['demo']['mode'] = j['mode']
        m['demo']['points'] = [[round(float(x), 1), round(float(y), 1)] for x, y in j['points']]
        f.write_text(json.dumps(data))
        return jsonify(ok=True)
    except Exception as e:
        return jsonify(error=str(e)), 400


@app.route('/sample_img/<path:filename>')
def sample_img(filename):
    return send_from_directory(SAMPLES_DIR, filename)


@app.post('/api/p1/sample')
def p1_sample():
    try:
        m = next((x for x in _samples() if x['id'] == request.form.get('name')), None)
        if m is None:
            raise ValueError("Unknown sample")
        L, R = cv2.imread(str(SAMPLES_DIR / m['left'])), cv2.imread(str(SAMPLES_DIR / m['right']))
        pose = (m['R'], m['T']) if 'R' in m else None      # stored pose, else read it from the checkerboard in the scene
        board = (9, 6, 24.0) if (m.get('board') and pose is None) else None
        return new_session(L, R, baseline=m.get('baseline_mm'), pose=pose, board=board)
    except Exception as e:
        return jsonify(error=str(e)), 400


@app.post('/api/p3/frame')
def p3_frame():
    try:
        t = float(request.form.get("t", 1))
        off = float(request.form.get("offset", 0))
        sbs = request.form.get("sbs") == "1"
        with tempfile.TemporaryDirectory() as d:
            lp = os.path.join(d, "left.mp4")
            request.files["left"].save(lp)
            if sbs:                                  # one side-by-side stereo video
                f = core.grab_frame(lp, t)
                w = f.shape[1] // 2
                L, R = f[:, :w], f[:, w:]
            elif "right" in request.files and request.files["right"].filename:   # two separate videos
                rp = os.path.join(d, "right.mp4")
                request.files["right"].save(rp)
                L, R = core.grab_frame(lp, t), core.grab_frame(rp, t + off)
            else:                                    # ONE video, camera sliding sideways: frame t and t+offset
                L, R = core.grab_frame(lp, t), core.grab_frame(lp, t + off)
        return new_session(L, R, _baseline(), calib_path=VIDEO_CALIB if os.path.exists(VIDEO_CALIB) else None, board=_board())
    except Exception as e:
        return jsonify(error=str(e)), 400


@app.post('/api/measure')
def stereo_measure():
    try:
        j = request.get_json()
        s = SESSIONS[j["sid"]]
        Lg = cv2.cvtColor(s["Lr"], cv2.COLOR_BGR2GRAY)
        Rg = cv2.cvtColor(s["Rr"], cv2.COLOR_BGR2GRAY)
        P, lines = [], []
        if j["mode"] == "wall_segments":         # all clicked points lie on ONE flat wall: intersect rays with the fitted wall plane
            if "plane" not in s:
                s["plane"] = core.wall_plane(s["Lr"], s["Rr"], s["cam"])
            pl = s["plane"]
            lines.append(f"Wall plane from {pl['inliers']}/{pl['total']} matches, distance {abs(pl['d0'])/1000:.2f} m, tilt {np.degrees(np.arccos(min(1, abs(pl['n'][2])))):.1f} deg")
            P = [core.ray_plane(x, y, s["cam"], pl) for x, y in j["points"]]
            j["mode"] = "segments"
            vals = core.measure_shape(P, "segments")
            lines.append("")
            for name, v in vals:
                lines.append(f"{name}: {v:.1f} mm = {v/10:.2f} cm")
            ref = j.get("ref_mm")
            if ref and vals and vals[0][1] > 0:
                k = float(ref) / vals[0][1]
                lines += ["", f"Scaled to reference (first length = {float(ref):.0f} mm, factor {k:.3f}):"]
                lines += [f"{name}: {v*k:.1f} mm = {v*k/10:.2f} cm" for name, v in vals]
            return jsonify(report="\n".join(lines))
        for i, (x, y) in enumerate(j["points"]):
            fB = s["cam"]["f"] * s["cam"]["B"]                       # plausible depth 0.3 m .. 20 m
            if "prior" not in s:
                s["prior"] = core.match_prior(s["Lr"], s["Rr"])
            d, score = core.match_guided(Lg, Rg, x, y, s["prior"], fB)
            p = core.to3d(round(x), round(y), d, s["cam"])
            P.append(p)
            warn = "  (LOW match score - re-click)" if score < 0.6 else ""
            lines.append(f"P{i+1}: disparity {d:.2f}px  Z = {p[2]:.0f} mm ({p[2]/1000:.2f} m)  NCC {score:.2f}{warn}")
        lines.append("")
        vals = core.measure_shape(P, j["mode"])
        for name, v in vals:
            lines.append(f"{name}: {v:.1f} mm = {v/10:.2f} cm")
        ref = j.get("ref_mm")
        if ref and vals and vals[0][1] > 0:      # optional: rescale so the FIRST length equals a tape-measured reference
            k = float(ref) / vals[0][1]
            lines += ["", f"Scaled to reference (first length = {float(ref):.0f} mm, factor {k:.3f}):"]
            lines += [f"{name}: {v*k:.1f} mm = {v*k/10:.2f} cm" for name, v in vals]
        return jsonify(report="\n".join(lines))
    except Exception as e:
        return jsonify(error=str(e)), 400


@app.post('/api/room_auto')
def room_auto():
    try:
        s = SESSIONS[request.get_json()["sid"]]
        disp = core.disparity_sgbm(s["Lr"], s["Rr"])
        P = core.cloud_from_disp(disp, s["cam"])
        if len(P) < 2000:
            raise ValueError("Too few valid depth points - check rectification/baseline/texture.")
        planes = core.fit_planes(P)
        lines = [f"{len(P)} 3D points, {len(planes)} planes found"]
        for k, p in enumerate(planes):
            lines.append(f"plane {k}: {p['count']} inliers, normal={np.round(p['n'], 2).tolist()}")
        lines.append("")
        for kind, d, i, j in core.room_dims(planes):
            lines.append(f"{kind}: planes {i}-{j}: {d/1000:.2f} m")
        vis = cv2.applyColorMap(np.clip(disp * 255 / max(disp.max(), 1), 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        return jsonify(report="\n".join(lines), disp=b64(vis))
    except Exception as e:
        return jsonify(error=str(e)), 400


if __name__ == '__main__':
    print("Web App running at http://127.0.0.1:5001 (or http://localhost:5001)")
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5001)), debug=True)

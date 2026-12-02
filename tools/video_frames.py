"""video_frames.py - save evenly spaced frames from a video (for calibrating from video, or picking room frames).
Usage: python -m tools.video_frames my_checkerboard_video.mov data/calib_video 20
Then: python -m stereo_lib.calibrate_single --dirs data/calib_video --cols 9 --rows 6 --square 24 --baseline 250 --out calibration/video_calibration.npz
(Part 3 automatically uses calibration/video_calibration.npz when it exists.)"""
import sys, os, cv2
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(src)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
for i in range(n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n))
    ok, f = cap.read()
    if ok:
        cv2.imwrite(os.path.join(out, f"v{i+1:02d}.jpg"), f)
print("saved", n, "frames to", out)

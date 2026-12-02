# Assignment 7 - Stereo additions (ONE phone slid sideways, checkerboard shown on a screen)
Add to your repo: app.py (REPLACES yours; Module 2 code kept), stereo_lib/, templates/stereo.html, static/stereo.js,
tools/, docs/, calibration/stereo_calibration.npz (already calibrated from your 12 checkerboard pairs: RMS 0.84 px).

## Method (write this in your report)
- Lens intrinsics (K, distortion) calibrated once from all 24 checkerboard photos (stereo_lib/calibrate_single.py).
- For every left/right pair the relative rotation and translation DIRECTION are estimated from SIFT matches
  (essential matrix + RANSAC); translation LENGTH = the slide distance you enter (mm). Then cv2.stereoRectify.
- Z = f*B/d, X=(x-cx)Z/f, Y=(y-cy)Z/f, size = 3D distance between points. All sizes scale linearly with B.
- Check on your own calibration photos: adjacent checkerboard corners measured 24.0 mm (true 24 mm) on pair 9.

## Steps
1. pip install flask numpy opencv-python-headless gunicorn
2. (only to redo calibration) python -m stereo_lib.calibrate_single --dirs data/calib/left data/calib/right --cols 9 --rows 6 --square 24 --baseline 80
3. python -m tools.selftest
4. python app.py -> http://127.0.0.1:5001/stereo
5. Photos: slide the phone EXACTLY the same distance every time, along a straight edge, no rotation, objects still.
   Put a ruler or a card of known length in every scene: if it measures X instead of the true L, multiply all results
   of that pair by L/X (or change "slide distance" until the ruler is right).
6. Part 2 by hand: docs/problem2_outline.md ; check numbers: python -m tools.part2_numeric_example
Room video (Part 3): put the laptop showing the checkerboard in the room so BOTH shots see it, tick "checkerboard visible", and slide the phone along a straight edge (a long baseline of 20-30 cm works best for rooms). Without the board, the pose is estimated from features and is less reliable.
Render: gunicorn app:app --workers 1 --timeout 120

## Sample pairs on the web page (sample_data/stereo_pairs/)
3 object pairs (o01 box, o02 cone, o03 globe; pose read from the checkerboard in the scene) and 6 checkerboard pairs (s01-s06, ~0.3-1.1 m) appear as a clickable gallery at the top of Part 1 on /stereo.
Each pair's relative pose was computed from the checkerboard itself (solvePnP) and stored in samples.json, so
measuring one 24 mm square gives 24.0-24.3 mm. To add your own object samples: copy sNN_L.jpg, sNN_R.jpg,
sNN_T.jpg (300x400 thumbnail) into that folder and add an entry to samples.json WITHOUT "R"/"T" but WITH "baseline_mm" (slide distance); or just use the
upload form (pose is then estimated from the photos using your "slide distance").

## Wall-plane mode (Part 3, plain walls)
Choose "Wall-plane segments": the app fits the wall plane from matched features, then each click is intersected with that plane,
so no per-point matching is needed on blank walls. All points must lie ON the same flat wall (baseboard bottom counts, floor does not).
Put a ruler/tape measure on the wall as segment 1 and type its length in "reference length" to fix the scale.

## Page behaviour (what a reviewer sees)
Opening /stereo loads the first sample pair (shoe box) and shows its measurement immediately, using stored click points
(sample_data/stereo_pairs/samples.json -> "demo"). The gallery under the result switches to other samples, each showing its own
stored result. "Clear" lets the reviewer click their own points. To change a default: select the sample, Clear, click your points,
Measure, then "Save points as this sample's default" (works when running locally; commit samples.json afterwards).

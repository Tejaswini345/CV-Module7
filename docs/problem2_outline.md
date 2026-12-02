# Problem 2 - Uncalibrated stereo size estimation: derivation outline (WRITE BY HAND, then SCAN)
1. Epipolar geometry: x2^T F x1 = 0, F = K2^-T [t]x R K1^-1. Properties: rank 2, 7 DOF, F e1 = 0, F^T e2 = 0.
2. Estimate F: one row per match (x2 x1, x2 y1, x2, y2 x1, y2 y1, y2, x1, y1, 1) . f = 0. Hartley
   normalisation (centroid 0, mean distance sqrt2), SVD -> last right singular vector, enforce rank 2 by zeroing
   the smallest singular value, denormalise F = T2^T F' T1. Do a small numeric example (8 points).
3. Uncalibrated rectification: find H1, H2 sending e1, e2 to infinity (1,0,0) so epipolar lines are horizontal.
4. In the rectified pair: Z = fB/d, X = B(x-cx)/d, Y = B(y-cy)/d  (f, B unknown).
5. Remove the unknown scale: place a reference object of KNOWN length in the scene. Frontal reference:
   B = L_ref / |(xa-cx)/da - (xb-cx)/db|. Then object width/height = B * |(x1-cx)/d1 - (x2-cx)/d2| etc.
   Depth-direction lengths additionally need f (EXIF, or a 2nd reference along Z).
6. General statement: F alone gives only a PROJECTIVE reconstruction (P2 = [[e2]x F | e2], ambiguity H 4x4).
   Upgrading to metric needs extra info: known K (self-calibration via IAC/Kruppa) or known lengths/angles.
Cite: Hartley & Zisserman, Multiple View Geometry (2nd ed.); Hartley 1997 "In defense of the eight-point algorithm";
OpenCV docs (stereoRectifyUncalibrated); your course notes.

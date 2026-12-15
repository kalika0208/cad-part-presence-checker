# CAD vs Real: Part Presence Checker

## Run
```
pip install -r requirements.txt
python detect_parts.py --real 0000_Real.jpeg --cad 0000_CAD.png \
    --mask 0000_Mask.png --json 0000_PartNamesToPixelMap.json --out results
```
Outputs `results/result.png` (CAD | Real, green = present, red = absent) and `results/report.json`.

## Problem 1 - approach
1. Align CAD to real (ECC homography on gradient maps); warp mask with nearest-neighbour so label ids stay intact.
2. For each JSON part, region = pixels where mask == StencilValue.
3. Score = 0.7 * edge coverage (CAD edges that also exist in real within 4 px) + 0.3 * texture ratio.
4. score >= 0.40 -> PRESENT, else ABSENT; region area < 60 px -> NOT_VISIBLE_IN_VIEW (don't call it missing).
Tune `--thr` on the provided samples. Known limits: lighting, heavy occlusion, big pose gap.

## Problem 2 - architecture (location / dimension check)
```
Real image --> Pose estimation (PnP from keypoints / render-and-compare, or FoundationPose)
                    |
CAD model  --> Render at estimated pose --> CAD image + part mask (per-part ID)
                    |
Real image --> Part segmentation (fine-tuned SAM2 / Mask2Former, trained on CAD renders
               with domain randomization: lighting, texture, background)
                    |
        Per-part comparison (real mask vs rendered mask)
          - Presence : mask area / classifier score
          - Location : centroid offset, IoU, Chamfer distance (px -> mm via known box size)
          - Dimension: bbox/ellipse fit of bolt head, washer OD (px -> mm scale from box edges)
          - Type     : crop classifier (M8 vs M10, washer small vs large)
                    |
        Rule engine with tolerances (mm) --> PASS / MISSING / MISPLACED / WRONG SIZE
                    |
        Report + overlay UI, low-confidence cases -> human review -> feeds retraining
```
Key points: synthetic data from CAD (stencil masks give free labels), pose refinement loop
(re-render, re-align), a scale reference for mm accuracy, depth/multi-view for out-of-plane errors.

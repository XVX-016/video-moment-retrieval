# Failure cases (final config, test split)

Final config: `configs/final.yaml` (baseline + E5 background subtraction, chosen on dev; see `results/ablation.csv`).
Plots are saved in `results/failures/`. Each plot shows the score curve, the labelled
segment (orange shade) and the top-1 predicted segment (red dashed box).

Test split: 57 queries, R@1@0.3 = 0.175, R@1@0.5 = 0.105, R@1@0.7 = 0.035, mIoU = 0.125.
The 5 lowest-IoU test queries (all IoU 0.0):

## 1. q00 `Arrest048_x264.mp4` — "A man in police uniform grabbed the man in red..." (labelled 38.4-43.0 s, predicted 98-115 s, IoU 0.0)
Plot: `results/failures/q00_Arrest048_x264.png`
Curve peak = 0.148 at 102 s, outside the labelled segment. The labelled 38.4-43.0 s region is near the curve floor (mean in-segment score -0.002 vs out-of-segment -0.003).
Likely cause: the short arrest action scores lower than a later, visually busier part of the video, so the thresholded region lands elsewhere.

## 2. q03 `Arrest046_x264.mp4` — "A male police officer walked from the bottom of the screen..." (labelled 184.6-202.2 s, predicted 17-31 s, IoU 0.0)
Plot: `results/failures/q03_Arrest046_x264.png`
Curve peak = 0.098 at 115 s, outside the labelled segment. The labelled 184.6-202.2 s region shows only a small bump; the highest activity is earlier.
Likely cause: the walking officer is a small, slow motion against a busy background, so the similarity peak lands on an earlier, more textured frame.

## 3. q05 `Arrest050_x264.mp4` — "A police car followed and parked next to the building..." (labelled 72.9-101.3 s, predicted 178-208 s, IoU 0.0)
Plot: `results/failures/q05_Arrest050_x264.png`
Curve peak = 0.113 at 192 s, outside the labelled segment. The labelled 72.9-101.3 s region has a mean in-segment score of -0.033, below the out-of-segment mean of 0.005.
Likely cause: the police-car event is not the strongest match for the query wording; a later scene with similar colours/objects scores higher.

## 4. q09 `Arson025_x264.mp4` — "A man ran to the driver's seat of the car next to the burning car..." (labelled 90.1-100.7 s, predicted 51-74 s, IoU 0.0)
Plot: `results/failures/q09_Arson025_x264.png`
Curve peak = 0.103 at 35 s, outside the labelled segment. The labelled 90.1-100.7 s region shows only a low bump.
Likely cause: the query describes a secondary action (getting into a car) that is visually similar to earlier car activity, so the peak lands on the earlier segment.

## 5. q12 `Arson024_x264.mp4` — "A man in white poured gasoline on a man lying in the lower right corner." (labelled 41.4-43.5 s, predicted 47-57 s, IoU 0.0)
Plot: `results/failures/q12_Arson024_x264.png`
Curve peak = 0.115 at 49 s, just after the labelled segment. The labelled 41.4-43.5 s region has a mean in-segment score of 0.027, close to the peak.
Likely cause: the action is very short (2.1 s) and the peak falls one segment later, so the 2 s minimum-length expansion overshoots the labelled window.
"
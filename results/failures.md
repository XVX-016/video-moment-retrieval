# Failure cases (final config, test split)

Final config: `configs/final.yaml` (baseline + E2 tiling, chosen on dev; see `results/ablation.csv`).
Plots are saved in `results/failures/`. Each plot shows the score curve, the labelled
segment (orange shade) and the top-1 predicted segment (red dashed box).

Test split: 30 queries, R@1@0.5 = 0.933, mIoU = 0.804. The 5 lowest-IoU test queries:

## 1. q37 `corridor_01.mp4` — "a person in a blue shirt stands in the corridor" (labelled 42-49 s, predicted 26-32 s, IoU 0.0)
Plot: `results/failures/q37_corridor_01.png`
The curve has its highest peak (about 0.10) at 26-33 s. The labelled 42-49 s region has only a small bump (about 0.03), and a later event at 75-82 s is also higher (about 0.08).
Likely cause: the static "stands" event gives a weak peak, and another corridor event with the same background scores higher with "blue shirt" in the query.

## 2. q42 `gate_02.mp4` — "a person carrying a bag stands near the gate" (labelled 62-71 s, predicted 38-45 s, IoU 0.0)
Plot: `results/failures/q42_gate_02.png`
The labelled 62-71 s region gives a moderate bump (about 0.095). The highest peaks are at 91-97 s (about 0.12). The chosen 38-45 s region (about 0.116) is just above the labelled bump.
Likely cause: the gate background is shared by several events, so the bag/standing wording does not separate the labelled event from other gate events.

## 3. q03 `lot_01.mp4` — "two people walk toward each other" (labelled 85-92 s, predicted 86-93 s, IoU 0.75)
Plot: `results/failures/q03_lot_01.png`
The peak (about 0.087) is at 90 s inside the labelled segment, and the predicted box covers 86-93 s.
Likely cause: the predicted segment starts one second late (likely boundary placement), while the peak is inside the labelled segment. The earlier 10-16 s event (about 0.08) is close in height.

## 4. q18 `warehouse_01.mp4` — "a person in a blue shirt stands near the shelves" (labelled 68-75 s, predicted 69-76 s, IoU 0.75)
Plot: `results/failures/q18_warehouse_01.png`
The curve rises sharply at 68 s and stays high (about 0.05) until 75 s. The peak is at 74 s, near the right edge. The predicted box is shifted one second later.
Likely cause: the peak sits at the right edge of the plateau, so the threshold expansion and min-length fitting place the segment 1 s late. Other warehouse events at 7-15 s and 29-38 s are close in score.

## 5. q19 `warehouse_01.mp4` — "two people walk in the warehouse" (labelled 85-92 s, predicted 86-93 s, IoU 0.75)
Plot: `results/failures/q19_warehouse_01.png`
The labelled 85-92 s region is the highest peak (about 0.092) at 92 s, right at the segment edge. An earlier event at 30-38 s peaks at about 0.078.
Likely cause: same as q18: the peak is at the end of the event, so the predicted box is 1 s late. A visually similar earlier event has a close score.

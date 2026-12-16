# Pyronear YOLO11s production baselines

Every release of [`pyronear/yolov11s`](https://huggingface.co/pyronear/yolov11s) with distinct weights,
benchmarked with the leaderboard protocol: confidence selected on **val** (max F1), scored on the
2640-frame **test** split, box matching at IoU ≥ 0.1 (class-agnostic). mIoU is the mean IoU of the
matched (true-positive) boxes. P@R.95 / P@R.98 is the best box-precision attainable while keeping
recall ≥ 0.95 / 0.98 ("—" = recall never reached). No release reaches 0.99 recall. All are
9.43M params, 55.3 GFLOPs, ~3.05 ms latency (RTX 4090, 1024px).

| Release | F1 | P | R | mIoU | Image FPR | P@R.95 | P@R.98 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mighty-mongoose v5.1.0 ⚠ | **0.930** | 0.922 | 0.939 | 0.782 | 0.107 | 0.879 | 0.656 |
| colorful-chameleon v3.0.0 ⚠ | 0.909 | 0.892 | 0.926 | 0.771 | 0.176 | 0.839 | 0.558 |
| legacy ⚠ | 0.907 | 0.888 | 0.928 | 0.781 | 0.145 | 0.825 | 0.508 |
| orbital-owl v7.0.0 | 0.873 | 0.866 | 0.879 | 0.723 | 0.134 | 0.607 | — |
| *nimble-narwhal v6.0.0 (reference)* | 0.872 | 0.853 | 0.891 | 0.717 | 0.125 | 0.539 | — |
| tenacious-tiger v8.3.0 (latest) | 0.866 | 0.889 | 0.844 | 0.711 | 0.092 | 0.563 | — |
| plucky-pelican v7.1.0 | 0.856 | 0.884 | 0.829 | 0.726 | 0.101 | 0.545 | — |
| quick-quokka v8.0.0 | 0.854 | 0.848 | 0.860 | 0.729 | 0.142 | 0.508 | — |
| swift-swallow v8.2.0 | 0.853 | 0.889 | 0.820 | 0.713 | 0.087 | 0.546 | — |

⚠ **Not comparable (unverified possible overlap):** `legacy`, v3.0.0 and v5.1.0 were trained on an
older `pyronear-mlops` `wildfire/full` dataset, whereas v6+ train on pyro-dataset's `yolo_train_val`,
which excludes this test split. They also score ~0.05 F1 higher on val, so their training data likely
overlaps our val/test frames; this could not be checked here.

Notes: v8.1.0 (rapid-raccoon, F1 0.861) is on the full leaderboard and is not repeated here.
v5.0.0 has no weights. `pyronear/yolov11n` was excluded because it is the stock 80-class COCO
yolo11n, not a smoke detector. Full results: `data/08_reporting/leaderboard.txt` and
`baseline_comparison.md`.

## YOLO26 (trained here) vs the best baseline

YOLO26s / YOLO26n trained on this dataset's train split (1024px, 100 epochs, batch 16, patience 20,
seed 42), scored with the same protocol as above. They are compared with the best comparable
baseline, **orbital-owl v7.0.0** (top F1 among the v6+ releases), plus the reference v6 and the
latest v8.3. Neither YOLO26 model reaches 0.95 recall, so precision at 0.85 / 0.90 recall is
added to give a comparison point where every model has a value.

| Model | F1 | P | R | mIoU | Image FPR | P@R.85 | P@R.90 | P@R.95 | max recall | Params(M) | GFLOPs | Latency(ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **orbital-owl v7.0.0 (best baseline)** | **0.873** | 0.866 | 0.879 | 0.723 | 0.134 | 0.903 | **0.847** | **0.607** | **0.972** | 9.4 | 55.3 | **3.05** |
| *nimble-narwhal v6.0.0 (reference)* | 0.872 | 0.853 | **0.891** | 0.717 | 0.125 | **0.914** | 0.838 | 0.539 | 0.956 | 9.4 | 55.3 | 3.04 |
| tenacious-tiger v8.3.0 (latest) | 0.866 | **0.889** | 0.844 | 0.711 | 0.092 | 0.883 | 0.784 | 0.563 | 0.967 | 9.4 | 55.3 | 3.06 |
| yolo26s-smoke | 0.834 | 0.832 | 0.835 | **0.761** | **0.061** | 0.796 | 0.580 | — | 0.940 | 9.9 | 58.4 | 3.90 |
| yolo26n-smoke | 0.823 | 0.802 | 0.847 | 0.750 | 0.106 | 0.795 | 0.560 | — | 0.944 | **2.5** | **15.2** | 3.63 |

**YOLO26s vs orbital-owl v7.0.0** (similar size: 9.9M vs 9.4M params):

- **Detection quality is worse:** F1 −0.039 (0.834 vs 0.873), precision −0.034, recall −0.044.
- **The gap widens at high recall,** which matters most because recall is enforced server-side.
  At 0.90 recall YOLO26s keeps 0.58 precision vs 0.85 for orbital-owl. It never reaches 0.95
  recall (max 0.940), while orbital-owl keeps 0.61 precision there.
- **Better on false alarms and box tightness:** image FPR 0.061 vs 0.134, less than half as many
  background frames that fire. mIoU 0.761 vs 0.723, the highest in this table.
- **Slightly slower:** 3.90 vs 3.05 ms (+28%), with similar params and GFLOPs.

**YOLO26n** is 3.8× smaller and 3.6× cheaper in GFLOPs, but scores 0.05 F1 lower than orbital-owl
and also fails to reach 0.95 recall. It is not faster on GPU at batch 1 (3.63 ms).

**Verdict:** YOLO26 does not replace the production YOLO11s here. Its lower FPR and tighter boxes
come at the cost of recall headroom, and recall is the constraint that matters. The gap is due to
the **architecture, not the training recipe**. A YOLO11s trained here with the identical recipe and
data (`yolo11s-smoke-repro`, commit `1f6c104`, later dropped from the board) scored F1 0.870
(P 0.890, R 0.852, FPR 0.131), matching the production releases. YOLO26s is 0.036 F1 below it
under the same conditions.

## Re-benchmark on the pyro-dataset v4.7.0 test split

All 20 leaderboard models were re-scored on the **v4.7.0** test split (3,924 frames: 1,962 smoke /
1,962 background; 240 smoke and 825 background sequences). Confidence is still selected on the same
val split, so only the test set changes. Predictions on the 2,005 frames shared with the old test
split are identical to the earlier runs for every model. Three views:

- **Full v4.7.0 test.**
- **New frames only**: 1,919 frames not in the old (v4.0.0) test split (1,262 smoke, 191 smoke sequences).
- **Cameras unseen by every model**: 474 frames (373 smoke, 40 smoke / 44 background sequences)
  from camera views in neither our train split nor v4.7.0's train/val. This is the fairest
  generalization test, but it is small: one sequence = 2.5 points of sequence recall.

Columns: frame F1, frame recall, image FPR, smoke sequences missed entirely, and background-sequence
false-alarm rate (at each model's val-selected confidence).

| Model | Full: F1 | R | FPR | seq missed | seq FA | New frames: F1 | R | FPR | Unseen cams: F1 | R | FPR | seq missed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tenacious-tiger v8.3.0 (latest prod) | 0.853 | 0.819 | 0.135 | 6/240 | 0.179 | 0.851 | 0.818 | 0.236 | 0.809 | **0.752** | 0.327 | 1/40 |
| orbital-owl v7.0.0 | 0.860 | **0.837** | 0.204 | 6/240 | 0.267 | 0.853 | 0.824 | 0.361 | 0.791 | 0.692 | 0.416 | 3/40 |
| nimble-narwhal v6.0.0 (reference) | 0.848 | 0.831 | 0.210 | 6/240 | 0.253 | 0.831 | 0.804 | 0.399 | 0.774 | 0.690 | 0.376 | 1/40 |
| sensitive-detector v1.1.0 | 0.853 | 0.825 | 0.335 | 5/240 | 0.406 | 0.849 | 0.816 | 0.504 | **0.815** | **0.752** | 0.584 | **0/40** |
| colorful-chameleon v3.0.0 ⚠ | **0.872** | 0.863 | 0.234 | **3/240** | 0.304 | 0.847 | 0.831 | 0.365 | 0.749 | 0.687 | 0.337 | 2/40 |
| mighty-mongoose v5.1.0 ⚠ | 0.845 | 0.779 | 0.110 | 20/240 | 0.159 | 0.788 | 0.688 | 0.132 | 0.575 | 0.417 | **0.099** | 12/40 |
| legacy ⚠ | 0.849 | 0.812 | 0.185 | 10/240 | 0.244 | 0.809 | 0.746 | 0.272 | 0.656 | 0.529 | 0.228 | 5/40 |
| rfdetr-nano (trained here) | 0.871 | 0.813 | **0.078** | 6/240 | **0.092** | **0.855** | 0.788 | 0.170 | 0.806 | 0.707 | 0.188 | 2/40 |
| lwdetr-small-paper (trained here) | 0.857 | 0.813 | 0.147 | 8/240 | 0.188 | 0.840 | 0.792 | 0.280 | 0.769 | 0.672 | 0.366 | 3/40 |
| deimv2-s (trained here) | 0.826 | 0.792 | 0.090 | 6/240 | 0.133 | 0.804 | 0.762 | 0.157 | 0.733 | 0.648 | 0.178 | 4/40 |
| yolo26s-smoke (trained here) | 0.797 | 0.758 | 0.106 | 7/240 | 0.130 | 0.778 | 0.720 | 0.207 | 0.703 | 0.586 | 0.188 | 2/40 |

The full 20-model tables are in `data/08_reporting/test_v47*/` (`leaderboard.txt`,
`sequence_leaderboard.txt`).

**Takeaways:**

- **The old releases' lead was specific to the old test frames.** mighty-mongoose v5.1.0 drops from
  F1 0.930 on the v4.0.0 test to 0.788 on new frames and 0.575 on unseen cameras, missing 12 of 40
  sequences there. legacy and v3.0.0 drop too. This supports the earlier suspicion that their
  training data overlapped the old test frames.
- **Everything is harder on new data:** recall drops 7–18 points from the full split to unseen
  cameras (28–36 for legacy and v5.1.0), and image FPR nearly doubles on new frames (1.7–2.2×).
- **Recent production releases generalize best to unseen cameras** (v8.3 and the sensitive detector:
  recall 0.752, at most 1 of 40 sequences missed), ahead of every model trained here. Part of this is
  likely more and more varied training data (v8.3 trained on v4.7.0, which includes the new
  deployments), not the architecture.
- **rfdetr-nano still has by far the fewest false alarms** (seq false-alarm rate 0.092 vs 0.18–0.27
  for v6–v8.3 on the full split) at similar sequence recall (6/240 missed), and the top F1 among
  comparable models (0.871).

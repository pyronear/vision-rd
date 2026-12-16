# Detector constraints

Requirements a smoke detector must meet to replace the production YOLO11s, and how we evaluate
them. Gathered from the detector-improvement discussion (Nov 2026). Keep this file updated as
constraints change.

## Deployment

- **Runs on a Raspberry Pi**, on the camera tower, on CPU. Pyronear's towers capture every 30 s;
  the Pi runs the detector and sends full frames + boxes to a server.
- **≤ 30 s per inference** (one frame, end to end: preprocessing, model, postprocessing).
- **RAM**: must fit on the Pi alongside the rest of the station software.
- Open questions that change the budget:
  - Pi model (Pi 4 vs Pi 5) and RAM size.
  - Number of camera views per Pi: if one Pi serves several azimuths per 30 s cycle, the
    per-frame budget is 30 s divided by the number of views.
  - Export runtime available on the Pi (ONNX Runtime, NCNN, OpenVINO, …).

## What the detector is optimized for

- **A server-side temporal model** analyzes each sequence and corrects false positives. The
  detector's job is to **not miss smoke**, while forwarding as little junk as possible.
- **Primary metric: precision at sequence recall ≥ 0.95 / 0.98 / 0.99.**
  - Recall is counted **per sequence**: a smoke sequence counts as detected if any frame has a
    box matching the smoke (IoU ≥ 0.1).
  - Precision counts **every box sent**, background frames included.
  - Also report **false boxes per background frame** (independent of the test set's
    smoke/background mix; server load ≈ this × background frames per day) and how many smoke
    frames per caught sequence still get a box (the temporal model builds tubes over frames).
  - Report thresholds **calibrated on val and applied to test** (deployment-like), together with
    the recall actually reached on test. Thresholds read off the test curve are optimistic.
- Frame-level P/R/F1 and mIoU are secondary diagnostics.

## Evaluation rules

- **Test set**: pyro-dataset **v4.7.0** test split (`test_v47`), plus two views:
  - frames new in v4.7.0 (not in the v4.0.0 test);
  - **cameras unseen by every model** (in neither our train split nor v4.7.0 train/val): the
    proxy for new deployments. Small (40 smoke sequences): 1 sequence = 2.5 recall points.
- The old v4.0.0 test split is kept for continuity only.
- **Sequences**: frames from the same `<source>_<camera>_<azimuth>`, ≤ 30 min apart, ordered by
  the filename timestamp.
- **Leakage**: no exact duplicates or shared event windows between train and test, but about half
  of the test smoke sequences have train frames of the same camera within 3 h (likely the same
  fire). Inflates recall by ~1–5 points. Prefer camera-disjoint or time-disjoint splits for new
  evaluations.
- **Run-to-run noise ≈ ±0.02 F1** for an identical YOLO11s recipe and data (v7.0.0 vs v7.1.0).
  Compare recipe or data changes over 2–3 seeds, not single runs.
- The old releases (`legacy`, v3.0.0, v5.1.0) likely trained on frames of the old test and val
  splits; don't use them as evidence on those splits.

## Reference numbers (v4.7.0 test, val-calibrated threshold)

| Model | P @ seq-R ≥ 0.95 | ≥ 0.98 | ≥ 0.99 | FP boxes / bg frame @ 0.99 | Params | GFLOPs @1024 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| rfdetr-nano | 0.917 | 0.839 | 0.760 | 0.13 | 31.5M | 329 |
| tenacious-tiger v8.3.0 (YOLO11s) | 0.842 | 0.673 | 0.375 | 0.71 | 9.4M | 55 |

Full tables: `data/08_reporting/test_v47*/sequence_leaderboard.txt`.

## Measured CPU cost (proxy for the Pi)

ONNX Runtime, 4 threads pinned to 4 efficiency cores of an i9-14900KF (`scripts/bench_onnx_cpu.py`),
forward pass only. These cores are several times faster than a Pi's, so absolute numbers are
**not** Pi numbers; ratios between models transfer better. Re-run the script on the target Pi.

| Model | Input | Latency FP32 | Latency INT8 (dynamic) | Peak RAM FP32 | Peak RAM INT8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s (v8.3) | 1024 | 314 ms | 365 ms | 499 MB | 438 MB |
| YOLO11s (v8.3) | 640 | 116 ms | 141 ms | 284 MB | 214 MB |
| RF-DETR-nano | 1024 | 1,948 ms | 1,763 ms | 1,528 MB | 1,443 MB |
| RF-DETR-nano | 768 | 883 ms | – | 702 MB | – |
| RF-DETR-nano | 640 | 556 ms | 483 ms | 490 MB | 331 MB |
| RF-DETR-nano | 512 | 331 ms | 284 ms | 351 MB | 261 MB |

Accuracy of the 1024-trained RF-DETR-nano checkpoint run at lower resolution **without
retraining** (v4.7.0 test, val-calibrated precision at sequence recall):

| Model | Input | P @ seq-R ≥ 0.95 | ≥ 0.98 | ≥ 0.99 | FP boxes / bg frame @ 0.99 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR-nano | 1024 | 0.917 | 0.839 | 0.760 | 0.13 |
| RF-DETR-nano | 768 | 0.897 | 0.765 | 0.514 | 0.35 |
| RF-DETR-nano | 640 | 0.868 | 0.735 | 0.603 | 0.26 |
| RF-DETR-nano | 512 | 0.616 | 0.479 | 0.096 | 3.65 |
| YOLO11s v8.3 | 1024 | 0.842 | 0.673 | 0.375 | 0.71 |

Results: `data/07_model_output_resolution/`.

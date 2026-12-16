# RF-DETR-nano at 1024×576: results report

**Date:** 2026-11-30 · **Test split:** pyro-dataset v4.7.0 test (1,962 smoke frames + 1,962 background
frames; 240 smoke sequences + 825 background sequences, 30-min gap) · **Matching:** class-agnostic,
greedy, IoU ≥ 0.1.

## TL;DR

- **RF-DETR-nano trained at 1024×576** (16:9, the camera aspect ratio) is the best model we have on
  this test set. It gives the fewest false alarms at 95% and 98% sequence recall. Its frame-level F1 (0.875)
  is the best of the five models, and its background-frame false-positive rate (6.2%) is the lowest.
- **Cost:** 152.6 GFLOPs, **2.8×** YOLO11s (55.3). On 4 CPU cores: 882 ms FP32 vs 314 ms for YOLO11s,
  and 710 MB peak RAM vs ~500 MB. That is **46%** of the square 1024² RF-DETR, which it matches or beats.
- **At 99% sequence recall** (threshold read off the test curve), it alarms on **19%** of
  background sequences, vs **37%** for YOLO11s v8.3 (prod) and **32%** for v7.0. Its *box* precision
  at that point (0.600) is lower than v7.0's (0.651): it emits several boxes per plume at low
  confidence, but those extra boxes land on the smoke frames, not on the background.
- **800×448 is not worth it:** half the cost, but it loses 7 points of frame recall and its precision
  collapses above 95% sequence recall.
- **ONNX export** of the 1024×576 model is ready (FP32 and dynamic INT8). See [ONNX export](#onnx-export).

## Methodology

### Data

- **Training / validation** (all models trained here): pyro-dataset **v4.0.0-corrected**, 14,767 train /
  1,426 val frames, one class (smoke).
- **Test:** pyro-dataset **v4.7.0** test split, 3,924 frames (1,962 with smoke boxes, 1,962 background).
  It groups into 240 smoke sequences and 825 background sequences.
- **Sequences:** frames of the same `<source>_<camera>_<azimuth>`, ordered by the timestamp in the
  filename. A new sequence starts after a gap of more than 30 min. A sequence is a *smoke* sequence if
  at least one of its frames has a ground-truth box; otherwise it is a *background* sequence.
- **Leakage caveat:** about half of the test smoke sequences have training frames from the same camera
  within 3 h (probably the same fire). This inflates recall by about 1–5 points for every model.
  The production YOLOs were trained by Pyronear on their own splits; the older ones (legacy, v3.0.0,
  v5.1.0) probably saw some of these test frames.

### Matching (shared by every metric)

On each frame, predicted boxes are sorted by confidence (highest first). Each one is matched greedily
to the unclaimed ground-truth box with the highest IoU, provided **IoU ≥ 0.1**. Each ground-truth box can
be claimed once, and matching ignores the class. A matched prediction is a **true positive (TP)**. An
unmatched prediction is a **false positive (FP)**, including one on a smoke frame that lands in the wrong
place. An unmatched ground-truth box is a **false negative (FN)**. IoU 0.1 is deliberately lenient: smoke
has no crisp boundary, and an alert only needs to point at the right plume.

### Frame-level metrics (single images)

All are computed at one confidence threshold:

| Metric | Definition |
| :--- | :--- |
| Precision | TP / (TP + FP), **boxes on smoke frames only** |
| Recall | TP / (TP + FN), ground-truth boxes on smoke frames |
| F1 | 2·P·R / (P + R) |
| Image FPR | background frames with ≥ 1 box / all background frames |
| FP boxes / bg frame | boxes on background frames / background frames |
| Mean IoU | mean IoU of the TP pairs (localisation quality) |
| Box precision at box recall R | sweep the threshold over every box score on the test set; best smoke-frame precision among thresholds with box recall ≥ R ("—" if R is never reached) |

False positives on background frames are not in frame-level precision; they are measured separately by
image FPR. The frame-level confusion matrices count frames, not boxes. A smoke frame is *detected* if it
has at least one TP box. A background frame is a *false positive* if it has any box.

### Sequence-level metrics (alerting)

| Metric | Definition |
| :--- | :--- |
| Sequence recall | smoke sequences with ≥ 1 TP box in any frame / smoke sequences. A box in the wrong place does **not** count |
| Sequence FPR | background sequences with ≥ 1 box in any frame / background sequences |
| Alarm precision | detected smoke sequences / (detected smoke + alarmed background sequences). Depends on the 240 : 825 mix |
| P @ seq-R ≥ X | at the chosen threshold: TP boxes / **all** boxes sent, on smoke **and** background frames |
| FP boxes / bg frame | as above, at the same threshold |

"P @ seq-R" is a box precision, not a sequence precision. It answers: *if the threshold is set so that
X% of fires raise an alarm, what fraction of the boxes the camera sends are real smoke?* Every false box
would reach a human or a server filter, so this is the cost side of the alerting trade-off.

### How thresholds are selected

Every model's raw scores are calibrated differently: YOLO scores high and peaky, DETRs lower and more
spread. A fixed threshold would therefore be unfair, so each model gets its own:

1. **Inference** runs once on val and test at confidence ≥ 0.01, keeping every candidate box.
   Thresholds are applied afterwards.
2. **Frame-level operating point (F1-optimal):** on **val**, scan the threshold over 0.01, 0.02, …, 0.95.
   At each step compute box F1 on val (same matching) and keep the threshold with the highest F1. On ties
   the lower threshold wins. The frame-level table is then scored on **test** at that threshold. Test is
   never used to pick it. The same threshold gives the "op" sequence numbers (sequences detected / missed).
3. **Thresholds for a target sequence recall X** (0.95 / 0.98 / 0.99), reported two ways:
   - **Val-calibrated (deployment-like):** on **val**, take the **highest** grid threshold whose val
     sequence recall is ≥ X, then apply it on test. Report the test precision and the test sequence recall
     it actually reached (it may fall short of X). Val has 161 smoke sequences (and 141 background ones), so at
     0.99 just one or two missed sequences decide the threshold, which makes this noisy.
   - **Test-curve ("true" recall):** on **test**, among grid thresholds whose test sequence recall is ≥ X,
     take the one with the best box precision. This guarantees the recall is really reached, so models are
     compared at the same recall. But the threshold is read off test, so it is a best case. **The tables in
     this report use this version** unless stated otherwise.
4. **Box precision at box recall** (frame level) uses no grid: it sweeps every box score on test.

The thresholds are therefore per model and per target. A deployment would calibrate them on recent field
data from the target cameras.

### Cost

- **Params and GFLOPs:** PyTorch `FlopCounterMode`, batch 1, at the model's input size, counted on CUDA.
  On CPU the counter misses fused attention kernels.
- **CPU latency and peak RAM:** ONNX Runtime, batch 1, forward pass only (no pre/post-processing),
  4 threads pinned to 4 E-cores of an i9-14900KF; median latency and the process's peak RSS. These are
  not Raspberry Pi numbers; use them as ratios between models.

## All models tested

Same evaluation for every model (v4.7.0 test, IoU 0.1). Frame metrics use each model's val-selected F1
threshold. P @ seq-R uses the test-curve threshold. Sorted by frame F1. "Prod" marks a Pyronear
production YOLO release (downloaded, not trained here). All others were trained here on v4.0.0-corrected.

| Model | Family | Input | Params | GFLOPs | Conf | Frame P | Frame R | Frame F1 | Image FPR | Seq-R @op | Seq FPR @op | P @ seq-R 0.95 | 0.98 | 0.99 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **rfdetr-nano-r1024x576** (this exp.) | RF-DETR | 1024×576 | 30.4M | 152.6 | 0.34 | 0.918 | 0.835 | **0.875** | **0.062** | 0.983 | 0.087 | **0.946** | **0.889** | 0.600 |
| yolo11s colorful-chameleon v3.0.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.23 | 0.880 | 0.863 | 0.872 | 0.234 | 0.988 | 0.304 | 0.847 | 0.771 | 0.632 |
| rfdetr-nano | RF-DETR | 1024² | 31.5M | 328.7 | 0.40 | 0.938 | 0.813 | 0.871 | 0.078 | 0.975 | 0.092 | 0.927 | 0.839 | **0.737** |
| yolo11s orbital-owl v7.0.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.24 | 0.885 | 0.837 | 0.860 | 0.204 | 0.975 | 0.267 | 0.833 | 0.705 | 0.651 |
| lwdetr-small | LW-DETR | 1024² | 14.2M | 110.2 | 0.38 | 0.907 | 0.813 | 0.857 | 0.147 | 0.967 | 0.188 | 0.888 | 0.515 | 0.322 |
| yolo11s tenacious-tiger v8.3.0 (**current prod**) | YOLO11s | 1024² | 9.4M | 55.3 | 0.26 | 0.890 | 0.819 | 0.853 | 0.135 | 0.975 | 0.179 | 0.877 | 0.643 | 0.518 |
| yolo11s sensitive-detector v1.1.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.23 | 0.882 | 0.825 | 0.853 | 0.335 | 0.979 | 0.406 | 0.737 | 0.542 | 0.432 |
| yolo11s legacy (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.22 | 0.890 | 0.812 | 0.849 | 0.185 | 0.958 | 0.244 | 0.842 | 0.632 | 0.615 |
| yolo11s nimble-narwhal v6.0.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.21 | 0.865 | 0.831 | 0.848 | 0.210 | 0.975 | 0.253 | 0.773 | 0.655 | 0.513 |
| yolo11s swift-swallow v8.2.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.23 | 0.886 | 0.809 | 0.846 | 0.166 | 0.983 | 0.198 | 0.864 | 0.773 | 0.692 |
| yolo11s mighty-mongoose v5.1.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.25 | 0.924 | 0.779 | 0.845 | 0.110 | 0.917 | 0.159 | 0.703 | 0.382 | 0.382 |
| yolo11s rapid-raccoon v8.1.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.24 | 0.886 | 0.804 | 0.843 | 0.200 | 0.975 | 0.241 | 0.787 | 0.714 | 0.467 |
| lwdetr-tiny | LW-DETR | 1024² | 11.7M | 78.0 | 0.46 | 0.924 | 0.767 | 0.838 | 0.130 | 0.975 | 0.171 | 0.869 | 0.769 | 0.582 |
| yolo11s plucky-pelican v7.1.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.24 | 0.894 | 0.785 | 0.836 | 0.172 | 0.979 | 0.221 | 0.849 | 0.622 | 0.498 |
| rfdetr-nano-r800x448 (this exp.) | RF-DETR | 800×448 | 30.2M | 83.4 | 0.36 | 0.919 | 0.764 | 0.834 | 0.069 | 0.946 | 0.070 | 0.846 | 0.602 | 0.398 |
| yolo11s quick-quokka v8.0.0 (prod) | YOLO11s | 1024² | 9.4M | 55.3 | 0.19 | 0.838 | 0.822 | 0.830 | 0.261 | 0.983 | 0.301 | 0.743 | 0.696 | 0.493 |
| deimv2-s | DEIMv2 | 640² | 9.7M | 49.3 | 0.40 | 0.863 | 0.792 | 0.826 | 0.090 | 0.975 | 0.133 | 0.861 | 0.496 | 0.182 |
| dfine-small | D-FINE | 1024² | 10.2M | 66.4 | 0.40 | 0.895 | 0.741 | 0.811 | 0.139 | 0.950 | 0.187 | 0.783 | — | — |
| rtdetrv2-r18 | RT-DETRv2 | 1024² | 20.1M | 153.4 | 0.01 | 0.769 | 0.847 | 0.806 | 0.483 | 1.000 | 0.662 | 0.479 | 0.479 | 0.479 |
| dfine-nano | D-FINE | 1024² | 3.7M | 17.9 | 0.12 | 0.887 | 0.738 | 0.806 | 0.148 | 0.950 | 0.206 | 0.818 | 0.342 | — |
| yolo26s-smoke | YOLO26s | 1024² | 9.9M | 58.4 | 0.25 | 0.841 | 0.758 | 0.797 | 0.106 | 0.971 | 0.130 | 0.817 | 0.461 | 0.262 |
| yolo26n-smoke | YOLO26n | 1024² | 2.5M | 15.2 | 0.22 | 0.802 | 0.771 | 0.786 | 0.161 | 0.963 | 0.196 | 0.749 | 0.279 | — |

Seq-R / Seq FPR @op: sequence recall and FPR at the frame-level F1 threshold. "—": that sequence
recall is never reached on the 0.01–0.95 threshold grid. The rest of this report focuses on the two
RF-DETR rectangular runs, the square RF-DETR, the current production YOLO (v8.3) and v7.0.

Other readings from the full table:

- **The RF-DETR models have the lowest image FPR** (0.06–0.08), below every YOLO11s (0.11–0.34). The other
  DETRs sit at 0.09–0.15. RT-DETRv2 is an outlier: its F1 optimum sits at the grid floor (0.01).
- **v3.0.0 (colorful-chameleon) ranks second on frame F1.** It is one of the old releases that probably
  trained on frames of the old test/val splits, so treat its numbers with caution. It also fires on 23%
  of background frames.
- **Among the production releases, v8.2.0 holds precision best at high recall** (0.692 at 0.99). That is
  better than the current v8.3.0 (0.518), which has better frame-level F1.
- **The small DETRs (D-FINE, DEIMv2, LW-DETR) and YOLO26 lose precision sharply above 95% sequence
  recall.** The two full-resolution RF-DETRs are the only models trained here that stay above 0.83 at 0.98.

## Focus models: cost

| Model | Input | Params | GFLOPs | CPU latency FP32 (INT8) | Peak RAM FP32 (INT8) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| YOLO11s v7.0 (orbital-owl) | 1024² | 9.4M | 55.3 | 314 ms | 501 MB |
| YOLO11s v8.3 (tenacious-tiger, prod) | 1024² | 9.4M | 55.3 | 314 ms (365) | 499 MB (438) |
| RF-DETR-nano 1024² | 1024² | 31.5M | 328.7 | 1,948 ms (1,763) | 1,528 MB (1,443) |
| **RF-DETR-nano 1024×576** | 1024×576 | 30.4M | 152.6 | 882 ms (775) | 710 MB (610) |
| RF-DETR-nano 800×448 | 800×448 | 30.2M | 83.4 | 474 ms (410) | 431 MB (333) |

GFLOPs: PyTorch `FlopCounterMode` on CUDA (same as the leaderboard). Latency and RAM: ONNX Runtime,
4 threads pinned to 4 E-cores of an i9-14900KF, batch 1, forward pass only. These are not Raspberry
Pi numbers; the ratios between models carry over better than the absolute values. Latency follows
GFLOPs closely (2.8× / 1.5× / 6.2× vs YOLO11s).

## Single images (frame level)

### At the F1-optimal threshold (selected on val)

| Model | Conf | Precision | Recall | F1 | Image FPR | Mean IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s v7.0 | 0.24 | 0.885 | **0.837** | 0.860 | 0.204 | **0.738** |
| YOLO11s v8.3 (prod) | 0.26 | 0.890 | 0.819 | 0.853 | 0.135 | 0.727 |
| RF-DETR 1024² | 0.40 | **0.938** | 0.813 | 0.871 | 0.078 | 0.729 |
| **RF-DETR 1024×576** | 0.34 | 0.918 | 0.835 | **0.875** | **0.062** | 0.717 |
| RF-DETR 800×448 | 0.36 | 0.919 | 0.764 | 0.834 | 0.069 | 0.702 |

Precision, recall and F1 count boxes. Image FPR is the share of background frames with at least one box.

### Box precision at fixed box recall (smoke frames only, best threshold on test)

| Model | R 0.90 | 0.95 | 0.98 | 0.99 | Max recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s v7.0 | **0.755** | **0.501** | — | — | 0.962 |
| YOLO11s v8.3 (prod) | 0.719 | 0.466 | — | — | 0.960 |
| RF-DETR 1024² | **0.755** | 0.488 | **0.234** | **0.132** | 0.999 |
| RF-DETR 1024×576 | 0.730 | 0.418 | 0.178 | 0.089 | 0.999 |
| RF-DETR 800×448 | 0.493 | 0.182 | 0.061 | 0.036 | 0.996 |

"—" means the model never reaches that box recall at any threshold (YOLO's maximum is about 0.96).

![Frame-level PR curves](figures/pr_frame.png)

## Sequences (the alerting view)

A **smoke sequence is detected** if at least one of its smoke frames has a box matched to a ground-truth
box with IoU ≥ 0.1. A box in the wrong place does not count. A **background sequence false-alarms** if
any of its frames has any box. The question is: *how many false alarms do we pay to catch X% of fires?*

### Precision at target sequence recall (true values: threshold read off the test curve)

| Model | Seq-R ≥ 0.95 | ≥ 0.98 | ≥ 0.99 | Conf @0.99 | False boxes / bg frame @0.99 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s v7.0 | 0.833 | 0.705 | 0.651 | 0.15 | 0.30 |
| YOLO11s v8.3 (prod) | 0.877 | 0.643 | 0.518 | 0.06 | 0.39 |
| RF-DETR 1024² | 0.927 | 0.839 | **0.737** | 0.27 | **0.15** |
| **RF-DETR 1024×576** | **0.946** | **0.889** | 0.600 | 0.16 | 0.22 |
| RF-DETR 800×448 | 0.846 | 0.602 | 0.398 | 0.09 | 0.41 |

Precision here is **box precision over all frames**: true-positive boxes divided by all boxes sent, on smoke
and background frames. It is not a sequence-level precision; that is the alarm precision below.
Because the threshold is read off test, these are best-case operating points. With the threshold
calibrated on val, 1024×576 reaches 0.942 / 0.927 / 0.916, but at an actual test recall of
0.967 / 0.979 / 0.979, so it misses the 0.99 target. The table above is the fair comparison at 0.99.

### What happens at each operating point (sequence counts)

| Model | Target | Conf | Smoke seq. detected (of 240) | Background seq. alarmed (of 825) | Alarm precision | bg frames with a box (of 1,962) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s v7.0 | 0.95 | 0.41 | 229 | 137 (17%) | 0.63 | 220 (11%) |
| YOLO11s v8.3 (prod) | 0.95 | 0.42 | 228 | 88 (11%) | 0.72 | 138 (7%) |
| RF-DETR 1024² | 0.95 | 0.53 | 228 | 47 (6%) | 0.83 | 87 (4%) |
| **RF-DETR 1024×576** | 0.95 | 0.54 | 228 | **41 (5%)** | **0.85** | **58 (3%)** |
| YOLO11s v7.0 | 0.98 | 0.20 | 236 | 237 (29%) | 0.50 | 438 (22%) |
| YOLO11s v8.3 (prod) | 0.98 | 0.13 | 236 | 229 (28%) | 0.51 | 419 (21%) |
| RF-DETR 1024² | 0.98 | 0.37 | 236 | 89 (11%) | 0.73 | 176 (9%) |
| **RF-DETR 1024×576** | 0.98 | 0.38 | 236 | **63 (8%)** | **0.79** | **106 (5%)** |
| YOLO11s v7.0 | 0.99 | 0.15 | 238 | 262 (32%) | 0.48 | 497 (25%) |
| YOLO11s v8.3 (prod) | 0.99 | 0.06 | 239 | 303 (37%) | 0.44 | 585 (30%) |
| RF-DETR 1024² | 0.99 | 0.27 | 238 | **116 (14%)** | **0.67** | **241 (12%)** |
| RF-DETR 1024×576 | 0.99 | 0.16 | 238 | 155 (19%) | 0.61 | 284 (14%) |

Alarm precision = detected smoke sequences / all alarmed sequences. It depends on the 240 : 825 mix,
so use it to compare models, not as an absolute rate in the field.

Readings:

- **Catching fires is not where the models differ.** At each target all models detect about the same
  number of smoke sequences (that is how the threshold is chosen), and at the F1 operating point RF-DETR 1024×576 misses
  4 of 240 vs 6 for both YOLOs (3 misses shared). **What differs is the cost in false alarms:**
  YOLO's hardest smoke sequences get very low scores, so it has to drop to conf 0.06–0.20 to catch
  them, and at that level it fires on 21–30% of background frames.
- **At 0.99 the ranking depends on the metric.** On box precision YOLO v7.0 edges out 1024×576
  (0.651 vs 0.600). But 1024×576 still alarms on half as many background sequences (155 vs 262) and
  fires on far fewer background frames (284 vs 497). Its extra false boxes (1,363 in total, ~940 of
  them on smoke frames) are mostly duplicate or offset boxes on frames that do contain smoke, which
  don't add alarms. At 0.99 the square 1024² model is the best overall.

![Sequence-level curves](figures/pr_sequence.png)

### Confusion matrices at each target recall

Rows: true class. Columns: model decision. Percent of row. A smoke sequence/frame counts as detected
only with an IoU ≥ 0.1 match.

![Sequence-level confusion matrices](figures/confusion_sequence.png)

![Frame-level confusion matrices](figures/confusion_frame.png)

## ONNX export

`data/06_models/rfdetr-nano-r1024x576_onnx/` (from `checkpoint_best_total.pth`, EMA, epoch 20):

| File | Size | Input | Outputs |
| :--- | ---: | :--- | :--- |
| `model_1024x576.onnx` | 105 MB | `input` float32 `[1, 3, 576, 1024]` | `dets` `[1, 300, 4]`, `labels` `[1, 300, 2]` |
| `model_1024x576_int8.onnx` | 30 MB | same | same |

- **Preprocessing:** RGB, resize the full frame to 1024×576 (no letterbox; 1280×720 maps exactly),
  scale to [0, 1], normalize with ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225), NCHW.
- **Postprocessing:** `sigmoid(labels)`; take the top 300 (query, column) scores; box = `dets[query]`
  as normalized `cx, cy, w, h`. No NMS needed. Smoke is column 0.
- **Suggested thresholds** (from the test curve; recalibrate on site data): 0.54 (≈95% seq recall),
  0.38 (≈98%), 0.34 (F1 optimum).

**Accuracy check:** full val + test inference with ONNX Runtime (CPU), same evaluation as above:

| Runtime | Frame F1 (conf) | Frame P / R | Image FPR | P @ seq-R 0.95 / 0.98 / 0.99 | bg seq. alarmed @ 0.95 / 0.98 / 0.99 |
| :--- | ---: | :--- | ---: | :--- | :--- |
| PyTorch (reference) | 0.875 (0.34) | 0.918 / 0.835 | 0.062 | 0.946 / 0.889 / 0.600 | 41 / 63 / 155 |
| ONNX FP32 | 0.873 (0.37) | 0.938 / 0.816 | 0.057 | 0.946 / 0.889 / 0.628 | 41 / 64 / 144 |
| ONNX INT8 (dynamic) | 0.861 (0.39) | 0.946 / 0.791 | 0.047 | 0.951 / 0.858 / 0.626 | 36 / 77 / 154 |

FP32 is equivalent to PyTorch. The small differences come from the val-selected threshold landing on a
neighbouring grid step. INT8 (weights only, no calibration) costs about 1 point of frame F1 and is a
little worse at 0.98, for 12% lower latency and 100 MB less RAM. Use FP32 unless the RAM budget forces INT8.

## Caveats

- **Thresholds read off test are optimistic.** The val-calibrated 1024×576 thresholds reached only 0.979
  sequence recall on test when targeting 0.98/0.99. Val (1,426 frames) is small for calibrating the tail.
- **Training was interrupted.** Both RF-DETR runs were interrupted by host kernel panics (a faulty CPU core,
  since offlined) and resumed from `last.ckpt`. Best EMA val mAP50-95: 0.377 (1024×576, epoch 20,
  early-stopped at 40), 0.352 (800×448), vs 0.382 for 1024². A clean rerun may move results by roughly ±0.02.
- **Not a Pi measurement.** CPU latency was measured on desktop cores. Re-run `scripts/bench_onnx_cpu.py`
  on the target device.
- **YOLO at 1024².** The YOLO numbers use their production 1024² input; a 1024×576 YOLO was not evaluated.

## Reproduce

```bash
# figures + metrics.json (run from this directory)
uv run --frozen --project ../detector-leaderboard python scripts/make_report_figures.py \
  --test-dir ../detector-leaderboard/data/01_raw/datasets/test_v47 \
  --model "RF-DETR 1024x576=data/07_model_output/rfdetr-nano-r1024x576/test_predictions.json" \
  --model "RF-DETR 800x448=data/07_model_output/rfdetr-nano-r800x448/test_predictions.json" \
  --model "RF-DETR 1024²=../detector-leaderboard/data/02_intermediate/rfdetr-nano/test_v47_predictions.json" \
  --model "YOLO11s v8.3 (prod)=../detector-leaderboard/data/02_intermediate/yolo11s-tenacious-tiger-v8.3.0/test_v47_predictions.json" \
  --model "YOLO11s v7.0=../detector-leaderboard/data/02_intermediate/yolo11s-orbital-owl-v7.0.0/test_v47_predictions.json" \
  --output-dir report
# CPU cost
taskset -c 16-19 uv run python scripts/bench_onnx_cpu.py --threads 4 data/06_models/*_onnx/*.onnx
```

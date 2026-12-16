# 🎯 Detector Leaderboard

Frame-level **object-detection** evaluation and ranking of smoke detectors on pyro-dataset's flat
YOLO test split. Unlike the
[temporal-model-leaderboard](../../temporal-models/temporal-model-leaderboard/), this measures the
**raw detector** — how well a checkpoint localizes smoke boxes per frame — with **no temporal
logic**. It pits the production YOLO11s against a YOLO26 control and finetuned transformer detectors
(D-FINE, LW-DETR, RT-DETRv2, RF-DETR, DEIMv2) on identical metrics.

## Objective

Quantify a detector's per-frame localization quality before any sequence-level verification stage,
so detector checkpoints can be compared head-to-head on the same frame-level benchmark.

## Approach

Several detector families are compared on the same frame-level benchmark. Each is a registry in
`params.yaml`; all run at **1024px** (matching the production YOLO's input):

- **ultralytics** (`ultralytics_detectors`): the Pyronear production YOLO11s releases, downloaded
  from HuggingFace Hub at a pinned revision (each `pyronear/yolov11s` git tag, plus the
  sensitive detector). All are flagged **baseline** on the leaderboard (`evaluate.py --baseline`).
- **yolo_trained** (`yolo_trained_detectors`): YOLO detectors trained here on our train split with a
  single recipe (1024px, 100 epochs, batch 16, patience 20, seed 42). Includes a **YOLO11s** control
  (same arch as production — checks the data/pipeline reproduce the baseline) and **YOLO26s / YOLO26n**
  (newer arch; YOLO26s at 9.9M is the closest param match to the 9.4M production model). Each entry
  carries a `workers` count — YOLO26 uses `workers: 2` (see note below).
- **dfine** / **hf_detr** (`dfine_detectors`, `hf_detr_detectors`): HF Transformers DETR-family
  detectors — [D-FINE](https://huggingface.co/docs/transformers/model_doc/d_fine) nano/small,
  [LW-DETR](https://huggingface.co/docs/transformers/model_doc/lw_detr)-tiny, and
  [RT-DETRv2](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2)-r18 — each finetuned
  from a COCO-pretrained checkpoint to single-class smoke via the shared `AutoModelForObjectDetection`
  path.
- **rfdetr** (`scripts/*_rfdetr.py`): [RF-DETR](https://github.com/roboflow/rf-detr)-Nano. RF-DETR
  ships a pinned dependency set, so it runs in an **isolated virtualenv** (`.rfdetr-venv`) as
  standalone scripts rather than through the DVC pipeline; it emits the same prediction/profile JSON
  the evaluator and leaderboard read.
- **deimv2** (`scripts/*_deimv2.py`): [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)-S (the
  9.7M variant, closest to the 9.4M baseline). Its own repo/training loop, run in an isolated
  virtualenv (`.deimv2-venv`) on the cloned `deimv2_repo`, reusing the `rfdetr_coco` COCO conversion
  (category_id 1 → `num_classes=2`). Trained with its native recipe at 640px; emits the same JSON.

Pipeline stages (DVC `foreach` over each registry):

1. **prepare** (ultralytics) — download weights. **train** / **train_hf** / **train_yolo** —
   finetune each detector on the train split.
2. **infer** — run each detector on the **test** and **val** frames at a low confidence, caching all
   candidate boxes (the operating confidence is applied at evaluation, so it can be selected without
   re-running inference).
3. **evaluate** — select each detector's confidence threshold on **val** (max F1), then score on
   **test** at it. This keeps the comparison fair across architectures whose raw scores are
   calibrated differently (YOLO scores high and peaky; the DETRs score low and diffuse).
4. **profile** — measure params, GFLOPs, latency/img, peak GPU memory (see Efficiency).
5. **leaderboard** — merge accuracy + efficiency and rank.

### DETR checkpoint selection (F1, not val loss)

For the DETR-family detectors, the validation **loss** bottoms out within a couple of epochs and
then drifts up *while detection quality keeps improving*, so selecting the checkpoint on `eval_loss`
keeps a barely-trained model. Finetuning here instead evaluates **box-level F1 on val each epoch**
(the same metric the leaderboard reports) and keeps the best-F1 checkpoint, early-stopping on F1.
RF-DETR's own trainer already selects on validation **mAP**, which is likewise a detection metric.
This selection is what makes the DETRs competitive (see Findings).

Beyond selection, the HF finetuner also supports D-FINE's **optimizer recipe** (opt-in flags on
`train.py`): a discriminative backbone learning rate (`--backbone-lr`), no weight decay on
norm/bias (`--no-wd-on-norm-bias`), and weight EMA (`--ema-decay`) — needed to get D-FINE-small to
its potential (see Findings). Training runs optionally log to **Weights & Biases** (`--wandb-project`,
`--log-images`): loss/LR, per-epoch val box-F1, and image panels of training inputs and val
predictions with GT + predicted boxes overlaid. DEIMv2 logs to TensorBoard (its framework's default);
`scripts/sync_tb_to_wandb.py` mirrors those scalars into the same W&B project.

## Metrics

Ground truth is read per frame from its YOLO label file. A frame with ≥1 GT box is a **smoke**
frame; a frame with an empty or missing label is a **background** frame (no smoke). Metrics split
accordingly:

- **Precision / Recall / F1** — box-level, on smoke frames. At the operating confidence, predicted
  boxes are greedily matched to GT boxes by descending confidence, a match requiring
  `IoU ≥ iou_threshold` (matching is class-agnostic).
- **mIoU** — mean IoU of the matched (true-positive) prediction/GT pairs at the operating
  confidence: how tightly the hits localize the smoke. Because matching uses a loose
  `iou_threshold=0.1`, this separates "found it" from "boxed it well".
- **Image FPR** — image-level false-positive rate on background frames: the fraction that have at
  least one detection at the operating confidence (lower is better).
- **Mean FP/frame** — mean number of detections per background frame.

The operating confidence is **selected per model on the val split** (max F1), so each detector is
scored at its own best point. The leaderboard ranks by **F1** descending by default.

### Efficiency

Profiled per model: parameter count, GFLOPs, forward-pass latency per image (batch 1, at the input
size), and peak GPU memory. GFLOPs use PyTorch `FlopCounterMode` (consistent across backends;
custom ops may be slightly under-counted). Latency is forward-only (excludes pre/post-processing
and NMS) on an RTX 4090.

## Data

Imported via DVC from [pyro-dataset](https://github.com/pyronear/pyro-dataset)
**v4.0.0-corrected** — the flat YOLO splits (`data/processed/yolo_{train_val,test}`):

- **test**: 2640 frames (1320 with GT smoke boxes + 1320 background)
- **train / val** (D-FINE finetuning): 14767 / 1426 frames
- Layout: `data/01_raw/datasets/{train,val,test}/{images/*.jpg, labels/*.txt}`
- Single class **smoke** (`nc: 1`); out-of-spec class ids are folded to smoke. GT read per frame
  (empty/missing label = background)

## Results — v4.7.0 test (primary)

**★ Recommended: `rfdetr-nano-r1024x576`** — RF-DETR-nano trained and run at the camera's 16:9
aspect (1024×576), from [`../rfdetr-nano-resolution`](../rfdetr-nano-resolution/) (full write-up in
its [report](../rfdetr-nano-resolution/report/REPORT.md); ONNX FP32/INT8 export included). It is the
best model on every view we care about: top frame F1 (0.875), the fewest false alarms on background
(image FPR 0.062), and the best precision at 95 % and 98 % sequence recall, for 152.6 GFLOPs (2.8× a
YOLO11s, less than half the square 1024² RF-DETR). On a 4-core CPU it runs at ~880 ms / 710 MB in ONNX
FP32 against ~315 ms / 500 MB for YOLO11s; the Pi measurement is still to do.

This is the split [CONSTRAINTS.md](CONSTRAINTS.md) makes primary: pyro-dataset **v4.7.0** test
(`test_v47`, 3,924 frames = 1,962 smoke + 1,962 background; 240 smoke and 825 background
sequences). Models are unchanged (trained on v4.0.0-corrected train/val), confidence is selected on
val, IoU ≥ 0.1. ⚠ rows are the old-train-set YOLO11s releases (likely saw test frames; not
comparable). About half of the smoke sequences have training frames from the same camera within 3 h,
which inflates recall by ~1–5 points for every model alike.

### Sequence level (primary metric)

A smoke sequence (same camera/azimuth, frames ≤ 30 min apart) counts as detected if any frame has a
box matching the smoke at IoU ≥ 0.1. **P @ seqR** = TP boxes / all boxes sent (smoke *and*
background frames) at the threshold that reaches that sequence recall, read off the test curve (the
true value). The last column is deployment-like: the threshold is calibrated on val and applied to
test, with the sequence recall it actually reaches on test in brackets. Sorted by P @ seqR 0.95.

| Model | Base | Params(M) | GFLOPs | Input | P @ seqR 0.95 | 0.98 | 0.99 | bg seqs alarmed @0.95 / 0.98 / 0.99 (of 825) | val-cal. P @ 0.95 / 0.98 / 0.99 (test seqR reached) |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :--- |
| **rfdetr-nano-r1024x576** ★ recommended |  | 30.4 | 152.6 | 1024x576 | 0.946 | 0.889 | 0.600 | 41 / 63 / 155 | 0.942 (0.967) / 0.927 (0.979) / 0.916 (0.979) |
| rfdetr-nano |  | 31.5 | 328.7 | 1024 | 0.927 | 0.839 | 0.737 | 47 / 89 / 116 | 0.917 (0.954) / 0.839 (0.983) / 0.760 (0.988) |
| lwdetr-small-paper |  | 14.2 | 110.2 | 1024 | 0.888 | 0.515 | 0.322 | 91 / 329 / 449 | 0.876 (0.954) / 0.494 (0.983) / 0.082 (1.000) |
| yolo11s-tenacious-tiger-v8.3.0 (current prod) | ✓ | 9.4 | 55.3 | 1024 | 0.877 | 0.643 | 0.518 | 88 / 229 / 303 | 0.842 (0.963) / 0.673 (0.979) / 0.375 (1.000) |
| lwdetr-tiny-paper-full |  | 11.7 | 78.0 | 1024 | 0.869 | 0.769 | 0.582 | 95 / 177 / 312 | 0.876 (0.946) / 0.769 (0.983) / 0.290 (1.000) |
| yolo11s-swift-swallow-v8.2.0 | ✓ | 9.4 | 55.3 | 1024 | 0.864 | 0.773 | 0.692 | 90 / 150 / 207 | 0.803 (0.963) / 0.692 (0.992) / 0.300 (1.000) |
| deimv2-s |  | 9.7 | 49.3 | 640 | 0.861 | 0.496 | 0.182 | 75 / 243 / 498 | 0.861 (0.950) / 0.599 (0.975) / 0.386 (0.988) |
| yolo11s-plucky-pelican-v7.1.0 | ✓ | 9.4 | 55.3 | 1024 | 0.849 | 0.622 | 0.498 | 102 / 251 / 309 | 0.730 (0.979) / 0.440 (1.000) / 0.344 (1.000) |
| yolo11s-colorful-chameleon-v3.0.0 ⚠ | ✓ | 9.4 | 55.3 | 1024 | 0.847 | 0.771 | 0.632 | 124 / 202 / 304 | 0.809 (0.967) / 0.586 (0.996) / 0.571 (0.996) |
| rfdetr-nano-r800x448 |  | 30.2 | 83.4 | 800x448 | 0.846 | 0.602 | 0.398 | 61 / 120 / 171 | 0.854 (0.946) / 0.532 (0.983) / 0.103 (0.996) |
| yolo11s-legacy ⚠ | ✓ | 9.4 | 55.3 | 1024 | 0.842 | 0.632 | 0.615 | 134 / 269 / 280 | 0.814 (0.954) / 0.708 (0.963) / 0.667 (0.971) |
| yolo11s-orbital-owl-v7.0.0 | ✓ | 9.4 | 55.3 | 1024 | 0.833 | 0.705 | 0.651 | 137 / 237 / 262 | 0.764 (0.971) / 0.571 (0.996) / 0.463 (0.996) |
| dfine-nano-paper |  | 3.7 | 17.9 | 1024 | 0.818 | 0.342 | — | 132 / 408 / — | 0.791 (0.950) / 0.342 (0.983) / — |
| yolo26s-smoke |  | 9.9 | 58.4 | 1024 | 0.817 | 0.461 | 0.262 | 91 / 206 / 298 | 0.516 (0.979) / — / — |
| yolo11s-rapid-raccoon-v8.1.0 | ✓ | 9.4 | 55.3 | 1024 | 0.787 | 0.714 | 0.467 | 155 / 208 / 350 | 0.802 (0.946) / 0.629 (0.988) / 0.513 (0.988) |
| dfine-small-paper |  | 10.2 | 66.4 | 1024 | 0.783 | — | — | 149 / — / — | 0.810 (0.938) / — / — |
| yolo11s-nimble-narwhal-v6.0.0 | ✓ | 9.4 | 55.3 | 1024 | 0.773 | 0.655 | 0.513 | 182 / 234 / 303 | 0.782 (0.942) / 0.635 (0.983) / 0.464 (0.992) |
| yolo26n-smoke |  | 2.5 | 15.2 | 1024 | 0.749 | 0.279 | — | 127 / 354 / — | 0.609 (0.971) / 0.228 (0.988) / — |
| yolo11s-quick-quokka-v8.0.0 | ✓ | 9.4 | 55.3 | 1024 | 0.743 | 0.696 | 0.493 | 186 / 229 / 345 | 0.688 (0.983) / 0.561 (0.988) / 0.382 (0.996) |
| yolo11s-sensitive-detector-v1.1.0 | ✓ | 9.4 | 55.3 | 1024 | 0.737 | 0.542 | 0.432 | 222 / 422 / 508 | 0.682 (0.979) / 0.469 (0.988) / 0.352 (1.000) |
| yolo11s-mighty-mongoose-v5.1.0 ⚠ | ✓ | 9.4 | 55.3 | 1024 | 0.703 | 0.382 | 0.382 | 213 / 410 / 410 | 0.886 (0.896) / 0.851 (0.912) / 0.717 (0.946) |
| rtdetrv2-r18-paper |  | 20.1 | 153.4 | 1024 | 0.479 | 0.479 | 0.479 | 546 / 546 / 546 | 0.479 (1.000) / — / — |

### Frame level (secondary diagnostics)

Box P/R/F1 on smoke frames at the val max-F1 confidence; image FPR = background frames with ≥ 1 box.
Sequence recall / FPR at the same confidence. GPU efficiency for these rows is in
`data/08_reporting/test_v47/leaderboard.txt` (RTX 4090, batch 1).

| Rank | Model | Base | conf | Precision | Recall | F1 | mIoU | Image FPR | Seq recall @conf | Seq FPR @conf |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **rfdetr-nano-r1024x576** ★ recommended |  | 0.34 | 0.918 | 0.835 | 0.875 | 0.717 | 0.062 | 0.983 | 0.087 |
| 2 | yolo11s-colorful-chameleon-v3.0.0 ⚠ | ✓ | 0.23 | 0.880 | 0.863 | 0.872 | 0.769 | 0.234 | 0.988 | 0.304 |
| 3 | rfdetr-nano |  | 0.40 | 0.938 | 0.813 | 0.871 | 0.729 | 0.078 | 0.975 | 0.092 |
| 4 | yolo11s-orbital-owl-v7.0.0 | ✓ | 0.24 | 0.885 | 0.837 | 0.860 | 0.738 | 0.204 | 0.975 | 0.267 |
| 5 | lwdetr-small-paper |  | 0.38 | 0.907 | 0.813 | 0.857 | 0.697 | 0.147 | 0.967 | 0.188 |
| 6 | yolo11s-tenacious-tiger-v8.3.0 (current prod) | ✓ | 0.26 | 0.890 | 0.819 | 0.853 | 0.727 | 0.135 | 0.975 | 0.179 |
| 7 | yolo11s-sensitive-detector-v1.1.0 | ✓ | 0.23 | 0.882 | 0.825 | 0.853 | 0.736 | 0.335 | 0.979 | 0.406 |
| 8 | yolo11s-legacy ⚠ | ✓ | 0.22 | 0.890 | 0.812 | 0.849 | 0.775 | 0.185 | 0.958 | 0.244 |
| 9 | yolo11s-nimble-narwhal-v6.0.0 | ✓ | 0.21 | 0.865 | 0.831 | 0.848 | 0.711 | 0.210 | 0.975 | 0.253 |
| 10 | yolo11s-swift-swallow-v8.2.0 | ✓ | 0.23 | 0.886 | 0.809 | 0.846 | 0.742 | 0.166 | 0.983 | 0.198 |
| 11 | yolo11s-mighty-mongoose-v5.1.0 ⚠ | ✓ | 0.25 | 0.924 | 0.779 | 0.845 | 0.784 | 0.110 | 0.917 | 0.159 |
| 12 | yolo11s-rapid-raccoon-v8.1.0 | ✓ | 0.24 | 0.886 | 0.804 | 0.843 | 0.744 | 0.200 | 0.975 | 0.241 |
| 13 | lwdetr-tiny-paper-full |  | 0.46 | 0.924 | 0.767 | 0.838 | 0.701 | 0.130 | 0.975 | 0.171 |
| 14 | yolo11s-plucky-pelican-v7.1.0 | ✓ | 0.24 | 0.894 | 0.785 | 0.836 | 0.748 | 0.172 | 0.979 | 0.221 |
| 15 | rfdetr-nano-r800x448 |  | 0.36 | 0.919 | 0.764 | 0.834 | 0.702 | 0.069 | 0.946 | 0.070 |
| 16 | yolo11s-quick-quokka-v8.0.0 | ✓ | 0.19 | 0.838 | 0.822 | 0.830 | 0.738 | 0.261 | 0.983 | 0.301 |
| 17 | deimv2-s |  | 0.40 | 0.863 | 0.792 | 0.826 | 0.730 | 0.090 | 0.975 | 0.133 |
| 18 | dfine-small-paper |  | 0.40 | 0.895 | 0.741 | 0.811 | 0.722 | 0.139 | 0.950 | 0.187 |
| 19 | rtdetrv2-r18-paper |  | 0.01 | 0.769 | 0.847 | 0.806 | 0.715 | 0.483 | 1.000 | 0.662 |
| 20 | dfine-nano-paper |  | 0.12 | 0.887 | 0.738 | 0.806 | 0.718 | 0.148 | 0.950 | 0.206 |
| 21 | yolo26s-smoke |  | 0.25 | 0.841 | 0.758 | 0.797 | 0.756 | 0.106 | 0.971 | 0.130 |
| 22 | yolo26n-smoke |  | 0.22 | 0.802 | 0.771 | 0.786 | 0.742 | 0.161 | 0.963 | 0.196 |

Reports: `data/08_reporting/test_v47/{leaderboard,sequence_leaderboard}.{txt,json}`. Regenerate with
`scripts/leaderboard.py --results-dir data/07_model_output_test_v47 --output-dir data/08_reporting/test_v47`
and `scripts/evaluate_sequences.py --split test_v47 --results-dir data/07_model_output_test_v47
--report-dir data/08_reporting/test_v47`.

## Results — v4.0.0 test (kept for continuity)

Accuracy at per-model val-selected confidence, `iou_threshold=0.1`, on the 2640-frame test set.
Detectors run at 1024px **except DEIMv2-S, whose sweet spot is its native 640px** (a 1024 retrain is
included and is slightly *worse* — see note). Efficiency measured on an RTX 4090 (latency = batch-1
forward only; GPU-clock sensitive, treat as indicative — params/GFLOPs are the reliable metrics).

| Rank | Model | Baseline | conf | Precision | Recall | F1 | mIoU | Image FPR | Params(M) | GFLOPs | Latency(ms) | GPU(MB) | Input |
|------|-------|----------|------|-----------|--------|----|------|-----------|-----------|--------|-------------|---------|-------|
| 1 | yolo11s-mighty-mongoose-v5.1.0 (prod v5.1; ⚠ old train set — see note) | ✓ | 0.25 | 0.922 | 0.939 | 0.930 | 0.782 | 0.107 | 9.4 | 55.3 | 3.1 | 219 | 1024 |
| 2 | yolo11s-colorful-chameleon-v3.0.0 (prod v3; ⚠ old train set) | ✓ | 0.23 | 0.892 | 0.926 | 0.909 | 0.771 | 0.176 | 9.4 | 55.3 | 3.1 | 219 | 1024 |
| 3 | yolo11s-legacy (prod legacy; ⚠ old train set) | ✓ | 0.22 | 0.888 | 0.928 | 0.907 | 0.781 | 0.145 | 9.4 | 55.3 | 3.1 | 219 | 1024 |
| 4 | lwdetr-small-paper (paper recipe) — **top F1 among detectors trained here** |  | 0.38 | 0.906 | 0.863 | 0.884 | 0.719 | 0.087 | 14.2 | 110.2 | 13.7 | 160 | 1024 |
| 5 | rfdetr-nano (finetuned) |  | 0.40 | 0.923 | 0.846 | 0.883 | 0.739 | 0.039 | 31.5 | 328.7 | 15.1 | 300 | 1024 |
| 6 | lwdetr-tiny-paper-full (paper recipe, 132ep) |  | 0.46 | 0.931 | 0.833 | 0.880 | 0.714 | 0.091 | 11.7 | 78.0 | 11.9 | 138 | 1024 |
| 7 | yolo11s-orbital-owl-v7.0.0 (prod v7.0) | ✓ | 0.24 | 0.866 | 0.879 | 0.873 | 0.723 | 0.134 | 9.4 | 55.3 | 3.0 | 219 | 1024 |
| 8 | yolo11s-nimble-narwhal-v6.0.0 (prod v6 — **reference baseline**) | ✓ | 0.21 | 0.853 | 0.891 | 0.872 | 0.717 | 0.125 | 9.4 | 55.3 | 3.0 | 219 | 1024 |
| 9 | yolo11s-sensitive-detector-v1.1.0 (prod; high-recall) | ✓ | 0.23 | 0.878 | 0.857 | 0.868 | 0.706 | 0.258 | 9.4 | 55.3 | 3.0 | 219 | 1024 |
| 10 | yolo11s-tenacious-tiger-v8.3.0 (prod v8.3 — **latest**) | ✓ | 0.26 | 0.889 | 0.844 | 0.866 | 0.711 | 0.092 | 9.4 | 55.3 | 3.1 | 219 | 1024 |
| 11 | deimv2-s (fair-param, native 640) |  | 0.40 | 0.863 | 0.864 | 0.864 | 0.740 | 0.065 | 9.7 | 49.3 | 8.4 | 100 | 640 |
| 12 | yolo11s-rapid-raccoon-v8.1.0 (prod v8.1) | ✓ | 0.24 | 0.881 | 0.841 | 0.861 | 0.728 | 0.108 | 9.4 | 55.3 | 3.0 | 219 | 1024 |
| 13 | yolo11s-plucky-pelican-v7.1.0 (prod v7.1) | ✓ | 0.24 | 0.884 | 0.829 | 0.856 | 0.726 | 0.101 | 9.4 | 55.3 | 3.0 | 219 | 1024 |
| 14 | yolo11s-quick-quokka-v8.0.0 (prod v8.0) | ✓ | 0.19 | 0.848 | 0.860 | 0.854 | 0.729 | 0.142 | 9.4 | 55.3 | 3.1 | 219 | 1024 |
| 15 | yolo11s-swift-swallow-v8.2.0 (prod v8.2) | ✓ | 0.23 | 0.889 | 0.820 | 0.853 | 0.713 | 0.087 | 9.4 | 55.3 | 3.1 | 219 | 1024 |
| 16 | dfine-nano-paper (paper recipe) |  | 0.12 | 0.878 | 0.825 | 0.851 | 0.731 | 0.112 | 3.7 | 17.9 | 5.8 | 142 | 1024 |
| 17 | dfine-small-paper (paper recipe) |  | 0.40 | 0.893 | 0.803 | 0.846 | 0.746 | 0.080 | 10.2 | 66.4 | 6.8 | 297 | 1024 |
| 18 | rtdetrv2-r18-paper (paper recipe; ⚠ FPR 0.47) |  | 0.01 | 0.785 | 0.893 | 0.835 | 0.731 | 0.470 | 20.1 | 153.4 | 7.1 | 342 | 1024 |
| 19 | yolo26s-smoke (fair-param) |  | 0.25 | 0.832 | 0.835 | 0.834 | 0.761 | 0.061 | 9.9 | 58.4 | 3.9 | 221 | 1024 |
| 20 | yolo26n-smoke  |  | 0.22 | 0.801 | 0.847 | 0.823 | 0.750 | 0.106 | 2.5 | 15.2 | 3.6 | 124 | 1024 |

**One row per trained detector — each is the best-performing version of that architecture**
(FPR-aware: the single best trained variant, SAHI/tiled-inference and superseded flat-recipe runs
removed); the production baselines are listed one row per release. The `*-paper` rows are the DETRs finetuned with their paper optimizer recipe (discriminative backbone LR +
EMA + no-WD-on-norm/bias + grad-clip 0.1 — see the paper-recipe Finding); their earlier flat-recipe
runs have been cleaned up. **Rows marked ✓ Baseline are the Pyronear production YOLO11s releases**
(identical arch: 9.4M params, 1024px) — every tagged release of
[`pyronear/yolov11s`](https://huggingface.co/pyronear/yolov11s) (v3.0.0 → v8.3.0 plus `legacy`), plus
the `sensitive-detector-v1.1.0`. `nimble-narwhal-v6.0.0` stays the reference all deltas are measured
against. Among releases trained on the current pyro-dataset split (v6 onwards), **none of the newer
ones beats v6 on F1**: the latest, **`tenacious-tiger-v8.3.0`, scores 0.866 vs 0.872** but with
markedly fewer false alarms (FPR 0.092 vs 0.125), and v7.0.0 `orbital-owl` is the best of them
(0.873). ⚠ **The three oldest releases (`legacy`, v3.0.0, v5.1.0) top the board (F1 0.91–0.93) but
are not comparable** — see *Older YOLO11s releases* in Findings. `pyronear/yolov11n` was also checked
and **excluded**: it is the stock 80-class COCO yolo11n, not a smoke detector (F1 0.004).
**LW-DETR-small is the top F1 among the detectors trained here — at less than half rfdetr-nano's params.** ⚠
**`rtdetrv2-r18-paper` is a trap:** the paper recipe lifted its F1 to 0.835 (best recall on
the board, 0.893) but its FPR is **0.47** — it fires on ~half of all background frames, operationally
the worst row here, so read it by FPR, not F1. **`deimv2-s` is the canonical fair-param
model** — 9.7M params, native 640px, lowest compute/GPU on the board.

The full R&D journey behind these numbers — the DETR checkpoint-selection fix, the flat-vs-paper
recipe story, SAHI/tiled-inference experiments, DEIMv2 resolution/epoch/augmentation ablations — is
in the Findings below and in git history; only the winning version of each model is kept here and in
`data/`. The auto-generated full table (now including the precision-at-recall columns below) is
`data/08_reporting/leaderboard.txt`.

### Precision at fixed recall (recall managed server-side)

Because recall is enforced downstream, the operationally interesting question is **how much precision
each model keeps when forced up to a high recall floor.** These are read off each model's **test**
PR curve (box-matching identical to the main table): for each recall floor, the best box-precision
attainable while keeping recall ≥ that floor (or **—** if the model never reaches that recall on the
test set, even at the lowest cached confidence). Box-precision on GT frames, same as the Precision
column; background false alarms are the separate Image-FPR metric. Sorted by precision @ 0.95 recall.

| Model | P @ R≥0.95 | P @ R≥0.98 | P @ R≥0.99 | max recall |
| :--- | ---: | ---: | ---: | ---: |
| yolo11s-mighty-mongoose-v5.1.0 ⚠ | 0.879 | 0.656 | — | 0.983 |
| yolo11s-colorful-chameleon-v3.0.0 ⚠ | 0.839 | 0.558 | — | 0.987 |
| yolo11s-legacy ⚠ | 0.825 | 0.508 | — | 0.980 |
| yolo11s-orbital-owl-v7.0.0 | 0.607 | — | — | 0.972 |
| rfdetr-nano | **0.570** | **0.353** | **0.210** | 1.000 |
| yolo11s-sensitive-detector-v1.1.0 | 0.565 | — | — | 0.966 |
| yolo11s-tenacious-tiger-v8.3.0 | 0.563 | — | — | 0.967 |
| yolo11s-swift-swallow-v8.2.0 | 0.546 | — | — | 0.963 |
| yolo11s-plucky-pelican-v7.1.0 | 0.545 | — | — | 0.963 |
| yolo11s-nimble-narwhal-v6.0.0 (baseline) | 0.539 | — | — | 0.956 |
| yolo11s-rapid-raccoon-v8.1.0 | 0.508 | — | — | 0.960 |
| yolo11s-quick-quokka-v8.0.0 | 0.508 | — | — | 0.967 |
| lwdetr-small-paper | 0.484 | 0.152 | 0.080 | 0.990 |
| deimv2-s | 0.468 | 0.147 | 0.053 | 0.993 |
| lwdetr-tiny-paper-full | 0.339 | 0.143 | 0.074 | 0.994 |
| yolo26n-smoke | — | — | — | 0.944 |
| yolo26s-smoke | — | — | — | 0.940 |
| dfine-nano-paper | — | — | — | 0.898 |
| rtdetrv2-r18-paper | — | — | — | 0.893 |
| dfine-small-paper | — | — | — | 0.855 |

**Takeaways:** (⚠ rows are the old-train-set releases, not comparable — see Findings.) Among
comparable models, **`rfdetr-nano` is the clear high-recall winner** — it's the only model that stays
usable at extreme recall (0.35 precision at 0.98, 0.21 at 0.99), roughly 2× every other model in that
regime. At the 0.95 floor the field is closer, with rfdetr-nano and the two production YOLO11s models
(sensitive-detector, tenacious-tiger, nimble-narwhal) leading at ~0.54–0.57; orbital-owl v7.0.0
reaches 0.61. No current-split YOLO11s release reaches 0.98 recall. **Five models — dfine-nano/small,
rtdetrv2-r18, yolo26 s/n — never reach 0.95 recall at all** (their PR curve tops out below it), so
they're unsuitable when a high recall floor is required regardless of their headline F1. Note this
is the opposite ranking from F1: lwdetr-small tops F1 but rfdetr-nano is far better where recall is
pinned high.

### Findings

- **Older YOLO11s releases (`legacy`, v3.0.0, v5.1.0) — high scores, not comparable.** They top
  the board (test F1 0.907 / 0.909 / 0.930, mIoU ~0.78, P@R.95 up to 0.88) — far above every
  later release (v6–v8.3: F1 0.853–0.873) and every detector trained here. Their checkpoints record
  training on an older `pyronear-mlops` `wildfire/full` dataset, while v6+ train on pyro-dataset's
  `yolo_train_val` (which excludes our test split). They are also ~0.05 F1 higher on **val**
  (0.88–0.90 vs 0.83 for v6/v8.3), so the likeliest explanation is that their training set
  overlaps our val/test frames. This is **unverified** (the old dataset isn't available here to
  check frame overlap). Don't read them as evidence the model regressed until overlap is
  ruled out.
- **Latest production releases do not beat v6.** v7.0 → v8.3 land at F1 0.853–0.873 vs v6's 0.872;
  the trend from v7.1 onward is **higher precision / lower FPR, lower recall** (v8.3: P 0.889,
  R 0.844, FPR 0.092 vs v6 P 0.853, R 0.891, FPR 0.125). mIoU is flat across releases (0.71–0.73).

- **Data + pipeline are sound (no bug).** Our from-scratch YOLO11s control (`yolo11s-smoke-repro`,
  trained on our train split) reproduces the production model almost exactly (F1 0.870 vs 0.872).
  Since it uses ultralytics' own data loading, this clears both the training data and our pipeline.
- **The DETRs' early weakness was a checkpoint-selection bug, not the models or the data.** With
  `eval_loss`-based selection the DETRs looked broken (RT-DETRv2 F1 0.14, D-FINE-nano 0.24,
  D-FINE-small 0.01). Switching to **per-epoch val-F1 selection** (see Approach) fixed every one of
  them: RT-DETRv2 0.14 → **0.74**, D-FINE-nano 0.24 → **0.77**, D-FINE-small 0.01 → **0.55**,
  LW-DETR 0.82 → **0.87**. The architectures and COCO annotations were fine all along — DETR val
  loss simply isn't a usable proxy for detection quality and bottoms out long before F1 peaks.
- **D-FINE-small needed its own optimizer recipe, not just the selection fix.** Even after F1
  selection, D-FINE-small lagged its smaller sibling (0.55 vs nano's 0.77) — suspicious for a bigger
  model. The cause was our *flat* recipe (uniform LR 1e-4, no EMA) applied to a model D-FINE trains
  with a **discriminative LR** (head/encoder/decoder 2e-4, backbone 1e-4) plus **EMA (0.9999)**.
  Retraining with [D-FINE's own hyperparameters](https://github.com/Peterande/D-FINE/blob/master/configs/dfine/dfine_hgnetv2_s_coco.yml)
  (`dfine-small-paper`) lifted it **0.55 → 0.846** and cut its FPR **0.20 → 0.08** — again confirming
  the data/format were never at fault. Selection and optimizer recipe are *both* load-bearing for
  DETR finetuning. (Opt-in via `--backbone-lr / --ema-decay / --no-wd-on-norm-bias` in `train.py`.)
- **The paper recipe generalizes: it lifted *every* Group-1 DETR, not just D-FINE-small.** The four
  HF DETRs (dfine-nano, lwdetr-tiny, rtdetrv2-r18) had originally shared one *flat* finetuning recipe
  (uniform LR 1e-4, no EMA), which — as with dfine-small — understated them. Retraining each with the
  same paper recipe as `dfine-small-paper` (base LR **2e-4** / backbone **1e-4**, EMA 0.9999, no WD on
  norm/bias, **grad-clip 0.1**) improved all of them: **dfine-nano 0.774 → 0.851** (at just **3.7M
  params**, now within 0.02 of the 9.4M baseline and *lower* FPR), **lwdetr-tiny 0.868 → 0.878** (now
  above baseline). We also added the **LW-DETR *small*** variant (14.2M, similar param class), trained
  with the same recipe: **F1 0.884 — the new top of the board**, edging rfdetr-nano (0.883) at *less
  than half the params* (14.2M vs 31.5M) and beating the baseline on both F1 and FPR. So the earlier
  leaderboard understated the DETR family purely through the flat recipe; three of the four now sit at
  or above the production baseline. Reproduced via `scripts/train_paper_recipe.sh`.
- **Grad-clipping is what makes the high-LR paper recipe safe.** The paper recipe's base LR 2e-4
  diverged to **NaN** on the small dfine-nano backbone when run without tight gradient clipping (the
  trainer had cosine + warmup but no clip). Dropping the LR to 1e-4 instead just *starved* learning
  (nano undertrained to F1 0.54, below even its flat 0.77). The fix was D-FINE's actual pairing —
  **keep LR 2e-4 and clip grad-norm to 0.1** — which trains all four architectures stably. (`train.py`
  now exposes `--max-grad-norm`, default 1.0.)
- **⚠ rtdetrv2-r18-paper: a big F1 gain that's operationally a regression.** The paper recipe raised
  RT-DETRv2-R18 the most on paper (**F1 0.744 → 0.835, +0.092**), but its **image FPR ballooned to
  0.47** — it fires on ~half of all background frames. It bought recall (0.893) with a flood of false
  alarms, so despite the headline F1 it is the *worst* model here for the metric that actually matters
  operationally. A caution that F1 alone can mislead on this task; judge by FPR at equal recall.
- **Full 132-epoch schedule vs early stopping (lwdetr-tiny) — negligible F1, but a cleaner operating
  point.** Rerunning lwdetr-tiny-paper with early stopping disabled (all 132 epochs) moved F1 within
  noise (0.878 → **0.880**) but tightened the model: precision 0.896 → **0.931** and **FPR 0.120 →
  0.091 (−24%)**, trading a little recall. So early stopping wasn't leaving accuracy on the table, but
  the full schedule yields a more precise, fewer-false-alarm model. (`scripts/train_lwdetr_tiny_full.sh`.)
- **DEIMv2-S is the best fair-param detector here — at 640px.** At **9.7M params** (the closest
  match to production's 9.4M) DEIMv2-S reaches **F1 0.864** with a low **0.065** FPR at the **lowest
  compute and GPU memory** on the board (49 GFLOPs, 100 MB), running at its native 640px. Trained
  with its native recipe (Mosaic/mixup aug, EMA, mAP selection) via its own repo.
- **Bigger input is not better for DEIMv2-S — 640 is its sweet spot.** Retrained at 1024 for a
  matched-resolution comparison, it got *slightly worse* (F1 0.864 → **0.853**, FPR 0.065 → 0.086:
  recall edged up but precision fell) while GFLOPs rose **4.4×** (49 → 218) and latency **5.4×**
  (8.4 → 45.5 ms — its ViT-Tiny attention is quadratic in tokens). So unlike the tiling experiment,
  this isn't a resolution-starved model: the small ViT backbone can't turn extra pixels into
  accuracy here, and 640 is both faster and better. Its 640 row is the one to compare.
- **More epochs don't help either — the model was already at its ceiling.** Continuing the 640
  model for +100 epochs (`--tuning` from its best checkpoint) plateaued immediately: val mAP peaked
  at **epoch 12** and never improved, so an early-stop watcher killed it at epoch 27. Test F1 moved
  within noise (0.864 → 0.869) while FPR worsened (0.065 → 0.084) — no real gain. Confirms the
  132-epoch / 640 run had converged. (`scripts/deim_earlystop.py` provides the val-mAP-patience
  early stopping DEIM lacks natively.)
- **A finetuned transformer beats production YOLO on this benchmark.** **RF-DETR-Nano tops the board
  at F1 0.883** and, more importantly for a smoke detector, fires on only **3.9% of background
  frames** vs YOLO's 12.5% — a ~3× lower false-alarm rate at higher recall-adjusted precision. The
  cost is compute: 31.5M params / 329 GFLOPs / 15 ms, the heaviest model here.
- **LW-DETR-tiny is the most attractive accuracy/FP trade.** It matches YOLO on F1 (0.868 vs 0.872)
  at 11.7M params while cutting the false-positive rate to 0.102 (vs 0.125) — and uses the least GPU
  memory on the board (138 MB).
- **D-FINE-nano is the efficiency standout.** F1 0.774 at just **3.7M params / 17.9 GFLOPs** (the
  smallest, lowest-compute model) — ~2.5× fewer params than YOLO. A strong candidate where compute
  budget dominates.
- **At a fair param budget (~9.4–11.7M), the field is tight on F1 but the transformers win on
  false alarms.** Ranked at like-for-like size: YOLO11s control **0.870**, LW-DETR **0.868**,
  DEIMv2-S **0.864**, D-FINE-small-paper **0.846**, YOLO26s **0.834** — all within ~4 F1 points. The
  real separator for a smoke detector is the **false-positive rate**, where the newer detectors
  crush the YOLO11s control (0.131): DEIMv2-S **0.065**, D-FINE-small-paper **0.080**, YOLO26s
  **0.061**, LW-DETR **0.102**. So at equal parameters you don't gain much raw F1 over production
  YOLO, but you can roughly **halve the false-alarm rate** — the metric that matters operationally.
  RF-DETR's higher F1 (0.883) comes at 3.3× the parameters, so it isn't a like-for-like comparison.
- **YOLO26-nano punches above its weight.** At **2.5M params / 15.2 GFLOPs** (the lightest model on
  the board) it reaches F1 0.823 — beating D-FINE-nano (0.774) with fewer params, and the joint-best
  latency/memory profile. The strongest pick under a tight compute budget.
- **Efficiency / latency:** measured back-to-back in one quiet GPU window. YOLO11s is fastest
  (~3 ms). The DETRs cluster at 6–15 ms; note RT-DETRv2's 153 GFLOPs still runs in ~7 ms (it
  parallelizes well), while RF-DETR's 329 GFLOPs at 1024px dominate its 15 ms. Latency is a batch-1
  forward pass (no pre/post-processing or NMS) on an RTX 4090 and is clock-sensitive — treat
  params/GFLOPs as the reliable size/compute metrics.
- **COCO annotation format verified:** the HF DETRs consume standard COCO-detection annotations; a
  GT box round-trips through our converter + the image processor exactly, so the labels fed to every
  DETR are correct.

### Does SAHI (tiled inference) help small-object recall?

[SAHI](https://github.com/obss/sahi) slices each frame into overlapping 640px tiles, runs the
detector on every tile (plus the full frame), and merges the boxes — the standard trick for tiny
objects. We re-ran **every** model with it (`-sahi` rows in `leaderboard.txt`; scripts
`infer_sahi.py`, `infer_sahi_rfdetr.py`, wrapper `sahi_hf.py`), selecting each variant's confidence
on val exactly as for the plain runs.

**Verdict: it does not help this benchmark — 7 of 9 models got worse, and the false-positive rate
rose for 7 of 9.** Test-set F1 (Δ vs plain) and image-FPR:

| Model | plain F1 | SAHI F1 | ΔF1 | plain FPR | SAHI FPR |
|-------|---------:|--------:|----:|----------:|---------:|
| rfdetr-nano | 0.883 | 0.847 | −0.035 | 0.039 | 0.059 |
| yolo11s-nimble-narwhal (prod) | 0.872 | 0.834 | −0.038 | 0.125 | 0.152 |
| yolo11s-smoke-repro | 0.870 | 0.839 | −0.032 | 0.131 | 0.181 |
| lwdetr-tiny | 0.868 | 0.724 | **−0.144** | 0.102 | 0.107 |
| yolo26s-smoke | 0.834 | 0.844 | **+0.011** | 0.061 | 0.104 |
| yolo26n-smoke | 0.823 | 0.825 | +0.002 | 0.106 | 0.167 |
| dfine-nano | 0.774 | 0.691 | −0.082 | 0.152 | 0.183 |
| rtdetrv2-r18 | 0.744 | 0.500 | **−0.244** | 0.170 | 0.140 |
| dfine-small | 0.550 | 0.472 | −0.078 | 0.201 | 0.153 |
| deimv2-s (640 tiles, no resize) | 0.864 | 0.806 | −0.058 | 0.065 | **0.327** |

The last row is a deliberate best-case test: DEIMv2-S is native-640, so tiling a ~1280px frame into
640×640 tiles feeds it at **full resolution with no downscale and no resize** (SAHI keeps tiles
full-size). It *still* lost 0.06 F1 — and the mechanism is unmistakable: **recall barely moved
(0.864→0.846, so native-res tiling did preserve the smoke) while precision collapsed and image-FPR
went 5× (0.065→0.327)**. That pins the SAHI failure on **false-positive multiplication / lost global
context**, not on resolution: even the ideal resolution scenario can't overcome ~6 background tiles
per frame each firing on context-free cloud/haze. Input resolution was never the bottleneck here.

Why SAHI backfires here:
- **The objects aren't small *enough*.** Native frames are ~1280px with a median GT box max-side of
  ~52px (only ~26% are <32px). The detectors already run at 1024px, so smoke is resolved fine
  without tiling; SAHI's usual win (tiny objects in multi-MP images) doesn't apply.
- **Tiling destroys global context.** Smoke is large and diffuse — a 640px tile often contains an
  ambiguous grey smudge the model can only read against the full horizon. The **DETRs suffer most**
  (global attention, fixed-resolution training): RT-DETRv2 −0.24, LW-DETR −0.14. The scale-augmented
  YOLOs are the most robust (yolo26s even nudges +0.01), but not enough to matter.
- **More tiles → more false alarms.** Each background tile is another chance to fire, so image-FPR
  climbed for almost every model — the opposite of what a smoke detector wants.

Net: for this data, **input resolution beats tiling**. If small-object recall needs a further push,
raising train/inference resolution (1280/1536) is the lever to try before tiling; SAHI would only
pay off on genuinely small objects in higher-resolution imagery. (SAHI's per-frame cost is also
~7× a single forward — the `-sahi` rows omit efficiency columns for that reason.)

### Follow-up: does *training* on tiles rescue tiled inference?

The naive SAHI failure above used a **full-frame-trained** model on tiles at inference — it had never
seen context-free background tiles, so it false-fired everywhere (FPR 0.327). Natural fix: **train on
640×640 native tiles too** (so train/infer distributions match and the model learns to stay quiet on
empty tiles), with positive-tile ×2 oversampling and richer augmentation — constrained color jitter
(hue off), gaussian blur, tile-mosaic, smoke context injection (CopyBlend-copy), and **hard-negative
`FPInject`** (pasting pyro-dataset fp/ distractor crops, no box). Full pipeline in
`build_tiled_coco_dataset.py`, `build_fp_crop_pool.py`, `smoke_aug.py`, `deimv2_s_smoke_tiled.yml`;
inference tiled+merged via `infer_sahi_deimv2.py`. DEIMv2-S, 640.

| DEIMv2-S | F1 | Precision | Recall | Image FPR |
|----------|---:|----------:|-------:|----------:|
| plain 640 (full-frame train + infer) | **0.864** | 0.863 | 0.864 | **0.065** |
| naive tiled infer (full-frame model) | 0.806 | 0.769 | 0.846 | 0.327 |
| **tiled train + tiled infer** (`deimv2-s-tiled`) | 0.843 | 0.816 | **0.871** | 0.187 |

**Verdict: it works as intended but still loses to full-frame.** Training on tiles **recovers most of
the naive-tiling loss** (F1 0.806→0.843, FPR 0.327→0.187) and delivers the intended win — **the best
recall of any DEIMv2 variant (0.871)**, i.e. it genuinely catches more small/faint smoke. But
precision/FPR stay far worse than full-frame (0.187 vs 0.065): even trained on them, the ~6
background tiles per frame produce more false alarms than one full-horizon view, because a 640 crop
lacks the global context that disambiguates smoke from haze/cloud. For a smoke detector where the
false-alarm rate is the operational metric, **plain full-frame 640 remains the better choice** — the
recall gain from tiling isn't worth ~3× the FPR. (Consistent with the SAHI and 1024 findings: for
this data, resolution/tiling is not the bottleneck.)

**And the augmentations don't transfer to the full-frame winner either.** Applying the tiled run's
augmentations to the plain full-frame model (`deimv2-s-aug`: fp-injection + copy-mode smoke injection
+ no-hue jitter + gaussian blur, MixUp off — but no tiling) made it **worse**: F1 0.864 → **0.828**,
and — counter to the intent — **FPR rose 0.065 → 0.171** despite adding fp hard-negatives meant to
suppress false alarms. It converged to a lower val-mAP peak (0.354 vs 0.39) at epoch 44. So the extra
augmentation is net-negative here: the **stock DEIMv2-S recipe** (which already includes Mosaic,
MixUp, and CopyBlend *blend*-mode context injection, with hue jitter) is already well-tuned, and the
heavier custom recipe (paste distractors + copy-paste smoke + blur) adds enough distribution shift /
label noise to degrade a model that was already at its ceiling. **`deimv2-s` (stock, 0.864) remains
the best DEIMv2 configuration across every variation tried** (tiling, 1024, +100 epochs, custom augs).

> Note: SAHI's built-in `huggingface` model returns every D-FINE/LW-DETR/RT-DETR box at score 1.0
> (it skips the model's score transform), which would make threshold selection meaningless. The
> `sahi_hf.py` wrapper reuses the model's real `post_process_object_detection`; verified to match the
> non-sliced inference exactly when run unsliced.

> Caveat: the in-training val-F1 selector uses a strided 500-image val subset on a coarse confidence
> grid for speed, so its reported F1 is a noisy *ranking* proxy and reads much lower than the final
> full-val number (e.g. ~0.45 vs 0.85 for the same LW-DETR checkpoint). It ranked checkpoints well
> enough to land results matching production YOLO; a finer in-training eval might recover a slightly
> better epoch.

> RF-DETR-Nano (31.5M) is well above the ~9.4M YOLO baseline — it is the **smallest** RF-DETR
> variant offered, so it is the closest available, not a param-matched comparison. **YOLO26s (9.9M)
> and DEIMv2-S (9.7M) are the fair, like-for-like param matches** to the 9.4M production model.

> DEIMv2-S is scored at its **native 640px**. We also retrained it at 1024 for a matched-resolution
> comparison (`deimv2-s-1024`): it came out **slightly worse** (0.853 vs 0.864) at 4.4× the compute,
> so 640 is not a handicap — it's the model's sweet spot, and the canonical row. Config
> `deimv2_s_smoke_1024.yml` is kept for reproducibility.

> YOLO26 training segfaults (SIGSEGV, exit 139, no traceback) stochastically at a random epoch with
> the ultralytics default of 8 dataloader workers on this CUDA stack (torch 2.12+cu130). `workers: 2`
> makes it rarer but not impossible (it still crashed once at epoch 26), so `train_yolo` runs are
> wrapped in a retry. Worker count does not affect the trained weights, so the comparison stays fair.
> YOLO11s is unaffected.

### DEIMv2-S: initialization & augmentation per run

All DEIMv2-S runs **initialize their backbone from the same DINOv3-distilled ViT-Tiny checkpoint
(`ckpts/vitt_distill.pt`)**; the detector head/encoder/decoder train from scratch on smoke. What
each run starts from and augments with:

| Run | Init | Resolution | Augmentations |
|-----|------|-----------|---------------|
| `deimv2-s` (canonical) | fresh (distilled backbone) | 640 | **stock DEIMv2-S recipe** (below) |
| `deimv2-s-1024` | fresh (distilled backbone) | 1024 | stock recipe |
| `deimv2-s-resume` | **`--tuning` from `deimv2-s` best** (warm-start of the 0.864 weights) | 640 | stock recipe |
| `deimv2-s-tiled` | **fresh (distilled backbone) — NOT from `deimv2-s`** | 640 tiles | tiled recipe (below) |

**`deimv2-s-tiled` is trained from scratch**, not warm-started from the 0.864 model — the only
`--resume` involved was continuing *its own* run after an external interruption (checkpoints saved
every epoch), not loading `deimv2-s` weights. (`deimv2-s-resume` is the one that warm-starts from
`deimv2-s`.)

**Stock DEIMv2-S recipe** (used by `deimv2-s`, `-1024`, `-resume`): Mosaic (2×2, `output_size` 320) ·
`RandomPhotometricDistort` p=0.5 **including hue** · RandomZoomOut · RandomIoUCrop p=0.8 ·
HorizontalFlip · multi-scale training (480–800) · **MixUp** p=0.5 (ep 4–64) · **CopyBlend blend-mode**
p=0.5 (ep 4–120) — i.e. it already does GT-crop context injection · policy stages [4,64,120]
(no-aug warmup → mosaic → no-mosaic → no-aug tail). EMA 0.9999.

**Tiled recipe** (`deimv2-s-tiled`, `deimv2_s_smoke_tiled.yml`): trained on 640×640 native tiles
(`build_tiled_coco_dataset.py`, positives ×2-oversampled). Changes vs stock: color jitter with **hue
disabled** and small ranges; **RandomGaussianBlur** p=0.3 (new); **CopyBlend switched to `copy`-mode +
`with_expand`** (harder context injection); **FPInject** (new — pastes hard-negative false-positive
crops from `build_fp_crop_pool.py`, adds no box); **MixUp disabled**. Mosaic/zoom/crop/flip/multi-
scale retained. Inference is tiled + merged (`infer_sahi_deimv2.py`).

## How to Reproduce

```bash
cd experiments/detectors/detector-leaderboard
make install

# One-time: import the flat YOLO splits (images + labels). test comes from
# yolo_test; train/val from yolo_train_val. Needs pyronear dataset S3 creds.
REPO=https://github.com/pyronear/pyro-dataset
REV=v4.0.0-corrected
for mod in images labels; do
  AWS_PROFILE=pyro uv run dvc import $REPO data/processed/yolo_test/$mod/test \
    -o data/01_raw/datasets/test/$mod --rev $REV
  AWS_PROFILE=pyro uv run dvc import $REPO data/processed/yolo_train_val/$mod/train \
    -o data/01_raw/datasets/train/$mod --rev $REV
  AWS_PROFILE=pyro uv run dvc import $REPO data/processed/yolo_train_val/$mod/val \
    -o data/01_raw/datasets/val/$mod --rev $REV
done
# Collaborators with the .dvc files committed can instead just pull:
AWS_PROFILE=pyro uv run dvc pull

uv run dvc repro            # trains the DETR + YOLO-control models (GPU, multi-hour)
uv run dvc metrics show
cat data/08_reporting/leaderboard.txt
```

RF-DETR runs outside DVC, in its isolated venv (after the splits are imported):

```bash
uv venv .rfdetr-venv && uv pip install --python .rfdetr-venv/bin/python "rfdetr[train,loggers]"
uv run python scripts/build_rfdetr_dataset.py \
  --train-dir data/01_raw/datasets/train --val-dir data/01_raw/datasets/val \
  --test-dir data/01_raw/datasets/test --output-dir data/05_model_input/rfdetr_coco
PY=.rfdetr-venv/bin/python
$PY scripts/train_rfdetr.py --dataset-dir data/05_model_input/rfdetr_coco \
  --output-dir data/06_models/rfdetr-nano --resolution 1024 --epochs 100 \
  --batch-size 2 --grad-accum-steps 8 --early-stop-patience 20
for split in val test; do
  $PY scripts/infer_rfdetr.py --data-dir data/01_raw/datasets/$split \
    --checkpoint data/06_models/rfdetr-nano/checkpoint_best_total.pth \
    --output-file data/02_intermediate/rfdetr-nano/${split}_predictions.json --resolution 1024
done
$PY scripts/profile_rfdetr.py --model-name rfdetr-nano \
  --checkpoint data/06_models/rfdetr-nano/checkpoint_best_total.pth \
  --output-file data/07_model_output/rfdetr-nano/profile.json --resolution 1024
# evaluate (main venv, backend-agnostic) then rebuild the leaderboard:
uv run python scripts/evaluate.py --model-name rfdetr-nano \
  --val-predictions data/02_intermediate/rfdetr-nano/val_predictions.json --val-dir data/01_raw/datasets/val \
  --test-predictions data/02_intermediate/rfdetr-nano/test_predictions.json --test-dir data/01_raw/datasets/test \
  --output-dir data/07_model_output/rfdetr-nano --iou-threshold 0.1
uv run python scripts/leaderboard.py --results-dir data/07_model_output --output-dir data/08_reporting
```

D-FINE-small with the paper optimizer recipe (`dfine-small-paper`), with W&B logging:

```bash
uv run python scripts/train.py --checkpoint ustc-community/dfine-small-coco \
  --train-dir data/01_raw/datasets/train --val-dir data/01_raw/datasets/val \
  --output-dir data/06_models/dfine-small-paper \
  --image-size 1024 --epochs 132 --batch-size 8 \
  --learning-rate 2e-4 --backbone-lr 1e-4 --weight-decay 1e-4 --no-wd-on-norm-bias \
  --ema-decay 0.9999 --early-stop-patience 20 --seed 42 \
  --wandb-project detector-leaderboard --wandb-run-name dfine-small-paper --log-images
# then infer (backend dfine) -> evaluate -> profile -> leaderboard, as for the DVC dfine rows.
```

DEIMv2-S runs outside DVC in its own venv on the cloned repo (reuses `rfdetr_coco`):

```bash
git clone https://github.com/Intellindust-AI-Lab/DEIMv2 deimv2_repo
uv venv .deimv2-venv --python 3.11
uv pip install --python .deimv2-venv/bin/python -r deimv2_repo/requirements.txt gdown
# ViT-Tiny distilled backbone -> ckpts/ (config deimv2_s_smoke.yml expects it there):
.deimv2-venv/bin/gdown 1YMTq_woOLjAcZnHSYNTsNg7f0ahj5LPs -O deimv2_repo/ckpts/vitt_distill.pt
# config configs/deimv2/deimv2_s_smoke.yml: num_classes=2, remap off, rfdetr_coco paths.
cd deimv2_repo && ../.deimv2-venv/bin/torchrun --nproc_per_node=1 train.py \
  -c configs/deimv2/deimv2_s_smoke.yml --use-amp --seed=0 && cd ..
# infer (val+test) + profile in the venv, then evaluate + leaderboard in the main env:
.deimv2-venv/bin/python scripts/infer_deimv2.py --config deimv2_repo/configs/deimv2/deimv2_s_smoke.yml \
  --checkpoint deimv2_repo/outputs/deimv2_s_smoke/best_stg2.pth \
  --data-dir data/01_raw/datasets/test \
  --output-file data/02_intermediate/deimv2-s/test_predictions.json  # + val
.deimv2-venv/bin/python scripts/profile_deimv2.py --config <cfg> --checkpoint <ckpt> \
  --model-name deimv2-s --output-file data/07_model_output/deimv2-s/profile.json
uv run python scripts/evaluate.py --model-name deimv2-s ...  # then leaderboard.py
# mirror DEIMv2's TensorBoard logs into W&B:
uv run python scripts/sync_tb_to_wandb.py --logdir deimv2_repo/outputs/deimv2_s_smoke/summary \
  --project detector-leaderboard --run-name deimv2-s
```

Optional — sliced (SAHI) inference for any model (see the SAHI finding above). Emits `<model>-sahi`
rows scored by the same evaluator:

```bash
uv pip install sahi   # main venv; and: uv pip install --python .rfdetr-venv/bin/python sahi
# YOLO (ultralytics) or HF DETR (hf_detr):
uv run python scripts/infer_sahi.py --backend ultralytics \
  --model-path data/06_models/yolo26s-smoke/best.pt \
  --data-dir data/01_raw/datasets/test \
  --output-file data/02_intermediate/yolo26s-smoke-sahi/test_predictions.json \
  --slice-size 640 --overlap 0.2 --confidence-threshold 0.01
# RF-DETR (isolated venv): scripts/infer_sahi_rfdetr.py, same flags + --checkpoint/--resolution.
# Then evaluate (val+test) with --model-name <model>-sahi and rebuild the leaderboard as above.
```

DEIMv2-S tiled training + tiled inference (`deimv2-s-tiled`; apply `deimv2_patch/` first — see its
README):

```bash
# 1. Build the 640-tile COCO dataset (positives x2-oversampled) + fp distractor pool:
uv run python scripts/build_tiled_coco_dataset.py \
  --train-dir data/01_raw/datasets/train --val-dir data/01_raw/datasets/val \
  --output-dir data/05_model_input/tiled_coco --tile 640 --overlap 0.2 --pos-oversample 2
AWS_PROFILE=pyro uv run dvc import --rev v4.0.0-corrected https://github.com/pyronear/pyro-dataset \
  data/processed/fp_yolo/images/train -o data/01_raw/fp_frames/train   # + val
uv run python scripts/build_fp_crop_pool.py --fp-dir data/01_raw/fp_frames \
  --output-dir data/05_model_input/fp_crops
# 2. Train (fresh from distilled backbone; early-stop watcher); config = configs/deimv2/deimv2_s_smoke_tiled.yml
cd deimv2_repo && ../.deimv2-venv/bin/torchrun --nproc_per_node=1 train.py \
  -c configs/deimv2/deimv2_s_smoke_tiled.yml --use-amp --seed=0 & cd ..
uv run python scripts/deim_earlystop.py --log deimv2_repo/outputs/deimv2_s_smoke_tiled/log.txt \
  --pid <torchrun_pid> --match "train.py -c configs/deimv2/deimv2_s_smoke_tiled" --patience 5 --min-epochs 5
# 3. Tiled inference + merge -> evaluate -> leaderboard (as model-name deimv2-s-tiled):
.deimv2-venv/bin/python scripts/infer_sahi_deimv2.py --config deimv2_repo/configs/deimv2/deimv2_s_smoke_tiled.yml \
  --checkpoint deimv2_repo/outputs/deimv2_s_smoke_tiled/best_stg1.pth \
  --data-dir data/01_raw/datasets/test --output-file data/02_intermediate/deimv2-s-tiled/test_predictions.json  # + val
uv run python scripts/evaluate.py --model-name deimv2-s-tiled ...  # then leaderboard.py
```

## Adding a Detector

- **YOLO (ultralytics):** add an entry under `ultralytics_detectors:` in `params.yaml`
  (`model_repo` + `model_filename` on HuggingFace Hub). For a YOLO trained here, add under
  `yolo_trained_detectors:` (an `arch` init `.pt`).
- **HF DETR (D-FINE / LW-DETR / RT-DETR / …):** add an entry under `dfine_detectors:` or
  `hf_detr_detectors:` (a COCO-pretrained `checkpoint`); it is finetuned with val-F1 selection by
  the `train` / `train_hf` stage. Any `AutoModelForObjectDetection`-compatible checkpoint works.
- **RF-DETR / DEIMv2:** run via their isolated-venv scripts above (not DVC); they emit the same
  `predictions.json` / `profile.json`, so the evaluator and leaderboard treat them like any other row.

For the DVC-backed registries, the key becomes the output dir name and the leaderboard `model_name`;
run `uv run dvc repro` — DVC's `foreach` picks up the new detector automatically. The leaderboard
auto-discovers any `data/07_model_output/<model>/metrics.json` (+ optional `profile.json`).

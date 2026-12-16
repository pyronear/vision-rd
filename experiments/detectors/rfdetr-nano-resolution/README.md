# RF-DETR-nano at rectangular resolution

## Objective

RF-DETR-nano has the best precision at high recall on the detector leaderboard (see
[`detector-leaderboard`](../detector-leaderboard/) and its `CONSTRAINTS.md`), but the
leaderboard model runs at 1024×1024: about 6× the CPU latency and 3× the RAM of the
production YOLO11s, too heavy for the Raspberry Pi on the camera tower.

Pyronear frames are 1280×720 (16:9). A square input stretches them vertically, so over 40% of
the pixels the model processes add no detail. This experiment trains RF-DETR-nano at
**rectangular 16:9 inputs** to test how much of the 1024×1024 model's precision survives at a
fraction of its cost:

| Run | Input | Pixels vs 1024² | Horizontal detail vs 1024² |
| :--- | :--- | ---: | ---: |
| `rfdetr-nano-r1024x576` | 1024×576 | 56% | same |
| `rfdetr-nano-r800x448` | 800×448 | 34% | 78% |

## Approach

- **Same recipe as the leaderboard `rfdetr-nano` (1024×1024)**: same `rfdetr` 1.7.1, torch
  2.12, torchvision 0.27, transformers 5.12; same optimizer, EMA, 100 epochs max with early
  stopping (patience 20), batch 2 × grad-accum 8, seed 42, RF-DETR's own val-mAP checkpoint
  selection. Only the input shape changes.
- **Rectangular mode**: `square_resize_div_64=False`, `resolution` = short side (576 or 448).
  Each frame is resized by its short side with the aspect ratio kept; the long side is padded
  to a multiple of 32 (1280×720 → 1024×576, or 796×448 → 800×448).
- **Multi-scale jitter, aspect-preserving**: the short side is drawn from `resolution ± 5×32`
  per image (`do_random_resize_via_padding=True`), mirroring the baseline's square jitter
  (864–1184 around 1024). Half the samples are random square crops, as in RF-DETR's standard
  augmentation.

Three issues with rectangular inputs in `rfdetr` 1.7.1, and how they're handled:

1. **Training stretched frames back to square.** By default the multi-scale jitter
   interpolates each batch to a random *square* size inside the training loop. Fixed by
   jittering in the data pipeline instead (`do_random_resize_via_padding=True`).
2. **`resolution` was silently ignored.** The rectangular resize ends with
   `LongestMaxSize(1333)`, which in Albumentations scales *up* as well as down: every 16:9
   frame came out at 1333×750, in training and in validation. `rfdetr_patches.apply()` drops
   that step (for our data it's only a safety cap that never fires).
   `tests/test_rfdetr_patches.py` checks the resulting shapes, and a spy on the training step
   confirmed the batches reaching the model are 16:9 at jittered sizes.
3. **ONNX export of rectangular shapes failed.** The backbone resizes its positional-embedding
   grid with antialiased bicubic interpolation, which ONNX can't express (plain bicubic is not
   equivalent: it uses a different kernel). For a fixed export shape that embedding is a
   constant, so `rfdetr_patches.baked_pos_embed` computes it exactly in PyTorch and bakes it
   in. ONNX vs PyTorch outputs agree to ~1e-6 (`tests/test_baked_pos_embed.py`).

**Crash resilience.** The first 1024×576 attempt died with a bare SIGSEGV (exit 139, no
Python traceback) at epoch 5, the same native crash YOLO26 training hit in the leaderboard on
this torch 2.12 + CUDA 13.0 stack. Dataloader workers are now 2 (data loading only; the weights
don't depend on it), and `scripts/train.py` runs training in a child process that, after a
native crash, resumes from `last.ckpt` (optimizer, EMA, epoch and early-stopping state
restored), up to `train.max_restarts` times. The training output is `persist: true` in
`dvc.yaml` so DVC keeps the checkpoint across re-runs, and earlier epochs' logs are kept as
`metrics_part<N>.csv`. The 1024×576 run resumed from its epoch-5 checkpoint.

Evaluation uses the leaderboard's own scripts (run in its environment via
`uv run --project ../detector-leaderboard`), so every metric is computed by exactly the code
behind the leaderboard numbers. The primary metric is **precision at sequence recall ≥ 0.95 /
0.98 / 0.99** with val-calibrated thresholds (see the leaderboard's `CONSTRAINTS.md`).

## Data

Imported from [pyro-dataset](https://github.com/pyronear/pyro-dataset) via `dvc import`
(flat YOLO splits, single class "smoke"):

- **Train / val**: `data/processed/yolo_train_val` at **v4.0.0-corrected** (14,767 / 1,426
  frames), byte-identical to the leaderboard's train/val (same DVC hashes).
- **Test**: `data/processed/yolo_test` at **v4.7.0** (3,924 frames: 1,962 smoke / 1,962
  background; 240 smoke and 825 background sequences), the leaderboard's `test_v47`.
- Layout: `data/01_raw/datasets/{train,val,test}/{images,labels}`; converted to RF-DETR's
  COCO layout in `data/05_model_input/coco`.

## Results

Full report with PR curves and confusion matrices: [`report/REPORT.md`](report/REPORT.md).

Test split v4.7.0. P @ seq-R = box precision over all frames at the threshold that reaches the target
sequence recall **on test** (true recall; the val-calibrated threshold for 1024×576 only reached 0.979
at the 0.98/0.99 targets). CPU latency and RAM on 4 cores of an i9-14900KF, ONNX Runtime FP32, forward
pass only:

| Model | GFLOPs | P @ seq-R ≥ 0.95 | ≥ 0.98 | ≥ 0.99 | FP boxes / bg frame @ 0.99 | CPU latency | Peak RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rfdetr-nano 1024×1024 (leaderboard) | 328.7 | 0.927 | 0.839 | **0.737** | **0.15** | 1,948 ms | 1,528 MB |
| YOLO11s v8.3 1024² (production) | 55.3 | 0.877 | 0.643 | 0.518 | 0.39 | 314 ms | 499 MB |
| YOLO11s v7.0 1024² | 55.3 | 0.833 | 0.705 | 0.651 | 0.30 | 314 ms | 501 MB |
| `rfdetr-nano-r1024x576` | 152.6 | **0.946** | **0.889** | 0.600 | 0.22 | 882 ms (INT8 775) | 710 MB (INT8 610) |
| `rfdetr-nano-r800x448` | 83.4 | 0.846 | 0.602 | 0.398 | 0.41 | 474 ms (INT8 410) | 431 MB (INT8 333) |

Frame-level box precision at box recall (IoU 0.1, GT frames only), R = 0.90 / 0.95 / 0.98 / 0.99:

| Model | 0.90 | 0.95 | 0.98 | 0.99 | max R |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rfdetr-nano-r1024x576` | 0.730 | 0.418 | 0.178 | 0.089 | 0.999 |
| `rfdetr-nano-r800x448` | 0.493 | 0.182 | 0.061 | 0.036 | 0.996 |
| rfdetr-nano 1024² | 0.755 | 0.488 | 0.234 | 0.132 | 0.999 |
| YOLO11s v8.3 (production) | 0.719 | 0.466 | — | — | 0.960 |
| YOLO11s v7.0 | 0.755 | 0.501 | — | — | 0.962 |

Training notes: best EMA val mAP50-95 0.377 (r1024x576, epoch 20, early-stopped at 40) and
0.352 (r800x448, epoch 37, stopped at 57), vs 0.382 for 1024². Both runs were interrupted by
host kernel panics (faulty CPU core, since offlined) and resumed from `last.ckpt`, so dataloader
order differs from an uninterrupted run.

## How to Reproduce

```bash
cd experiments/detectors/rfdetr-nano-resolution
make install   # needs uv >= 0.13.4 (repo-wide constraint)

# Data was imported with (needs pyro-dataset S3 credentials):
#   REPO=https://github.com/pyronear/pyro-dataset
#   for mod in images labels; do
#     AWS_PROFILE=pyro uv run dvc import $REPO data/processed/yolo_train_val/$mod/train \
#       -o data/01_raw/datasets/train/$mod --rev v4.0.0-corrected
#     AWS_PROFILE=pyro uv run dvc import $REPO data/processed/yolo_train_val/$mod/val \
#       -o data/01_raw/datasets/val/$mod --rev v4.0.0-corrected
#     AWS_PROFILE=pyro uv run dvc import $REPO data/processed/yolo_test/$mod/test \
#       -o data/01_raw/datasets/test/$mod --rev v4.7.0
#   done
# The .dvc files are committed, so collaborators just pull:
AWS_PROFILE=pyro uv run dvc pull

# build_coco -> train -> infer -> export -> evaluate -> sequence_report
# (training takes several hours per run on an RTX 4090)
uv run dvc repro
cat data/08_reporting/sequence_leaderboard.txt

# CPU benchmark of the exported models (run it on the Pi too; needs numpy + onnxruntime):
taskset -c 16-19 uv run python scripts/bench_onnx_cpu.py --threads 4 \
  data/06_models/*_onnx/*.onnx
```

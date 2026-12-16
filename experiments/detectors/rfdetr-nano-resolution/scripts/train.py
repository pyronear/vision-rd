"""Finetune RF-DETR-nano at a rectangular (aspect-preserving) input resolution.

Identical recipe to the detector-leaderboard ``rfdetr-nano`` run (1024x1024
square): same rfdetr release, optimizer, EMA, multi-scale augmentation, early
stopping and seed. The only change is the input shape: with
``square_resize_div_64=False`` RF-DETR resizes each frame so its **short side**
equals ``--short-side`` and keeps the aspect ratio, so 1280x720 frames train at
16:9 (e.g. short 576 -> 1024x576) instead of being stretched square. Multi-scale
augmentation jitters that short side (``--short-side`` +-5x32, as the square
baseline jitters its side), done per image in the data pipeline so the aspect
ratio survives. Checkpoint selection is RF-DETR's own val mAP tracker
(``checkpoint_best_total.pth``).

    uv run python scripts/train.py --dataset-dir data/05_model_input/coco \
        --output-dir data/06_models/rfdetr-nano-r1024x576 --short-side 576
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from rfdetr import RFDETRNano

from rfdetr_nano_resolution import rfdetr_patches
from rfdetr_nano_resolution.supervise import run_with_restarts

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


_CHILD_ENV = "RFDETR_TRAIN_CHILD"


def _supervise(args: argparse.Namespace) -> int:
    """Run training in a child process; on a native crash, resume and retry.

    On this machine's torch 2.12 + CUDA 13.0 stack, training occasionally dies with
    a bare SIGSEGV (no Python traceback) at a random epoch, as YOLO26 training did
    in the detector-leaderboard. The child is restarted from ``last.ckpt``
    (Lightning restores optimizer, EMA, epoch and early-stopping state), so the
    run continues instead of starting over.
    """
    last = args.output_dir / "last.ckpt"

    def run(resume: bool) -> int:
        argv = list(sys.argv[1:])
        if resume and args.resume is None:
            argv += ["--resume", str(last)]
        # rfdetr overwrites metrics.csv when resuming: keep earlier epochs' log.
        metrics = args.output_dir / "metrics.csv"
        if resume and metrics.exists():
            k = len(list(args.output_dir.glob("metrics_part*.csv"))) + 1
            metrics.rename(args.output_dir / f"metrics_part{k}.csv")
        env = {**os.environ, _CHILD_ENV: "1"}
        return subprocess.run([sys.executable, __file__, *argv], env=env).returncode

    return run_with_restarts(run, last, args.max_restarts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--short-side", type=int, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--grad-accum-steps", type=int, required=True)
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--lr-encoder", type=float, required=True)
    p.add_argument("--weight-decay", type=float, required=True)
    p.add_argument("--lr-vit-layer-decay", type=float, required=True)
    p.add_argument("--lr-component-decay", type=float, required=True)
    p.add_argument("--clip-max-norm", type=float, required=True)
    p.add_argument("--ema-decay", type=float, required=True)
    p.add_argument("--ema-tau", type=float, required=True)
    p.add_argument("--early-stop-patience", type=int, required=True)
    p.add_argument("--num-workers", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument(
        "--max-restarts",
        type=int,
        default=0,
        help="restart (resuming from last.ckpt) after a native crash, up to N times",
    )
    args = p.parse_args()

    if os.environ.get(_CHILD_ENV) != "1":
        sys.exit(_supervise(args))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_args.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2)
    )
    # rfdetr 1.7.1's rectangular resize forces every frame to 1333 px long side,
    # ignoring resolution and multi-scale; see rfdetr_patches for the fix.
    rfdetr_patches.apply()
    model = RFDETRNano(resolution=args.short_side, num_classes=1)
    logger.info(
        "Training RF-DETR-nano rectangular: short side %d, batch %d x accum %d",
        args.short_side,
        args.batch_size,
        args.grad_accum_steps,
    )
    model.train(
        dataset_dir=str(args.dataset_dir),
        output_dir=str(args.output_dir),
        resolution=args.short_side,
        square_resize_div_64=False,  # aspect-preserving: short side = resolution
        multi_scale=True,
        expanded_scales=True,
        # Multi-scale jitter in the *data pipeline* (random short side per image,
        # aspect kept). The default (False) instead interpolates each batch to a
        # random SQUARE size in the training loop, which would stretch our 16:9
        # frames back to square and defeat the experiment.
        do_random_resize_via_padding=True,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.learning_rate,
        lr_encoder=args.lr_encoder,
        weight_decay=args.weight_decay,
        lr_vit_layer_decay=args.lr_vit_layer_decay,
        lr_component_decay=args.lr_component_decay,
        clip_max_norm=args.clip_max_norm,
        warmup_epochs=0.0,
        lr_scheduler="step",
        lr_drop=args.epochs,  # scheduler-free, as in the RF-DETR recipe
        use_ema=True,
        ema_decay=args.ema_decay,
        ema_tau=args.ema_tau,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=str(args.resume) if args.resume else None,
        early_stopping=True,
        early_stopping_patience=args.early_stop_patience,
        skip_best_epochs=3,
        checkpoint_interval=10,
        tensorboard=True,
        wandb=False,
    )
    best = args.output_dir / "checkpoint_best_total.pth"
    logger.info("Training complete; best=%s exists=%s", best, best.exists())


if __name__ == "__main__":
    main()

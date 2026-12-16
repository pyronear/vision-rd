"""Run a trained RF-DETR-nano on a flat YOLO split; write leaderboard-schema JSON.

Each frame is resized the way it was in training: short side = ``--short-side``,
aspect ratio kept, long side rounded up to a multiple of 32 (see
``rfdetr_nano_resolution.shapes.rect_shape``). Low confidence threshold, so the
operating point can be chosen at evaluation time.

    uv run python scripts/infer.py --data-dir data/01_raw/datasets/test \
        --checkpoint data/06_models/rfdetr-nano-r1024x576/checkpoint_best_total.pth \
        --short-side 576 --confidence-threshold 0.01 \
        --output-file data/07_model_output/rfdetr-nano-r1024x576/test_predictions.json
"""

import argparse
import json
import logging
from pathlib import Path

from PIL import Image
from rfdetr import RFDETRNano

from rfdetr_nano_resolution.shapes import rect_shape
from rfdetr_nano_resolution.yolo_coco import to_prediction

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--short-side", type=int, required=True)
    p.add_argument("--output-file", type=Path, required=True)
    p.add_argument("--confidence-threshold", type=float, required=True)
    args = p.parse_args()

    model = RFDETRNano.from_checkpoint(
        str(args.checkpoint), resolution=args.short_side, num_classes=1
    )
    paths = sorted((args.data_dir / "images").glob("*.jpg"))
    logger.info("Inference on %d images (short side %d)", len(paths), args.short_side)
    results = []
    for i, path in enumerate(paths, 1):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        det = model.predict(
            image,
            threshold=args.confidence_threshold,
            shape=rect_shape(w, h, args.short_side),
        )
        xyxy = [tuple(float(v) for v in b) for b in det.xyxy]
        results.append(to_prediction(path.stem, xyxy, list(det.confidence), w, h))
        if i % 500 == 0:
            logger.info("%d/%d", i, len(paths))
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(results))
    logger.info("Saved %d frames to %s", len(results), args.output_file)


if __name__ == "__main__":
    main()

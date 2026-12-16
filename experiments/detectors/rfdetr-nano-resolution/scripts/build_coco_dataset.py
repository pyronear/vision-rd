"""Convert the flat YOLO splits to the Roboflow-COCO layout RF-DETR trains on.

Maps train->train, val->valid, test->test under ``--output-dir``, symlinks the
images, and writes one single-class ``_annotations.coco.json`` per split.

    uv run python scripts/build_coco_dataset.py \
        --train-dir data/01_raw/datasets/train --val-dir data/01_raw/datasets/val \
        --test-dir data/01_raw/datasets/test --output-dir data/05_model_input/coco
"""

import argparse
import json
import logging
from pathlib import Path

from PIL import Image

from rfdetr_nano_resolution.yolo_coco import (
    CATEGORIES,
    coco_annotations,
    parse_yolo_label,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_split(src: Path, dst: Path) -> tuple[int, int]:
    dst.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for img_id, img in enumerate(sorted((src / "images").glob("*.jpg")), start=1):
        link = dst / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
        with Image.open(img) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": img.name, "width": w, "height": h})
        boxes = parse_yolo_label(src / "labels" / f"{img.stem}.txt")
        annotations += coco_annotations(boxes, w, h, img_id, len(annotations) + 1)
    coco = {"images": images, "annotations": annotations, "categories": CATEGORIES}
    (dst / "_annotations.coco.json").write_text(json.dumps(coco))
    return len(images), len(annotations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for src, name in [
        (args.train_dir, "train"),
        (args.val_dir, "valid"),
        (args.test_dir, "test"),
    ]:
        n_img, n_box = build_split(src, args.output_dir / name)
        logger.info("%s -> %s: %d images, %d boxes", src, name, n_img, n_box)


if __name__ == "__main__":
    main()

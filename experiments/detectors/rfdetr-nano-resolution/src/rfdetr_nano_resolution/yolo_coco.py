"""Flat YOLO split <-> RF-DETR inputs/outputs.

* Read a flat YOLO split (``<split>/images/*.jpg`` + ``<split>/labels/*.txt``;
  empty or missing label = background frame) into a single-class COCO dict, the
  layout RF-DETR trains on (``{train,valid,test}/_annotations.coco.json``).
* Write predictions in the detector-leaderboard JSON schema
  (``[{frame_id, detections: [{class_id, cx, cy, w, h, confidence}]}]``, boxes
  normalized center-based), so its evaluator scores them unchanged.
"""

from pathlib import Path

CATEGORIES = [{"id": 1, "name": "smoke", "supercategory": "none"}]


def parse_yolo_label(label_path: Path) -> list[tuple[float, float, float, float]]:
    """Normalized ``(cx, cy, w, h)`` boxes; ``[]`` for a missing/empty file.

    Every class id is folded to smoke (single-class, ``nc: 1``).
    """
    if not label_path.is_file():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append((cx, cy, w, h))
    return boxes


def coco_annotations(
    boxes: list[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    image_id: int,
    first_ann_id: int,
) -> list[dict]:
    """COCO ``annotations`` (category 1) for one image's normalized boxes."""
    anns = []
    for k, (cx, cy, w, h) in enumerate(boxes):
        bw, bh = w * img_w, h * img_h
        x, y = (cx - w / 2) * img_w, (cy - h / 2) * img_h
        anns.append(
            {
                "id": first_ann_id + k,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            }
        )
    return anns


def to_prediction(
    frame_id: str,
    xyxy: list[tuple[float, float, float, float]],
    scores: list[float],
    img_w: int,
    img_h: int,
) -> dict:
    """One frame in the detector-leaderboard prediction schema."""
    dets = []
    for (x1, y1, x2, y2), s in zip(xyxy, scores, strict=True):
        dets.append(
            {
                "class_id": 0,
                "cx": (x1 + x2) / 2 / img_w,
                "cy": (y1 + y2) / 2 / img_h,
                "w": (x2 - x1) / img_w,
                "h": (y2 - y1) / img_h,
                "confidence": float(s),
            }
        )
    return {"frame_id": frame_id, "detections": dets}

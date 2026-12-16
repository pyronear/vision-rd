"""Tests for YOLO label parsing, COCO conversion and prediction schema."""

import pytest

from rfdetr_nano_resolution.yolo_coco import (
    coco_annotations,
    parse_yolo_label,
    to_prediction,
)


def test_parse_yolo_label_folds_classes_and_handles_missing(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.2 0.1\n3 0.25 0.25 0.1 0.1\n\n")
    assert parse_yolo_label(f) == [(0.5, 0.5, 0.2, 0.1), (0.25, 0.25, 0.1, 0.1)]
    assert parse_yolo_label(tmp_path / "missing.txt") == []


def test_coco_annotations_pixel_xywh():
    (ann,) = coco_annotations(
        [(0.5, 0.5, 0.25, 0.5)], 1280, 720, image_id=7, first_ann_id=3
    )
    assert ann["bbox"] == [480.0, 180.0, 320.0, 360.0]
    assert (ann["id"], ann["image_id"], ann["category_id"]) == (3, 7, 1)


def test_prediction_round_trips_to_normalized_center_boxes():
    pred = to_prediction("f", [(480.0, 180.0, 800.0, 540.0)], [0.9], 1280, 720)
    (d,) = pred["detections"]
    assert pred["frame_id"] == "f"
    assert (d["cx"], d["cy"], d["w"], d["h"]) == pytest.approx((0.5, 0.5, 0.25, 0.5))
    assert d["confidence"] == pytest.approx(0.9)

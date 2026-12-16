"""Tests for sequence grouping and sequence-level metrics."""

from datetime import timedelta
from pathlib import Path

from detector_leaderboard.data import FrameRef
from detector_leaderboard.sequences import (
    evaluate_sequence,
    group_sequences,
    parse_stem,
    precision_at_sequence_recall,
    sequence_pr_curve,
    summarize,
)
from detector_leaderboard.types import Detection


def _box(conf=1.0):
    return Detection(class_id=0, cx=0.5, cy=0.5, w=0.2, h=0.2, confidence=conf)


def _frame(stem, smoke):
    return FrameRef(
        stem, Path(f"{stem}.jpg"), Path(f"{stem}.txt"), [_box()] if smoke else []
    )


def test_parse_stem():
    info = parse_stem("pyronear-sdis-07_brison_110_2024-02-05T09-04-40")
    assert info.camera_key == "pyronear-sdis-07_brison_110"
    assert (info.time.hour, info.time.minute, info.time.second) == (9, 4, 40)


def test_group_splits_on_gap_and_camera_and_orders_by_time():
    frames = [
        _frame("src_cam_10_2024-01-01T10-05-00", True),
        _frame("src_cam_10_2024-01-01T10-00-00", True),
        _frame("src_cam_10_2024-01-01T11-00-00", True),  # 55 min later -> new seq
        _frame("src_cam_20_2024-01-01T10-01-00", True),  # other azimuth -> new seq
    ]
    seqs = group_sequences(frames, timedelta(minutes=30))
    assert [len(s.frames) for s in seqs] == [2, 1, 1]
    assert seqs[0].frames[0].stem.endswith("10-00-00")  # time-ordered


def test_one_hit_detects_the_whole_sequence():
    seq = group_sequences(
        [_frame(f"s_c_1_2024-01-01T10-0{i}-00", True) for i in range(3)]
    )[0]
    preds = {seq.frames[2].stem: [_box(0.9)]}  # only the last frame is hit
    r = evaluate_sequence(seq, preds, conf=0.5, iou_threshold=0.1)
    assert r.detected and r.n_tp_frames == 1
    assert r.first_detection_frame == 2 and r.seconds_to_detection == 120


def test_background_sequence_false_alarm_and_summary():
    smoke = group_sequences([_frame("s_c_1_2024-01-01T10-00-00", True)])[0]
    bg = group_sequences(
        [
            _frame("s_c_2_2024-01-01T10-00-00", False),
            _frame("s_c_2_2024-01-01T10-01-00", False),
        ]
    )[0]
    preds = {bg.frames[1].stem: [_box(0.9)]}  # smoke seq missed, bg fires once
    res = [evaluate_sequence(s, preds, 0.5, 0.1) for s in (smoke, bg)]
    s = summarize(res, 0.5)
    assert (s.seq_recall, s.seq_fpr, s.alarm_precision) == (0.0, 1.0, 0.0)


def test_sequence_pr_curve_counts_background_boxes_in_precision():
    smoke = [_frame(f"s_c_1_2024-01-01T10-0{i}-00", True) for i in range(2)]
    bg = [_frame("s_c_2_2024-01-01T10-00-00", False)]
    seqs = group_sequences(smoke + bg)
    preds = {
        smoke[0].stem: [_box(0.9)],  # TP on frame 0
        smoke[1].stem: [_box(0.3)],  # TP on frame 1, low conf
        bg[0].stem: [_box(0.5)],  # background box -> FP
    }
    lo, mid, hi = sequence_pr_curve(seqs, preds, 0.1, [0.2, 0.6, 0.95])
    assert (lo.seq_recall, lo.median_tp_frames) == (1.0, 2.0)
    assert lo.box_precision_all == 2 / 3  # background box counts against precision
    assert (lo.fp_per_bg_frame, lo.image_fpr, lo.seq_fpr) == (1.0, 1.0, 1.0)
    assert (mid.seq_recall, mid.box_precision_all, mid.seq_fpr) == (1.0, 1.0, 0.0)
    assert mid.box_recall == 0.5 and mid.median_tp_frames == 1.0
    assert hi.seq_recall == 0.0

    best = precision_at_sequence_recall([lo, mid, hi], [1.0])["1.00"]
    assert best is mid  # highest precision that keeps every smoke sequence

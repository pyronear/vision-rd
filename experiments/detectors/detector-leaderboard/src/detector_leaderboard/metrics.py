"""Frame-level object-detection metrics.

Computes Pyronear-style detection metrics for a detector's cached predictions
over a flat YOLO split:

* **Box-level precision / recall / F1** on frames that carry ground-truth boxes.
  Predicted boxes are greedily matched to GT boxes by descending confidence, a
  match requiring ``IoU >= iou_threshold``.
* **Mean IoU** of the matched (true-positive) prediction/GT pairs — how tightly
  the detected boxes localize the smoke, given they were counted as hits.
* **Image-level false-positive rate** on background frames (empty/no GT label).
  A background frame "fires" if it has any detection at ``conf >= conf_threshold``.

All bounding boxes are normalized center-based (``cx, cy, w, h`` in [0, 1]).
"""

from collections.abc import Sequence
from pathlib import Path

from .data import iter_frames
from .serialization import load_predictions
from .types import Detection, DetectionMetrics


def iou_xywhn(a: Detection, b: Detection) -> float:
    """Intersection-over-union of two normalized center-based boxes.

    Returns 0.0 when the boxes do not overlap or either has zero area.
    """
    ax1, ay1 = a.cx - a.w / 2, a.cy - a.h / 2
    ax2, ay2 = a.cx + a.w / 2, a.cy + a.h / 2
    bx1, by1 = b.cx - b.w / 2, b.cy - b.h / 2
    bx2, by2 = b.cx + b.w / 2, b.cy + b.h / 2

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    union = a.w * a.h + b.w * b.h - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _greedy_match(
    preds: Sequence[Detection],
    gts: Sequence[Detection],
    iou_threshold: float,
) -> list[float]:
    """Greedy confidence-ordered matching; returns the IoU of each matched pair.

    Predictions are considered in descending confidence order. Each prediction
    claims the highest-IoU unmatched GT box whose ``IoU >= iou_threshold``.
    Matching is class-agnostic. ``len(result)`` is the number of true positives.
    """
    matched_gt: set[int] = set()
    matched_ious: list[float] = []
    for pred in sorted(preds, key=lambda d: d.confidence, reverse=True):
        best_iou = iou_threshold
        best_gt = -1
        for gi, gt in enumerate(gts):
            if gi in matched_gt:
                continue
            iou = iou_xywhn(pred, gt)
            if iou >= best_iou:
                best_iou = iou
                best_gt = gi
        if best_gt >= 0:
            matched_gt.add(best_gt)
            matched_ious.append(best_iou)
    return matched_ious


def match_frame(
    preds: Sequence[Detection],
    gts: Sequence[Detection],
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Greedily match predictions to ground-truth boxes for a single frame.

    See :func:`_greedy_match` for the matching rule.

    Returns:
        ``(tp, fp, fn)`` where ``tp`` = matched predictions, ``fp`` = unmatched
        predictions, and ``fn`` = unmatched GT boxes.
    """
    tp = len(_greedy_match(preds, gts, iou_threshold))
    return tp, len(preds) - tp, len(gts) - tp


def _match_labels(
    preds: Sequence[Detection], gts: Sequence[Detection], iou_threshold: float
) -> list[tuple[float, bool]]:
    """Per-prediction ``(confidence, is_true_positive)`` under greedy IoU matching.

    Same matching as :func:`match_frame` (highest-confidence-first, each GT
    claimed once, class-agnostic) but keeps the per-box outcome so a full
    precision-recall curve can be swept from it.
    """
    matched_gt: set[int] = set()
    out: list[tuple[float, bool]] = []
    for pred in sorted(preds, key=lambda d: d.confidence, reverse=True):
        best_iou = iou_threshold
        best_gt = -1
        for gi, gt in enumerate(gts):
            if gi in matched_gt:
                continue
            iou = iou_xywhn(pred, gt)
            if iou >= best_iou:
                best_iou = iou
                best_gt = gi
        if best_gt >= 0:
            matched_gt.add(best_gt)
            out.append((pred.confidence, True))
        else:
            out.append((pred.confidence, False))
    return out


def precision_at_recall(
    model_name: str,
    data_dir: Path,
    predictions_path: Path,
    iou_threshold: float,
    recall_targets: Sequence[float],
) -> dict[str, float | None]:
    """Best box-precision attainable at each target recall, from the PR curve.

    Builds the precision-recall curve over the split's GT-bearing frames (box
    matching identical to :func:`compute_detection_metrics`) by sorting every
    predicted box by confidence and sweeping the threshold from high to low. For
    each target recall ``R`` returns the highest precision reached while recall
    ``>= R`` — i.e. the best precision achievable at that recall floor — or
    ``None`` if the model never reaches recall ``R`` on this split.

    Precision here is box-precision on GT frames (matching the ``precision``
    field); background-frame false alarms are captured separately by ``image_fpr``.

    Returns a dict keyed by the target formatted as ``"%.2f"`` (e.g. ``"0.95"``).
    """
    preds_by_frame = {
        fr.frame_id: fr.detections for fr in load_predictions(predictions_path)
    }
    labeled: list[tuple[float, bool]] = []
    total_gt = 0
    for frame in iter_frames(data_dir):
        if not frame.gt_boxes:
            continue
        total_gt += len(frame.gt_boxes)
        labeled.extend(
            _match_labels(
                preds_by_frame.get(frame.stem, []), frame.gt_boxes, iou_threshold
            )
        )

    keys = [f"{r:.2f}" for r in recall_targets]
    if total_gt == 0 or not labeled:
        return dict.fromkeys(keys)

    labeled.sort(key=lambda x: x[0], reverse=True)
    best = {r: 0.0 for r in recall_targets}
    tp = fp = 0
    max_recall = 0.0
    for _conf, is_tp in labeled:
        if is_tp:
            tp += 1
        else:
            fp += 1
        recall = tp / total_gt
        precision = tp / (tp + fp)
        max_recall = recall
        for r in recall_targets:
            if recall >= r and precision > best[r]:
                best[r] = precision
    return {
        f"{r:.2f}": (best[r] if max_recall >= r - 1e-9 else None)
        for r in recall_targets
    }


def _filter_by_conf(detections: Sequence[Detection], conf: float) -> list[Detection]:
    return [d for d in detections if d.confidence >= conf]


def compute_detection_metrics(
    model_name: str,
    data_dir: Path,
    predictions_path: Path,
    conf_threshold: float,
    iou_threshold: float,
) -> DetectionMetrics:
    """Compute detection metrics for one detector over a flat YOLO split.

    Iterates over every frame in *data_dir* (via :func:`iter_frames`), pairs it
    with the cached predictions from *predictions_path* (matched by frame stem),
    and accumulates box-level TP/FP/FN on GT-bearing frames and firing counts on
    background frames.

    Args:
        model_name: Identifier recorded in the returned metrics.
        data_dir: Flat split directory containing ``images/`` and ``labels/``.
        predictions_path: JSON file written by ``scripts/infer.py``.
        conf_threshold: Operating confidence threshold.
        iou_threshold: IoU threshold for matching predictions to GT.

    Returns:
        A :class:`DetectionMetrics` summarising the detector on this split.
    """
    preds_by_frame = {
        fr.frame_id: fr.detections for fr in load_predictions(predictions_path)
    }

    box_tp = box_fp = box_fn = 0
    matched_iou_sum = 0.0
    num_frames_with_gt = 0
    num_background_frames = 0
    background_frames_fired = 0
    background_detections_total = 0

    for frame in iter_frames(data_dir):
        preds = _filter_by_conf(preds_by_frame.get(frame.stem, []), conf_threshold)

        if frame.gt_boxes:
            num_frames_with_gt += 1
            ious = _greedy_match(preds, frame.gt_boxes, iou_threshold)
            tp = len(ious)
            matched_iou_sum += sum(ious)
            box_tp += tp
            box_fp += len(preds) - tp
            box_fn += len(frame.gt_boxes) - tp
        else:
            num_background_frames += 1
            background_detections_total += len(preds)
            if preds:
                background_frames_fired += 1

    precision = box_tp / (box_tp + box_fp) if (box_tp + box_fp) > 0 else 0.0
    recall = box_tp / (box_tp + box_fn) if (box_tp + box_fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    image_fpr = (
        background_frames_fired / num_background_frames
        if num_background_frames > 0
        else 0.0
    )
    mean_fp_per_background_frame = (
        background_detections_total / num_background_frames
        if num_background_frames > 0
        else 0.0
    )

    mean_iou = matched_iou_sum / box_tp if box_tp > 0 else None

    return DetectionMetrics(
        model_name=model_name,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        num_frames_with_gt=num_frames_with_gt,
        num_background_frames=num_background_frames,
        box_tp=box_tp,
        box_fp=box_fp,
        box_fn=box_fn,
        precision=precision,
        recall=recall,
        f1=f1,
        background_frames_fired=background_frames_fired,
        image_fpr=image_fpr,
        mean_fp_per_background_frame=mean_fp_per_background_frame,
        mean_iou=mean_iou,
    )


def select_best_threshold(
    model_name: str,
    data_dir: Path,
    predictions_path: Path,
    iou_threshold: float,
    conf_grid: list[float],
) -> tuple[float, float]:
    """Pick the confidence threshold that maximizes F1 over *conf_grid*.

    Intended to be run on the validation split so the chosen operating point is
    selected without touching the test set. Ties keep the lower threshold (the
    grid is scanned in ascending order and a strictly-greater F1 is required to
    update).

    Returns:
        ``(best_conf, best_f1)``.
    """
    best_conf = conf_grid[0]
    best_f1 = -1.0
    for conf in conf_grid:
        m = compute_detection_metrics(
            model_name, data_dir, predictions_path, conf, iou_threshold
        )
        if m.f1 > best_f1:
            best_f1 = m.f1
            best_conf = conf
    return best_conf, best_f1


__all__ = [
    "iou_xywhn",
    "match_frame",
    "compute_detection_metrics",
    "select_best_threshold",
    "precision_at_recall",
]

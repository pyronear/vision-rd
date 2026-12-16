"""Sequence-level grouping and metrics.

Frames are named ``<source>_<camera>_<azimuth>_<YYYY-MM-DDTHH-MM-SS>``. Frames
from the same ``(source, camera, azimuth)`` whose consecutive timestamps are at
most ``max_gap`` apart form one **sequence** (one camera view of one event).

Sequence metrics reflect an alerting system that only needs *one* hit per event:

* A **smoke sequence** (>= 1 frame with GT) is **detected** if any of its GT
  frames has a true-positive box (IoU-matched, as in the frame metrics) at the
  operating confidence. Sequence recall = detected / smoke sequences.
* A **background sequence** (no GT in any frame) **false-alarms** if any of its
  frames has any detection at the operating confidence. Sequence FPR =
  false-alarming / background sequences.
* **Time to detection**: seconds (and frames) from the sequence's first GT frame
  to its first true-positive frame.
"""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .data import FrameRef
from .metrics import _match_labels, match_frame
from .types import Detection

TIME_FMT = "%Y-%m-%dT%H-%M-%S"


@dataclass(frozen=True)
class StemInfo:
    camera_key: str  # "<source>_<camera>_<azimuth>"
    time: datetime


def parse_stem(stem: str) -> StemInfo:
    """Split ``<source>_<camera>_<azimuth>_<timestamp>`` into key + time."""
    key, ts = stem.rsplit("_", 1)
    return StemInfo(camera_key=key, time=datetime.strptime(ts, TIME_FMT))


@dataclass
class SequenceRef:
    """Time-ordered frames of one camera view of one event."""

    seq_id: str  # "<camera_key>_<first timestamp>"
    camera_key: str
    frames: list[FrameRef] = field(default_factory=list)
    times: list[datetime] = field(default_factory=list)

    @property
    def start(self) -> datetime:
        return self.times[0]

    @property
    def end(self) -> datetime:
        return self.times[-1]

    @property
    def has_smoke(self) -> bool:
        return any(f.gt_boxes for f in self.frames)


def group_sequences(
    frames: Iterable[FrameRef], max_gap: timedelta = timedelta(minutes=30)
) -> list[SequenceRef]:
    """Group frames into time-ordered sequences per camera key."""
    by_key: dict[str, list[tuple[datetime, FrameRef]]] = defaultdict(list)
    for f in frames:
        info = parse_stem(f.stem)
        by_key[info.camera_key].append((info.time, f))

    seqs: list[SequenceRef] = []
    for key, items in sorted(by_key.items()):
        items.sort(key=lambda x: (x[0], x[1].stem))
        cur: SequenceRef | None = None
        for t, f in items:
            if cur is None or t - cur.end > max_gap:
                cur = SequenceRef(
                    seq_id=f"{key}_{t.strftime(TIME_FMT)}", camera_key=key
                )
                seqs.append(cur)
            cur.frames.append(f)
            cur.times.append(t)
    return seqs


@dataclass
class SequenceResult:
    seq_id: str
    camera_key: str
    n_frames: int
    n_gt_frames: int
    has_smoke: bool
    detected: bool  # smoke seq: any TP; background seq: always False
    fired: bool  # any detection in any frame
    n_tp_frames: int  # GT frames with >= 1 TP
    first_detection_frame: int | None  # index among GT frames (0 = first)
    seconds_to_detection: float | None
    duration_s: float


def evaluate_sequence(
    seq: SequenceRef,
    preds_by_frame: dict[str, Sequence[Detection]],
    conf: float,
    iou_threshold: float,
) -> SequenceResult:
    first_gt_time: datetime | None = None
    first_tp_idx: int | None = None
    secs: float | None = None
    fired = False
    n_tp = n_gt = 0
    for f, t in zip(seq.frames, seq.times, strict=True):
        preds = [d for d in preds_by_frame.get(f.stem, []) if d.confidence >= conf]
        fired = fired or bool(preds)
        if not f.gt_boxes:
            continue
        if first_gt_time is None:
            first_gt_time = t
        tp, _, _ = match_frame(preds, f.gt_boxes, iou_threshold)
        if tp > 0:
            n_tp += 1
            if first_tp_idx is None:
                first_tp_idx = n_gt
                secs = (t - first_gt_time).total_seconds()
        n_gt += 1
    return SequenceResult(
        seq_id=seq.seq_id,
        camera_key=seq.camera_key,
        n_frames=len(seq.frames),
        n_gt_frames=n_gt,
        has_smoke=n_gt > 0,
        detected=n_tp > 0,
        fired=fired,
        n_tp_frames=n_tp,
        first_detection_frame=first_tp_idx,
        seconds_to_detection=secs,
        duration_s=(seq.end - seq.start).total_seconds(),
    )


@dataclass
class SequenceSummary:
    conf: float
    n_smoke_seqs: int
    n_background_seqs: int
    seq_recall: float
    seq_fpr: float
    alarm_precision: float  # detected smoke seqs / (detected + false-alarm bg seqs)
    median_frames_to_detection: float | None
    median_seconds_to_detection: float | None


def summarize(results: Sequence[SequenceResult], conf: float) -> SequenceSummary:
    smoke = [r for r in results if r.has_smoke]
    bg = [r for r in results if not r.has_smoke]
    det = [r for r in smoke if r.detected]
    fa = [r for r in bg if r.fired]

    def _median(xs: list[float]) -> float | None:
        if not xs:
            return None
        xs = sorted(xs)
        m = len(xs) // 2
        return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2

    return SequenceSummary(
        conf=conf,
        n_smoke_seqs=len(smoke),
        n_background_seqs=len(bg),
        seq_recall=len(det) / len(smoke) if smoke else 0.0,
        seq_fpr=len(fa) / len(bg) if bg else 0.0,
        alarm_precision=len(det) / (len(det) + len(fa)) if (det or fa) else 0.0,
        median_frames_to_detection=_median([r.first_detection_frame for r in det]),
        median_seconds_to_detection=_median([r.seconds_to_detection for r in det]),
    )


# --- Precision at sequence recall ---------------------------------------------
#
# The server-side temporal model consumes the detector's boxes per sequence and
# filters false positives, so the detector's job is: put a box on the smoke in
# (at least one frame of) every smoke sequence, while forwarding as little junk
# as possible. Recall is therefore counted per sequence and precision over *all*
# forwarded boxes, background frames included.


@dataclass
class SequencePRPoint:
    """Detector metrics at one confidence threshold, sequence-recall oriented."""

    conf: float
    seq_recall: float  # smoke sequences with >= 1 TP box
    box_precision_all: float  # TP boxes / all boxes, smoke AND background frames
    fp_per_bg_frame: float  # boxes per background frame (prevalence-free)
    image_fpr: float  # background frames with >= 1 box
    seq_fpr: float  # background sequences with >= 1 box
    box_recall: float  # matched GT boxes / all GT boxes
    median_tp_frames: float | None  # TP frames per detected smoke sequence


def sequence_pr_curve(
    seqs: Sequence[SequenceRef],
    preds_by_frame: dict[str, Sequence[Detection]],
    iou_threshold: float,
    grid: Sequence[float],
) -> list[SequencePRPoint]:
    """Exact :class:`SequencePRPoint` at every threshold in ``grid``.

    Greedy matching processes boxes in descending confidence, so raising the
    threshold only removes a suffix and never changes the earlier matches: one
    matching pass per frame at the lowest confidence gives every threshold.
    """
    tp_confs: list[float] = []  # TP boxes (smoke frames)
    fp_smoke_confs: list[float] = []  # unmatched boxes on smoke frames
    bg_box_confs: list[float] = []  # every box on background frames
    bg_frame_max: list[float] = []  # max box conf per background frame (0 = none)
    bg_seq_max: list[float] = []  # max box conf per background sequence
    smoke_seq_frame_tp: list[list[float]] = []  # per smoke seq: max TP conf/frame
    n_gt = 0
    for seq in seqs:
        seq_max = 0.0
        frame_tp: list[float] = []
        for f in seq.frames:
            preds = preds_by_frame.get(f.stem, [])
            if f.gt_boxes:
                n_gt += len(f.gt_boxes)
                labels = _match_labels(preds, f.gt_boxes, iou_threshold)
                tps = [c for c, ok in labels if ok]
                tp_confs.extend(tps)
                fp_smoke_confs.extend(c for c, ok in labels if not ok)
                frame_tp.append(max(tps, default=0.0))
            else:
                confs = [d.confidence for d in preds]
                bg_box_confs.extend(confs)
                m = max(confs, default=0.0)
                bg_frame_max.append(m)
                seq_max = max(seq_max, m)
        if seq.has_smoke:
            smoke_seq_frame_tp.append(frame_tp)
        else:
            bg_seq_max.append(seq_max)

    tp_s, fps_s, bgb_s = sorted(tp_confs), sorted(fp_smoke_confs), sorted(bg_box_confs)
    bgf_s, bgq_s = sorted(bg_frame_max), sorted(bg_seq_max)

    def ge(sorted_vals: list[float], c: float) -> int:
        return len(sorted_vals) - bisect_left(sorted_vals, c)

    curve = []
    for c in grid:
        tp, fp = ge(tp_s, c), ge(fps_s, c) + ge(bgb_s, c)
        hits = sorted(sum(1 for v in ft if v >= c) for ft in smoke_seq_frame_tp)
        detected = [h for h in hits if h > 0]
        curve.append(
            SequencePRPoint(
                conf=c,
                seq_recall=len(detected) / len(hits) if hits else 0.0,
                box_precision_all=tp / (tp + fp) if (tp + fp) else 0.0,
                fp_per_bg_frame=ge(bgb_s, c) / len(bgf_s) if bgf_s else 0.0,
                image_fpr=ge(bgf_s, c) / len(bgf_s) if bgf_s else 0.0,
                seq_fpr=ge(bgq_s, c) / len(bgq_s) if bgq_s else 0.0,
                box_recall=tp / n_gt if n_gt else 0.0,
                median_tp_frames=_median([float(h) for h in detected]),
            )
        )
    return curve


def precision_at_sequence_recall(
    curve: Sequence[SequencePRPoint], targets: Sequence[float]
) -> dict[str, SequencePRPoint | None]:
    """Best all-frame box precision among thresholds with seq recall >= target.

    Returns ``{"0.95": point, ...}`` (``None`` if the target is unreachable).
    """
    out: dict[str, SequencePRPoint | None] = {}
    for t in targets:
        ok = [p for p in curve if p.seq_recall >= t - 1e-9]
        out[f"{t:.2f}"] = (
            max(ok, key=lambda p: (p.box_precision_all, p.conf)) if ok else None
        )
    return out


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2

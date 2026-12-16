"""Sequence-level evaluation: one hit per event is enough.

Groups each split's frames into sequences (same source/camera/azimuth, frames
<= ``--max-gap-min`` apart, time-ordered; see ``detector_leaderboard.sequences``)
and scores every model on the test split at two operating points:

* **op**: the model's frame-level val-selected confidence (from metrics.json).
* **precision @ sequence recall 0.95 / 0.98 / 0.99**: the server-side temporal
  model consumes the detector's boxes per sequence and filters false positives,
  so recall is counted per sequence (>= 1 matched box on any frame) and
  precision over every box sent (smoke and background frames). Reported both
  with the threshold read off this split (optimistic, like the frame-level
  P@R) and calibrated on val then applied here (deployment-like), with
  FP boxes per background frame and the background-sequence false-alarm rate.

Writes per model ``data/07_model_output/<model>/test_sequences.csv`` and
``sequence_metrics.json``, plus ``data/08_reporting/sequence_leaderboard.{txt,json}``.

    uv run python scripts/evaluate_sequences.py
"""

import argparse
import csv
import dataclasses
import json
from datetime import timedelta
from pathlib import Path

from detector_leaderboard.data import iter_frames
from detector_leaderboard.sequences import (
    evaluate_sequence,
    group_sequences,
    precision_at_sequence_recall,
    sequence_pr_curve,
    summarize,
)
from detector_leaderboard.serialization import load_predictions

ROOT = Path(__file__).resolve().parent.parent
GRID = [round(0.01 * i, 2) for i in range(1, 96)]
TARGETS = (0.95, 0.98, 0.99)


PRED_ROOT = ROOT / "data/02_intermediate"  # overridable via --predictions-root


def _preds(model: str, split: str) -> dict:
    path = PRED_ROOT / model / f"{split}_predictions.json"
    return {fr.frame_id: fr.detections for fr in load_predictions(path)}


def _eval(seqs, preds, conf, iou):
    return [evaluate_sequence(s, preds, conf, iou) for s in seqs]


def _point(p) -> dict | None:
    return dataclasses.asdict(p) if p is not None else None


def val_calibrated(val_curve, test_curve, targets=TARGETS) -> dict[str, dict | None]:
    """Threshold chosen on val (highest conf with val seq recall >= target),
    then read on test — how the operating point would be set in deployment."""
    by_conf = {p.conf: p for p in test_curve}
    out: dict[str, dict | None] = {}
    for t in targets:
        ok = [p.conf for p in val_curve if p.seq_recall >= t - 1e-9]
        out[f"{t:.2f}"] = _point(by_conf[max(ok)]) if ok else None
    return out


def main() -> None:
    global PRED_ROOT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--max-gap-min", type=float, default=30.0)
    parser.add_argument("--iou-threshold", type=float, default=0.1)
    parser.add_argument(
        "--split", default="test", help="split dir name; predictions <split>_..."
    )
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "data/07_model_output"
    )
    parser.add_argument("--report-dir", type=Path, default=ROOT / "data/08_reporting")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data/01_raw/datasets",
        help="dir holding <split>/ and val/ (lets other experiments reuse this)",
    )
    parser.add_argument(
        "--predictions-root",
        type=Path,
        default=PRED_ROOT,
        help="dir holding <model>/<split>_predictions.json",
    )
    args = parser.parse_args()
    PRED_ROOT = args.predictions_root

    gap = timedelta(minutes=args.max_gap_min)
    seqs = {
        "test": group_sequences(iter_frames(args.data_root / args.split), gap),
        "val": group_sequences(iter_frames(args.data_root / "val"), gap),
    }
    out_root = args.results_dir
    models = args.models or sorted(
        p.name for p in out_root.iterdir() if (p / "metrics.json").is_file()
    )

    board = []
    for m in models:
        fm = json.loads((out_root / m / "metrics.json").read_text())
        test_p = _preds(m, args.split)
        op = fm["conf_threshold"]
        res_op = _eval(seqs["test"], test_p, op, args.iou_threshold)
        s_op = summarize(res_op, op)
        curve = sequence_pr_curve(seqs["test"], test_p, args.iou_threshold, GRID)
        val_curve = sequence_pr_curve(
            seqs["val"], _preds(m, "val"), args.iou_threshold, GRID
        )
        par = {
            k: _point(v)
            for k, v in precision_at_sequence_recall(curve, TARGETS).items()
        }
        par_val = val_calibrated(val_curve, curve)

        with (out_root / m / f"{args.split}_sequences.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dataclasses.asdict(res_op[0])))
            w.writeheader()
            w.writerows(dataclasses.asdict(r) for r in res_op)
        row = {
            "model_name": m,
            "baseline": fm.get("baseline", False),
            "max_gap_min": args.max_gap_min,
            "frame_recall": fm["recall"],
            "op": dataclasses.asdict(s_op),
            "precision_at_seq_recall": par,  # threshold read off this test split
            "precision_at_seq_recall_val_calibrated": par_val,
        }
        (out_root / m / "sequence_metrics.json").write_text(json.dumps(row, indent=2))
        board.append(row)

    board.sort(
        key=lambda r: (
            -((r["precision_at_seq_recall"]["0.95"] or {}).get("box_precision_all", 0))
        )
    )

    def _cell(r, key, k):
        v = r[key][k]
        val = key.endswith("val_calibrated")
        if v is None:
            return f"{'-':>27s}" if val else f"{'-':>21s}"
        cell = (
            f"{v['box_precision_all']:5.3f} {v['fp_per_bg_frame']:5.2f} "
            f"{v['seq_fpr']:4.2f} {v['conf']:4.2f}"
        )
        return cell + (f" {v['seq_recall']:5.3f}" if val else "")

    def _headers(val: bool) -> tuple[str, str]:
        sub = f"{'P_all':>5s} {'FP/bg':>5s} {'sFPR':>4s} {'conf':>4s}"
        w = 21
        if val:
            sub += f" {'testR':>5s}"
            w = 27
        hdr = f"{'Model':36s} {'Base':4s} | op: {'seqR':>5s} {'missed':>6s} | " + (
            " | ".join(f"{('seqR>=' + k):^{w}s}" for k in ("0.95", "0.98", "0.99"))
        )
        return hdr, f"{'':36s} {'':4s} | {'':16s} | " + " | ".join([sub] * 3)

    blocks = []
    for key, title in (
        ("precision_at_seq_recall", "threshold read off this split (optimistic)"),
        (
            "precision_at_seq_recall_val_calibrated",
            "threshold calibrated on val, applied here (deployment-like); "
            "testR = sequence recall actually reached on this split",
        ),
    ):
        hdr, hdr2 = _headers(key.endswith("val_calibrated"))
        lines = [f"[{title}]", hdr, hdr2, "-" * len(hdr2)]
        for r in board:
            o = r["op"]
            missed = o["n_smoke_seqs"] - round(o["seq_recall"] * o["n_smoke_seqs"])
            lines.append(
                f"{r['model_name']:36s} {'yes' if r['baseline'] else '':4s} | "
                f"op: {o['seq_recall']:5.3f} {missed:6d} | "
                + " | ".join(_cell(r, key, k) for k in ("0.95", "0.98", "0.99"))
            )
        blocks.append("\n".join(lines))
    n_s, n_b = board[0]["op"]["n_smoke_seqs"], board[0]["op"]["n_background_seqs"]
    header = (
        f"Sequence-level {args.split} metrics (max gap {args.max_gap_min:g} min): "
        f"{n_s} smoke sequences, {n_b} background sequences.\n"
        "P_all = TP boxes / all boxes sent (smoke AND background frames); "
        "FP/bg = boxes per background frame; sFPR = background sequences with a box.\n"
    )
    table = header + "\n\n".join(blocks)
    rep = args.report_dir
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "sequence_leaderboard.txt").write_text(table + "\n")
    (rep / "sequence_leaderboard.json").write_text(json.dumps(board, indent=2) + "\n")
    print(table)


if __name__ == "__main__":
    main()

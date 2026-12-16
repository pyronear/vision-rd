"""PR curves and confusion matrices for the rfdetr-nano-resolution report.

Uses the detector-leaderboard matching and sequence code (IoU 0.1, 30-min
sequence gap), so run it inside that project:

    uv run --frozen --project ../detector-leaderboard python scripts/make_report_figures.py \
        --test-dir ../detector-leaderboard/data/01_raw/datasets/test_v47 \
        --model "RF-DETR 1024x576=data/07_model_output/rfdetr-nano-r1024x576/test_predictions.json" \
        ... --output-dir report

For each model and each target sequence recall (0.95 / 0.98 / 0.99) the
threshold is the one with the best all-frame box precision among thresholds
reaching that recall **on this test split** (the leaderboard's test-curve
operating point). Writes figures/*.png and metrics.json.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from detector_leaderboard.data import iter_frames  # noqa: E402
from detector_leaderboard.metrics import _match_labels  # noqa: E402
from detector_leaderboard.sequences import (  # noqa: E402
    group_sequences,
    precision_at_sequence_recall,
    sequence_pr_curve,
)
from detector_leaderboard.serialization import load_predictions  # noqa: E402

IOU = 0.1
TARGETS = (0.95, 0.98, 0.99)
GRID = [round(c, 2) for c in np.arange(0.01, 0.96, 0.01)]
# Reference categorical palette (dataviz skill), fixed order, light mode.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"


def per_model(seqs, preds):
    """Everything the curves and matrices need, at the lowest confidence."""
    box = []  # (conf, is_tp) for every box on smoke frames
    bg_box = []  # conf of every box on background frames
    n_gt = 0
    smoke_frame_tp, bg_frame_max = [], []  # per frame: max TP conf / max conf
    smoke_seq_tp, bg_seq_max = [], []  # per sequence
    for s in seqs:
        seq_tp, seq_max = 0.0, 0.0
        for f in s.frames:
            p = preds.get(f.stem, [])
            if f.gt_boxes:
                n_gt += len(f.gt_boxes)
                lab = _match_labels(p, f.gt_boxes, IOU)
                box += lab
                m = max((c for c, ok in lab if ok), default=0.0)
                smoke_frame_tp.append(m)
                seq_tp = max(seq_tp, m)
            else:
                cs = [d.confidence for d in p]
                bg_box += cs
                m = max(cs, default=0.0)
                bg_frame_max.append(m)
                seq_max = max(seq_max, m)
        (smoke_seq_tp if s.has_smoke else bg_seq_max).append(seq_tp if s.has_smoke else seq_max)
    return {
        "box": box, "bg_box": np.array(bg_box), "n_gt": n_gt,
        "smoke_frame_tp": np.array(smoke_frame_tp), "bg_frame_max": np.array(bg_frame_max),
        "smoke_seq_tp": np.array(smoke_seq_tp), "bg_seq_max": np.array(bg_seq_max),
    }


def box_pr(d):
    """Box PR over smoke frames (GT-only precision) and all frames (P_all)."""
    lab = sorted(d["box"], key=lambda x: -x[0])
    conf = np.array([c for c, _ in lab])
    tp = np.cumsum([ok for _, ok in lab])
    fp = np.cumsum([not ok for _, ok in lab])
    bg = np.searchsorted(-np.sort(-d["bg_box"]), -conf, side="right")  # bg boxes >= conf
    rec = tp / d["n_gt"]
    return rec, tp / (tp + fp), tp / (tp + fp + bg)


def confusion(d, c):
    """Sequence-, frame- and box-level counts at threshold ``c``."""
    sd = int((d["smoke_seq_tp"] >= c).sum())
    bf = int((d["bg_seq_max"] >= c).sum())
    fd = int((d["smoke_frame_tp"] >= c).sum())
    ff = int((d["bg_frame_max"] >= c).sum())
    tpb = sum(1 for cc, ok in d["box"] if ok and cc >= c)
    fpb = sum(1 for cc, ok in d["box"] if not ok and cc >= c) + int((d["bg_box"] >= c).sum())
    return {
        "sequence": {"tp": sd, "fn": len(d["smoke_seq_tp"]) - sd, "fp": bf, "tn": len(d["bg_seq_max"]) - bf},
        "frame": {"tp": fd, "fn": len(d["smoke_frame_tp"]) - fd, "fp": ff, "tn": len(d["bg_frame_max"]) - ff},
        "box": {"tp": tpb, "fp": fpb, "fn": d["n_gt"] - tpb},
    }


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=16)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(color=GRIDC, linewidth=0.8)
    ax.tick_params(colors=TEXT2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def target_lines(ax):
    for t in TARGETS:
        ax.axvline(t, color="#999999", linestyle=":", linewidth=1)
        ha = {0.98: "right", 0.99: "left"}.get(t, "center")
        ax.text(t, 1.005, f" {t:.2f} ", color=TEXT2, fontsize=8, ha=ha, va="bottom",
                transform=ax.get_xaxis_transform())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=predictions.json")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    figs = a.output_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    frames = list(iter_frames(a.test_dir))
    seqs = group_sequences(frames)
    models = [m.split("=", 1) for m in a.model]
    data, out = {}, {}
    for name, path in models:
        preds = {f.frame_id: f.detections for f in load_predictions(Path(path))}
        d = per_model(seqs, preds)
        curve = sequence_pr_curve(seqs, preds, IOU, GRID)
        ops = precision_at_sequence_recall(curve, TARGETS)
        data[name] = (d, curve)
        out[name] = {}
        for t, p in ops.items():
            if p is None:
                out[name][t] = None
                continue
            out[name][t] = {"conf": p.conf, "seq_recall": p.seq_recall,
                            "box_precision_all": p.box_precision_all,
                            "fp_per_bg_frame": p.fp_per_bg_frame, **confusion(d, p.conf)}
        print(name, {t: (v["conf"], round(v["box_precision_all"], 3)) for t, v in out[name].items() if v})
    (a.output_dir / "metrics.json").write_text(json.dumps(out, indent=2))

    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white", "axes.facecolor": "white"})

    # 1. Frame-level box PR curves.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for i, (name, (d, _)) in enumerate(data.items()):
        rec, p_gt, p_all = box_pr(d)
        axes[0].plot(rec, p_gt, color=COLORS[i], linewidth=2, label=name)
        axes[1].plot(rec, p_all, color=COLORS[i], linewidth=2, label=name)
    style(axes[0], "Box precision on smoke frames vs box recall", "Box recall (IoU ≥ 0.1)", "Precision")
    style(axes[1], "Box precision over all frames (incl. background)", "Box recall (IoU ≥ 0.1)", "")
    for ax in axes:
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0, 1.0)
        target_lines(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(figs / "pr_frame.png", dpi=150)
    plt.close(fig)

    # 2. Sequence-level curves.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, (name, (d, curve)) in enumerate(data.items()):
        sr = [p.seq_recall for p in curve]
        # Alarm precision = alarmed smoke seqs / all alarmed seqs, per threshold.
        ap_ = [
            (n_det := (d["smoke_seq_tp"] >= p.conf).sum())
            / max(n_det + (d["bg_seq_max"] >= p.conf).sum(), 1)
            for p in curve
        ]
        axes[0].plot(sr, ap_, color=COLORS[i], linewidth=2, label=name, marker="o", markersize=2.5)
        axes[1].plot(sr, [p.box_precision_all for p in curve], color=COLORS[i], linewidth=2,
                     label=name, marker="o", markersize=2.5)
    style(axes[0], "Alarm precision vs sequence recall", "Sequence recall (240 smoke sequences)",
          "Alarmed sequences that are smoke")
    style(axes[1], "Box precision (all frames) vs sequence recall", "Sequence recall",
          "Box precision, all frames")
    for ax in axes:
        ax.set_xlim(0.85, 1.0)
        ax.set_ylim(0, 1.0)
        target_lines(ax)
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(figs / "pr_sequence.png", dpi=150)
    plt.close(fig)

    # 3-4. Confusion matrices: rows = models, columns = target sequence recall.
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#257de0"])
    for level in ("sequence", "frame"):
        fig, axes = plt.subplots(len(data), len(TARGETS), figsize=(9.5, 2.35 * len(data)))
        axes = np.atleast_2d(axes)
        for r, name in enumerate(data):
            for c, t in enumerate(f"{x:.2f}" for x in TARGETS):
                ax = axes[r, c]
                v = out[name][t]
                ax.set_xticks([])
                ax.set_yticks([])
                if v is None:
                    ax.text(0.5, 0.5, "not reachable", ha="center", va="center", color=TEXT2)
                    for s in ax.spines.values():
                        s.set_visible(False)
                    continue
                m = v[level]
                cnt = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])
                rate = cnt / cnt.sum(axis=1, keepdims=True)
                ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
                for (i, j), n in np.ndenumerate(cnt):
                    ax.text(j, i, f"{n}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if rate[i, j] > 0.6 else TEXT)
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(f"seq-recall ≥ {t}", color=TEXT, fontsize=10)
                ax.set_xlabel(f"conf {v['conf']:.2f}", color=TEXT2, fontsize=8, labelpad=2)
                if c == 0:
                    ax.set_ylabel(name, color=TEXT, fontsize=9)
                if r == len(data) - 1:
                    ax.set_xticks([0, 1], ["alarm", "no alarm"] if level == "sequence" else ["detected", "not detected"],
                                  fontsize=8, color=TEXT2)
                if c == len(TARGETS) - 1:
                    ax.yaxis.set_label_position("right")
                    ax.set_yticks([0, 1], ["smoke", "background"], fontsize=8, color=TEXT2)
                    ax.yaxis.tick_right()
        fig.suptitle(
            f"{level.capitalize()}-level confusion (rows: true class; % of row; "
            f"smoke = IoU-matched box ≥ 0.1)" if level == "frame" else
            "Sequence-level confusion (rows: true class; % of row; smoke alarm needs an IoU-matched box)",
            color=TEXT, fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(figs / f"confusion_{level}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()

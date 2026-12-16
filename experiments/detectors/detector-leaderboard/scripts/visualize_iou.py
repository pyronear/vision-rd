# ruff: noqa: E501  (inline HTML/caption strings)
"""Visualize a detector's test predictions per GT box, sorted by IoU ascending.

For every ground-truth smoke box on the test split, records the IoU of the
prediction it was matched to at the model's operating confidence (read from its
``metrics.json``), using the leaderboard's matching rule (greedy,
highest-confidence-first, class-agnostic, IoU >= ``iou_threshold``). A missed GT
box gets IoU 0, so the worst cases (misses, then loose boxes) come first.

Each GT box gets a panel: the full frame (downscaled) and a zoomed crop around
the box. GT is green, matched (TP) predictions blue, unmatched (FP) red. Writes
the panels plus an ``index.html`` gallery and a ``boxes.csv`` table.

    uv run python scripts/visualize_iou.py --model yolo11s-orbital-owl-v7.0.0
"""

import argparse
import csv
import html
import json
from datetime import timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from detector_leaderboard.data import iter_frames
from detector_leaderboard.metrics import iou_xywhn
from detector_leaderboard.sequences import group_sequences
from detector_leaderboard.serialization import load_predictions
from detector_leaderboard.types import Detection

ROOT = Path(__file__).resolve().parent.parent
GREEN, BLUE, RED = (0, 230, 0), (40, 160, 255), (255, 70, 30)
FULL_W = 720  # width of the downscaled full frame
CROP_H = 405  # height of the zoomed crop (matches FULL_W's 16:9 height)


def match_with_ious(
    preds: list[Detection], gts: list[Detection], iou_thr: float
) -> tuple[list[tuple[Detection, int]], list[float]]:
    """Greedy match mirroring ``metrics._greedy_match``.

    Returns ``(pred_info, gt_iou)``: each prediction with the GT index it claimed
    (-1 = FP), and per-GT matched IoU (0.0 if missed).
    """
    matched: dict[int, float] = {}
    pred_info: list[tuple[Detection, int]] = []
    for pred in sorted(preds, key=lambda d: d.confidence, reverse=True):
        best_iou, best_gt = iou_thr, -1
        for gi, gt in enumerate(gts):
            if gi in matched:
                continue
            iou = iou_xywhn(pred, gt)
            if iou >= best_iou:
                best_iou, best_gt = iou, gi
        if best_gt >= 0:
            matched[best_gt] = best_iou
        pred_info.append((pred, best_gt))
    return pred_info, [matched.get(i, 0.0) for i in range(len(gts))]


def _xyxy(d: Detection, w: int, h: int) -> tuple[float, float, float, float]:
    return (
        (d.cx - d.w / 2) * w,
        (d.cy - d.h / 2) * h,
        (d.cx + d.w / 2) * w,
        (d.cy + d.h / 2) * h,
    )


def _dashed_rect(
    draw: ImageDraw.ImageDraw, box, color, width: int, dash: int = 8
) -> None:
    """Rectangle outline drawn as dashes (PIL has no native dashed lines)."""
    x1, y1, x2, y2 = box
    for (ax, ay), (bx, by) in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        length = max(abs(bx - ax), abs(by - ay))
        n = max(1, int(length // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1.0, (i + 1) / n)
            draw.line(
                (
                    ax + (bx - ax) * t0,
                    ay + (by - ay) * t0,
                    ax + (bx - ax) * t1,
                    ay + (by - ay) * t1,
                ),
                fill=color,
                width=width,
            )


def _label(draw, xy, text, color, font) -> None:
    """Text on a dark backing so it stays readable on any background."""
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font)
    draw.rectangle((x0 - 2, y0 - 1, x1 + 2, y1 + 1), fill=(0, 0, 0))
    draw.text(xy, text, fill=color, font=font)


def _draw_boxes(
    img: Image.Image,
    gts: list[Detection],
    gt_idx: int,
    pred_info: list[tuple[Detection, int]],
    gt_iou: list[float],
    origin: tuple[float, float],
    scale: float,
    src_size: tuple[int, int],
    labels: bool,
) -> None:
    """Draw GT (solid green) and preds (dashed blue=TP / red=FP) on a view.

    ``origin``/``scale`` map source-pixel coords into this (cropped, resized) view.
    """
    W, H = src_size
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=14)

    def view(d: Detection):
        x1, y1, x2, y2 = _xyxy(d, W, H)
        ox, oy = origin
        return (
            (x1 - ox) * scale,
            (y1 - oy) * scale,
            (x2 - ox) * scale,
            (y2 - oy) * scale,
        )

    for gi, g in enumerate(gts):
        box = view(g)
        draw.rectangle(box, outline=GREEN, width=4 if gi == gt_idx else 2)
        if labels:
            _label(draw, (box[0], box[3] + 2), "GT", GREEN, font)
    for p, gi in pred_info:
        box = view(p)
        color = BLUE if gi >= 0 else RED
        _dashed_rect(draw, box, color, 3)
        if labels:
            txt = f"pred {p.confidence:.2f}" + (
                f" IoU {gt_iou[gi]:.2f}" if gi >= 0 else " FP"
            )
            _label(draw, (box[0], max(0, box[1] - 18)), txt, color, font)


def render_panel(
    img: Image.Image,
    gts: list[Detection],
    gt_idx: int,
    pred_info: list[tuple[Detection, int]],
    gt_iou: list[float],
    caption: str,
) -> Image.Image:
    """Full frame (all boxes) + zoomed crop around GT ``gt_idx``, side by side."""
    W, H = img.size
    src = img.convert("RGB")

    # Crop: the GT box (and its matched pred, if any) with 2x context, min 160px.
    g = gts[gt_idx]
    boxes = [_xyxy(g, W, H)] + [_xyxy(p, W, H) for p, gi in pred_info if gi == gt_idx]
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(160.0, 2 * (x2 - x1), 2 * (y2 - y1) * 16 / 9)
    cw, ch = side, side * 9 / 16
    left = min(max(0.0, cx - cw / 2), max(0.0, W - cw))
    top = min(max(0.0, cy - ch / 2), max(0.0, H - ch))
    crop = src.crop((int(left), int(top), int(left + cw), int(top + ch)))
    cscale = CROP_H / max(crop.height, 1)
    crop = crop.resize((int(crop.width * cscale), CROP_H))
    _draw_boxes(
        crop,
        gts,
        gt_idx,
        pred_info,
        gt_iou,
        (int(left), int(top)),
        cscale,
        (W, H),
        labels=True,
    )

    fscale = FULL_W / W
    full = src.resize((FULL_W, int(H * fscale)))
    _draw_boxes(
        full, gts, gt_idx, pred_info, gt_iou, (0, 0), fscale, (W, H), labels=False
    )

    bar = 28
    out = Image.new(
        "RGB",
        (full.width + crop.width + 8, max(full.height, crop.height) + bar),
        (20, 20, 20),
    )
    out.paste(full, (0, bar))
    out.paste(crop, (full.width + 8, bar))
    ImageDraw.Draw(out).text(
        (6, 5), caption, fill=(240, 240, 240), font=ImageFont.load_default(size=16)
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--iou-threshold", type=float, default=0.1)
    parser.add_argument(
        "--limit", type=int, default=None, help="render only the N worst boxes"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "data/07_model_output",
        help="where <model>/metrics.json (operating conf) lives",
    )
    parser.add_argument("--max-gap-min", type=float, default=30.0)
    args = parser.parse_args()

    conf = json.loads((args.results_dir / args.model / "metrics.json").read_text())[
        "conf_threshold"
    ]
    preds_path = (
        ROOT / "data/02_intermediate" / args.model / f"{args.split}_predictions.json"
    )
    preds_by_frame = {fr.frame_id: fr.detections for fr in load_predictions(preds_path)}
    out_dir = (
        args.output_dir
        or ROOT / "data/09_visualizations" / f"{args.model}_iou_{args.split}"
    )
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)

    frames = list(iter_frames(ROOT / "data/01_raw/datasets" / args.split))
    seq_of: dict[str, tuple[str, int, int]] = {}  # stem -> (seq_id, k, n_gt_frames)
    for q in group_sequences(frames, timedelta(minutes=args.max_gap_min)):
        gt_frames = [f for f in q.frames if f.gt_boxes]
        for k, f in enumerate(gt_frames, 1):
            seq_of[f.stem] = (q.seq_id, k, len(gt_frames))

    rows = []
    for frame in frames:
        if not frame.gt_boxes:
            continue
        preds = [d for d in preds_by_frame.get(frame.stem, []) if d.confidence >= conf]
        pred_info, gt_iou = match_with_ious(preds, frame.gt_boxes, args.iou_threshold)
        for gi, iou in enumerate(gt_iou):
            raw_max = max(
                (iou_xywhn(p, frame.gt_boxes[gi]) for p in preds), default=0.0
            )
            g = frame.gt_boxes[gi]
            rows.append(
                {
                    "frame": frame,
                    "gt_idx": gi,
                    "iou": iou,
                    "max_overlap": raw_max,
                    "pred_info": pred_info,
                    "gt_iou": gt_iou,
                    "n_fp": sum(1 for _, m in pred_info if m < 0),
                    "gt_area_px": g.w * g.h,
                }
            )
    # A sequence is caught if any of its GT boxes is matched on any frame.
    caught = {seq_of[r["frame"].stem][0] for r in rows if r["iou"] > 0}
    # Worst first: lowest matched IoU; ties (misses) broken by lowest raw overlap.
    rows.sort(key=lambda r: (r["iou"], r["max_overlap"]))
    if args.limit:
        rows = rows[: args.limit]

    items = []
    with (out_dir / "boxes.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "rank",
                "frame",
                "gt_idx",
                "iou",
                "status",
                "max_overlap_any_pred",
                "n_fp_in_frame",
                "gt_w",
                "gt_h",
                "sequence",
                "seq_frame",
                "seq_caught",
            ]
        )
        for rank, r in enumerate(rows, 1):
            f, gi = r["frame"], r["gt_idx"]
            g = f.gt_boxes[gi]
            status = "MISS" if r["iou"] == 0 else "TP"
            seq_id, k, n = seq_of[f.stem]
            seq_ok = seq_id in caught
            img = Image.open(f.image_path)
            W, H = img.size
            seq_txt = (
                "seq caught" if seq_ok else "SEQ MISSED ENTIRELY"
            ) + f" (frame {k}/{n})"
            cap = (
                f"#{rank}  {status}  IoU={r['iou']:.3f}  GT {g.w * W:.0f}x{g.h * H:.0f}px  "
                f"FP in frame: {r['n_fp']}  {seq_txt}  {f.stem}"
            )
            name = f"{rank:05d}_{f.stem}_{gi}.jpg"
            render_panel(img, f.gt_boxes, gi, r["pred_info"], r["gt_iou"], cap).save(
                out_dir / "panels" / name, quality=85
            )
            wr.writerow(
                [
                    rank,
                    f.stem,
                    gi,
                    f"{r['iou']:.4f}",
                    status,
                    f"{r['max_overlap']:.4f}",
                    r["n_fp"],
                    round(g.w * W),
                    round(g.h * H),
                    seq_id,
                    f"{k}/{n}",
                    seq_ok,
                ]
            )
            items.append((rank, status, r["iou"], name, f.stem, seq_ok, f"{k}/{n}"))

    n_miss = sum(1 for it in items if it[1] == "MISS")
    n_seq_missed_boxes = sum(1 for it in items if not it[5])
    n_seqs = len({v[0] for v in seq_of.values()})
    n_seqs_missed = n_seqs - len(caught)
    cards = "\n".join(
        f'<figure data-s="{s}" data-q="{int(ok)}"><img loading="lazy" src="panels/{n}"><figcaption>#{k} · {s} · IoU {i:.3f} · '
        f"{'seq caught' if ok else '<b style=color:#f66>sequence missed entirely</b>'} (frame {fk}) · {html.escape(stem)}</figcaption></figure>"
        for k, s, i, n, stem, ok, fk in items
    )
    (out_dir / "index.html").write_text(f"""<!doctype html><meta charset="utf-8">
<title>{html.escape(args.model)} — IoU ascending</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:16px}}figure{{margin:0 0 18px}}
img{{max-width:100%}}figcaption{{opacity:.7}}label{{margin-right:12px}}</style>
<h2>{html.escape(args.model)} · {args.split} · conf ≥ {conf} · IoU-match ≥ {args.iou_threshold}</h2>
<p>{len(items)} GT boxes, sorted by matched IoU ascending ({n_miss} misses first).
<span style="color:#0e0">━ GT (solid green)</span> · <span style="color:#28a0ff">┅ matched prediction (dashed blue, conf + IoU)</span> ·
<span style="color:#ff4620">┅ unmatched prediction / FP (dashed red)</span>. Left: full frame, right: zoom on the GT box.</p>
<p>Sequences (same camera view, frames ≤ {args.max_gap_min:g} min apart): <b>{n_seqs_missed} of {n_seqs}</b> smoke
sequences are missed on every frame ({n_seq_missed_boxes} boxes). A miss tagged "seq caught" is recovered on another frame of the same sequence.</p>
<label><input type=checkbox id=hm> hide misses</label>
<label><input type=checkbox id=sm> only sequences missed entirely</label>
<script>
const upd=()=>document.querySelectorAll('figure').forEach(f=>f.hidden=(hm.checked&&f.dataset.s==='MISS')||(sm.checked&&f.dataset.q==='1'));
hm.onchange=upd; sm.onchange=upd;
</script>
{cards}
""")
    print(f"{len(items)} GT boxes ({n_miss} misses) -> {out_dir}/index.html")


if __name__ == "__main__":
    main()

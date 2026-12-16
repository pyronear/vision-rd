"""Check train/val vs test leakage at the sequence level.

Groups every split into sequences (see ``detector_leaderboard.sequences``) and,
for each test sequence, reports:

* **same event**: a train (or val) sequence from the same source/camera/azimuth
  whose time window overlaps, or lies within ``--max-gap-min`` of, the test one
  (i.e. they would have been one sequence had the splits been merged);
* **same camera-day**: a train sequence from the same camera key on the same day;
* **duplicate images**: byte-identical image files across splits (md5).

Writes ``data/08_reporting/split_overlap.json`` and prints a summary.

    uv run python scripts/check_split_overlap.py
"""

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from detector_leaderboard.data import iter_frames
from detector_leaderboard.sequences import group_sequences

ROOT = Path(__file__).resolve().parent.parent


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-gap-min", type=float, default=30.0)
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/08_reporting/split_overlap.json"
    )
    args = parser.parse_args()
    gap = timedelta(minutes=args.max_gap_min)

    seqs = {
        s: group_sequences(iter_frames(ROOT / "data/01_raw/datasets" / d), gap)
        for s, d in (("train", "train"), ("val", "val"), ("test", args.test_split))
    }
    by_key = {s: defaultdict(list, {}) for s in ("train", "val")}
    for s in ("train", "val"):
        for q in seqs[s]:
            by_key[s][q.camera_key].append(q)

    report = {"max_gap_min": args.max_gap_min, "test_sequences": []}
    for q in seqs["test"]:
        entry = {
            "seq_id": q.seq_id,
            "has_smoke": q.has_smoke,
            "n_frames": len(q.frames),
        }
        for s in ("train", "val"):
            cands = by_key[s].get(q.camera_key, [])
            entry[f"same_event_{s}"] = [
                c.seq_id
                for c in cands
                if c.start - gap <= q.end and q.start - gap <= c.end
            ]
            entry[f"same_day_{s}"] = [
                c.seq_id for c in cands if c.start.date() == q.start.date()
            ]
            entry[f"camera_in_{s}"] = bool(cands)
        report["test_sequences"].append(entry)

    # Byte-identical images across splits.
    hashes: dict[str, dict[str, list[str]]] = {}
    for s in ("train", "val", "test"):
        h = defaultdict(list)
        for q in seqs[s]:
            for f in q.frames:
                h[_md5(f.image_path)].append(f.stem)
        hashes[s] = h
    dups = {
        f"test-{s}": sorted(
            (hashes["test"][k][0], hashes[s][k][0])
            for k in hashes["test"].keys() & hashes[s].keys()
        )
        for s in ("train", "val")
    }
    dups["val-train"] = sorted(
        (hashes["val"][k][0], hashes["train"][k][0])
        for k in hashes["val"].keys() & hashes["train"].keys()
    )
    report["duplicate_images"] = dups

    # Summary.
    ts = report["test_sequences"]
    lines = [f"test sequences: {len(ts)} (max gap {args.max_gap_min:g} min)"]
    for kind in ("smoke", "background"):
        sub = [e for e in ts if e["has_smoke"] == (kind == "smoke")]
        for s in ("train", "val"):
            ev = sum(1 for e in sub if e[f"same_event_{s}"])
            day = sum(1 for e in sub if e[f"same_day_{s}"])
            cam = sum(1 for e in sub if e[f"camera_in_{s}"])
            lines.append(
                f"  {kind:10s} ({len(sub):3d}) vs {s:5s}: same event {ev:3d} | "
                f"same camera-day {day:3d} | camera seen {cam:3d}"
            )
    for k, v in dups.items():
        lines.append(f"  duplicate images {k}: {len(v)}")
    summary = "\n".join(lines)
    report["summary"] = summary
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()

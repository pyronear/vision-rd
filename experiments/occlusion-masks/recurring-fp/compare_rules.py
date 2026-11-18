"""Compare masking rules on the recurring false positives of a dataset.

    uv run compare_rules.py                    # laluque, hand-set zones of ZONES
    uv run compare_rules.py --dataset sis-67 --masks-as-zones
    uv run compare_rules.py --fires export.json

A rule says whether a detection box belongs to a known emitter, given a zone and
a tolerance. The table counts, per label, the sequences that lose at least half
of their boxes: `fire` must stay low, the other columns should go up.

`--masks-as-zones` uses the current API masks of every pose as zones, to measure
a change of rule alone. `--fires` takes an annotation export (`annotations
.items[].annotation.sequences_bbox[]` with `smoke_type == "wildfire"`), for
datasets without fire labels: each hand-set zone is slid along the image width
and the rule is applied to those fires.
"""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from download_sequences import DATA, real_boxes

# Source zones (xmin, ymin, xmax, ymax), set by hand around the narrow boxes of
# each emitter: the place where its smoke leaves the horizon.
ZONES = {
    225: [  # laluque-02, azimuth 63
        [0.488, 0.395, 0.508, 0.420],  # plant on the horizon
        [0.068, 0.400, 0.096, 0.430],  # second emitter, far left
    ],
}
BAND = 0.25  # share of the box height counted as its base
# A masked box is at most this many times the height of its zone. A tall column
# rising from a known emitter is not its usual plume: it may be a real fire.
HEIGHT_CAP = 2.0
# (x, y) tolerance around a zone. A plume drifts along the horizon, so the box
# often frames its continuation and not its start: x needs room, y does not.
TOLERANCES = ((0.0, 0.0), (0.02, 0.005), (0.06, 0.005))
LABELS = {"wildfire_smoke": "fire", "other_smoke": "smoke", "other": "other"}
GROUPS = ("fire", "smoke", "other", "none")


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def grow(box, tol):
    tx, ty = tol
    return [box[0] - tx, box[1] - ty, box[2] + tx, box[3] + ty]


def iou_rule(box, zone, tol):
    """Today's rule in pyro-engine. It has no tolerance."""
    inter = overlap(box, zone)
    return inter / (area(box) + area(zone) - inter) > 0.1


def ioa_rule(box, zone, tol):
    """More than half of the box lies in the zone."""
    return overlap(box, grow(zone, tol)) / area(box) > 0.5


def bottom_centre_rule(box, zone, tol):
    """The middle of the bottom edge lies in the zone."""
    z = grow(zone, tol)
    return z[0] <= (box[0] + box[2]) / 2 <= z[2] and z[1] <= box[3] <= z[3]


def base_band_rule(box, zone, tol):
    """The zone touches the bottom band of the box, over its whole width."""
    base = [box[0], box[3] - BAND * (box[3] - box[1]), box[2], box[3]]
    return overlap(base, grow(zone, tol)) > 0


def capped_base_band_rule(box, zone, tol):
    """Base band, unless the box is much taller than the zone."""
    small = box[3] - box[1] <= HEIGHT_CAP * (zone[3] - zone[1])
    return small and base_band_rule(box, zone, tol)


RULES = {
    "IoU > 0.1": iou_rule,
    "inter / box > 0.5": ioa_rule,
    "bottom-centre": bottom_centre_rule,
    "base band": base_band_rule,
    "base band, capped": capped_base_band_rule,
}


def caught(boxes, zones, rule, tol):
    """One flag per box: does any zone catch it?"""
    return [any(rule(box, zone, tol) for zone in zones) for box in boxes]


def half_removed(boxes, zones, rule, tol):
    flags = caught(boxes, zones, rule, tol)
    return sum(flags) >= len(flags) / 2


def fires_touched(fires, zones, rule, tol):
    """Mean share of real fires touched when each zone is slid along x."""
    shares = []
    for zone in zones:
        for step in range(1, 20):
            dx = step * 0.05 - (zone[0] + zone[2]) / 2
            moved = [[zone[0] + dx, zone[1], zone[2] + dx, zone[3]]]
            hit = sum(any(caught(f, moved, rule, tol)) for f in fires)
            shares.append(hit / len(fires))
    return mean(shares)


def load_fires(path):
    export = json.loads(Path(path).read_text())
    tubes = [
        [b["xyxyn"] for b in tube["bboxes"] if area(b["xyxyn"]) > 0]
        for item in export["annotations"]["items"]
        for tube in item["annotation"]["sequences_bbox"]
        if tube["smoke_type"] == "wildfire"
    ]
    return [tube for tube in tubes if tube]


def compare(tubes, fires=(), fire_zones=()):
    """`tubes` is a list of (group, boxes, zones), one per sequence."""
    totals = Counter(group for group, _, _ in tubes)
    n_boxes = sum(len(boxes) for _, boxes, _ in tubes)
    head = "".join(f"{g:>7}" for g in GROUPS) + ("   slid" if fires else "")
    total = "".join(f"{totals[g]:>7}" for g in GROUPS)
    for tol in TOLERANCES:
        print(f"\ntolerance x={tol[0]} y={tol[1]}")
        print(f"  {'rule':<20}{'boxes':>7}{head}\n  {'sequences':<20}{'':>7}{total}")
        for name, rule in RULES.items():
            flags = [(g, caught(boxes, zones, rule, tol)) for g, boxes, zones in tubes]
            removed = Counter(g for g, f in flags if sum(f) >= len(f) / 2)
            boxes = sum(sum(f) for _, f in flags) / n_boxes
            row = "".join(f"{removed[g]:>7}" for g in GROUPS)
            slid = (
                f"{fires_touched(fires, fire_zones, rule, tol):>7.1%}" if fires else ""
            )
            print(f"  {name:<20}{boxes:>7.1%}{row}{slid}")


def main():
    parser = argparse.ArgumentParser(description="Compare masking rules")
    parser.add_argument("--dataset", default="laluque", help="folder under data/")
    parser.add_argument("--masks-as-zones", action="store_true")
    parser.add_argument("--fires", help="annotation export with real wildfires")
    args = parser.parse_args()

    data = json.loads((DATA / args.dataset / "sequences.json").read_text())
    if args.masks_as_zones:
        zones = {
            int(pose): [list(ast.literal_eval(m["mask"])) for m in masks]
            for pose, masks in data["masks"].items()
            if masks
        }
    else:
        zones = ZONES

    tubes = []
    for seq in data["sequences"]:
        boxes = [b for d in seq.get("detections", []) for b in real_boxes(d)]
        if boxes and seq["pose_id"] in zones:
            group = LABELS.get(seq["is_wildfire"], "none")
            tubes.append((group, boxes, zones[seq["pose_id"]]))
    poses = {s["pose_id"] for s in data["sequences"]} & set(zones)
    kind = "current masks" if args.masks_as_zones else "hand-set zones"
    print(f"{args.dataset}, {kind}: {len(tubes)} sequences on {len(poses)} poses")

    fires = load_fires(args.fires) if args.fires and not args.masks_as_zones else []
    compare(tubes, fires, [zone for pose in poses for zone in zones[pose]])


if __name__ == "__main__":
    main()

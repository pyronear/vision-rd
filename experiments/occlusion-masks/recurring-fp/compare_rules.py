"""Compare masking rules on the recurring false positives of a pose.

    uv run compare_rules.py                      # reads data/sequences.json
    uv run compare_rules.py --fires export.json  # also counts real fires touched

A rule says whether a detection box belongs to a known emitter, given a zone and
a tolerance. `--fires` takes an annotation export (`annotations.items[].annotation
.sequences_bbox[]` with `smoke_type == "wildfire"`): each zone is slid along the
image width and the rule is applied to those real fires, as a rough measure of
how much of the image the rule blinds.
"""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from download_sequences import CELL, DATA, real_boxes, seq_box

# Source zones (xmin, ymin, xmax, ymax), set by hand around the narrow boxes of
# each emitter: the place where its smoke leaves the horizon.
ZONES = {
    225: [  # laluque-02, azimuth 63
        [0.488, 0.395, 0.508, 0.420],  # plant on the horizon
        [0.068, 0.400, 0.096, 0.430],  # second emitter, far left
    ],
}
BAND = 0.25  # share of the box height counted as its base
# (x, y) tolerance around a zone. A plume drifts along the horizon, so the box
# often frames its continuation and not its start: x needs room, y does not.
TOLERANCES = ((0.0, 0.0), (0.02, 0.02), (0.02, 0.005), (0.04, 0.005), (0.06, 0.005))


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


RULES = {
    "IoU > 0.1": iou_rule,
    "inter / box > 0.5": ioa_rule,
    "bottom-centre": bottom_centre_rule,
    "base band": base_band_rule,
}


def caught(boxes, zones, rule, tol, sticky=False):
    """One flag per box, in time order. With `sticky`, once a box is caught the
    rest of the sequence is caught too: the plume can drift off its source."""
    flags = [any(rule(box, zone, tol) for zone in zones) for box in boxes]
    if sticky and True in flags:
        first = flags.index(True)
        flags[first:] = [True] * (len(flags) - first)
    return flags


def fires_touched(fires, zones, rule, tol, sticky):
    """Mean share of real fires touched when each zone is slid along x."""
    shares = []
    for zone in zones:
        for step in range(1, 20):
            dx = step * 0.05 - (zone[0] + zone[2]) / 2
            moved = [[zone[0] + dx, zone[1], zone[2] + dx, zone[3]]]
            hit = sum(any(caught(f, moved, rule, tol, sticky)) for f in fires)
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


def compare(sequences, zones, current_masks, fires):
    tubes = [[b for d in s["detections"] for b in real_boxes(d)] for s in sequences]
    tubes = [t for t in tubes if t]
    n_boxes = sum(map(len, tubes))
    print(f"{len(tubes)} sequences, {n_boxes} boxes, {len(zones)} zones")

    def line(name, zone_set, rule, tol, sticky=False):
        flags = [caught(t, zone_set, rule, tol, sticky) for t in tubes]
        boxes = sum(map(sum, flags)) / n_boxes
        full = sum(all(f) for f in flags)
        half = sum(sum(f) >= len(f) / 2 for f in flags)
        fire = (
            f"{fires_touched(fires, zone_set, rule, tol, sticky):>7.1%}"
            if fires
            else ""
        )
        print(f"  {name:<24}{boxes:>7.1%}{full:>7}{half:>7}{fire}")

    header = f"  {'rule':<24}{'boxes':>7}{'all':>7}{'half':>7}"
    for tol in TOLERANCES:
        print(
            f"\ntolerance x={tol[0]} y={tol[1]}\n{header}{'  fires' if fires else ''}"
        )
        if tol == TOLERANCES[0] and current_masks:
            line("current masks, IoU", current_masks, iou_rule, tol)
        for name, rule in RULES.items():
            line(name, zones, rule, tol)
        line("base band, sticky", zones, base_band_rule, tol, sticky=True)


def remaining(sequences, zones, tol):
    """Places still alerting once the base band rule is applied."""
    places = Counter()
    for seq in sequences:
        tube = [b for d in seq["detections"] for b in real_boxes(d)]
        if not tube:
            continue
        flags = caught(tube, zones, base_band_rule, tol)
        if sum(flags) < len(flags) / 2:
            box = seq_box(seq)
            x = round((box[0] + box[2]) / 2 / CELL) * CELL
            places[f"x={x:.3f} y={round(box[3] / CELL) * CELL:.3f}"] += 1
    print(f"\n{sum(places.values())} sequences left at tolerance {tol}, top places:")
    for place, count in places.most_common(8):
        print(f"  {place}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Compare masking rules")
    parser.add_argument("--fires", help="annotation export with real wildfires")
    args = parser.parse_args()

    data = json.loads((DATA / "sequences.json").read_text())
    fires = load_fires(args.fires) if args.fires else []
    if fires:
        print(f"{len(fires)} real fires from {args.fires}")
    for pose_id, zones in ZONES.items():
        sequences = [s for s in data["sequences"] if s["pose_id"] == pose_id]
        masks = [list(ast.literal_eval(m["mask"])) for m in data["masks"][str(pose_id)]]
        print(f"\n=== pose {pose_id} ({sequences[0]['camera_name']})")
        compare(sequences, zones, masks, fires)
        remaining(sequences, zones, tol=TOLERANCES[-1])


if __name__ == "__main__":
    main()

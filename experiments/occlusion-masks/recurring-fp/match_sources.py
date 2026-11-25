"""Does the origin of a sequence fall on the reference point of its emitter?

    uv run --with ultralytics match_sources.py --pyro-dataset PATH
    uv run --with ultralytics match_sources.py --frames data/laluque/images/pose_225

The method kept for #131: one reference point per emitter, checked by a person.
A sequence is matched when its origin (see `compare_rules.origin`) lies within
TOL of that point, once the shift of the camera since the reference image is
removed. A second point is added to an emitter only when one is not enough.

Frames and types (industrial smoke, wildfire) come from the annotated sequences
of a pyro-dataset checkout. Their pose comes from the API downloads of
`download_sequences.py`, joined on the alert id.

The shift is a translation, measured by phase correlation on the land and
skyline band of the frames. Nothing says what the true shift is, so the script
checks that the measure agrees with itself: the shift of a frame seen from three
reference frames (first, middle, last of the pose) must be the same whichever
way round. `--frames` runs that check alone on a folder of frames of one pose.

No reference point has been placed by hand yet. The middle of each group of
industrial origins of a pose stands in for it, which favours the rule: read the
counts as what a well placed point can reach.
"""

import argparse
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from compare_rules import FIRST, origin
from download_sequences import DATA, real_boxes

# (x, y) around a reference point. Kept tight: a wider x matches real fires.
TOL = (0.02, 0.005)
LINK = 0.03  # origins closer than this in x belong to the same emitter
BAND = (0.34, 0.80)  # rows used to measure the shift: land and skyline, no sky


def edges(path):
    """Gradient strength of the land band of a frame, and the frame size. Light
    changes from one day to the next, the skyline does not."""
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    height, width = grey.shape
    band = grey[int(BAND[0] * height) : int(BAND[1] * height)]
    band = cv2.GaussianBlur(band, (0, 0), 1.5)
    strength = cv2.magnitude(
        cv2.Sobel(band, cv2.CV_32F, 1, 0), cv2.Sobel(band, cv2.CV_32F, 0, 1)
    )
    return strength, (width, height)


def shift(reference, image):
    """(dx, dy) in pixels by which `image` is moved with respect to `reference`."""
    window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
    moved, _ = cv2.phaseCorrelate(reference, image, window)
    return moved


def closure(strengths):
    """How far three references disagree on the shift of each frame: one (x, y)
    gap in pixels for every frame seen from two of the first, middle and last."""
    refs = (0, len(strengths) // 2, len(strengths) - 1)
    seen = {r: [shift(strengths[r], s) for s in strengths] for r in refs}
    return [
        tuple(abs(seen[a][k][i] - seen[b][k][i] - seen[a][b][i]) for i in (0, 1))
        for a, b in combinations(refs, 2)
        for k in set(range(len(strengths))) - {a, b}
    ]


def near(point, reference, tol):
    """Within the tolerance of a reference point. Coordinates come rounded to
    three decimals, so a point right on the limit is common: it counts as in,
    whatever the float rounding says."""
    return all(abs(point[i] - reference[i]) <= tol[i] + 1e-9 for i in (0, 1))


def emitters(origins):
    """Groups of origins that follow each other within LINK in x, each with its
    reference point: the middle of its extent, at its median height."""
    groups = []
    for point in sorted(origins):
        if groups and point[0] - groups[-1][-1][0] <= LINK:
            groups[-1].append(point)
        else:
            groups.append([point])
    return [(((g[0][0] + g[-1][0]) / 2, median(y for _, y in g)), g) for g in groups]


def closest_frame(images, moment):
    """The frame of a pyro-dataset sequence taken nearest to a detection."""
    wanted = datetime.fromisoformat(moment)

    def gap(path):  # names end with the time of the frame
        taken = datetime.strptime(path.stem[-19:], "%Y-%m-%dT%H-%M-%S")
        return abs((taken - wanted).total_seconds())

    return min(images.glob("*.jpg"), key=gap)


def typed_sequences(root, dataset):
    """Sequences of an API download that pyro-dataset also holds, as dicts with
    their pose, label, types, origin and first frame."""
    held = {}
    for meta in root.glob("raw/*/data/*/meta.json"):
        content = json.loads(meta.read_text())
        types = {
            kind
            for lane in content["lanes"]
            for kind in lane["smoke_types"] or lane["false_positive_types"]
        }
        held[content["platform_alert_id"]] = (types, meta.parent / "images")

    sequences = json.loads((DATA / dataset / "sequences.json").read_text())
    found = []
    for seq in sequences["sequences"]:
        frames = [d for d in seq.get("detections", []) if real_boxes(d)]
        if seq["id"] not in held or not frames:
            continue
        types, images = held[seq["id"]]
        boxes = [box for d in frames[:FIRST] for box in real_boxes(d)]
        found.append(
            {
                "pose": seq["pose_id"],
                "started_at": seq["started_at"],
                "fire": seq["is_wildfire"] == "wildfire_smoke",
                "industrial": types == {"industrial"},
                "origin": origin(boxes),
                "frame": closest_frame(images, frames[0]["recorded_at"]),
            }
        )
    return found


def compensate(sequences):
    """Add to each sequence its camera shift, in pixels, since the first
    sequence of its pose, and its origin with that shift removed."""
    first = {}
    for seq in sorted(sequences, key=lambda s: s["started_at"]):
        strength, (width, height) = edges(seq["frame"])
        seq["reference"] = seq["pose"] not in first
        dx, dy = shift(first.setdefault(seq["pose"], strength), strength)
        x, y = seq["origin"]
        seq["shift"] = (dx, dy)
        seq["steady"] = (x - dx / width, y - dy / height)


def report(dataset, sequences):
    # A sequence labelled fire by an operator and industrial by an annotator
    # tells nothing either way: it is left out of both sides.
    plants = [s for s in sequences if s["industrial"] and not s["fire"]]
    fires = [s for s in sequences if s["fire"] and not s["industrial"]]
    points, grouped = {}, []
    for pose in {s["pose"] for s in plants}:
        here = [s for s in plants if s["pose"] == pose]
        found = emitters([s["steady"] for s in here])
        points[pose] = [point for point, _ in found]
        repeated = {o for _, group in found if len(group) > 1 for o in group}
        grouped += [s for s in here if s["steady"] in repeated]
    exposed = [s for s in fires if s["pose"] in points]

    moves = [s["shift"] for s in plants if not s["reference"]]
    print(
        f"\n{dataset}: {len(plants)} industrial sequences on {len(points)} poses, "
        f"{sum(map(len, points.values()))} reference points"
    )
    for axis, name in enumerate("xy"):
        sizes = sorted(abs(m[axis]) for m in moves)
        middle, largest = median(sizes), sizes[-1]
        print(f"  camera shift in {name}: median {middle:.1f} px, max {largest:.1f}")
    print("  tolerance       matched as recorded   shift removed   fires matched")
    for tol in (TOL, (0.025, TOL[1]), (0.03, TOL[1])):
        counts = [
            sum(any(near(s[key], p, tol) for p in points[s["pose"]]) for s in group)
            for key, group in (
                ("origin", grouped),
                ("steady", grouped),
                ("steady", exposed),
            )
        ]
        print(
            f"  {tol[0]:<5} {tol[1]:<8}  {counts[0]:>3} of {len(grouped):<14}"
            f"{counts[1]:>3} of {len(grouped):<10}{counts[2]:>3} of {len(exposed)}"
        )


def stability(name, poses):
    """Print how well the shift agrees with itself over the frames of each pose
    (lists of frame paths in time order)."""
    gaps = [g for paths in poses for g in closure([edges(p)[0] for p in paths])]
    frames = sum(map(len, poses))
    print(f"\n{name}: shift checked on {frames} frames of {len(poses)} poses")
    for axis, label in enumerate("xy"):
        sizes = sorted(g[axis] for g in gaps)
        off = sum(v > 2 for v in sizes) / len(sizes)
        print(
            f"  disagreement in {label}: median {median(sizes):.2f} px, "
            f"90% under {sizes[int(0.9 * len(sizes))]:.2f}, over 2 px: {off:.0%}"
        )


def main():
    parser = argparse.ArgumentParser(description="Match origins to source points")
    parser.add_argument("--pyro-dataset", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["laluque", "sis-67"])
    parser.add_argument("--frames", type=Path, help="frames of one pose, by name")
    args = parser.parse_args()
    if args.frames:
        return stability(args.frames.name, [sorted(args.frames.glob("*.jpg"))])
    if not args.pyro_dataset:
        parser.error("give --pyro-dataset or --frames")
    for dataset in args.datasets:
        sequences = typed_sequences(args.pyro_dataset, dataset)
        kept = [s for s in sequences if s["industrial"] or s["fire"]]
        compensate(kept)
        report(dataset, kept)
        poses = {}
        for seq in sorted(sequences, key=lambda s: s["started_at"]):
            poses.setdefault(seq["pose"], []).append(seq["frame"])
        stability(dataset, [frames for frames in poses.values() if len(frames) >= 8])


if __name__ == "__main__":
    main()

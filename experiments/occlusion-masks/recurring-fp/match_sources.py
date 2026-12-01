"""Does the origin of a sequence fall on the reference point of its emitter?

    uv run --with ultralytics match_sources.py --pyro-dataset PATH
    uv run --with ultralytics match_sources.py --frames data/laluque/images/pose_225

The method kept for #131: one reference point per emitter, checked by a person.
A sequence is matched when its origin (see `compare_rules.origin`) lies within
TOL of that point, once the vertical shift of the camera since the reference
image is removed. More points are added when one is not enough.

Only the vertical shift is removed: the camera moves by a few pixels both ways,
which is little against the x tolerance and more than the y tolerance. It is
measured on each of the first images of the sequence, by phase correlation on
the land and skyline band. Their median is kept, and trusted when most of them
lie within AGREE of it: one image that registers elsewhere does not matter.
A sequence whose shift is not trusted is not matched: the alert goes through.

Nothing says what the true shift is, so the script checks that the measure
agrees with itself: the shift of a sequence seen from three reference frames
(first, middle, last of the pose) must be the same whichever way round.
`--frames` runs that check on a folder with one frame per sequence.

Frames and types (industrial smoke, wildfire) come from the annotated sequences
of a pyro-dataset checkout. Their pose comes from the API downloads of
`download_sequences.py`, joined on the alert id.

No reference point has been placed by hand yet. The middle of each group of
industrial origins of a pose stands in for it, which favours the rule: read the
counts as what a well placed point can reach.
"""

import argparse
import json
from datetime import datetime
from functools import cache
from itertools import combinations
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from compare_rules import FIRST, main_track, origin
from download_sequences import DATA, real_boxes

# (x, y) around a reference point. Kept tight: a wider x matches real fires.
TOL = (0.02, 0.005)
LINK = 0.03  # origins closer than this in x belong to the same emitter
BAND = (0.34, 0.80)  # rows used to measure the shift: land and skyline, no sky
AGREE = 1.0  # pixels: most first images of a sequence must be this close


@cache
def edges(path):
    """Gradient strength of the land band of a frame. Light changes from one
    day to the next, the skyline does not."""
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    height = grey.shape[0]
    band = grey[int(BAND[0] * height) : int(BAND[1] * height)]
    band = cv2.GaussianBlur(band, (0, 0), 1.5)
    return cv2.magnitude(
        cv2.Sobel(band, cv2.CV_32F, 1, 0), cv2.Sobel(band, cv2.CV_32F, 0, 1)
    )


def shift(reference, image):
    """(dx, dy) in pixels by which `image` is moved with respect to `reference`."""
    window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
    moved, _ = cv2.phaseCorrelate(reference, image, window)
    return moved


def vertical(reference, images):
    """Vertical shift in pixels of a sequence against a reference frame: the
    median over its images, trusted when most of them lie within AGREE of it."""
    moves = [shift(reference, image)[1] for image in images]
    middle = median(moves)
    close = sum(abs(move - middle) <= AGREE for move in moves)
    return middle, close > len(moves) / 2


def closure(sequences):
    """How far three references disagree on the vertical shift of each sequence
    (lists of images, in time order): for every sequence seen from two of the
    first, middle and last, the gap in pixels and whether the shift was trusted."""
    refs = (0, len(sequences) // 2, len(sequences) - 1)
    seen = {r: [vertical(sequences[r][0], s) for s in sequences] for r in refs}
    return [
        (abs(seen[a][k][0] - seen[b][k][0] - seen[a][b][0]), seen[a][k][1])
        for a, b in combinations(refs, 2)
        for k in set(range(len(sequences))) - {a, b}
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
    their pose, label, types, origin and first frames."""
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
        first = [d for d in seq.get("detections", []) if real_boxes(d)][:FIRST]
        if seq["id"] not in held or not first:
            continue
        types, images = held[seq["id"]]
        frames = [closest_frame(images, d["recorded_at"]) for d in first]
        found.append(
            {
                "pose": seq["pose_id"],
                "started_at": seq["started_at"],
                "fire": seq["is_wildfire"] == "wildfire_smoke",
                "industrial": types == {"industrial"},
                "origin": origin(
                    main_track([box for d in first for box in real_boxes(d)])
                ),
                "frames": list(dict.fromkeys(frames)),
            }
        )
    return found


def compensate(sequences):
    """Add to each sequence the shift of the camera since the first sequence of
    its pose, in pixels, whether that shift is trusted, and its origin with the
    vertical shift removed."""
    first = {}
    for seq in sorted(sequences, key=lambda s: s["started_at"]):
        images = [edges(frame) for frame in seq["frames"]]
        seq["reference"] = seq["pose"] not in first
        reference = first.setdefault(seq["pose"], images[0])
        dy, seq["trusted"] = vertical(reference, images)
        seq["shift"] = (shift(reference, images[0])[0], dy)
        height = images[0].shape[0] / (BAND[1] - BAND[0])
        seq["steady"] = (seq["origin"][0], seq["origin"][1] - dy / height)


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

    def matched(seqs, key, tol):
        return sum(
            (key == "origin" or s["trusted"])
            and any(near(s[key], p, tol) for p in points[s["pose"]])
            for s in seqs
        )

    moves = [s["shift"] for s in plants if not s["reference"]]
    print(
        f"\n{dataset}: {len(plants)} industrial sequences on {len(points)} poses, "
        f"{sum(map(len, points.values()))} reference points"
    )
    for axis, name in enumerate("xy"):
        sizes = sorted(abs(m[axis]) for m in moves)
        middle, largest = median(sizes), sizes[-1]
        print(f"  camera shift in {name}: median {middle:.1f} px, max {largest:.1f}")
    doubted = sum(not s["trusted"] for s in grouped + exposed)
    print(f"  shift not trusted: {doubted} of {len(grouped) + len(exposed)} sequences")
    print("  tolerance       matched as recorded   y shift removed   fires matched")
    for tol in (TOL, (0.025, TOL[1]), (0.03, TOL[1])):
        print(
            f"  {tol[0]:<5} {tol[1]:<8}"
            f"  {matched(grouped, 'origin', tol):>3} of {len(grouped):<14}"
            f"{matched(grouped, 'steady', tol):>3} of {len(grouped):<12}"
            f"{matched(exposed, 'steady', tol):>3} of {len(exposed)}"
        )


def stability(name, poses):
    """Print how well the vertical shift agrees with itself on each pose (lists
    of sequences in time order, each a list of frame paths)."""
    gaps = [
        gap
        for sequences in poses
        for gap in closure([[edges(p) for p in frames] for frames in sequences])
    ]
    count = sum(map(len, poses))
    print(
        f"\n{name}: vertical shift checked on {count} sequences of {len(poses)} poses"
    )
    for label, part in (
        ("all", gaps),
        ("trusted", [g for g in gaps if g[1]]),
        ("not trusted", [g for g in gaps if not g[1]]),
    ):
        sizes = sorted(g[0] for g in part)
        if sizes:
            off = sum(v > 2 for v in sizes) / len(sizes)
            print(
                f"  {label:<16}{len(sizes) / len(gaps):>5.0%} of cases, disagreement: "
                f"median {median(sizes):.2f} px, over 2 px: {off:.1%}"
            )


def main():
    parser = argparse.ArgumentParser(description="Match origins to source points")
    parser.add_argument("--pyro-dataset", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["laluque", "sis-67"])
    parser.add_argument("--frames", type=Path, help="one frame per sequence, by name")
    args = parser.parse_args()
    if args.frames:
        alone = [[frame] for frame in sorted(args.frames.glob("*.jpg"))]
        return stability(args.frames.name, [alone])
    if not args.pyro_dataset:
        parser.error("give --pyro-dataset or --frames")
    for dataset in args.datasets:
        sequences = typed_sequences(args.pyro_dataset, dataset)
        kept = [s for s in sequences if s["industrial"] or s["fire"]]
        compensate(kept)
        report(dataset, kept)
        poses = {}
        for seq in sorted(sequences, key=lambda s: s["started_at"]):
            poses.setdefault(seq["pose"], []).append(seq["frames"])
        stability(dataset, [found for found in poses.values() if len(found) >= 8])


if __name__ == "__main__":
    main()

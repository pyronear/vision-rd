"""Does the origin of a sequence fall on the reference point of its emitter?

    uv run --with ultralytics match_sources.py --pyro-dataset PATH
    uv run --with ultralytics match_sources.py --export EXPORT --datasets sis-67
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
An image whose match with the reference is too faint (SAME_VIEW) does not
count: the camera was reframed and the points of the pose no longer hold.
Nor does an image whose left and right halves give different shifts (LEVEL):
it is rotated against the reference and one shift is only right at its centre.
A sequence whose shift is not trusted is not matched: the alert goes through.

Nothing says what the true shift is, so the script checks that the measure
agrees with itself: the shift of a sequence seen from three reference frames
(first, middle, last of the pose) must be the same whichever way round.
`--frames` runs that check on a folder with one frame per sequence.

Frames and types (industrial smoke, wildfire) come from the annotated sequences
of a pyro-dataset checkout, or from a pyro-annotator export (`--export`). Their
pose and their boxes come from the API downloads of `download_sequences.py`,
joined on the alert id: the API has the start of the alert, the annotated
frames often start later.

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
# Peak of the phase correlation under which two frames are not the same view.
# Frames of one pose give 0.15 to 0.5, frames of two poses never over 0.06.
SAME_VIEW = 0.1
# Pixels by which the shifts of the left and right halves of a frame may
# differ. A frame rotated against its reference passes every other check with
# a shift that is only right at its centre. On a year of SDIS 77 frames the
# halves differ by over 2 px on 2 of 431 pairs of 36 poses, and by 3.6 to
# 6.5 px on 24 of 56 pairs of the 5 poses whose view was rotated.
LEVEL = 2.0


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


def register(reference, image):
    """(dx, dy) in pixels by which `image` is moved with respect to `reference`,
    and how sharp the match is, from 0 to 1."""
    window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
    return cv2.phaseCorrelate(reference, image, window)


def shift(reference, image):
    """(dx, dy) in pixels by which `image` is moved with respect to `reference`."""
    return register(reference, image)[0]


def halves(reference, image):
    """Vertical shift of the left half of a frame minus that of its right half,
    in pixels, and the fainter of the two matches."""
    middle = reference.shape[1] // 2
    found = [
        register(
            np.ascontiguousarray(reference[:, part]),
            np.ascontiguousarray(image[:, part]),
        )
        for part in (slice(None, middle), slice(middle, None))
    ]
    (left, right), sharp = [moved[1] for moved, _ in found], [s for _, s in found]
    return left - right, min(sharp)


def level(reference, image):
    """Whether one shift holds across the frame: both halves show the view of
    the reference and move by the same height."""
    gap, sharp = halves(reference, image)
    return sharp >= SAME_VIEW and abs(gap) <= LEVEL


def vertical(reference, images):
    """Vertical shift in pixels of a sequence against a reference frame: the
    median over its images, trusted when most of them show the view of the
    reference, lie within AGREE of that median and are level with it. Images
    of one sequence look alike, so they agree with each other even on a view
    that has changed."""
    found = [register(reference, image) for image in images]
    middle = median(moved[1] for moved, _ in found)
    close = sum(
        abs(moved[1] - middle) <= AGREE
        and sharp >= SAME_VIEW
        and level(reference, image)
        for (moved, sharp), image in zip(found, images, strict=True)
    )
    return middle, close > len(found) / 2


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


def closest_frame(frames, moment):
    """The frame, among (time, path) pairs, taken nearest to a detection."""
    wanted = datetime.fromisoformat(moment)
    return min(frames, key=lambda frame: abs((frame[0] - wanted).total_seconds()))[1]


def pyro_dataset_alerts(root):
    """{alert id: (types, frames, organisation)} of the sequences of a
    pyro-dataset checkout, frames as (time, path) pairs. It names no
    organisation."""
    held = {}
    for meta in root.glob("raw/*/data/*/meta.json"):
        content = json.loads(meta.read_text())
        types = {
            kind
            for lane in content["lanes"]
            for kind in lane["smoke_types"] or lane["false_positive_types"]
        }
        frames = [  # names end with the time of the frame
            (datetime.strptime(path.stem[-19:], "%Y-%m-%dT%H-%M-%S"), path)
            for path in (meta.parent / "images").glob("*.jpg")
        ]
        held[content["platform_alert_id"]] = (types, frames, None)
    return held


def export_alerts(export):
    """The same for a pyro-annotator export (`make export-alerts`)."""
    held = {}
    for line in (export / "manifest.jsonl").read_text().splitlines():
        alert = json.loads(line)
        types = {
            kind
            for lane in alert["objects"]
            for kind in lane["smoke_types"] or lane["false_positive_types"]
        }
        frames = {
            frame["image_path"]: datetime.fromisoformat(frame["recorded_at"])
            for lane in alert["objects"]
            for frame in lane["frames"]
        }
        held[alert["platform_alert_id"]] = (
            types,
            [
                (taken.replace(tzinfo=None), export / path)
                for path, taken in frames.items()
            ],
            alert["organisation_name"],
        )
    return held


def typed_sequences(held, dataset):
    """Sequences of an API download that are also annotated, as dicts with their
    pose, label, origin and first frames. The boxes come from the API, which
    has the start of the alert; the annotated frames may start later."""
    sequences = json.loads((DATA / dataset / "sequences.json").read_text())
    found = []
    for seq in sequences["sequences"]:
        first = [d for d in seq.get("detections", []) if real_boxes(d)][:FIRST]
        types, frames, organisation = held.get(seq["id"], (set(), [], None))
        frames = [frame for frame in frames if frame[1].exists()]
        if not first or not frames or seq["pose_id"] is None:
            continue
        nearest = [closest_frame(frames, d["recorded_at"]) for d in first]
        found.append(
            {
                "group": organisation or dataset,
                "pose": seq["pose_id"],
                "started_at": seq["started_at"],
                # The operator saw the event: the annotator also files under
                # "wildfire" smokes that the operator called something else.
                "fire": seq["is_wildfire"] == "wildfire_smoke",
                "smoke": "wildfire" in types,
                # A sequence the temporal check never validated raised no
                # alert: no operator saw it, so no point is drawn from it.
                "industrial": types == {"industrial"} and seq.get("is_validated", True),
                "origin": origin(
                    main_track([box for d in first for box in real_boxes(d)])
                ),
                "frames": list(dict.fromkeys(nearest)),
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
    points, grouped, later = {}, [], []
    for pose in {s["pose"] for s in plants}:
        here = [s for s in plants if s["pose"] == pose]
        found = emitters([s["steady"] for s in here])
        points[pose] = [point for point, _ in found]
        repeated = {o for _, group in found if len(group) > 1 for o in group}
        grouped += [s for s in here if s["steady"] in repeated]
        # Points drawn from the plants themselves favour the rule: the later
        # half of a pose is also tried on points drawn from its earlier half.
        here.sort(key=lambda s: s["started_at"])
        early = [p for p, _ in emitters([s["steady"] for s in here[: len(here) // 2]])]
        later += [(s, early) for s in here[len(here) // 2 :]] if early else []
    exposed = [s for s in fires if s["pose"] in points]
    unsure = [s for s in sequences if s["smoke"] and not s["fire"]]
    unsure = [s for s in unsure if s["pose"] in points]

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
    print(
        "  tolerance       as recorded   y shift removed   fires   later half", end=""
    )
    print("   other wildfire label")
    for tol in (TOL, (TOL[0], 0.01), (0.025, TOL[1]), (0.03, TOL[1])):
        held_out = sum(
            s["trusted"] and any(near(s["steady"], p, tol) for p in early)
            for s, early in later
        )
        print(
            f"  {tol[0]:<5} {tol[1]:<8}"
            f"  {matched(grouped, 'origin', tol):>3} of {len(grouped):<8}"
            f"{matched(grouped, 'steady', tol):>3} of {len(grouped):<11}"
            f"{matched(exposed, 'steady', tol):>3} of {len(exposed):<5}"
            f"{held_out:>3} of {len(later):<8}"
            f"{matched(unsure, 'steady', tol):>3} of {len(unsure)}"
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
    parser.add_argument("--export", type=Path, help="pyro-annotator export")
    parser.add_argument("--datasets", nargs="+", default=["laluque", "sis-67"])
    parser.add_argument("--frames", type=Path, help="one frame per sequence, by name")
    args = parser.parse_args()
    if args.frames:
        alone = [[frame] for frame in sorted(args.frames.glob("*.jpg"))]
        return stability(args.frames.name, [alone])
    if not (args.pyro_dataset or args.export):
        parser.error("give --pyro-dataset, --export or --frames")
    held = pyro_dataset_alerts(args.pyro_dataset) if args.pyro_dataset else {}
    held |= export_alerts(args.export) if args.export else {}
    # An organisation may be spread over several downloads: its sequences are
    # put together, as the points of a pose are drawn from all its plants.
    found = [s for dataset in args.datasets for s in typed_sequences(held, dataset)]
    for group in sorted({s["group"] for s in found}):
        sequences = [s for s in found if s["group"] == group]
        kept = [s for s in sequences if s["industrial"] or s["fire"] or s["smoke"]]
        compensate(kept)
        report(group, kept)
        poses = {}
        for seq in sorted(sequences, key=lambda s: s["started_at"]):
            poses.setdefault(seq["pose"], []).append(seq["frames"])
        stability(group, [found for found in poses.values() if len(found) >= 8])


if __name__ == "__main__":
    main()

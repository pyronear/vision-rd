"""How long does a reference image of a pose stay usable to measure the shift?

    uv run --with ultralytics reference_age.py EXPORT/sdis-77

For every pose of a platform export (`pose-<id>/**/<time>_<camera>_sequence-<id>/
images/*.jpg`), one frame per sequence is registered on the most recent daylight
frame of the pose, with the measure of `match_sources.py`. A registration counts
when its match is sharp enough (SAME_VIEW); it is level when the left and right
halves of the frame give the same shift (LEVEL). `--checked` takes as reference the
most recent daylight frame that registers on the one before it.

Nothing says what the true shift is, so a registration is also checked against a
detour: the shift from the reference to a frame must equal the shift from the
reference to the previous frame of the pose plus the shift between the two.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2

from match_sources import AGREE, LEVEL, SAME_VIEW, edges, halves, register

NIGHT = 12  # mean saturation under which a frame is an infrared night image
AGES = (7, 30, 90, 180, 400)  # days before the reference
HOURS = (2, 5, 12)  # hours between the times of day of frame and reference


def taken(folder):
    return datetime.strptime(folder.name[:19], "%Y-%m-%dT%H-%M-%S")


def night(path):
    hsv = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2HSV)
    return hsv[..., 1].mean() < NIGHT


def measure(pose, checked=False):
    """One row per sequence of a pose folder, oldest first: its age in days,
    whether it is a night frame, and its registration on the reference, on
    the previous frame, and that of the previous frame on the reference.
    Frames taken after the reference are left out."""
    sequences = sorted(
        {p.parent.parent for p in pose.glob("**/images/*.jpg")}, key=taken
    )
    frames = [(taken(s), min((s / "images").glob("*.jpg"))) for s in sequences]
    dark = {path: night(path) for _, path in frames}
    by_day = [frame for frame in frames if not dark[frame[1]]]
    if len(by_day) < 2:
        return []
    # The most recent frame may be a bad one (tilt miss, drops on the lens):
    # with `checked`, the reference must register on the daylight frame before.
    for k in range(len(by_day) - 1, 0, -1):
        moment, reference = by_day[k]
        target = edges.__wrapped__(reference)  # not cached: a pose holds many
        earlier = edges.__wrapped__(by_day[k - 1][1])
        if not checked or (
            earlier.shape == target.shape and register(earlier, target)[1] >= SAME_VIEW
        ):
            break
    else:
        return []  # no frame registers on the one before it: no reference
    rows, before = [], None
    for when, path in frames:
        if when >= moment:
            continue
        image = edges.__wrapped__(path)
        if image.shape != target.shape:
            continue
        (dx, dy), sharp = register(target, image)
        tilt, faint = halves(target, image)
        row = {
            "pose": pose.name,
            "camera": path.parent.parent.name.split("_")[1],
            "taken": when.isoformat(),
            "age": (moment - when).total_seconds() / 86400,
            "hours": abs((when.hour - moment.hour + 12) % 24 - 12),
            "night": int(dark[path]),
            "dx": round(dx, 2),
            "dy": round(dy, 2),
            "sharp": round(sharp, 4),  # the 0.1 gate reads it
            "tilt": round(tilt, 2),
            "halves": round(faint, 4),
        }
        if before is not None:
            (_, step), step_sharp = register(before[0], image)
            row |= {
                "step": round(step, 2),
                "step_sharp": round(step_sharp, 4),
                "before_dy": before[1],
                "before_sharp": before[2],
            }
        before = (image, row["dy"], row["sharp"])
        rows.append(row)
    return rows


def share(rows, test):
    return f"{sum(map(test, rows)) / len(rows):>4.0%} of {len(rows):<5}" if rows else ""


def summary(rows):
    def ok(row):
        return float(row["sharp"]) >= SAME_VIEW

    def flat(row):  # one shift holds across the frame
        return (
            ok(row)
            and float(row["halves"]) >= SAME_VIEW
            and abs(float(row["tilt"])) <= LEVEL
        )

    def detour(row):
        """Direct shift against the one through the previous frame, when the
        three registrations count; None otherwise."""
        if not row.get("step") or not ok(row):
            return None
        if min(float(row["step_sharp"]), float(row["before_sharp"])) < SAME_VIEW:
            return None
        return abs(float(row["dy"]) - float(row["before_dy"]) - float(row["step"]))

    day = [r for r in rows if not int(r["night"])]
    poses = {r["pose"] for r in rows}
    print(f"{len(rows)} frames of {len(poses)} poses, {len(rows) - len(day)} at night")
    print(f"registered on the most recent daylight frame: {share(day, ok)}")
    print(f"registered, both halves agreeing:             {share(day, flat)}")
    night_rows = [r for r in rows if int(r["night"])]
    print(f"night frames registered on it:                {share(night_rows, ok)}")
    print("\nby age, daylight        registered    and level     detour within 1 px")
    low = 0
    for high in AGES:
        part = [r for r in day if low <= float(r["age"]) < high]
        checked = [d for d in map(detour, part) if d is not None]
        agree = share(checked, lambda gap: gap <= AGREE)
        print(
            f"  {low:>3} to {high:<3} days     {share(part, ok):<14}"
            f"{share(part, flat):<14}{agree}"
        )
        low = high
    print("\nby gap in time of day, daylight    registered")
    low = 0
    for high in HOURS:
        part = [r for r in day if low <= int(r["hours"]) < high]
        print(f"  {low:>2} to {high:<2} hours          {share(part, ok)}")
        low = high
    print("\nby pose, daylight: registered, and level, median |dy| of those")
    for pose in sorted(poses, key=lambda p: int(p.split("-")[1])):
        part = [r for r in day if r["pose"] == pose]
        moves = sorted(abs(float(r["dy"])) for r in part if ok(r))
        middle = f"{moves[len(moves) // 2]:.1f} px" if moves else "-"
        camera = part[0]["camera"] if part else ""
        print(f"  {pose:<10}{camera:<26}{share(part, ok)} {share(part, flat)} {middle}")


def main():
    parser = argparse.ArgumentParser(description="Validity of a pose reference in time")
    parser.add_argument("export", type=Path, help="folder holding pose-<id> folders")
    parser.add_argument("--out", type=Path, default=Path("data/reference-age.csv"))
    parser.add_argument("--min", type=int, default=30, help="sequences per pose")
    parser.add_argument("--checked", action="store_true", help="vet the reference")
    args = parser.parse_args()
    if args.out.exists():
        print(f"reading {args.out}: delete it to measure again")
    else:
        rows = []
        for pose in sorted(args.export.glob("pose-*")):
            if len(list(pose.glob("**/images"))) >= args.min:
                rows += measure(pose, args.checked)
                print(f"\r{pose.name}: {len(rows)} frames", end="", flush=True)
        print()
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with args.out.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    with args.out.open() as held:
        summary(list(csv.DictReader(held)))


if __name__ == "__main__":
    main()

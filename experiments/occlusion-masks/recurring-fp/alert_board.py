"""Board to try the reference-point rule on sequences exported from the platform.

    uv run --with ultralytics alert_board.py data/alert-board EXPORT.zip ...
    uv run review_app.py data/alert-board --page alert_board.html

An export is the archive the platform gives for one sequence, named
`<camera>_<date>_<sequence>_images_bbox.zip`: its frames, with the detection box
drawn in red and no coordinates. The boxes are read back from the red outlines.
An archive built from another source may carry a `boxes.json` ({frame name:
[boxes]}): its boxes are then used as they are, on frames left clean.

Each sequence is cut into groups of FIRST consecutive frames, as if each were a
new alert at the same place, and the origin of each group is computed. Two
sequences of a camera are taken as the same pose when their first frames
register on each other. The board shows which groups fall on a reference point,
with the vertical shift of the camera removed; a click moves the point of a
sequence and the counts follow. Points are saved in `annotations.json`, which is
never overwritten: `--points` (a JSON of {sequence: [x, y]}) only sets the
points of sequences that have none yet, the others start on the computed origin.
"""

import argparse
import json
import zipfile
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from compare_rules import FIRST, main_track, origin, origin_case
from match_sources import TOL, edges, vertical

SAME_POSE = 0.2  # least phase-correlation response between frames of one pose
VIEW = 0.25  # share of the frame width shown on the board
SHOWN = (960, 540)  # size of the crops of the board


def red_boxes(image):
    """Boxes drawn as red outlines on a BGR frame, as normalised (x1, y1, x2, y2)."""
    height, width = image.shape[:2]
    blue, green, red = (image[:, :, i].astype(int) for i in range(3))
    mask = ((red > 150) & (red - green > 70) & (red - blue > 70)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    boxes = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask, 8)[2][1:]:
        # A drawn box is red all along its border; a red roof or car is not.
        # The outermost line of a side is often half lost to JPEG blur, so each
        # side is judged on the reddest of its three outer lines.
        patch = mask[y : y + h, x : x + w]
        sides = (patch[:3], patch[-3:], patch[:, :3].T, patch[:, -3:].T)
        framed = all(side.mean(axis=1).max() >= 0.85 for side in sides)
        if min(w, h) >= 8 and framed and not patch[h // 2, w // 2]:  # hollow
            box = ((x + 1) / width, (y + 1) / height)
            box += ((x + w - 1) / width, (y + h - 1) / height)
            boxes.append([round(v, 4) for v in box])
    return boxes


def read_export(archive, folder):
    """Unpack the frames of an export and return its camera, date, sequence and
    the frames that hold a box, in time order, as (time, path, boxes)."""
    camera, date, sequence = archive.name.split("_")[:3]
    frames = folder / "frames" / sequence
    frames.mkdir(parents=True, exist_ok=True)
    for stale in frames.glob("*.jpg"):  # frames of an earlier build
        stale.unlink()
    with zipfile.ZipFile(archive) as content:
        for name in content.namelist():
            if Path(name).name == name and name.endswith(".jpg"):  # no sub-path
                (frames / name).write_bytes(content.read(name))
        given = None
        if "boxes.json" in content.namelist():
            given = json.loads(content.read("boxes.json"))
    found = []
    for path in sorted(frames.glob("*.jpg")):
        if given is None:
            boxes = red_boxes(cv2.imread(str(path)))
        else:
            boxes = given.get(path.name, [])
        if boxes:
            found.append((path.name[11:19], path, boxes))
    return {"id": sequence, "camera": camera, "date": date, "frames": found}


def response(reference, image):
    window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
    return cv2.phaseCorrelate(reference, image, window)[1]


def main():
    parser = argparse.ArgumentParser(description="Board of exported sequences")
    parser.add_argument("folder", type=Path, help="board folder under data/")
    parser.add_argument("exports", type=Path, nargs="+", help="export archives")
    parser.add_argument("--points", type=Path, help="JSON of {sequence: [x, y]}")
    args = parser.parse_args()

    alerts = [read_export(archive, args.folder) for archive in args.exports]
    alerts = [alert for alert in alerts if alert["frames"]]
    alerts.sort(key=lambda a: (a["camera"], a["date"], a["id"]))
    poses = []  # (camera, edges of a first frame) of each pose met so far
    for alert in alerts:
        frames = alert.pop("frames")
        first = edges(frames[0][1])
        height, width = cv2.imread(str(frames[0][1])).shape[:2]
        alert["size"] = [width, height]
        alert["pose"] = next(
            (
                k
                for k, (camera, seen) in enumerate(poses)
                if camera == alert["camera"] and response(seen, first) >= SAME_POSE
            ),
            len(poses),
        )
        if alert["pose"] == len(poses):
            poses.append((alert["camera"], first))
        alert["edges"], alert["height"] = first, height

        alert["groups"] = []
        for i in range(0, len(frames) - FIRST + 1, FIRST):
            part = frames[i : i + FIRST]
            boxes = main_track([box for _, _, found in part for box in found])
            dy, trusted = vertical(first, [edges(path) for _, path, _ in part])
            x, y = origin(boxes)
            alert["groups"].append(
                {
                    "time": part[0][0],
                    "origin": [round(float(x), 4), round(float(y - dy / height), 4)],
                    "case": origin_case(boxes),
                    "trusted": trusted,
                    "bottom": round(
                        float(median(b[3] for b in boxes) - dy / height), 4
                    ),
                }
            )

        # A window on the small boxes of the sequence: they sit on the source.
        small = sorted(frames, key=lambda f: f[2][0][2] - f[2][0][0])
        small = small[: max(3, len(small) // 3)]
        x0 = median((f[2][0][0] + f[2][0][2]) / 2 for f in small) - VIEW / 2
        y0 = median(f[2][0][3] for f in small) - 0.65 * VIEW
        x0, y0 = min(max(0.0, x0), 1 - VIEW), min(max(0.0, y0), 1 - VIEW)
        alert["region"] = [round(x0, 4), round(y0, 4), VIEW]
        alert["images"] = []
        for k in sorted(
            {0, min(FIRST, len(frames)) - 1, len(frames) // 2, len(frames) - 1}
        ):
            time, path, _ = frames[k]
            frame = cv2.imread(str(path))
            h, w = frame.shape[:2]
            crop = frame[
                round(y0 * h) : round((y0 + VIEW) * h),
                round(x0 * w) : round((x0 + VIEW) * w),
            ]
            name = f"{alert['id']}_{k}.jpg"
            shown = cv2.resize(crop, SHOWN, interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(str(args.folder / name), shown)
            alert["images"].append({"file": name, "time": time})

    # Vertical shift of every other sequence of the pose, seen from this one.
    for alert in alerts:
        alert["shift"] = {
            other["id"]: round(
                vertical(alert["edges"], [other["edges"]])[0] / alert["height"], 5
            )
            for other in alerts
            if other["pose"] == alert["pose"] and other is not alert
        }
    given = json.loads(args.points.read_text()) if args.points else {}
    for alert in alerts:
        del alert["edges"], alert["height"]
        alert["proposed"] = given.get(alert["id"], alert["groups"][0]["origin"])
    board = {"tolerance": list(TOL), "alerts": alerts}
    (args.folder / "board.json").write_text(json.dumps(board, indent=1))

    saved = args.folder / "annotations.json"
    state = {"tolerance": list(TOL), "snap": False, "points": {}}
    if saved.exists():
        state = json.loads(saved.read_text())
    for alert in alerts:
        state["points"].setdefault(
            alert["id"], {"point": alert["proposed"], "on": True}
        )
    saved.write_text(json.dumps(state, indent=1))
    for alert in alerts:
        start = alert["groups"][0]["origin"]
        print(
            f"{alert['camera']} {alert['date']} {alert['id']}: pose {alert['pose']}, "
            f"{len(alert['groups'])} groups, first origin {start}"
        )
    print(f"-> {args.folder}")


if __name__ == "__main__":
    main()

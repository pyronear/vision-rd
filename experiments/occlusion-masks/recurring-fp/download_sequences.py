"""Download sequences of some cameras from the Pyronear alert API and keep the
ones that look like a recurring false positive (same place, several days).

    uv run download_sequences.py --dataset sdis-40   # every camera the login sees
    uv run download_sequences.py --camera laluque    # only cameras named *laluque*
    uv run download_sequences.py --camera laluque --images 225  # frames of a pose
    uv run download_sequences.py --dataset sis-67 --images-of 44869 69017
    uv run download_sequences.py --dataset sis-67 --context --images-of 44869

Credentials come from PYRO_API_LOGIN / PYRO_API_PASSWORD or an interactive prompt.
Each dataset has its folder under data/. The download is saved as it goes and
an API token lasts one hour: when it stops, run the same command again to
resume. Delete data/<dataset>/sequences.json to start over.
"""

import argparse
import ast
import getpass
import json
import os
import random
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from statistics import median

API = "https://alertapi.pyronear.org/api/v1"
DATA = Path(__file__).parent / "data"
CELL = 0.025  # grid used to name a place in the image


def call(path, token=None, form=None, **params):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    body = urllib.parse.urlencode(form).encode() if form else None
    request = urllib.request.Request(url, data=body)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def pages(path, token, limit, **params):
    offset = 0
    while True:
        page = call(path, token, limit=limit, offset=offset, **params)
        yield from page
        if len(page) < limit:
            return
        offset += limit


def login():
    user = os.environ.get("PYRO_API_LOGIN") or input("API login: ")
    password = os.environ.get("PYRO_API_PASSWORD") or getpass.getpass("API password: ")
    return call("/login/creds", form={"username": user, "password": password})[
        "access_token"
    ]


def list_sequences(token, camera_filter, days):
    cameras = [
        c for c in call("/cameras/", token) if camera_filter in c["name"].lower()
    ]
    if not cameras:
        raise SystemExit(f"No camera name contains '{camera_filter}'")
    names = {c["id"]: c["name"] for c in cameras}
    print("Cameras:", ", ".join(names.values()))

    masks = {
        pose["id"]: call(f"/poses/{pose['id']}/occlusion_masks", token)
        for camera in cameras
        for pose in camera["poses"]
    }

    sequences = []
    for back in range(days):
        day = (date.today() - timedelta(days=back)).isoformat()
        for seq in pages("/sequences/all/fromdate", token, 100, from_date=day):
            if seq["camera_id"] in names:
                seq["camera_name"] = names[seq["camera_id"]]
                sequences.append(seq)
        print(f"\r{day}: {len(sequences)} sequences", end="", flush=True)
    print()
    return {"cameras": cameras, "masks": masks, "sequences": sequences}


def download(raw, camera_filter, days):
    """Fill `raw` with the sequences and their boxes, resuming a partial file."""
    token = login()
    if raw.exists():
        data = json.loads(raw.read_text())
    else:
        data = list_sequences(token, camera_filter, days)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(data))

    todo = [s for s in data["sequences"] if "detections" not in s]
    done = len(data["sequences"]) - len(todo)
    try:
        for i, seq in enumerate(todo, 1):
            # Presigned image URLs expire: keep bucket_key, drop the URLs.
            path = f"/sequences/{seq['id']}/detections"
            seq["detections"] = [
                {
                    "id": d["id"],
                    "recorded_at": d["recorded_at"],
                    "bucket_key": d["bucket_key"],
                    "boxes": [list(b[:4]) for b in ast.literal_eval(d["bbox"])],
                }
                for d in pages(path, token, 500, desc=False)
            ]
            if i % 200 == 0:
                raw.write_text(json.dumps(data))
            total = len(data["sequences"])
            print(f"\rdetections: {done + i}/{total}", end="", flush=True)
    except OSError as error:  # network errors, and HTTP 401 once the token expires
        print(f"\nStopped: {error}. Run the same command again to resume.")
    print()
    raw.write_text(json.dumps(data))
    return data


def real_boxes(detection):
    """The API stores zero-area placeholder boxes on some frames: skip them."""
    return [b for b in detection["boxes"] if b[2] > b[0] and b[3] > b[1]]


def seq_box(seq):
    """Median box of the sequence, or None when it has no real box."""
    boxes = [b for d in seq["detections"] for b in real_boxes(d)]
    return [median(v) for v in zip(*boxes, strict=True)] if boxes else None


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def recurring(sequences, iou_thr, margin, min_days):
    """Keep a sequence when sequences of the same pose that overlap its dilated
    median box cover at least `min_days` different days (its own included).
    Returns {sequence id: place}, the place being the pose and the grid cell of
    the bottom-centre of the box."""
    by_pose = {}
    for seq in sequences:
        box = seq_box(seq)
        if box is not None and seq.get("is_wildfire") != "wildfire_smoke":
            wide = [box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin]
            by_pose.setdefault(seq["pose_id"], []).append((seq, box, wide))

    kept = {}
    # ponytail: O(n²) pairs per pose, fine for a few thousand sequences a pose.
    # Direct neighbours only: chaining overlaps merged a whole pose into one group.
    for items in by_pose.values():
        for seq, box, wide in items:
            days = {
                other["started_at"][:10]
                for other, _, other_wide in items
                if iou(wide, other_wide) >= iou_thr
            }
            if len(days) >= min_days:
                x = round((box[0] + box[2]) / 2 / CELL) * CELL
                y = round(box[3] / CELL) * CELL
                kept[seq["id"]] = f"{seq['pose_id']}:{x:.3f}:{y:.3f}"
    return kept


def report(sequences, places):
    by_place = {}
    for seq in sequences:
        if seq["id"] in places:
            by_place.setdefault(places[seq["id"]], []).append(seq)
    print(f"{'camera':<12}{'azim':>5}  {'pose:x:y':<16}{'seqs':>5}{'days':>5}  width")
    ranked = sorted(by_place.items(), key=lambda kv: len(kv[1]), reverse=True)
    for place, members in ranked[:40]:
        widths = [b[2] - b[0] for b in map(seq_box, members) if b]
        days = {s["started_at"][:10] for s in members}
        first = members[0]
        print(
            f"{first['camera_name']:<12}{first['camera_azimuth']:>5.0f}  {place:<16}"
            f"{len(members):>5}{len(days):>5}  {min(widths):.3f}-{max(widths):.3f}"
        )


def pick(sequences, per_label, seed=0):
    """`per_label` sequences of each API label, taking the cameras in turn so
    that none dominates. The same seed gives the same list."""
    rng = random.Random(seed)
    chosen = []
    for label in ("wildfire_smoke", "other_smoke", "other"):
        cameras = {}
        for seq in sequences:
            if seq["is_wildfire"] == label and seq_box(seq):
                cameras.setdefault(seq["camera_name"], []).append(seq)
        turns = [cameras[name] for name in sorted(cameras)]
        rng.shuffle(turns)  # else the first cameras by name fill a small pick
        for group in turns:
            rng.shuffle(group)
        picked = []
        while len(picked) < per_label and any(turns):
            picked += [group.pop() for group in turns if group]
        chosen += picked[:per_label]
    return chosen


def frames_of(seq, context=False):
    """The middle frame that has a box and, with `context`, the first and the
    last one too, in time order."""
    frames = [d for d in seq["detections"] if real_boxes(d)]
    keep = {len(frames) // 2} | ({0, len(frames) - 1} if context else set())
    return [frames[k] for k in sorted(keep)]


def frame_path(folder, seq, frame):
    name = f"{seq['started_at'][:10]}_{seq['id']}_{frame['id']}.jpg"
    return folder / "images" / f"pose_{seq['pose_id']}" / name


def download_images(folder, todo, context=False):
    token = login()
    for i, seq in enumerate(todo, 1):
        for frame in frames_of(seq, context):
            target = frame_path(folder, seq, frame)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                url = call(f"/detections/{frame['id']}/url", token)["url"]
                urllib.request.urlretrieve(url, target)
        print(f"\rimages: {i}/{len(todo)}", end="", flush=True)
    print(f"\n-> {folder / 'images'}")


def main():
    parser = argparse.ArgumentParser(description="Recurring false positive candidates")
    parser.add_argument("--camera", default="", help="camera name contains")
    parser.add_argument("--dataset", help="folder under data/, default: --camera")
    parser.add_argument("--days", type=int, default=180, help="days back from today")
    parser.add_argument("--iou", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.02, help="box dilation")
    parser.add_argument("--min-days", type=int, default=5)
    parser.add_argument("--images", type=int, metavar="POSE_ID")
    parser.add_argument("--images-of", type=int, nargs="+", metavar="SEQUENCE_ID")
    parser.add_argument("--context", action="store_true", help="first and last too")
    args = parser.parse_args()
    folder = DATA / (args.dataset or args.camera or "all")
    raw = folder / "sequences.json"
    data = json.loads(raw.read_text()) if raw.exists() else None
    if data is None or any("detections" not in s for s in data["sequences"]):
        data = download(raw, args.camera.lower(), args.days)

    sequences = [s for s in data["sequences"] if "detections" in s]
    if len(sequences) < len(data["sequences"]):
        print(f"Partial: {len(sequences)}/{len(data['sequences'])} sequences so far")
    places = recurring(sequences, args.iou, args.margin, args.min_days)
    if args.images or args.images_of:
        ids = set(args.images_of or [])
        todo = [
            s
            for s in sequences
            if s["id"] in ids or (s["pose_id"] == args.images and s["id"] in places)
        ]
        return download_images(folder, [s for s in todo if seq_box(s)], args.context)
    kept = [{**s, "place": places[s["id"]]} for s in sequences if s["id"] in places]
    out = folder / "recurring_candidates.json"
    out.write_text(json.dumps(kept))
    print(f"{len(kept)}/{len(sequences)} sequences kept -> {out}")
    print(Counter(s["camera_name"] for s in kept))
    report(sequences, places)


if __name__ == "__main__":
    main()

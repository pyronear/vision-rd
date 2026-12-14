"""Download one frame per alert sequence of some cameras, plus each pose's reference image.

    python3 download_alert_frames.py --cameras 161 162 --days 365 --out data/alerts
    python3 download_alert_frames.py --all-cameras --every 14 --days 400 --out data/alerts_all

Credentials: PYRO_API_LOGIN / PYRO_API_PASSWORD, else an interactive prompt.
Resumable: frames already on disk are skipped, the token is renewed on HTTP 401.
Writes <out>/frames.csv and <out>/pose_<id>/{reference.jpg, <date>_<seq>.jpg}.
"""

import argparse
import ast
import csv
import getpass
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

API = "https://alertapi.pyronear.org/api/v1"


def call(path, token=None, form=None, **params):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode() if form else None)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def login():
    user = os.environ.get("PYRO_API_LOGIN") or input("API login: ")
    pwd = os.environ.get("PYRO_API_PASSWORD") or getpass.getpass("API password: ")
    return call("/login/creds", form={"username": user, "password": pwd})["access_token"]


class Api:
    def __init__(self):
        self.token = login()

    def get(self, path, **params):
        for attempt in range(5):
            try:
                return call(path, self.token, **params)
            except urllib.error.HTTPError as e:
                if e.code != 401:
                    raise
                self.token = login()
            except OSError:
                time.sleep(5 * (attempt + 1))
        return call(path, self.token, **params)


def middle_frame(api, seq_id):
    """Middle detection that has a real box, else the middle one."""
    dets = api.get(f"/sequences/{seq_id}/detections", limit=100, desc="false")
    boxed = [d for d in dets if any(b[2] > b[0] and b[3] > b[1] for b in ast.literal_eval(d["bbox"]))]
    pool = boxed or dets
    return pool[len(pool) // 2] if pool else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cameras", type=int, nargs="*", default=[])
    p.add_argument("--names", nargs="*", default=[], help="camera name substrings")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--all-cameras", action="store_true", help="every camera the login sees")
    p.add_argument("--every", type=int, default=0, help="keep one sequence per pose every N days")
    p.add_argument("--out", type=Path, default=Path("data/alerts"))
    a = p.parse_args()
    api, cams = Api(), set(a.cameras)
    if a.names or a.all_cameras:
        listed = api.get("/cameras/")
        if a.all_cameras:
            cams |= {c["id"] for c in listed}
        cams |= {c["id"] for c in listed if any(n in c["name"] for n in a.names)}
        print("Cameras:", ", ".join(c["name"] for c in listed if c["id"] in cams))
    if not cams:
        raise SystemExit("No camera selected")
    a.out.mkdir(parents=True, exist_ok=True)

    listing = a.out / "sequences.json"  # the listing is slow: kept for a resumed run
    seqs = json.loads(listing.read_text()) if listing.exists() else []
    for back in range(0 if seqs else a.days):
        day = (date.today() - timedelta(days=back)).isoformat()
        offset = 0
        while True:
            page = api.get("/sequences/all/fromdate", from_date=day, limit=100, offset=offset)
            seqs += [s for s in page if s["camera_id"] in cams]
            if len(page) < 100:
                break
            offset += 100
        print(f"\r{day}: {len(seqs)} sequences", end="", flush=True)
    print()
    listing.write_text(json.dumps(seqs))
    if a.every:  # per pose, N-day window and 6 h slot (night, morning, midday, evening UTC)
        best = {}
        for s in seqs:
            hour = int(s["started_at"][11:13])
            slot = (hour + 3) // 6 % 4  # 0: 21-03, 1: 03-09, 2: 09-15, 3: 15-21
            k = (s["pose_id"], date.fromisoformat(s["started_at"][:10]).toordinal() // a.every, slot)
            off = abs((hour + 3) % 6 - 3)  # distance to the slot centre
            if k not in best or off < best[k][0]:
                best[k] = (off, s)
        seqs = [s for _, s in best.values()]
        print(f"{len(seqs)} sequences after one per pose, {a.every} days and time slot")

    for pose in {s["pose_id"] for s in seqs} - {None}:
        ref = a.out / f"pose_{pose}" / "reference.jpg"
        if ref.exists():
            continue
        try:
            url = api.get(f"/poses/{pose}").get("image_url")
        except urllib.error.HTTPError as e:  # pose deleted since: no reference image
            if e.code != 404:
                raise
            continue
        if url:
            ref.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, ref)

    rows_path = a.out / "frames.csv"
    done = {}
    if rows_path.exists():
        with rows_path.open() as f:
            done = {int(r["sequence_id"]): r for r in csv.DictReader(f)}
    fields = ["sequence_id", "camera_id", "pose_id", "started_at", "recorded_at", "is_wildfire", "file"]
    with rows_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fields)
        if not done:
            w.writeheader()
        todo = [s for s in seqs if s["id"] not in done and s["pose_id"] is not None]
        for i, s in enumerate(todo, 1):
            d = middle_frame(api, s["id"])
            if d is None:
                continue
            target = a.out / f"pose_{s['pose_id']}" / f"{s['started_at'][:10]}_{s['id']}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                part = target.with_suffix(".part")
                urllib.request.urlretrieve(api.get(f"/detections/{d['id']}/url")["url"], part)
                part.rename(target)
            w.writerow(dict(sequence_id=s["id"], camera_id=s["camera_id"], pose_id=s["pose_id"],
                            started_at=s["started_at"], recorded_at=d["recorded_at"],
                            is_wildfire=s.get("is_wildfire"), file=str(target.relative_to(a.out))))
            f.flush()
            print(f"\rframes: {i}/{len(todo)}", end="", flush=True)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()

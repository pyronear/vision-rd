"""Which reference makes alert frames registrable over months?

For every pose, alert frames in time order are registered (same method as
measure_on_pi.py) with four reference strategies:
- api:   the pose image stored in the API (reference.jpg)
- first: the first alert frame of the pose
- prev:  the previous frame of the pose (chained, reference-free)
- bank:  a growing set of references; a frame joins the bank when no bank
         reference reaches BANK_CC, its offset is carried over from the best one
Plus a sample of random pairs per pose, to see how the correlation decays with
the time gap and the hour difference between two frames.

    uv run --no-project --with opencv-python-headless --with numpy --with pandas \
        python analyze_references.py data/alerts data/alerts_report
"""

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CROP_TOP, SCALE, VALID, BANK_CC, PAIRS = 0.45, 0.5, 0.5, 0.7, 1500


def prepare(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    gray = cv2.resize(gray, (int(1280 * SCALE), int(720 * SCALE)), interpolation=cv2.INTER_AREA)
    g = gray[int(gray.shape[0] * CROP_TOP) :].astype(np.float32) / 255.0
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / max(float(mag.max()), 1e-6)


def register(ref, img):
    if ref is None or img is None:
        return np.nan, np.nan, np.nan
    (sx, sy), _ = cv2.phaseCorrelate(ref, img, cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F))
    warp = np.array([[1, 0, sx], [0, 1, sy]], dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(ref, img, warp, cv2.MOTION_TRANSLATION,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
    except cv2.error:
        return np.nan, np.nan, np.nan
    return warp[0, 2] / SCALE, warp[1, 2] / SCALE, float(cc)


def run_pose(folder, rows):
    imgs = [prepare(folder / f) for f in rows.file]
    api_ref = prepare(folder / rows.file.iloc[0].split("/")[0] / "reference.jpg")
    out, bank = [], []  # bank: (image, dx, dy) in the first bank reference's frame
    for i, g in enumerate(imgs):
        r = {"api": register(api_ref, g),
             "first": register(imgs[0], g),
             "prev": register(imgs[i - 1], g) if i else (np.nan,) * 3}
        best = max(((register(b, g), bx, by) for b, bx, by in bank), key=lambda t: np.nan_to_num(t[0][2], nan=-1),
                   default=((np.nan,) * 3, 0.0, 0.0))
        (dx, dy, cc), bx, by = best
        r["bank"] = (dx + bx, dy + by, cc)
        if g is not None and not (cc >= BANK_CC):
            # ponytail: an unregistrable frame joins with offset 0, a later bridge does not fix it
            bank.append((g, dx + bx if cc >= VALID else 0.0, dy + by if cc >= VALID else 0.0))
        row = {k: v for name, (x, y, c) in r.items() for k, v in ((f"{name}_dx", x), (f"{name}_dy", y), (f"{name}_cc", c))}
        out.append(row | {"bank_size": len(bank)})
    rng = random.Random(0)
    n, t = len(imgs), pd.to_datetime(rows.recorded_at, format="ISO8601").reset_index(drop=True)
    pairs = []
    for _ in range(min(PAIRS, n * (n - 1) // 2)):
        i, j = rng.sample(range(n), 2)
        cc = register(imgs[i], imgs[j])[2]
        dh = abs((t[i].hour + t[i].minute / 60) - (t[j].hour + t[j].minute / 60))
        pairs.append({"days": abs((t[j] - t[i]).total_seconds()) / 86400, "hours": min(dh, 24 - dh), "cc": cc})
    return pd.concat([rows.reset_index(drop=True), pd.DataFrame(out)], axis=1), pd.DataFrame(pairs)


def main(folder, out):
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(folder / "frames.csv").sort_values("recorded_at")
    res, pairs = [], []
    for (cam, pose), rows in meta.groupby(["camera_id", "pose_id"]):
        r, p = run_pose(folder, rows)
        res.append(r)
        pairs.append(p.assign(camera_id=cam, pose_id=pose))
        print(f"camera {cam} pose {pose}: {len(rows)} frames, bank {r.bank_size.iloc[-1]}", flush=True)
    res, pairs = pd.concat(res), pd.concat(pairs)
    res.to_csv(out / "registrations.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)

    valid = res.groupby(["camera_id", "pose_id"]).agg(
        frames=("file", "size"),
        first_day=("recorded_at", "min"), last_day=("recorded_at", "max"),
        **{f"{s}_valid": (f"{s}_cc", lambda c: (c >= VALID).mean()) for s in ("api", "first", "prev", "bank")},
        bank_size=("bank_size", "max"),
    )
    pairs["gap"] = pd.cut(pairs.days, [0, 1, 7, 30, 90, 180, 400], right=False)
    pairs["hour_gap"] = pd.cut(pairs.hours, [0, 1, 3, 6, 13], right=False)
    by_gap = pairs.groupby("gap", observed=True).cc.agg(pairs="size", valid=lambda c: (c >= VALID).mean(), median_cc="median")
    by_hour = pairs.groupby("hour_gap", observed=True).cc.agg(pairs="size", valid=lambda c: (c >= VALID).mean(), median_cc="median")
    both = res[(res.api_cc >= VALID) & (res.bank_cc >= VALID)]
    agree = (both.api_dx - both.bank_dx - (both.api_dx - both.bank_dx).median()).abs()
    with (out / "summary.md").open("w") as f:
        f.write("# Reference strategies on alert frames\n\n## Validity (cc >= 0.5) per pose\n\n")
        f.write(valid.to_markdown(floatfmt=".2f") + "\n\n## Random pairs: by time gap (days)\n\n")
        f.write(by_gap.to_markdown(floatfmt=".2f") + "\n\n## Random pairs: by hour-of-day gap\n\n")
        f.write(by_hour.to_markdown(floatfmt=".2f") + "\n\n")
        f.write(f"api vs bank dx agreement (both valid, n={len(both)}): median {agree.median():.2f} px, p95 {agree.quantile(.95):.2f} px\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:3])

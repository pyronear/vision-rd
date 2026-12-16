"""Which rows to register on: fixed top cut vs skyline, and cutting the bottom of the frame.

Each sampled alert frame is registered on the API image of its pose with several crops:
- top: fixed at 45 % of the height, or just above the skyline found once per pose on the API image
  by the smoke-localization sky model (5 % margin, falls back to 45 % without sky),
- bottom: 0, 5, 10 or 15 % of the height removed.
No ground truth for hard frames, so: valid rate (cc >= 0.5), and disagreement with the median offset of
all crops valid on that frame (> 3 px at full res = likely wrong).

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate \
        --with ncnn==1.0.20240410 --with pyproj --with rasterio --with scipy --with requests python analyze_crop.py data/alerts_all data/seasons_report 800 \
        ../../../../smoke-localization/src
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VALID, MARGIN, FIXED_TOP, MAX_TOP = 0.5, 0.05, 0.45, 0.6
BOTTOMS = (0.0, 0.05, 0.10, 0.15)
W, H = 640, 360


def gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if img is None else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def grad(g, top, bottom):
    g = g[int(H * top) : H - int(H * bottom)].astype(np.float32) / 255.0
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / max(float(mag.max()), 1e-6)


def register(ref, img):
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(ref.copy(), img.copy(), win)
    warp = np.array([[1, 0, sx], [0, 1, sy]], dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(ref, img, warp, cv2.MOTION_TRANSLATION,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
    except cv2.error:
        return np.nan, np.nan, np.nan
    return warp[0, 2] * 2, warp[1, 2] * 2, float(cc)  # full-res px


def skyline_top(path, detect_sky, find_horizon_line):
    """Top cut just above the skyline of the API image, None without sky"""
    bgr = cv2.imread(str(path))
    t0 = time.perf_counter()
    rows = find_horizon_line(detect_sky(bgr))
    ms = (time.perf_counter() - t0) * 1e3
    rows = rows[rows >= 0]
    if len(rows) < 0.1 * bgr.shape[1]:
        return None, ms
    top = max(0.0, np.percentile(rows, 10) / bgr.shape[0] - MARGIN)
    return (top if top <= MAX_TOP else -1.0), ms  # -1: skyline too low to trust, fixed cut used


def main(folder, out, n, skyseg_src):
    folder, out = Path(folder), Path(out)
    sys.path.insert(0, str(Path(skyseg_src).resolve()))
    from smoke_localisation.sky import detect_sky, find_horizon_line

    meta = pd.read_csv(folder / "frames.csv")
    meta["ref"] = [folder / f.split("/")[0] / "reference.jpg" for f in meta.file]
    meta = meta[meta.ref.map(Path.exists)].sample(int(n), random_state=0)
    meta["night"] = (pd.to_datetime(meta.recorded_at, format="ISO8601").dt.hour + 3) // 6 % 4 == 0
    tops, ms = {}, []
    for ref in meta.ref.unique():
        tops[ref], t = skyline_top(ref, detect_sky, find_horizon_line)
        ms.append(t)
    rows = []
    for r in meta.itertuples():
        ref_g, img_g = gray(r.ref), gray(folder / r.file)
        if ref_g is None or img_g is None:
            continue
        for top_name, top in (("fixed 45%", FIXED_TOP), ("skyline", tops[r.ref] if (tops[r.ref] or -1) >= 0 else FIXED_TOP)):
            for b in BOTTOMS:
                dx, dy, cc = register(grad(ref_g, top, b), grad(img_g, top, b))
                rows.append({"file": r.file, "night": r.night, "top": top_name, "bottom": b, "top_frac": top,
                             "dx": dx, "dy": dy, "cc": cc})
    res = pd.DataFrame(rows)
    res["ok"] = res.cc >= VALID
    med = res[res.ok].groupby("file")[["dx", "dy"]].median()
    res = res.join(med, on="file", rsuffix="_med")
    res["off"] = np.hypot(res.dx - res.dx_med, res.dy - res.dy_med).where(res.ok)
    table = res.groupby(["top", "bottom"]).agg(
        valid=("ok", "mean"), valid_night=("ok", lambda x: x[res.loc[x.index, "night"]].mean()),
        disagree_3px=("off", lambda e: (e > 3).sum() / max(e.notna().sum(), 1)),
        disagree_median_px=("off", "median"))
    too_low = sum(v == -1.0 for v in tops.values())
    top = pd.Series({k: v for k, v in tops.items() if v is not None and v >= 0})
    text = (f"# Crop: top (fixed 45 % vs skyline) and bottom cut ({len(meta)} frames vs API image)\n\n"
            f"Sky model on {len(tops)} API images: {np.median(ms):.0f} ms median (this machine), "
            f"skyline found and used on {len(top)}, too low (> {MAX_TOP:.0%}) on {too_low}; skyline top cut: median {top.median():.2f}, "
            f"p10 {top.quantile(.1):.2f}, p90 {top.quantile(.9):.2f} of the height; "
            f"below 45 %: {(top > FIXED_TOP).mean():.0%} of poses\n\n{table.to_markdown(floatfmt='.3f')}\n")
    (out / "crop.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:5])

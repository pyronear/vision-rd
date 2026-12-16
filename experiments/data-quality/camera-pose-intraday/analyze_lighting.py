"""Does registration fail because of the time of day (sun direction) or because of the lighting (sun vs overcast)?

Pairs of day frames of the same pose less than 7 days apart (same season), registered with pyro-engine's code.
Each frame gets its UTC hour, its brightness (mean gray below the skyline) and its contrast (std of gray: strong
with direct sun and shadows, weak when overcast). Registration success (cc >= 0.5) is cross-tabulated against the
hour gap and the lighting gap, each with the other held small.

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate --with pillow \
        --with ncnn==1.0.20240410 --with huggingface_hub --with httpx \
        python analyze_lighting.py <pyro-engine checkout> data/alerts data/seasons_report/lighting.md
"""

import importlib.util
import itertools
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("registration", Path(sys.argv[1]) / "pyroengine" / "registration.py")
reg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reg)

DATA = Path(sys.argv[2])
MAX_DAYS = 7
PAIRS_PER_POSE = 600


def run_pose(job):
    pose, rows = job
    from PIL import Image

    top = reg.skyline_top(Image.open(DATA / f"pose_{pose}" / "reference.jpg"))
    frames = []
    for t, file in rows:
        try:
            img = Image.open(DATA / file).convert("RGB")
        except OSError:
            continue
        rgb = np.asarray(img).astype(np.int16)
        if np.max(rgb[:, :, 0] - rgb[:, :, 1]) == 0:  # infrared night frame: the engine skips it
            continue
        gray = np.asarray(img.convert("L"))[int(img.height * top):]
        frames.append((t, reg.prepare(img, top), float(gray.mean()), float(gray.std())))
    pairs = [(a, b) for a, b in itertools.combinations(frames, 2) if abs((a[0] - b[0]).days) < MAX_DAYS]
    random.Random(pose).shuffle(pairs)
    out = []
    for a, b in pairs[:PAIRS_PER_POSE]:
        r = reg.register(a[1], b[1])
        ha, hb = a[0].hour + a[0].minute / 60, b[0].hour + b[0].minute / 60
        out.append({"pose": pose, "ok": r is not None and r[2] >= reg.VALID, "hour_gap": abs(ha - hb), "h": (ha, hb),
                    "hours": tuple(sorted((reg.slot_of(a[0]), reg.slot_of(b[0])))),
                    "bright_ratio": max(a[2], b[2]) / max(min(a[2], b[2]), 1),
                    "contrast_ratio": max(a[3], b[3]) / max(min(a[3], b[3]), 1)})
    return out


def main():
    frames = pd.read_csv(DATA / "frames.csv")
    frames["recorded_at"] = pd.to_datetime(frames.recorded_at, format="ISO8601")
    jobs = [(p, list(zip(g.recorded_at, g.file))) for p, g in frames.groupby("pose_id")
            if (DATA / f"pose_{p}" / "reference.jpg").exists()]
    with Pool() as pool:
        d = pd.DataFrame([r for rs in pool.map(run_pose, jobs) for r in rs])
    d["hour_gap"] = pd.cut(d.hour_gap, [0, 1, 2, 3, 4, 6, 12], right=False)
    d["contrast_gap"] = pd.cut(d.contrast_ratio, [1, 1.15, 1.3, 1.6, 100], right=False,
                               labels=["< 15 %", "15-30 %", "30-60 %", "> 60 %"])
    d["bright_gap"] = pd.cut(d.bright_ratio, [1, 1.15, 1.3, 1.6, 100], right=False,
                             labels=["< 15 %", "15-30 %", "30-60 %", "> 60 %"])

    def rate(x):
        return f"{x.mean():.0%} ({len(x)})"

    # one frame at midday (11-13 h UTC, sun south), the other at any hour
    noon = pd.DataFrame([{"other": int(h[1 - i]), "ok": ok, "contrast_gap": c}
                         for h, ok, c in zip(d.h, d.ok, d.contrast_gap) for i in (0, 1) if 11 <= h[i] < 13])
    similar = d[d.contrast_gap == "< 15 %"]
    close = d[d.hour_gap.cat.codes == 0]
    text = (f"# Time of day vs lighting ({DATA})\n\n{len(d)} pairs of day frames of the same pose, < {MAX_DAYS} days "
            f"apart, {d.pose.nunique()} poses. Cells: share registered (cc >= 0.5) and number of pairs.\n\n"
            "## Hour gap, frames with a similar contrast (< 15 % apart)\n\n"
            + similar.groupby("hour_gap", observed=True).ok.agg(rate).to_frame("registered").to_markdown()
            + "\n\n## Contrast gap, frames less than 1 h apart in time of day\n\n"
            + close.groupby("contrast_gap", observed=True).ok.agg(rate).to_frame("registered").to_markdown()
            + "\n\n## Brightness gap, frames less than 1 h apart in time of day\n\n"
            + close.groupby("bright_gap", observed=True).ok.agg(rate).to_frame("registered").to_markdown()
            + "\n\n## Hour gap x contrast gap\n\n"
            + d.pivot_table(index="hour_gap", columns="contrast_gap", values="ok", aggfunc=rate, observed=True)
            .to_markdown()
            + "\n\n## One frame at 11-13 h UTC, by the hour of the other (UTC), all / similar contrast\n\n"
            + pd.concat([noon.groupby("other").ok.agg(rate).rename("all"),
                         noon[noon.contrast_gap == "< 15 %"].groupby("other").ok.agg(rate).rename("similar contrast")],
                        axis=1).to_markdown()
            + "\n\n## Slots of the two frames (UTC: morning < 10 h, midday 10-14 h, evening >= 14 h)\n\n"
            + d.groupby("hours").ok.agg(rate).to_frame("registered").to_markdown() + "\n")
    Path(sys.argv[3]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()

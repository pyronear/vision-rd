"""Summarise the motion.csv produced on the Pi by measure_on_pi.py.

    uv run --with pandas --with matplotlib report.py motion.csv out/

Writes out/summary.md (per camera/pose/day table + hourly profile) and
out/timelines.png (dx, dy vs time of day). 1 px = 0.042° (54.2° / 1280 px).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MIN_CC = 0.5  # same validity threshold as PR #164
DEG_PER_PX = 54.2 / 1280

d = pd.read_csv(sys.argv[1], dtype={"time": str, "day": str})
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d["t"] = pd.to_datetime(d.day + d.time, format="%Y%m%d%H%M%S")
d["hour"] = d.t.dt.hour + d.t.dt.minute / 60
d["valid"] = d.cc >= MIN_CC
d["series"] = d.camera.str.split(".").str[-1] + "_p" + d.pose.astype(str)

rows = []
for (series, day), g in d.groupby(["series", "day"]):
    v = g[g.valid].sort_values("t")
    # offsets vs the day's median position, so the reference frame choice drops out
    off = np.hypot(v.dx - v.dx.median(), v.dy - v.dy.median())
    step = np.hypot(v.dx.diff(), v.dy.diff()).dropna()
    rows.append(dict(
        series=series, day=day, n=len(g), valid_pct=round(100 * g.valid.mean(), 1),
        off_med=off.median(), off_p95=off.quantile(0.95), off_max=off.max(),
        dx_range=v.dx.quantile(0.95) - v.dx.quantile(0.05),
        dy_range=v.dy.quantile(0.95) - v.dy.quantile(0.05),
        step_med=step.median(), step_p95=step.quantile(0.95),
        jumps_gt2px=int((step > 2).sum()), jumps_gt5px=int((step > 5).sum()),
    ))  # fmt: skip
t = pd.DataFrame(rows).round(2)
t.to_csv(out / "per_series_day.csv", index=False)

v = d[d.valid].copy()
med = v.groupby(["series", "day"])[["dx", "dy"]].transform("median")
v["rdx"], v["rdy"] = v.dx - med.dx, v.dy - med.dy
hourly = v.groupby(v.t.dt.hour)[["rdx", "rdy"]].median().round(2)
hourly["valid_pct"] = (100 * d.groupby(d.t.dt.hour).valid.mean()).round(1)
hourly["n"] = d.groupby(d.t.dt.hour).size()

off = np.hypot(v.rdx, v.rdy)
step = v.sort_values("t").groupby(["series", "day"])[["dx", "dy"]].diff()
step = np.hypot(step.dx, step.dy).dropna()
with open(out / "summary.md", "w") as f:
    f.write(f"{len(d)} frames, {d.series.nunique()} camera/pose series, days {sorted(d.day.unique())}\n\n")
    f.write(f"valid (cc >= {MIN_CC}): {100 * d.valid.mean():.1f} %\n\n")
    f.write(f"offset vs day median: median {off.median():.2f} px, p95 {off.quantile(.95):.2f} px, "
            f"p99 {off.quantile(.99):.2f} px, max {off.max():.1f} px "
            f"(p95 = {off.quantile(.95) * DEG_PER_PX:.3f}°)\n\n")
    f.write(f"frame-to-frame step: median {step.median():.2f} px, p95 {step.quantile(.95):.2f} px, "
            f"steps > 2 px: {(step > 2).sum()}, > 5 px: {(step > 5).sum()}\n\n")
    f.write("## Per series and day (px)\n\n" + t.to_markdown(index=False) + "\n\n")
    f.write("## Hourly median offset vs day median (px)\n\n" + hourly.to_markdown() + "\n")

series = sorted(d.series.unique())
fig, ax = plt.subplots(len(series), 2, figsize=(12, 2 * len(series)), sharex=True, squeeze=False)
for i, s in enumerate(series):
    for day, g in v[v.series == s].groupby("day"):
        for j, c in enumerate(["rdx", "rdy"]):
            ax[i, j].plot(g.hour, g[c], ".", ms=2, label=day)
    ax[i, 0].set_ylabel(s, fontsize=8)
    for j in range(2):
        ax[i, j].set_ylim(-5, 5)
        ax[i, j].axhline(0, c="k", lw=0.5)
ax[0, 0].set_title("dx vs day median (px)")
ax[0, 1].set_title("dy vs day median (px)")
ax[0, 1].legend(fontsize=7, markerscale=4)
ax[-1, 0].set_xlabel("hour")
ax[-1, 1].set_xlabel("hour")
fig.tight_layout()
fig.savefig(out / "timelines.png", dpi=110)
print((out / "summary.md").read_text())

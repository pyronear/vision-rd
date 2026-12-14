"""Rolling reference: start from the API pose image, replace it step by step.

For each pose, frames in time order. Each frame is registered against the current
reference; it is corrected if cc >= VALID (offset to the API image = offset of the
reference + offset to it). If cc >= the update threshold, it becomes the new
reference. Scored for several thresholds:
- valid: share of frames corrected,
- error: |chained offset - direct offset to the API image|, on frames whose direct
  registration is confident (cc >= 0.7), taken from analyze_seasons.py's output,
- updates: how many times the reference changed.

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate \
        python simulate_rolling.py data/alerts_all data/seasons_report
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_references import VALID, prepare, register

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.01)  # 1.01: never update (API image only)


def run_pose(args):
    folder, rows = args
    rows = rows.reset_index(drop=True)
    imgs = [prepare(folder / f) for f in rows.file]
    api = prepare(folder / rows.file[0].split("/")[0] / "reference.jpg")
    out = []
    for thr in THRESHOLDS:
        ref, off, updates = api, np.zeros(2), 0
        for i, g in enumerate(imgs):
            dx, dy, cc = register(ref, g)
            ok = cc >= VALID
            out.append({"thr": thr, "i": i, "t": rows.t[i], "ok": ok, "dx": off[0] + dx if ok else np.nan,
                        "dy": off[1] + dy if ok else np.nan, "updates": updates})
            if cc >= thr:
                ref, off, updates = g, off + (dx, dy), updates + 1
    return pd.DataFrame(out).assign(pose_id=rows.pose_id[0])


def main(folder, seasons):
    folder, seasons = Path(folder), Path(seasons)
    meta = pd.read_csv(folder / "frames.csv")
    meta["t"] = pd.to_datetime(meta.recorded_at, format="ISO8601", utc=True)
    meta = meta.sort_values("t")
    jobs = [(folder, g) for _, g in meta.groupby("pose_id") if len(g) >= 12]
    with ProcessPoolExecutor(8) as ex:
        sim = pd.concat(ex.map(run_pose, jobs), ignore_index=True)
    reg = pd.read_csv(seasons / "registrations.csv")
    truth = reg[(reg.ref == "api") & (reg.cc >= 0.7)][["pose_id", "i", "dx", "dy"]]
    sim = sim.merge(truth, on=["pose_id", "i"], how="left", suffixes=("", "_api"))
    sim["err"] = np.hypot(sim.dx - sim.dx_api, sim.dy - sim.dy_api)
    sim["night"] = (pd.to_datetime(sim.t, utc=True).dt.hour + 3) // 6 % 4 == 0
    sim.to_csv(seasons / "rolling.csv", index=False)
    per_pose = sim.groupby(["thr", "pose_id"]).ok.mean().groupby("thr").quantile([0.25, 0.5]).unstack()
    table = sim.groupby("thr").agg(
        valid=("ok", "mean"),
        valid_night=("ok", lambda s: s[sim.loc[s.index, "night"]].mean()),
        err_median=("err", "median"), err_p95=("err", lambda e: e.quantile(0.95)),
        err_over_3px=("err", lambda e: (e.dropna() > 3).mean()),
        updates_per_pose=("updates", lambda u: u.groupby(sim.loc[u.index, "pose_id"]).max().median()),
    ).join(per_pose.rename(columns={0.25: "pose_p25", 0.5: "pose_median"}))
    table.index = [("never (API only)" if t > 1 else f"cc >= {t}") for t in table.index]
    text = ("# Rolling reference from the API pose image\n\nUpdate threshold vs results "
            f"({sim[sim.thr == THRESHOLDS[0]].shape[0]} frames). Error vs direct API registration "
            "(cc >= 0.7), px.\n\n" + table.to_markdown(floatfmt=".2f") + "\n")
    (seasons / "rolling.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])

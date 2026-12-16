"""Does one reference image per pose hold all year and all day, or must it be refreshed?

Frames are tagged with a 6 h slot (0 night 21-03, 1 morning 03-09, 2 midday 09-15,
3 evening 15-21, UTC). For every pose, every frame is registered against the API
pose image and against one frame per (month, slot) (closest to the 15th). A frame
is never scored against itself. Answers:
- API image validity by month and by slot,
- validity vs month gap (same slot) and vs slot (same month): seasons vs time of day,
- per pose: API image, best single reference, reference of the same month and slot,
  reference one month older,
- error of chaining monthly midday references back to the API image (refresh drift).

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate \
        python analyze_seasons.py data/alerts_all data/seasons_report
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_references import VALID, prepare, register


def slot_of(t):
    return (t.dt.hour + 3) // 6 % 4


def run_pose(args):
    folder, rows = args
    rows = rows.reset_index(drop=True)
    imgs = [prepare(folder / f) for f in rows.file]
    refs = {"api": (prepare(folder / rows.file[0].split("/")[0] / "reference.jpg"), -1)}
    for (m, s), g in rows.groupby([rows.t.dt.tz_localize(None).dt.to_period("M"), slot_of(rows.t)]):
        k = (g.t.dt.day - 15).abs().idxmin()
        refs[f"{m}|{s}"] = (imgs[k], k)
    out = []
    for name, (ref, k) in refs.items():
        for i, g in enumerate(imgs):
            if i != k:
                out.append({"i": i, "ref": name, **dict(zip(("dx", "dy", "cc"), register(ref, g)))})
    months = sorted(k for k in refs if k.endswith("|2"))
    chain, cum = [], np.zeros(2)
    for prev, cur in zip(["api"] + months, months):
        dx, dy, cc = register(refs[prev][0], refs[cur][0])
        cum = cum + (dx, dy) if cc >= VALID else cum * np.nan
        ddx, ddy, dcc = register(refs["api"][0], refs[cur][0])
        chain.append({"month": cur, "step_cc": cc, "chain_dx": cum[0], "chain_dy": cum[1],
                      "direct_dx": ddx, "direct_dy": ddy, "direct_cc": dcc})
    reg = pd.DataFrame(out).merge(rows[["camera_id", "pose_id", "t"]], left_on="i", right_index=True)
    return reg, pd.DataFrame(chain).assign(pose_id=rows.pose_id[0])


def main(folder, out):
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(folder / "frames.csv")
    meta["t"] = pd.to_datetime(meta.recorded_at, format="ISO8601", utc=True)
    meta = meta.sort_values("t")
    if (out / "registrations.csv").exists():  # ponytail: delete the folder to recompute
        reg = pd.read_csv(out / "registrations.csv")
        reg["t"] = pd.to_datetime(reg.t, utc=True)
        chain = pd.read_csv(out / "chain.csv")
    else:
        jobs = [(folder, g) for _, g in meta.groupby("pose_id") if len(g) >= 12]
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(run_pose, jobs))
        reg = pd.concat([r for r, _ in res], ignore_index=True)
        chain = pd.concat(c for _, c in res)
        reg.to_csv(out / "registrations.csv", index=False)
        chain.to_csv(out / "chain.csv", index=False)

    reg["ok"] = reg.cc >= VALID
    reg["fmonth"] = reg.t.dt.tz_localize(None).dt.to_period("M")
    reg["fslot"] = slot_of(reg.t)
    api = reg[reg.ref == "api"]
    by_month = api.pivot_table(index="fmonth", columns="fslot", values="ok", aggfunc="mean")
    by_month["frames"] = api.groupby("fmonth").size()
    m = reg[reg.ref != "api"].copy()
    m[["rmonth", "rslot"]] = m.ref.str.split("|", expand=True)
    m["rslot"] = m.rslot.astype(int)
    m["sgap"] = (m.fmonth - pd.PeriodIndex(m.rmonth, freq="M")).apply(lambda x: x.n)
    same_slot = m[m.rslot == m.fslot]
    by_gap = same_slot.groupby(same_slot.sgap.abs()).ok.agg(pairs="size", valid="mean")
    same_month = m[m.sgap == 0]
    by_slot = same_month.pivot_table(index="rslot", columns="fslot", values="ok", aggfunc="mean")
    per_pose = pd.DataFrame({
        "frames": api.groupby("pose_id").size(),
        "api_ref": api.groupby("pose_id").ok.mean(),
        "best_single_ref": m.groupby(["pose_id", "ref"]).ok.mean().groupby("pose_id").max(),
        "same_month_slot": same_slot[same_slot.sgap == 0].groupby("pose_id").ok.mean(),
        "month_older_same_slot": same_slot[same_slot.sgap == 1].groupby("pose_id").ok.mean(),
    })
    # production-like: API image + references of strictly earlier months, any slot
    past = m[pd.PeriodIndex(m.rmonth, freq="M") < m.fmonth]
    bank = pd.concat([past, api]).groupby(["pose_id", "i"]).ok.any().rename("bank")
    both = api.set_index(["pose_id", "i"]).ok.rename("api").to_frame().join(bank).fillna(False)
    per_pose["api_plus_past_months"] = both.groupby("pose_id").bank.mean()
    c = chain.dropna(subset=["chain_dx"])
    c = c[c.direct_cc >= VALID].copy()
    err = np.hypot(c.chain_dx - c.direct_dx, c.chain_dy - c.direct_dy)
    c["months"] = pd.cut(c.groupby("pose_id").cumcount() + 1, [0, 3, 6, 9, 14])
    by_len = err.groupby(c.months, observed=True).agg(["size", "median", "max"])
    with (out / "summary.md").open("w") as f:
        f.write("# One reference all year and all day?\n\nSlots (UTC): 0 night 21-03, 1 morning 03-09, "
                "2 midday 09-15, 3 evening 15-21.\n\n## API pose image: validity by month and slot\n\n")
        f.write(by_month.to_markdown(floatfmt=".2f") + "\n\n## Same slot: validity vs month gap\n\n")
        f.write(by_gap.to_markdown(floatfmt=".2f") + "\n\n## Same month: reference slot (rows) vs frame slot (columns)\n\n")
        f.write(by_slot.to_markdown(floatfmt=".2f") + "\n\n## Per pose (median over poses)\n\n")
        f.write(per_pose.describe().loc[["count", "25%", "50%", "75%"]].to_markdown(floatfmt=".2f") + "\n\n")
        f.write(f"All frames: API image {both.api.mean():.2f}, API image + earlier monthly refs "
                f"{both.bank.mean():.2f} (n={len(both)})\n\n## Chained monthly refs vs direct, by chain length\n\n")
        f.write(by_len.to_markdown(floatfmt=".2f") + "\n\n")
        f.write(f"Chained monthly midday refs vs direct to API image (n={len(err)}): "
                f"median {err.median():.2f} px, p95 {err.quantile(.95):.2f} px, max {err.max():.2f} px\n")
    per_pose.to_csv(out / "per_pose.csv")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:3])

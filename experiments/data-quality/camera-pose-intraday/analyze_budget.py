"""How many reference images per pose are worth keeping, given how often the camera moves?

Reuses registrations.csv from analyze_seasons.py (every frame vs the API image and vs one
frame per month and 6 h slot). For each bank policy (which slots, how many past refs per
slot), simulated causally per pose:
- a ref joins the bank only if it registers (cc >= 0.5) on the API image or an earlier
  member; its offset to the API image is chained through the member it matched best,
- a frame is corrected if its best cc over the bank is >= 0.5.
Motion: the frame's offset to the API image (best of the full bank); frames no bank can
correct take the offset of the nearest corrected frame of the pose within 30 days.
Offsets > 100 px are pose changes (reference redone) and counted apart.
Risk at tolerance T = frame not corrected AND moved by more than T px.

    uv run --no-project --with numpy --with pandas --with tabulate \
        python analyze_budget.py data/alerts_all data/seasons_report
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_references import VALID

SLOTS = {"midday": [2], "midday+night": [2, 0], "4 slots": [0, 1, 2, 3]}
KEEP = (1, 2, 3, 6, 12)
TOL = (2, 5, 10)
POSE_CHANGE = 100


def slot_of(t):
    return (t.dt.hour + 3) // 6 % 4


def simulate(rows, reg, slots, keep):
    """rows: frames of one pose (index = i). reg: indexed by (i, ref). Returns per-frame ok, dx, dy."""
    refs = rows.groupby([rows.t.dt.tz_localize(None).dt.to_period("M"), slot_of(rows.t)])
    refs = sorted(((g.t.dt.day - 15).abs().idxmin(), f"{m}|{s}", s) for (m, s), g in refs)
    refs = [(rows.t[k], k, name, s) for k, name, s in refs if s in slots]
    refs.sort()
    off = {"api": np.zeros(2)}
    members = []  # (t, name, slot)

    def bank(t):
        past = [m for m in members if m[0] < t]
        kept = [m for s in slots for m in [m for m in past if m[2] == s][-keep:]]
        return ["api"] + [m[1] for m in kept]

    def best(i, names):
        c = reg.loc[[(i, n) for n in names if (i, n) in reg.index]].dropna(subset=["cc"])
        if c.empty:
            return None
        r = c.cc.idxmax()
        return r[1], c.loc[r]

    for t, k, name, s in refs:
        b = best(k, bank(t))
        if b and b[1].cc >= VALID:
            off[name] = off[b[0]] + (b[1].dx, b[1].dy)
            members.append((t, name, s))
    out = []
    for i, t in rows.t.items():
        b = best(i, bank(t))
        ok = bool(b) and b[1].cc >= VALID
        d = off[b[0]] + (b[1].dx, b[1].dy) if ok else (np.nan, np.nan)
        out.append((i, ok, *d))
    return pd.DataFrame(out, columns=["i", "ok", "dx", "dy"]).set_index("i")


def main(folder, seasons):
    folder, seasons = Path(folder), Path(seasons)
    meta = pd.read_csv(folder / "frames.csv")
    meta["t"] = pd.to_datetime(meta.recorded_at, format="ISO8601", utc=True)
    meta = meta.sort_values("t")
    reg = pd.read_csv(seasons / "registrations.csv").set_index(["pose_id", "i", "ref"]).sort_index()
    policies = [("API only", [], 0)] + [(f"{n}, last {k}", s, k) for n, s in SLOTS.items() for k in KEEP]
    res = []
    for pose, rows in meta.groupby("pose_id"):
        if len(rows) < 12 or pose not in reg.index.get_level_values(0):
            continue
        rows = rows.reset_index(drop=True)
        r = reg.loc[pose]
        for name, s, k in policies:
            sim = simulate(rows, r, s, k).assign(policy=name, size=1 + len(s) * k, pose_id=pose,
                                                 t=rows.t, night=slot_of(rows.t) == 0)
            res.append(sim)
    res = pd.concat(res)
    full = res[res.policy == "4 slots, last 12"].reset_index()
    full["shift"] = np.hypot(full.dx, full.dy)
    # uncorrectable frames: offset of the nearest corrected frame of the pose within 30 days
    full = full.sort_values("t")
    known = full.dropna(subset=["shift"])[["pose_id", "t", "shift"]].rename(columns={"shift": "near"})
    full = pd.merge_asof(full, known, on="t", by="pose_id", direction="nearest",
                         tolerance=pd.Timedelta("30D"))
    full["shift"] = full["shift"].fillna(full.near)
    shift = full.set_index(["pose_id", "i"])["shift"]
    # does the offset change over time, or is it a fixed offset of an old API image?
    f = full.dropna(subset=["dx"])
    f = f[np.hypot(f.dx, f.dy) <= POSE_CHANGE].sort_values(["pose_id", "t"])
    g = f.groupby("pose_id")
    change = pd.DataFrame({
        "vs_pose_median": np.hypot(f.dx - g.dx.transform("median"), f.dy - g.dy.transform("median")),
        "vs_previous_frame": np.hypot(g.dx.diff(), g.dy.diff())})
    res = res.reset_index().join(shift, on=["pose_id", "i"])
    res = res[~(res["shift"] > POSE_CHANGE)]  # pose changes: reference redone, not a correction case
    table = res.groupby(["policy", "size"], sort=False).agg(
        corrected=("ok", "mean"), corrected_night=("ok", lambda x: x[res.loc[x.index, "night"]].mean()))
    for T in TOL:
        table[f"risk_moved_>{T}px"] = res.assign(r=~res.ok & (res["shift"] > T)).groupby(
            ["policy", "size"], sort=False).r.mean()
    table["unknown_shift"] = res.assign(r=~res.ok & res["shift"].isna()).groupby(
        ["policy", "size"], sort=False).r.mean()
    table = table.reset_index().sort_values(["size", "corrected"])
    sh = shift[shift <= POSE_CHANGE].dropna()
    motion = pd.Series({f"> {T} px": (sh > T).mean() for T in (1, 2, 5, 10, 20, 50)})
    per_pose = sh.groupby("pose_id").apply(lambda x: (x > 5).mean())
    text = (f"# Bank size vs corrected frames\n\nFrames {len(sh)} (pose changes > {POSE_CHANGE} px "
            f"excluded: {(shift > POSE_CHANGE).mean():.1%}).\n\n## How often the camera is off its API image\n\n"
            f"{motion.to_frame('frames').to_markdown(floatfmt='.3f')}\n\n"
            f"Offset change (corrected frames, px): share above threshold\n\n"
            f"{pd.DataFrame({f'> {T} px': (change > T).mean() for T in (1, 2, 5, 10, 20)}).T.to_markdown(floatfmt='.3f')}\n\n"
            f"Poses with no frame > 5 px: {(per_pose == 0).mean():.0%}; poses with > 50 % of frames > 5 px: "
            f"{(per_pose > .5).mean():.0%}\n\n## Policies\n\n"
            f"{table.to_markdown(index=False, floatfmt='.3f')}\n")
    (seasons / "budget.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])

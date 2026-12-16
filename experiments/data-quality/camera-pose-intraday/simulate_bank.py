"""Does the production reference bank record false positions over time, compared with the reference image only?

Replays pyro-engine's ReferenceBank (pyroengine/registration.py) on the alert frames of each pose, in time order,
from the pose's API image (the anchor). Each frame is first measured, then offered to the bank as a patrol frame
(once a day per slot, as in production). Infrared night frames are left out, as the engine skips them. "Reference only" is the frame registered on the anchor alone.
Truth: anchor registration with cc >= 0.7. The "others" estimate leaves the anchor out, to see the error of the
slot references even when the anchor matches.

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate --with pillow \
        --with ncnn==1.0.20240410 --with huggingface_hub --with httpx \
        python simulate_bank.py <pyro-engine checkout> data/alerts_all data/seasons_report/bank_year
"""

import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# registration.py alone: the pyroengine package imports the detector
_spec = importlib.util.spec_from_file_location("registration", Path(sys.argv[1]) / "pyroengine" / "registration.py")
reg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reg)

DATA = Path(sys.argv[2])
TRUTH = 0.7
# camera coordinates are not in the downloaded data: a point in the middle of the sites (sun times within ~25 min)
SITE = (49.0, 3.5)


def best(regs, refs, names):
    out = None
    for name in names:
        r = regs[name]
        if r is not None and r[2] >= reg.VALID and (out is None or r[2] > out[2]):
            out = (refs[name].offset[0] + r[0], refs[name].offset[1] + r[1], r[2])
    return out


def run_pose(job):
    pose, rows = job
    from PIL import Image

    anchor = Image.open(DATA / f"pose_{pose}" / "reference.jpg")
    anchor.load()
    bank = reg.ReferenceBank("ref", anchor)
    w, h = anchor.size
    out = []
    for t, file in rows:
        try:
            frame = Image.open(DATA / file)
            frame.load()
        except OSError:
            continue
        rgb = np.asarray(frame.convert("RGB")).astype(np.int16)
        if np.max(rgb[:, :, 0] - rgb[:, :, 1]) == 0:  # infrared night frame: the engine skips it
            continue
        img = reg.prepare(frame, bank.top)
        regs = {name: reg.register(ref.img, img) for name, ref in bank.refs.items()}
        rec = {"pose": pose, "t": t, "refs": len(bank.refs)}
        others = [n for n in regs if n != "anchor"]
        for kind, r in (("direct", best(regs, bank.refs, ["anchor"])),
                        ("bank", best(regs, bank.refs, list(regs))),
                        ("others", best(regs, bank.refs, others))):
            if r is not None:
                rec.update({f"{kind}_dx": r[0] * w, f"{kind}_dy": r[1] * h, f"{kind}_cc": r[2]})
        out.append(rec)
        # sparse frames: each one stands for its closest slot, taken at the slot's time (t is UTC)
        times = reg.slot_times(t.date(), *SITE)
        bank.refresh(frame, min(times.values(), key=lambda s: abs(s - t.tz_localize("UTC"))), *SITE)
    return out


def main():
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(DATA / "frames.csv")
    frames["recorded_at"] = pd.to_datetime(frames.recorded_at, format="ISO8601")
    frames = frames.sort_values("recorded_at")
    frames = frames[[(DATA / f"pose_{p}" / "reference.jpg").exists() for p in frames.pose_id]]
    jobs = [(pose, list(zip(g.recorded_at, g.file))) for pose, g in frames.groupby("pose_id") if len(g) >= 5]
    with Pool() as pool:
        res = pd.DataFrame([r for rs in pool.map(run_pose, jobs) for r in rs])
    res.to_csv(out_dir / "bank.csv", index=False)
    for kind in ("direct", "bank", "others"):
        if f"{kind}_cc" not in res:
            res[[f"{kind}_dx", f"{kind}_dy", f"{kind}_cc"]] = float("nan")
    res["month"] = ((res.t - res.groupby("pose").t.transform("min")).dt.days // 30).clip(upper=12)
    truth = res[res.direct_cc >= TRUTH].copy()
    for kind in ("bank", "others"):
        truth[f"{kind}_err"] = ((truth[f"{kind}_dx"] - truth.direct_dx) ** 2
                                + (truth[f"{kind}_dy"] - truth.direct_dy) ** 2) ** 0.5
    by = truth.groupby("month").agg(
        frames=("pose", "size"),
        bank_err_p50=("bank_err", "median"), bank_err_p95=("bank_err", lambda x: x.quantile(0.95)),
        bank_over_3px=("bank_err", lambda x: (x > 3).mean()),
        others_n=("others_err", "count"),
        others_err_p50=("others_err", "median"), others_err_p95=("others_err", lambda x: x.quantile(0.95)),
        others_over_3px=("others_err", lambda x: (x.dropna() > 3).mean()))
    text = (f"# Reference bank vs reference image only, replayed in time order ({DATA})\n\n"
            f"{res.pose.nunique()} poses, {len(res)} frames. Measured: reference only {(res.direct_cc >= reg.VALID).mean():.1%}, "
            f"bank {(res.bank_cc >= reg.VALID).mean():.1%}.\n\n"
            f"Error vs the reference image (frames where it matches with cc >= {TRUTH}), px at full resolution, "
            "by months since the pose's first frame:\n\n" + by.round(2).to_markdown() + "\n")
    (out_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

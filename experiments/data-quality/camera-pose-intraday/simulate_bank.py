"""Does the production reference bank record false positions over time, compared with the reference image only?

Replays pyro-engine's ReferenceBank (pyroengine/registration.py) on the alert frames of each pose, in time order,
from the pose's API image (the anchor). Each frame is first measured, then offered to the bank as a patrol frame
(at most once a day per 6 h slot, as in production). Variants refuse references more than 1 or 2 registrations
away from the anchor, so that a wrong link cannot be passed on.
"Reference only" is the frame registered on the anchor alone. Truth: anchor registration with cc >= 0.7. The
chained estimate uses only the bank's other references, and the deep one only references 2 or more registrations
away from the anchor, to see how chains drift even when the anchor matches.

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate --with pillow \
        --with ncnn==1.0.20240410 --with huggingface_hub --with httpx \
        python simulate_bank.py <pyro-engine checkout> data/alerts data/seasons_report/bank_dense
"""

import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

# registration.py alone: the pyroengine package imports the detector
_spec = importlib.util.spec_from_file_location("registration", Path(sys.argv[1]) / "pyroengine" / "registration.py")
reg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reg)
DIRECT, VALID, ReferenceBank, prepare, register, slot_of = (
    reg.DIRECT, reg.VALID, reg.ReferenceBank, reg.prepare, reg.register, reg.slot_of)

DATA = Path(sys.argv[2])
MAX_HOPS = {"max 1 hop": 1, "max 2 hops": 2}
MODES = ("production", *MAX_HOPS)


def best(regs, refs, skip=()):
    out = None
    for name, r in regs.items():
        if name not in skip and r is not None and r[2] >= VALID and (out is None or r[2] > out[2]):
            ref = refs[name]
            out = (ref.offset[0] + r[0], ref.offset[1] + r[1], r[2], ref.hops)
    return out


def run_pose(job):
    pose, rows, mode = job
    from PIL import Image

    anchor = Image.open(DATA / f"pose_{pose}" / "reference.jpg")
    anchor.load()
    bank = ReferenceBank("ref", anchor)
    w, h = anchor.size
    out = []
    for k, (t, file) in enumerate(rows):
        try:
            frame = Image.open(DATA / file)
            frame.load()
        except OSError:
            continue
        img = prepare(frame, bank.top)
        regs = {name: register(ref.img, img) for name, ref in bank.refs.items()}
        rec = {"pose": pose, "t": t, "refs": len(bank.refs)}
        for kind, r in (("direct", best(regs, bank.refs, skip=[n for n in regs if n != "anchor"])),
                        ("bank", best(regs, bank.refs)),
                        ("chained", best(regs, bank.refs, skip=["anchor"])),
                        ("deep", best(regs, bank.refs, skip=[n for n, ref in bank.refs.items() if ref.hops < 2]))):
            if r is not None:
                rec.update({f"{kind}_dx": r[0] * w, f"{kind}_dy": r[1] * h, f"{kind}_cc": r[2], f"{kind}_hops": r[3]})
        out.append(rec)
        bank.refresh(frame, pd.Timestamp.combine(t.date(), t.time()).replace(hour=slot_of(t) * 6))
        if mode in MAX_HOPS:  # refuse a reference linked too far from the anchor
            bank.refs = {n: ref for n, ref in bank.refs.items() if ref.hops <= MAX_HOPS[mode]}
    return out


def main():
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(DATA / "frames.csv")
    frames["recorded_at"] = pd.to_datetime(frames.recorded_at, format="ISO8601")
    frames = frames.sort_values("recorded_at")
    frames = frames[[(DATA / f"pose_{p}" / "reference.jpg").exists() for p in frames.pose_id]]
    jobs = [(pose, list(zip(g.recorded_at, g.file)), mode)
            for mode in MODES for pose, g in frames.groupby("pose_id") if len(g) >= 5]
    with Pool() as pool:
        results = pool.map(run_pose, jobs)
    lines = [f"# Reference bank vs reference image only, replayed in time order ({DATA})\n"]
    for mode in MODES:
        res = pd.DataFrame([r for job, rs in zip(jobs, results) if job[2] == mode for r in rs])
        res.to_csv(out_dir / f"{mode}.csv", index=False)
        res["month"] = ((res.t - res.groupby("pose").t.transform("min")).dt.days // 30).clip(upper=12)
        truth = res[res.direct_cc >= DIRECT].copy()
        for kind in ("bank", "chained", "deep"):
            if f"{kind}_dx" not in truth:  # no reference that far from the anchor
                truth[[f"{kind}_dx", f"{kind}_dy", f"{kind}_hops"]] = float("nan")
            truth[f"{kind}_err"] = ((truth[f"{kind}_dx"] - truth.direct_dx) ** 2
                                    + (truth[f"{kind}_dy"] - truth.direct_dy) ** 2) ** 0.5
        lines.append(f"\n## Refresh: {mode}\n\n{res.pose.nunique()} poses, {len(res)} frames. "
                     f"Measured: reference only {(res.direct_cc >= VALID).mean():.1%}, "
                     f"bank {(res.bank_cc >= VALID).mean():.1%}.\n")
        by = truth.groupby("month").agg(
            frames=("pose", "size"),
            bank_err_p50=("bank_err", "median"), bank_err_p95=("bank_err", lambda x: x.quantile(0.95)),
            bank_over_3px=("bank_err", lambda x: (x > 3).mean()),
            chained_n=("chained_err", "count"),
            chained_err_p50=("chained_err", "median"), chained_err_p95=("chained_err", lambda x: x.quantile(0.95)),
            chained_over_3px=("chained_err", lambda x: (x.dropna() > 3).mean()),
            chained_hops_max=("chained_hops", "max"))
        lines.append("Error vs the reference image (frames where it matches with cc >= 0.7), px at full resolution, "
                     "by months since the pose's first frame:\n\n" + by.round(2).to_markdown() + "\n")
        deep = truth.dropna(subset=["deep_err"]).groupby("deep_hops").deep_err.agg(
            frames="size", err_p50="median", err_p95=lambda x: x.quantile(0.95), over_3px=lambda x: (x > 3).mean(),
            over_5px=lambda x: (x > 5).mean())
        lines.append("\nSame frames measured only through references 2+ registrations from the anchor, by hops:\n\n"
                     + deep.round(2).to_markdown() + "\n")
        hops = res.groupby("month").bank_hops.agg(["mean", "max"]).round(1)
        lines.append("\nHops of the reference used by the bank:\n\n" + hops.to_markdown() + "\n")
    (out_dir / "summary.md").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()

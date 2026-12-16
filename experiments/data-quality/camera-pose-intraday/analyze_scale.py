"""Registration quality and cost vs image size.

A random sample of alert frames is registered on the API image of its pose at several
scales of the 1280x720 frame. Truth: full resolution where cc >= 0.7. Reports valid rate,
agreement with truth and time per registration (prepare + register, one core).

    uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate \
        python analyze_scale.py data/alerts_all data/seasons_report 800
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import analyze_references as ar

SCALES = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)


def run(args):
    cv2.setNumThreads(1)
    folder, file = args
    out = []
    for s in SCALES:
        ar.SCALE = s  # prepare/register read the module global
        t0 = time.perf_counter()
        ref = ar.prepare(folder / file.split("/")[0] / "reference.jpg")
        img = ar.prepare(folder / file)
        dx, dy, cc = ar.register(ref, img)
        out.append({"file": file, "scale": s, "dx": dx, "dy": dy, "cc": cc,
                    "ms": (time.perf_counter() - t0) * 1e3})
    return out


def main(folder, out, n):
    folder, out = Path(folder), Path(out)
    meta = pd.read_csv(folder / "frames.csv")
    meta = meta[[(folder / f.split("/")[0] / "reference.jpg").exists() for f in meta.file]]
    files = meta.sample(int(n), random_state=0).file
    with ProcessPoolExecutor(8) as ex:
        res = pd.DataFrame([r for rs in ex.map(run, [(folder, f) for f in files]) for r in rs])
    truth = res[(res.scale == 1.0) & (res.cc >= 0.7)].set_index("file")[["dx", "dy"]]
    res = res.join(truth, on="file", rsuffix="_t")
    res["err"] = np.hypot(res.dx - res.dx_t, res.dy - res.dy_t).where(res.cc >= ar.VALID)
    table = res.groupby("scale").agg(
        width=("scale", lambda s: int(1280 * s.iloc[0])), valid=("cc", lambda c: (c >= ar.VALID).mean()),
        err_median=("err", "median"), err_p95=("err", lambda e: e.quantile(.95)),
        err_over_3px=("err", lambda e: (e > 3).sum() / e.notna().sum()), ms=("ms", "median"))
    text = (f"# Registration vs image size ({len(files)} frames vs API image, truth = full res cc >= 0.7, "
            f"n truth {len(truth)})\n\n{table.to_markdown(floatfmt='.3f')}\n")
    res.to_csv(out / "scale.csv", index=False)
    (out / "scale.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:4])

"""Half vs full resolution: speed and shift agreement, on a sample of the USB frames.

Same registration as measure_on_pi.py, run at SCALE 0.5 and 1.0 on every STEP-th
frame of each <day>/<ip>_<pose> folder. Times include JPEG decode. One CSV row per frame.

    docker exec -i engine nice -n 19 python - /usr/src/app/mnt/usb/frames/save < compare_scale_on_pi.py
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CROP_TOP = 0.45
STEP = 30


def prepare(path, scale):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = gray[int(gray.shape[0] * CROP_TOP) :, :].astype(np.float32) / 255.0
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / max(float(mag.max()), 1e-6)


def register(ref, img, scale):
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(ref, img, win)
    warp = np.array([[1, 0, sx], [0, 1, sy]], dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(ref, img, warp, cv2.MOTION_TRANSLATION, crit, None, 5)
    except cv2.error:
        return np.nan, np.nan, np.nan
    return warp[0, 2] / scale, warp[1, 2] / scale, cc


def main(root):
    out = csv.writer(sys.stdout)
    out.writerow(["day", "camera", "pose", "time", "scale", "dx", "dy", "cc", "seconds"])
    for pose_dir in sorted(Path(root).glob("*/*_*")):
        cam, pose = pose_dir.name.rsplit("_", 1)
        files = sorted(pose_dir.glob("*.jpg"))
        if not files:
            continue
        for scale in (0.5, 1.0):
            ref = prepare(files[len(files) // 2], scale)
            for f in files[::STEP]:
                t0 = time.perf_counter()
                dx, dy, cc = register(ref, prepare(f, scale), scale)
                dt = time.perf_counter() - t0
                out.writerow([pose_dir.parent.name, cam, pose, f.stem.split("-")[1], scale,
                              f"{dx:.3f}", f"{dy:.3f}", f"{cc:.3f}", f"{dt:.4f}"])
            sys.stdout.flush()
        print(f"done {pose_dir}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])

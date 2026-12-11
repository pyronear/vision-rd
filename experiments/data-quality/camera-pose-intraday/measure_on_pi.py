"""Measure intra-day camera motion from the frames saved on a Pi's USB key.

Runs on the Pi inside the engine container (it has cv2 + numpy), so images never
leave the site. Same registration as PR #164 (phase-correlation seed + gradient
ECC, translation only, 45 % terrain crop), on half-resolution frames to keep the
Pi's CPU free; shifts are reported in full-resolution pixels. For each
<day>/<ip>_<pose> folder, every frame is registered against the middle frame of
that day (dx, dy, cc). Prints one CSV row per frame.

    ssh pi@<site> 'sudo docker exec -i engine nice -n 19 python - \
        /usr/src/app/mnt/usb/frames/save' < measure_on_pi.py > motion.csv
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

CROP_TOP = 0.45
SCALE = 0.5  # ponytail: half-res for speed (~2 frames/s on a Pi 5), 1.0 for full precision


def prepare(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, np.nan
    small = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    g = small[int(small.shape[0] * CROP_TOP) :, :].astype(np.float32) / 255.0
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    m = float(mag.max())
    return (mag / m if m > 0 else mag), float(gray.mean())


def register(ref, img):
    if ref is None or img is None:
        return np.nan, np.nan, np.nan
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(ref, img, win)
    warp = np.array([[1, 0, sx], [0, 1, sy]], dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(ref, img, warp, cv2.MOTION_TRANSLATION, crit, None, 5)
    except cv2.error:
        return np.nan, np.nan, np.nan
    return float(warp[0, 2]) / SCALE, float(warp[1, 2]) / SCALE, float(cc)


def main(root):
    out = csv.writer(sys.stdout)
    out.writerow(["day", "camera", "pose", "time", "dx", "dy", "cc", "bright"])
    for pose_dir in sorted(Path(root).glob("*/*_*")):
        cam, pose = pose_dir.name.rsplit("_", 1)
        files = sorted(pose_dir.glob("*.jpg"))
        if not files:
            continue
        ref, _ = prepare(files[len(files) // 2])
        for f in files:
            g, bright = prepare(f)
            row = [pose_dir.parent.name, cam, pose, f.stem.split("-")[1], *register(ref, g), bright]
            out.writerow([f"{v:.3f}" if isinstance(v, float) else v for v in row])
        sys.stdout.flush()
        print(f"done {pose_dir}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])

# Intra-day camera pose motion, measured on the Pi

Follow-up to PR #164 (pose misalignment over a year of alerts): how much do the PTZ
cameras move **within a day**? Measured on the frames that pyro-engine saves on the
USB key (`save_captured_frames`, engine tag `usb-frame-backup`), directly on the Pi.
No image left the site, only the CSV of offsets.

## Method

- `measure_on_pi.py` runs inside the `engine` container (it has cv2 + numpy), at `nice 19`:
  same registration as #164 (phase-correlation seed + gradient ECC, translation only,
  45 % terrain crop), on half-resolution frames, shifts reported in full-res px.
  Every frame of a `<day>/<ip>_<pose>` folder is registered against the middle frame of that day.
- `report.py` (local) works on offsets vs each pose's **daily median**, validity `cc ≥ 0.5`.
- 1 px = 0.042°.

```bash
scp measure_on_pi.py pi@<site>:/tmp/ && ssh pi@<site> 'sudo mkdir -p /mnt/usb/motion && sudo cp /tmp/measure_on_pi.py /mnt/usb/motion/ && sudo systemd-run --unit=motion-measure sh -c "docker exec -i engine nice -n 19 python - /usr/src/app/mnt/usb/frames/save < /mnt/usb/motion/measure_on_pi.py > /mnt/usb/motion/motion.csv 2> /mnt/usb/motion/log.txt"'
scp pi@<site>:/mnt/usb/motion/motion.csv data/motion.csv
uv run --no-project --with pandas --with matplotlib --with tabulate report.py data/motion.csv data/report
```

~8.6 frames/s on the Pi, 16,920 frames in ~33 min.

## Data

fire-station-north-limburg, 2 Reolink 823S2 PTZ × 4 poses, 2026-12-09 → 12-11,
daylight only (~07:00–16:00), one frame per pose every ~30 s.

Snow Valley could not be measured: its USB key is not enumerated by the kernel
(`usb 3-1 … error -71`) since the 2026-11-18 boot, so it has saved no frame.

## Results

- **Cameras are steady within a day.** 99.7 % of frames register. Offset vs daily median:
  median 0.27 px, p95 1.0 px (0.044°). Frame-to-frame step: median 0.24 px, p95 1.25 px.
- **No time-of-day trend overall**: hourly median offset stays within ±0.1 px (±0.2 px at 16:00).
- **Slow tilt drift on 2026-12-11 morning**: dy drifts by 1–1.5 px over 1–3 h, on both
  cameras, then returns. Smooth, not a step: looks thermal (mast/housing) or atmospheric,
  not mechanical. Absent on 12-09 and 12-10.
- **Pan stops at ±5 px on camera 01** (same ±5–6 px bimodal stops as #164): ~10–20 times a day,
  the 4 poses land 5 px off together (pose 0: +5 px, pose 1: −5.5 px), for one to a few
  patrol cycles, then come back. Purely horizontal.
- **Camera 02 pose 0** shows scattered horizontal outliers up to −15 px (65 on 12-11 morning),
  one frame at a time and only on this pose, with lower correlation (cc 0.65–0.72 vs 0.8).
  More likely moving content in the crop than camera motion; not checked visually.
- Camera 02 poses 1–3 have no step > 5 px over the 3 days.

Figures and tables: `data/report/` (`summary.md`, `per_series_day.csv`, `timelines.png`).

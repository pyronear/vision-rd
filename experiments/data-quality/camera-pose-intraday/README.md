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
- **Camera 02 pose 0** lands −13 to −15 px off horizontally on scattered patrols (65 frames
  on 12-11 morning), only on this pose. Checked visually: the whole scene is shifted, so this
  is real camera motion, not moving content (cc 0.91 on 12-11 09:15; lower at dusk).
- Camera 02 poses 1–3 have no step > 5 px over the 3 days.
- **Not the hourly autofocus**: the engine's hourly focus search stops the patrol ~93 s
  (visible as gaps); none of the 47 offset episodes starts right after one. An affine
  registration of offset frames gives scale 1.0000–1.0003 and rotation < 0.08°: pure pan.
- **Half resolution costs nothing** (`compare_scale_on_pi.py`, 327 sampled frames run locally):
  |half − full| median 0.03 px, p95 0.17 px, max 0.45 px, same validity; full res is 2.5× slower.

Figures and tables: `data/report/` (`summary.md`, `per_series_day.csv`, `timelines.png`).

## Which reference in production? (alert frames, Sep–Dec 2026)

`download_alert_frames.py` fetches one frame per alert sequence (middle frame with a box)
and each pose's API image; `analyze_references.py` registers them in time order with
several references. Cameras 161/162 (north-limburg) and 171/172 (snow-valley),
2026-09-10 → 12-14: 1,937 frames, 23 poses, 21 % at night.

```bash
python3 download_alert_frames.py --cameras 161 162 171 172 --days 365 --out data/alerts
uv run --no-project --with opencv-python-headless --with numpy --with pandas --with tabulate \
    python analyze_references.py data/alerts data/alerts_report
```

| Reference | Valid, day | Valid, night |
| --- | ---: | ---: |
| API pose image only | 73 % | 22 % |
| Bank of references per pose (4–40 images) | 98 % | 96 % |

Random pairs of frames of a pose: valid 89 % under 1 day apart, 76 % at 1–7 days, 70 % at
7–30 days, 51 % at 30–90 days; 84 % under 1 h apart in time of day, 48 % at 6 h or more.
Season and lighting break registration much faster than the cameras move.

Bank offsets agree with direct API-image registration (both valid, per-pose constant
removed, n = 739): median 0.15 px, p95 1.4 px; 15 % of camera 172 frames differ by > 3 px.
In this experiment a frame that registers nowhere joins the bank with offset 0, which
likely explains part of that; production should never add such a frame. Night offsets
have no ground truth here.

Other findings: camera-level tilt states shared by all poses (161: +7 → 0 → +5 px, 162:
0 → −10 px and back), like #164; snow-valley camera 172 poses 609–612 sat −54 to −387 px
off their API image until 2026-10-28, when presets were redefined under the same pose ids.

### One reference all year? (all cameras, 13 months)

`download_alert_frames.py --all-cameras --every 30 --days 400` keeps at most one alert
per pose, month and 6 h slot (night 21–03, morning 03–09, midday 09–15, evening 15–21 UTC):
6,657 frames, 2025-11 → 2026-12. `analyze_seasons.py` registers each frame against the API
pose image and against one frame per (month, slot) of the same pose, never against itself.
233 poses with ≥ 12 frames, 5,931 frames scored. Results: `data/seasons_report/`.

| Reference | Valid, all frames | Median pose | 25th pct pose |
| --- | ---: | ---: | ---: |
| API pose image only | 65 % | 73 % | 28 % |
| Best single reference (chosen afterwards) | – | 90 % | 73 % |
| API image + one reference per earlier month | 88 % | 90 % | 79 % |

Same slot, validity vs month gap between reference and frame: 82 % (1 month), 71 % (3),
63 % (6), 72 % (9), 76 % (12). It is a seasonal cycle: a reference from the same season a
year earlier works almost as well as last month's. Same month, a daytime reference
registers 66–74 % of other daytime slots but 33–52 % of night frames (few night alerts).

Chaining monthly midday references back to the API image, compared with direct
registration (n = 979): median error 0.10 px after 1–3 months, 0.41 px after 10–13,
max 3.9 px. Refreshing the reference does not make the masks drift.

Limits: valid means cc ≥ 0.5, not a checked offset; references come from alerts, which
are sparse at night; the 12 % left mixes first months (no earlier reference), redefined
poses and nights.

### A rolling reference does not work

`simulate_rolling.py`: start from the API pose image; each frame is registered against the
current reference (corrected if cc ≥ 0.5) and replaces it when cc ≥ an update threshold,
offsets chained. Error vs direct registration to the API image (cc ≥ 0.7).

| Update threshold | All cameras, year: valid | error p95 | Limburg dense: valid | error p95 | > 3 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| never (API only) | 65 % | 0 px | 58 % | 0 px | 0 % |
| cc ≥ 0.8 | 64 % | 0.5 px | 58 % | 1.7 px | 1 % |
| cc ≥ 0.7 | 62 % | 1.1 px | 58 % | 5.9 px | 13 % |
| cc ≥ 0.5 | 64 % | 2.1 px | 71 % | 13.8 px | 23 % |

A high threshold almost never updates and gains nothing; a low one gains a little and
accumulates error (64 updates per pose on dense data). One reference cannot follow
alternating conditions (day/night, seasons): night stays at 0–10 %. The bank (88 %,
0.4 px after a year) wins because each reference is few hops from the anchor and old
references are reused. Tables: `data/seasons_report/rolling.md`, `rolling_limburg.md`.

### How many references to keep, at what image size?

`analyze_budget.py` (all cameras, 13 months, pose changes > 100 px excluded). The camera
moves often: 44 % of frames are > 5 px off the API image, 25 % > 5 px off the pose's
usual offset (patrol stops do not repeat exactly). Risk = frame not corrected while
moved by > 5 px. A ref joins the bank only if it registers on a bank member.

| Bank | Images | Corrected | Night | Risk > 5 px | Risk > 10 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| API only | 1 | 65 % | 25 % | 9.7 % | 4.2 % |
| + last midday | 2 | 71 % | 36 % | 6.6 % | 2.7 % |
| + last of each 6 h slot | 5 | 76 % | 49 % | 3.8 % | 1.6 % |
| + last 12 of each slot | 49 | 77 % | 49 % | 3.4 % | 1.4 % |
| + last 12 midday | 13 | 73 % | 44 % | 5.4 % | 2.2 % |

Time-of-day coverage matters, history does not: 5 images per pose (~0.6 MB) is the
optimum. Night is pessimistic here (monthly samples, no dusk frames to bridge day/night).

`analyze_scale.py` (800 frames vs API image, truth = full res cc ≥ 0.7): 160 px wide is
wrong on hard frames (26 % > 3 px vs 640 px); 320 px p95 1.7 px; 480–640 px p95 < 0.7 px;
full res is 4× slower and corrects fewer frames. Keep 640 px (~115 ms per registration on
the Pi). Tables: `data/seasons_report/budget.md`, `scale.md`.

### Which rows to register on?

`analyze_crop.py` registers 800 alert frames on the API image of their pose with the top cut fixed at 45 %
of the height, or 5 % above the skyline found once per pose on the API image by the smoke-localization sky
model (U²-Netp, MIT), and 0 to 15 % removed at the bottom ([crop.md](data/seasons_report/crop.md)).

- The skyline cut registers 67.7 % of frames vs 64.1 % with the fixed cut. It cuts at 37 % of the height
  on median, and the skyline is below 45 % on 16 % of poses, where the fixed cut lost it.
- Removing the bottom of the frame does not help (−1.5 to +0.7 points).
- The sky model takes 50 ms per image on a laptop, once per anchor. It places the skyline below 60 % of the
  height on 22 of 252 API images (night, fog): the fixed cut is kept there.

### Does the bank drift over time?

`simulate_bank.py` replays pyro-engine's `ReferenceBank` on the 13-month alert frames, pose by pose in time order,
from the API image: each day frame is measured, then offered to the bank as a patrol frame (once a day per slot).
Compared with the API image alone; truth = API image registration with cc ≥ 0.7
([summary](data/seasons_report/bank_year/summary.md)). 271 poses, 6,177 day frames.

A first version chained references (a night reference linked to the evening one, itself linked to the API image):
chains reached 8 registrations, could only be checked where the API image also matched (2 hops: 5 % of frames
> 5 px off), and a wrong link would be passed on to every later reference. Linking each reference directly to
the API image cost only 1.5 points, so the engine now does that, with 3 daytime slots timed on the sun at the
camera (1 h after sunrise, solar noon, 1 h before sunset; fixed hours would put a 16:00 reference in midday
light in June and at dusk in December). Night frames are skipped by the engine anyway. The replay uses one point
in the middle of the sites for the sun times; with about one frame per pose, month and slot, it cannot tell
sun-timed slots from fixed UTC hours (81.3 % both): that needs the daily patrol frames of shadow mode.

| | Measured | Error p95 (truth frames) | > 3 px |
| --- | ---: | ---: | ---: |
| API image only | 70.5 % | 0 px | 0 % |
| Bank (3 slots, each linked to the API image) | 81.3 % | 0.2–0.4 px | 0.1 % |
| Same, slot references only (API image left out) | – | 0.35–0.65 px | 0.3 % |

No drift: the error stays the same every month for 13 months.

### Time of day or lighting?

`analyze_lighting.py`: 7,884 pairs of day frames of the same pose less than 7 days apart (dense north-limburg and
snow-valley alerts, Sep–Dec), registered with the engine code ([lighting.md](data/seasons_report/lighting.md)).
Contrast (std of gray below the skyline) stands for sun vs overcast.

- Lighting matters most when it changes a lot: within 1 h of time of day, 96 % register with a similar contrast,
  87 % with a 30–60 % contrast gap, 71 % above 60 % (sun vs overcast).
- Time of day matters gradually: with a similar contrast, 96 % within 1 h, 91 % at 2–3 h, 87–89 % at 3–6 h,
  82 % at 6 h or more (morning vs evening: 80 %).
- Both together are worst: 47–49 % with 4 h or more and a contrast gap above 60 %.
- A midday frame (11–13 h UTC) registers 99 % of 13 h frames, 94 % at 14 h, 89 % at 15 h, 85 % at 16 h.

### Proposed production design

1. **Anchor**: the API pose image, on which occlusion masks are drawn. All offsets are
   expressed against it; it is never replaced automatically.
2. **Bank per pose on the Pi**: gradient images (half res) with their offset to the anchor:
   the anchor, one midday reference per month kept for a year (seasons come back), and a
   few night references. About 15 images per pose.
3. **Refresh from patrol frames**: once a month per pose, a midday patrol frame that
   registers on the bank with cc ≥ 0.5 joins it with the chained offset (night the same
   way, bridged through dusk); a frame that registers nowhere never joins.
4. **On a detection**: register against the latest reference, then the same-season one a
   year earlier and the closest time of day; keep the best, stop at cc ≥ 0.7; shift the
   mask by (dx, dy). ~115 ms per registration on the Pi.
5. **Guards**: apply only if cc ≥ 0.5 and the offset is consistent with the previous one;
   whatever its size (a redefined pose −387 px off still registers); otherwise no shift,
   and log it.
6. **Preset change alarm**: offset to the anchor > ~20 px for more than a day, or nothing
   registers → redo the pose image and its masks.
7. **Rollout**: shadow mode first on these two sites (compute and report dx, dy, cc without
   touching masks), then enable.

Still to check: night offsets by eye, bank lookup time on the Pi with 20 references,
backlit cloudy skylines (#164).

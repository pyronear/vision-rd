# Masking rules for recurring false positives

## Objective

For [#131](https://github.com/pyronear/vision-rd/issues/131), compare ways to
decide that a detection comes from a known emitter (factory, chimney). Today
pyro-engine drops a detection when its IoU with a mask box exceeds 0.1, which
fails when the plume changes size or direction.

This is a case study on one camera pose, not a benchmark: laluque-02, pose 225
(azimuth 63°), 23 May to 17 November 2026.

## Approach

`download_sequences.py` pulls the sequences, detection boxes and current masks
of the Laluque cameras from the alert API into `data/sequences.json`, and ranks
the places of the image that alert on many different days. `--images POSE_ID`
adds one frame per sequence.

`compare_rules.py` applies each rule to every box of the pose, with one hand-set
source zone per emitter (`ZONES`): a small box where the smoke leaves the
horizon.

| Rule | A box is masked when |
|---|---|
| IoU > 0.1 | its IoU with the zone exceeds 0.1 (today's rule) |
| inter / box > 0.5 | more than half of it lies in the zone |
| bottom-centre | the middle of its bottom edge lies in the zone |
| base band | the zone touches its bottom quarter, over its whole width |
| base band, sticky | same, and the rest of the sequence once one box is masked |

```bash
uv run download_sequences.py
uv run download_sequences.py --images 225
uv run compare_rules.py --fires /path/to/annotation_export.json
```

## Results

Pose 225 has 237 sequences and 6900 boxes. Two emitters sit on the horizon: a
plant at x ≈ 0.50 and a second one at x ≈ 0.08. On the plant, narrow boxes stay
at x 0.49–0.50 while wide boxes keep one edge there and stretch the other way
with the wind.

The box often frames the continuation of the plume and not its start: of the
4001 boxes near the plant, 53% overlap the zone horizontally, and the others sit
further along the horizon (gap up to 0.034 for 75% of boxes, 0.082 for 90%). So
the tolerance around a zone is split: wide in x, tight in y.

Share of the pose removed, with the tolerance as (x, y):

| Rule | Tolerance | Boxes | Sequences half removed | Fires touched |
|---|---|---|---|---|
| Current masks, IoU > 0.1 | none | 1.6% | 1 | 0.5% |
| IoU > 0.1 | none | 20.0% | 46 | 0.6% |
| inter / box > 0.5 | 0.06, 0.005 | 26.8% | 57 | 0.9% |
| bottom-centre | 0.02, 0.02 | 25.3% | 54 | 0.5% |
| bottom-centre | 0.06, 0.005 | 55.4% | 128 | 0.5% |
| base band | 0.02, 0.02 | 48.8% | 102 | 1.3% |
| base band | 0.02, 0.005 | 48.8% | 102 | 0.6% |
| base band | 0.06, 0.005 | 61.4% | 137 | 1.0% |
| base band, sticky | 0.06, 0.005 | 67.9% | 145 | 1.0% |

The y tolerance is what touches fires; the x tolerance is what reaches the
plumes. With a wide x tolerance the bottom-centre rule comes close to the base
band rule and touches half as many fires.

"Fires touched" slides each zone along the image width and applies the rule to
146 real fires from another organisation's cameras. It measures how much of the
image a rule blinds, not the risk on this pose.

## Limits

- Only 28 of the 1537 Laluque sequences are labelled, so "false positive" rests
  on recurrence and on looking at the frames, not on labels.
- The API only holds detections that already passed the current masks.
- A wide x tolerance masks every detection whose base is on the horizon within
  that distance of an emitter, including a real fire that starts there.
- Sequence 45149 (1 June 2026, two hours, confidence 0.82) is a dark column
  about 0.03 to the right of the plant zone. Five other days show smoke at the
  same place, so it is read as the plant, with a box that misses the start of
  the plume. Base band masks 0 of its 56 boxes without tolerance and all 56 with
  (0.06, 0.005). No label confirms it.
- The zones were placed from box statistics, not drawn on a reference image.

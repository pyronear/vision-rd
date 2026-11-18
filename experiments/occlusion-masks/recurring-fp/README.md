# Masking rules for recurring false positives

## Objective

For [#131](https://github.com/pyronear/vision-rd/issues/131), compare ways to
decide that a detection comes from a known emitter (factory, chimney). Today
pyro-engine drops a detection when its IoU with a mask box exceeds 0.1, which
fails when the plume changes size or direction.

Two datasets, 23 May to 18 November 2026:

- `laluque`: 2 cameras, 1537 sequences, 28 labelled (1 fire). Used as a case
  study on pose 225, where a plant on the horizon alerts through the masks.
- `sis-67`: 13 cameras, 5390 sequences, 878 labelled (140 fires), 71 masks on
  28 poses. Used to count real fires removed.

## Approach

`download_sequences.py` pulls the sequences, detection boxes and current masks
of the cameras a login can see into `data/<dataset>/sequences.json`, and ranks
the places of the image that alert on many different days. `--camera` keeps the
cameras whose name contains a string; `--images POSE_ID` and `--images-of
SEQUENCE_ID ...` add one frame per sequence. A download that stops (an API token
lasts one hour) resumes when the same command is run again.

`compare_rules.py` applies each rule to every box, against zones that are either
set by hand (`ZONES`, one small box where each emitter's smoke leaves the
horizon) or the current API masks (`--masks-as-zones`).

| Rule | A box is masked when |
|---|---|
| IoU > 0.1 | its IoU with the zone exceeds 0.1 (today's rule) |
| inter / box > 0.5 | more than half of it lies in the zone |
| bottom-centre | the middle of its bottom edge lies in the zone |
| base band | the zone touches its bottom quarter, over its whole width |
| base band, capped | same, and the box is at most twice as tall as the zone |

The tolerance around a zone is a pair (x, y).

```bash
uv run download_sequences.py --camera laluque
uv run download_sequences.py --dataset sis-67
uv run compare_rules.py --fires /path/to/annotation_export.json
uv run compare_rules.py --dataset sis-67 --masks-as-zones
```

## Results

Counts are sequences that lose at least half of their boxes.

### sis-67, current masks as zones

3640 sequences on the 28 poses that have masks: 100 fires, 244 other smoke,
271 other, 3025 unlabelled.

| Rule | Tolerance | Fires | Other smoke | Other | Unlabelled |
|---|---|---|---|---|---|
| IoU > 0.1 | none | 3 | 19 | 17 | 104 |
| bottom-centre | none | 4 | 22 | 16 | 148 |
| base band | none | 9 | 40 | 35 | 236 |
| base band, capped | none | 5 | 33 | 27 | 198 |
| base band | 0.02, 0.005 | 13 | 55 | 59 | 364 |
| base band, capped | 0.02, 0.005 | 9 | 47 | 46 | 301 |
| base band | 0.06, 0.005 | 19 | 70 | 79 | 460 |

The base band rule removes about twice as many false positives as IoU, and
three times as many labelled fires. IoU lets a tall column through because its
overlap with a small mask is low; a rule that only looks at the base loses that.
The height cap gives it back: of six sequences read as real smoke on their
frames (44869, 59018, 69017, 57959, 58074, 58156), base band removes 2 without
tolerance and the capped rule none.

A wide x tolerance is not safe: at 0.06 it removes smoke 0.05 away from a mask
on two consecutive days (57959, 58074, 58156).

### laluque, pose 225, hand-set zones

237 sequences and 6900 boxes. Two emitters sit on the horizon: a plant at
x ≈ 0.50 and a second one at x ≈ 0.08. Of the 4001 boxes near the plant, 53%
overlap its zone horizontally; the others frame the continuation of the plume
further along the horizon (gap up to 0.034 for 75% of boxes, 0.082 for 90%).

| Rule | Tolerance | Boxes | Sequences |
|---|---|---|---|
| Current masks, IoU > 0.1 | none | 1.6% | 1 |
| IoU > 0.1 | none | 20.0% | 46 |
| bottom-centre | 0.02, 0.005 | 25.3% | 54 |
| base band | none | 36.8% | 75 |
| base band | 0.02, 0.005 | 48.8% | 102 |
| base band, capped | 0.02, 0.005 | 25.2% | 50 |
| base band | 0.06, 0.005 | 61.4% | 137 |

Here the cap removes most of the gain: this plant's plumes are often taller than
twice its zone, so a cap tied to the zone height treats them as possible fires.

### Segmentation link to the source (laluque, pose 225)

`segment_origin.py` asks SAM 2.1 base+, zero-shot, whether smoke links a
detection to the plant, on one frame per sequence. Each prompt is tested towards
the source and towards a mirrored point on the other side of the box, as a
control.

```bash
uv run --with ultralytics segment_origin.py --dataset laluque --pose 225
```

On the 122 frames whose box sits beside the source, level with it:

| Prompt | Reaches the source | Reaches the mirrored point |
|---|---|---|
| Detection box | 28 (23%) | not tested |
| Box stretched to the point | 122 (100%) | 116 (95%) |
| Single point in the box | 90 (74%) | 88 (72%) |

The model fills the box it is given and, from a single point, returns the sky
(median mask: 58% of the crop). It answers the same towards the control, so it
carries no evidence of a link. A box-only prompt stays inside the box and adds
nothing to the box geometry.

## Limits

- The two results pull in opposite directions. A source with large plumes
  cannot be told from a large fire at the same place by box geometry alone.
- The cap is tied to the zone height. It should follow the usual plume size of
  each source, which is not measured yet.
- On sis-67 the zones are the current masks, drawn around past detections, not
  source zones. On laluque the zones were placed from box statistics.
- "Real smoke" on the six sis-67 sequences is a reading of one frame each.
- Laluque has almost no labels: "false positive" there rests on recurrence and
  on looking at the frames.
- The API only holds detections that already passed the current masks.

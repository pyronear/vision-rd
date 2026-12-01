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

## Method kept

One reference point per emitter (plant, chimney), placed on a reference image
of the pose and checked by a person. A sequence is matched to an emitter when
its origin lies within 0.02 in x and 0.005 in y of that point, once the
vertical shift of the camera since the reference image is removed. The origin comes from the
detection boxes of the first 4 images (see below). Points are added as needed:
when false positives keep coming from a place, it gets another point. The
tolerance stays tight, because a wider one matches real fires.

Where to place a point. The rule compares where a smoke appears, not where it
is born: every smoke rising from behind a tree line, a ridge or the horizon
appears at the same pixel, so a point placed there covers a corridor in depth,
not a site.

- Source visible (the chimney, roof or building the smoke leaves): place the
  point on it.
- Source hidden behind trees, relief or the horizon: place no point, or a
  point that only flags a likely known source and never drops the alert.
- In doubt, place none: a false positive that comes up costs less than a
  hidden fire.

This is a human judgement. The check is the count, per point, of matched
alerts later labelled as fire: a point that catches some is removed. See the
sis-67 fire under "Trying the rule on exported alerts".

`match_sources.py` measures this on the sequences that pyro-dataset types as
industrial smoke. No point has been placed by hand yet: the middle of each
group of industrial origins stands in for it, which favours the rule.

```bash
uv run --with ultralytics match_sources.py --pyro-dataset /path/to/pyro-dataset/data
uv run --with ultralytics match_sources.py --frames data/laluque/images/pose_225
```

| Tolerance (x, y) | laluque: matched as recorded | laluque: vertical shift removed | sis-67: labelled fires matched |
|---|---|---|---|
| 0.02, 0.005 | 16 of 26 | 23 of 26 | 0 of 16 |
| 0.025, 0.005 | 18 of 26 | 26 of 26 | 2 of 16 |
| 0.03, 0.005 | 18 of 26 | 26 of 26 | 2 of 16 |

The 26 sequences form 5 groups on 3 poses of one camera; 8 more industrial
sequences stand alone and would each need a point. The origins of one plant
spread over up to 0.043 in x (55 pixels): at 0.02 the misses lie 2 pixels
outside the zone.

### How long a reference image stays usable

`reference_age.py` registers one frame per sequence on the most recent daylight
frame of its pose, over a year of SDIS 77 sequences (April 2025 to April 2026,
8 PTZ cameras, 41 poses of 30 sequences or more, 7,988 frames). A registration
counts when its match is sharp enough (`SAME_VIEW`). The true shift is not
known: each one is checked against the detour through the previous frame of
the pose.

```bash
uv run --with ultralytics reference_age.py EXPORT/sdis-77 --checked
```

| Age of the frame | Registered | Registered and level | Detour within 1 px |
|---|---|---|---|
| under 7 days | 96% of 397 | 96% | 100% |
| 7 to 30 days | 98% of 990 | 98% | 100% |
| 30 to 90 days | 98% of 1459 | 96% | 99% |
| 90 to 180 days | 97% of 2039 | 90% | 100% |
| 180 to 400 days | 90% of 2971 | 74% | 98% |

"Level" is the check added after the review below: the left and right halves
of the frame give the same shift within 2 px. With it a reference keeps 96%
of the frames or more for three months, 90% up to six, and 74% beyond: 588 of
the 7443 registered frames have halves over 2 px apart, most of them on 4
poses that fall under 50%. 29 poses of 41 stay at 90% or more.

- "Registered" is what the measure declares, so a sample was checked with
  another one, the median move of ORB keypoints (one-off, not in the script).
  On 239 of 492 registered frames drawn at random where the keypoints give a
  clean answer, the two agree within 1 px 97% of the time and never differ by
  more than 2.5 px, shifts over 10 px included (13 of 13). On 82 refused
  frames the keypoints give no clean answer either.
- Neither measure is the truth: the above is an agreement. The one truth at
  hand is a move made on purpose (one-off). 410 registered frames were moved by
  a known amount (up to 25 px in height, 10 in width) and stored again as JPEG:
  the measured shift follows within 1 px for 409 of them (median error
  0.05 px, bias -0.02 px); the last one is off by 4.2 px, at the limit of
  `SAME_VIEW`. The shift between two real days has no truth without landmarks
  placed by hand.
- One shift for the whole frame is not always right. Registered apart, the
  left and right halves of the sampled frames differ by more than 3.6 px on
  24 of 487 pairs (up to 6.5 px), all on 5 of the 41 poses and always the same
  way round on a pose: the frame is slightly rotated against its reference.
  The other 36 poses have no such pair. Every check above passes on these
  pairs, and the keypoints give no clean answer on any of them. The rule
  therefore only trusts a shift when both halves agree within 2 px (`LEVEL`).
- A reference does not wear out with the seasons: the frames of April 2025,
  a year older than it, register at 100%. The time of day does not matter
  either (95 to 96% whatever the gap in hours).
- What fails is local. May and June 2025 fall to 91% and 78% on five poses of
  two cameras whose frames register on each other but not on the reference:
  the view was different for a while. 30 poses of 41 are at 95% or more, one
  is under 80%.
- The reference must be vetted. Taken blindly, the most recent frame gives 93%
  and loses two poses: one camera pointed too high at dusk (0% of 208), one
  frame with drops on the lens (22% of 108). Asking the reference to register
  on the frame before it (`--checked`) repairs the first pose (84%), not the
  second.
- 34% of the registered frames sit more than 3.6 px away in height (median
  1.5 px): on these cameras the 0.005 tolerance cannot hold without the
  correction. In width the 95th percentile is 8.7 px, under the tolerance.
- Dawn and dusk are no worse than full daylight: 95% within an hour of
  sunrise, 96% in the last hour before sunset, 94% in the hour after it.
- Night frames register on a daylight reference 36% of the time (132 frames).
  Cameras are not meant to capture at night, so this is left aside.

This is one organisation, and frames taken when an alert was raised. The pose
study of PR #164 registers 75% of its frames, with another measure (ECC on the
terrain only, correlation of 0.5 or more) and another period.

### Replay on the pyro-annotator export

The same measure on every alert finished in pyro-annotator: 1051 alerts of June
to September 2026 (820 sis-67, 146 sdis-91, 85 sdis-12; export of 2026-12-01).
Types come from the annotator, boxes from the alert API. The frames of the
export only serve to measure the camera shift: for 355 of the 729 sis-67
alerts first compared they start after the alert did, up to four hours later.

```bash
uv run download_sequences.py --annotated EXPORT   # boxes of the alerts not held yet
uv run --with ultralytics match_sources.py --export EXPORT --datasets sis-67 annotated
```

| At (0.02, 0.005), then with 0.01 in y | sis-67 | sdis-91 |
|---|---|---|
| Industrial sequences, poses, points | 37, 15, 21 | 9, 6, 8 |
| Plants matched, points drawn from all of them | 9 then 12 of 20 | 2 of 2 |
| Later half of each pose, points drawn from its earlier half | 6 then 8 of 14 | 1 of 3 |
| Fires for the operator, matched | 0 of 42 | 0 of 6 |
| Wildfire for the annotator only, matched | 1 of 42 | 1 of 8 |

sdis-12 has one industrial sequence: nothing to measure.

- Points are only drawn from sequences the temporal check validated: the
  others raised no alert, so no operator would have placed a point on them.
  23 of the 65 sis-67 industrial sequences are in that case. Drawing points
  from them too matches one fire of 49 (sequence 58659), 7 px from a
  one-minute sequence that was never shown, both rising from behind the tree
  line of the horizon.
- The two sequences that only the annotator calls wildfire show the plume of
  the industrial alert they match (58297 behind a ridge, 50728 over an
  industrial zone): the labels disagree, no fire is hidden.
- 0.01 in y matches no more fire and 3 more plants.
- Points drawn from the first sightings catch under half of the later ones.
  Of the 8 sis-67 misses, 6 lie over 50 px, or 10 px in height, from every
  earlier point: another emitter, which needs its point. 2 miss in height, by
  4 and 6 px.
- A pose does not always keep its view. The match between a frame and the
  reference is sharp (0.15 to 0.5) on one view and never over 0.06 between two
  poses; under 0.1 the shift is not trusted and the sequence is not matched.
  This sets aside 3% of the sis-67 sequences and 36% of the sdis-91 ones,
  whose cameras were reframed under the same pose id.
- Nor is a frame always level with its reference (see above): the shift is
  only trusted when the left and right halves of the frame give the same one
  within 2 px. This sets aside another 11% of the sis-67 sequences (63 with
  halves 2 to 7 px apart, 19 with a half too faint to tell) and 5% of the
  sdis-91 ones. It costs 2 plants of 20 and hides no more fire.

### Camera shift

A camera does not come back exactly to a pose. Between sequences the frame
moves by 3 pixels in x and 1 in y (medians), up to 7, and one pose has two
vertical positions 5 pixels apart. That is more than the y tolerance (0.005 is
3.6 pixels), so the shift has to be removed: it explains all the vertical
spread of the origins of a plant, and almost none of the horizontal one.

Only the vertical shift is removed. The x tolerance (26 pixels) is well above
the horizontal shift, the y tolerance is below the vertical one. Measured once
on the 26 laluque sequences, with one image per sequence: 16 matched with no
correction, 17 with the horizontal shift removed, 22 with the vertical one, 22
with both.

The shift is taken as a translation and measured by phase correlation against
the reference frame, on the gradient of the land and skyline band; only its
vertical part is used. It is measured on each of the first 4 images of the
sequence and their median is kept: one image that registers elsewhere does not
matter. The shift is trusted when most of the images lie within 1 pixel of that
median; otherwise the sequence is not matched and the alert goes through. A
vertical shift read from a profile of horizontal edges alone, without the full
registration, was tried and is less reliable (22% of sis-67 comparisons off by
more than 2 pixels).

There is no ground truth for the shift, so the check is that the measure
agrees with itself: a sequence seen from three reference frames (first, middle
and last of the pose) must get the same shift whichever way round.

| Sequences | Period | Disagreement, median | Over 2 pixels |
|---|---|---|---|
| laluque pose 225, 232 (one frame each) | 23 May to 17 November, 5 h to 19 h UTC | 0.13 px | 0% |
| sis-67, 377 on 30 poses | July to September | 0.13 px | 2.9% |

The measure holds through six months of light and season on one pose. On
sis-67 the disagreements come almost all from one pose, where every image
fails the same way: the images of a sequence then agree with each other, so
the trust test does not catch it (asking all 4 images to agree instead of most
drops 3% of the sequences and brings 2.9% down to 2.5%). A wrong shift mostly
moves the origin out of the tolerance, so the sequence is not matched: the
error goes the safe way.

A longer study of the same question,
[#164](https://github.com/pyronear/vision-rd/pull/164) (SDIS 77, one year,
9,914 images of 30 poses, gradient ECC on the terrain below the skyline),
finds the same thing with more data: no slow drift but discrete positions,
including vertical states 4.5 to 10 pixels apart shared by all the poses of a
camera, a median offset of 2.6 pixels (p95 10.9) and an estimator good to
0.2 pixel. It also shows what the two tests above are too small to see: only
75% of images register, from 28% to 100% depending on the pose and about 60%
early and late in the day against 85% around noon. A sequence whose shift
cannot be measured cannot be matched with this tolerance, so the share of
plant sequences matched is bounded by that validity. The registration of #164
is calibrated and should replace the one here once merged; its fixed crop
leaves the skyline out, which the band used here keeps.

Where it fits in pyro-engine (read, not run): today a detection is dropped
frame by frame when its IoU with a mask exceeds 0.1, before anything else. With
the temporal service on, the engine already groups the frames of an alert into
an event, submits the frames that hold a detection from the 4th on, keeps the
verdict for the rest of the event and sends the frames anyway when the service
does not answer. The rule here needs the same things: the first 4 images, one
verdict per event, and no masking when in doubt. The engine also uploads an
image of each pose every day at noon, the hour when registration works best in
#164: a fresh reference for the season.

Proposal, not tested end to end: keep with each pose the reference image on
which its points were placed, measure the vertical shift of the first images of
each alert against it, and replace the reference image when the check starts to
fail (new season, pruned trees), carrying the points over with the shift
between the old and the new reference.

## Approach

`download_sequences.py` pulls the sequences, detection boxes and current masks
of the cameras a login can see into `data/<dataset>/sequences.json`, and ranks
the places of the image that alert on many different days. `--camera` keeps the
cameras whose name contains a string; `--images POSE_ID` and `--images-of
SEQUENCE_ID ...` add one frame per sequence. A download that stops (an API token
lasts one hour) resumes when the same command is run again.

`compare_rules.py` applies each rule to every box, against zones that are either
set by hand (`ZONES`, one small box where each emitter's smoke leaves the
horizon) or the current API masks (`--masks-as-zones`). `--points` shrinks each
zone to the middle of its bottom edge, to test a source point with a tolerance.

| Rule | A box is masked when |
|---|---|
| IoU > 0.1 | its IoU with the zone exceeds 0.1 (today's rule) |
| inter / box > 0.5 | more than half of it lies in the zone |
| bottom-centre | the middle of its bottom edge lies in the zone |
| base band | the zone touches its bottom quarter, over its whole width |
| base band, capped | same, and the box is at most twice as tall as the zone |
| origin, first 4 | the origin of the sequence lies in the zone |
| origin, scaled | same, with an x tolerance of at least the box width |

The tolerance around a zone is a pair (x, y).

The origin rule answers once per sequence, from its first 4 images (one every
30 s). The origin is read at the height of the base of the boxes, in one of
three ways, which also says how far to trust it: a box that stays put (edges
moving less than 0.004) gives its bottom-centre; when one side edge moves half
as much as the other it is that edge, as a plume is anchored at its source;
otherwise the bottom-centre again, marked unclear. Only the boxes that sit on
the detected smoke are used: when the first boxes fall on two places (about 1%
of the sequences, the detection jumping to another smoke for a frame), the
largest group linked by overlap is kept, else the origin lies between the two. Four images are enough: on pose
225, 70 of the 143 sequences near a source have their origin within 0.02 of it
with 4 images, 68 with the whole sequence and 46 with 2 images (one-off
measurement, not in the script). Later the plume drifts along the horizon.

The scaled variant takes the larger of the x tolerance and the median width of
the first boxes. A small box that covers its source cannot place the origin
wrong by more than half its width; a wide one can, and on pose 225 a wide box
beside the plant almost touches it (median gap 0.009 above a width of 0.06).

```bash
uv run download_sequences.py --camera laluque
uv run download_sequences.py --dataset sis-67
uv run compare_rules.py --fires /path/to/annotation_export.json
uv run compare_rules.py --dataset sis-67 --masks-as-zones
uv run compare_rules.py --dataset sis-67 --masks-as-zones --points
```

## Reviewing origin annotations

`review_app.py` serves a page to check, image by image, a proposed smoke origin
and a proposed mask: is it smoke, where does it start (visible source, hidden
source or none), is the mask good. It reads and rewrites `annotations.json` in a
batch folder; the format is in the script docstring.

```bash
uv run --with ultralytics make_batch.py --dataset sis-67 --name origin-batch2
uv run review_app.py data/origin-batch2
```

`make_batch.py` picks the same number of sequences per API label, spread over
the cameras, and prepares for each a crop of its first, middle and last frame
with a SAM mask on the middle one. Every other item is blind: the proposal and
the API label stay hidden until the reviewer has answered.

Two batches were annotated by an AI assistant (blind to the labels in the
second one) and checked by one reviewer: 18 images from the API downloads, then 40 of 60 images
from pyro-dataset (20 wildfire, 20 industrial smoke, 20 false positives), 19 of
them blind. The reviewer placed an origin on 26 images.

| Origin estimate | Within 0.02 in x of the reviewer |
|---|---|
| bottom-centre of the box | 15 of 26 |
| stable edge, first 4 images | 19 of 26 |
| bottom of the SAM mask | 21 of 26 |
| assistant | 25 of 25 (6 of 6 blind, largest gap 0.015) |

- The way the origin was read tells when to trust it: right 8 times of 8 on
  a box that stays put, 6 of 9 on a steady edge, 5 of 9 when unclear. Of the
  3640 sis-67 sequences, 2397 start with a box that stays put and 567 are
  unclear.
- The spread comes from wide boxes: under 0.03 wide every estimate is right
  (5 of 5); over 0.06, bottom-centre is right 3 times of 10, the stable edge 6
  and the SAM mask 8.
- On these 26 images the origin is always inside the detection box.
- Smoke or not: the assistant and the reviewer never gave opposite answers; 10
  of 40 differ by one step (yes / unsure / no). The reviewer is unsure on 15 of
  40 images, 10 of them labelled smoke in the dataset.
- SAM masks on the 22 images where the reviewer sees smoke: 11 good, 7 too
  large, 2 partial, 2 unrelated. The assistant's opinion of a mask matches the
  reviewer 8 times of 19 when blind: it is not a usable quality gate.

One reviewer, 58 images: these are orders of magnitude, not rates.

## Trying the rule on exported alerts

`alert_board.py` builds a board from the archives the platform exports for a
sequence (frames with the box drawn in red, read back from the outline), served
by `review_app.py --page alert_board.html`. Each sequence is cut into groups of
4 images, as if each were a new alert; a click moves the reference point of a
sequence and the counts follow.

    uv run --with ultralytics alert_board.py data/alert-board EXPORT.zip ...
    uv run review_app.py data/alert-board --page alert_board.html

Seven plant and chimney alerts of three cameras, points placed by the
reviewer (one-off measurement, exports not in the repository):

- 5 of 7 are recognised from their first 4 images at (0.02, 0.005). The two
  misses are in height only: the computed origin sits 2 to 8 px below the
  hand-placed point, more than the 3.6 px allowed.
- Taking the height of the point from the bottom of the boxes of the sequence
  it was placed on ("snap" on the board), or allowing 0.01 to 0.015 in height,
  gives 7 of 7 and 68 of 69 groups.
- A point placed one day matches the same plant three days later once the 4 px
  vertical shift of the camera is removed. Two chimneys of one view are never
  taken for each other.

One wildfire of sis-67 cannot be told from a plant: its first 4 images put the
origin 7 px to the side and 3 px below the point of an industrial smoke seen
three weeks earlier on the same pose, while that smoke's own groups lie 9 to
31 px from the point. A point on the plant hides the start of this fire at any
tolerance that still catches the plant.

## Results

Counts are sequences that lose at least half of their boxes (all of them for
the origin rule).

### sis-67, current masks as zones

3640 sequences on the 28 poses that have masks: 100 fires, 244 other smoke,
271 other, 3025 unlabelled.

| Rule | Tolerance | Fires | Other smoke | Other | Unlabelled |
|---|---|---|---|---|---|
| IoU > 0.1 | none | 3 | 19 | 17 | 104 |
| bottom-centre | none | 4 | 22 | 16 | 148 |
| base band | none | 9 | 40 | 35 | 236 |
| base band, capped | none | 5 | 33 | 27 | 198 |
| origin, first 4 | none | 4 | 25 | 18 | 156 |
| base band | 0.02, 0.005 | 13 | 55 | 59 | 364 |
| base band, capped | 0.02, 0.005 | 9 | 47 | 46 | 301 |
| origin, first 4 | 0.02, 0.005 | 11 | 47 | 43 | 294 |
| base band | 0.06, 0.005 | 19 | 70 | 79 | 460 |

The base band rule removes about twice as many false positives as IoU, and
three times as many labelled fires. IoU lets a tall column through because its
overlap with a small mask is low; a rule that only looks at the base loses that.
The height cap gives it back: of six sequences read as real smoke on their
frames (44869, 59018, 69017, 57959, 58074, 58156), base band removes 2 without
tolerance and the capped rule none.

A wide x tolerance is not safe: at 0.06 it removes smoke 0.05 away from a mask
on two consecutive days (57959, 58074, 58156).

### sis-67, current masks as source points

Same sequences, each mask shrunk to the middle of its bottom edge (`--points`).

| Rule | Tolerance | Fires | Other smoke | Other | Unlabelled |
|---|---|---|---|---|---|
| bottom-centre | 0.02, 0.005 | 4 | 16 | 19 | 144 |
| base band | 0.02, 0.005 | 7 | 26 | 31 | 192 |
| origin, first 4 | 0.02, 0.005 | 3 | 15 | 23 | 147 |
| origin, scaled | 0.02, 0.005 | 4 | 17 | 24 | 157 |
| bottom-centre | 0.06, 0.005 | 12 | 27 | 34 | 195 |
| base band | 0.06, 0.005 | 15 | 36 | 47 | 255 |
| origin, first 4 | 0.06, 0.005 | 9 | 25 | 35 | 201 |

The origin rule depends on what the zone is. Around a source point with a tight
tolerance it removes 188 sequences for 3 fires, against 143 for 3 with today's
rule, and none of the six sequences read as real smoke. With the whole mask as
zone and the same tolerance it removes 11 fires: a mask drawn around past
detections is much larger than the place the smoke comes from.

Scaling the x tolerance with the box width costs one more fire here, where a
fixed tolerance of 0.06 costs six.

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
| origin, first 4 | none | 25.3% | 63 |
| origin, first 4 | 0.02, 0.005 | 39.5% | 81 |
| origin, scaled | 0.02, 0.005 | 46.3% | 100 |
| base band | 0.06, 0.005 | 61.4% | 137 |
| origin, first 4 | 0.06, 0.005 | 61.4% | 133 |

Here the cap removes most of the gain: this plant's plumes are often taller than
twice its zone, so a cap tied to the zone height treats them as possible fires.
The origin rule does not look at the size of the box: with a tight tolerance it
removes 81 sequences, against 46 for IoU on the same zones, and 100 when the
x tolerance follows the box width.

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
  source zones. On laluque the zones were placed from box statistics. A source
  point taken at the bottom-centre of a mask is a guess, not an annotation.
- The thresholds of the origin (a box that stays put, one edge moving half as
  much as the other) and the width scale (1.0) are not tuned.
- "Real smoke" on the six sis-67 sequences is a reading of one frame each.
- The shift check covers one pose over six months, in a pine forest that
  changes little, and 30 poses over three summer months. No winter, no snow, no
  leaf fall. Agreeing with itself is not the same as being right: the vertical
  spread of plant origins dropping from 0.009 to 0.002 once the shift is
  removed is the only outside evidence.
- The matching counts rest on 26 sequences of one camera and 16 labelled fires.
- Laluque has almost no labels: "false positive" there rests on recurrence and
  on looking at the frames.
- The API only holds detections that already passed the current masks.

"""Does a segmentation mask link a detection to a known emitter?

    uv run --with ultralytics segment_origin.py --dataset laluque --pose 225

Works on the frames fetched by `download_sequences.py --images POSE_ID` (one per
sequence). For each frame near a source of `compare_rules.ZONES`, SAM 2.1 is
prompted with three boxes on a crop around the detection:

- `box`: the detection box. Does the smoke mask inside it reach the source?
- `to_source`: the box stretched to the source. Is there smoke in between?
- `mirror`: the box stretched the same distance the other way, as a control.
  A method that answers "yes" there as often as towards the source sees nothing.

A fourth mask comes from a single point in the middle of the box (`point`), and
is tested against the source and against the mirrored source (`point_mirror`).

Results go to data/<dataset>/segmentation/pose_<id>/: results.json and one
overlay per frame (box in red, source in yellow, `to_source` mask tinted).
"""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import SAM

from compare_rules import ZONES, base_band_rule
from download_sequences import DATA, real_boxes

MODEL = "sam2.1_b.pt"
REACH = (0.02, 0.01)  # (dx, dy): the mask reaches a source within this distance
MAX_GAP = 0.20  # frames further than this from every source are skipped
MARGIN = 0.04  # room around the box and the source in the crop


def nearest_source(box, zones):
    """Centre of the closest zone and its horizontal gap to the box."""
    points = [((z[0] + z[2]) / 2, (z[1] + z[3]) / 2) for z in zones]
    gaps = [max(0.0, box[0] - x, x - box[2]) for x, _ in points]
    gap = min(gaps)
    return points[gaps.index(gap)], gap


def stretch(box, point):
    """The box grown to contain a point."""
    x, y = point
    return [min(box[0], x), min(box[1], y), max(box[2], x), max(box[3], y)]


def prompts(box, source):
    """The three boxes to segment and the mirrored source."""
    mirror = (box[0] + box[2] - source[0], source[1])
    return {
        "box": box,
        "to_source": stretch(box, source),
        "mirror": stretch(box, mirror),
    }, mirror


def window(boxes):
    """Crop region around a few boxes, at least 0.25 wide and 0.2 high."""
    x1 = min(b[0] for b in boxes) - MARGIN
    y1 = min(b[1] for b in boxes) - MARGIN
    x2 = max(b[2] for b in boxes) + MARGIN
    y2 = max(b[3] for b in boxes) + MARGIN
    grow_x = max(0.0, 0.25 - (x2 - x1)) / 2
    grow_y = max(0.0, 0.20 - (y2 - y1)) / 2
    return [
        max(0.0, x1 - grow_x),
        max(0.0, y1 - grow_y),
        min(1.0, x2 + grow_x),
        min(1.0, y2 + grow_y),
    ]


def to_pixels(box, region, size):
    """A normalised box in the pixels of a crop of `size` (width, height)."""
    sx = size[0] / (region[2] - region[0])
    sy = size[1] / (region[3] - region[1])
    return [
        (box[0] - region[0]) * sx,
        (box[1] - region[1]) * sy,
        (box[2] - region[0]) * sx,
        (box[3] - region[1]) * sy,
    ]


def reaches(mask, point, region):
    """Does the mask have a pixel within REACH of a normalised point?"""
    h, w = mask.shape
    near = [point[0] - REACH[0], point[1] - REACH[1]]
    near += [point[0] + REACH[0], point[1] + REACH[1]]
    x1, y1, x2, y2 = (round(v) for v in to_pixels(near, region, (w, h)))
    return bool(mask[max(0, y1) : max(0, y2) + 1, max(0, x1) : max(0, x2) + 1].any())


def segment(model, image, **prompt):
    """First mask for a prompt, or an empty one when the model returns none."""
    masks = model(image, verbose=False, **prompt)[0].masks
    if masks is None or len(masks.data) == 0:
        return np.zeros(image.shape[:2], dtype=bool)
    return masks.data[0].cpu().numpy().astype(bool)


def overlay(crop, mask, box, source, region):
    tint = np.array(crop).astype(float)
    tint[mask] = 0.6 * tint[mask] + 0.4 * np.array([255.0, 40.0, 40.0])
    image = Image.fromarray(tint.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle(to_pixels(box, region, image.size), outline=(255, 0, 0))
    near = [source[0] - REACH[0], source[1] - REACH[1]]
    near += [source[0] + REACH[0], source[1] + REACH[1]]
    draw.rectangle(to_pixels(near, region, image.size), outline=(255, 255, 0))
    return image


def main():
    parser = argparse.ArgumentParser(description="Segmentation link to a source")
    parser.add_argument("--dataset", default="laluque")
    parser.add_argument("--pose", type=int, default=225)
    parser.add_argument("--limit", type=int, help="only the first N frames")
    args = parser.parse_args()

    folder = DATA / args.dataset
    out = folder / "segmentation" / f"pose_{args.pose}"
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((folder / "sequences.json").read_text())
    sequences = {s["id"]: s for s in data["sequences"]}
    zones = ZONES[args.pose]
    (DATA / "models").mkdir(exist_ok=True)
    model = SAM(str(DATA / "models" / MODEL))

    rows = []
    frames = sorted((folder / "images" / f"pose_{args.pose}").glob("*.jpg"))
    for path in frames[: args.limit]:
        _, seq_id, det_id = path.stem.split("_")
        detection = next(
            d for d in sequences[int(seq_id)]["detections"] if d["id"] == int(det_id)
        )
        box = real_boxes(detection)[0]
        source, gap = nearest_source(box, zones)
        if gap > MAX_GAP:
            continue
        asked, mirror = prompts(box, source)
        region = window(list(asked.values()))
        image = Image.open(path).convert("RGB")
        w, h = image.size
        crop = image.crop(
            (
                round(region[0] * w),
                round(region[1] * h),
                round(region[2] * w),
                round(region[3] * h),
            )
        )
        # Ultralytics reads numpy images as BGR.
        bgr = np.array(crop)[:, :, ::-1]
        masks = {
            name: segment(model, bgr, bboxes=[to_pixels(b, region, crop.size)])
            for name, b in asked.items()
        }
        # A single point in the middle of the box: unlike a stretched box, this
        # prompt does not say which way the smoke should go.
        x1, y1, x2, y2 = to_pixels(box, region, crop.size)
        point = segment(model, bgr, points=[[(x1 + x2) / 2, (y1 + y2) / 2]], labels=[1])

        row = {
            "sequence": int(seq_id),
            "gap": round(gap, 4),
            "y_off": round(abs(box[3] - source[1]), 4),
            "base_band": any(base_band_rule(box, z, (0.02, 0.005)) for z in zones),
            "box": reaches(masks["box"], source, region),
            "to_source": reaches(masks["to_source"], source, region),
            "mirror": reaches(masks["mirror"], mirror, region),
            "point": reaches(point, source, region),
            "point_mirror": reaches(point, mirror, region),
            "point_share": round(float(point.mean()), 4),
        }
        rows.append(row)
        overlay(crop, masks["to_source"], box, source, region).save(
            out / f"{path.stem}.jpg", quality=88
        )
        print(f"\r{len(rows)} frames", end="", flush=True)

    (out / "results.json").write_text(json.dumps(rows))
    print(f"\n-> {out}")
    for name, keep in (
        ("box over the source", lambda r: r["gap"] == 0),
        ("box beside the source", lambda r: r["gap"] > 0),
    ):
        # Only boxes whose base is level with the source: the others are not
        # candidates for this emitter.
        part = [r for r in rows if keep(r) and r["y_off"] <= 0.03]
        keys = ("base_band", "box", "to_source", "mirror", "point", "point_mirror")
        counts = {k: sum(r[k] for r in part) for k in keys}
        print(f"{name}: {len(part)} frames, reaching the source: {counts}")


if __name__ == "__main__":
    main()

"""Build a batch of images for review_app.py.

    uv run --with ultralytics make_batch.py --dataset sis-67 --name origin-batch2
    uv run --with ultralytics make_batch.py --pyro-dataset PATH --name origin-batch2

Takes the sequences chosen by `download_sequences.pick` (or `--sequences`), from
an API download or, with `--pyro-dataset`, from the annotated sequences of a
pyro-dataset checkout (`raw/wildfire` and `raw/fp`, read only). For
each one it writes into data/<name>/ a crop of its first, middle and last frame
around the box of the middle one, the outline of the SAM 2.1 mask prompted with
that box, and an entry in annotations.json with no proposal yet. Every other
item is blind: the reviewer answers before the proposal is shown.

Sequences whose middle frame is not on disk stop the script, which prints the
command that downloads them. First and last frames are used when present.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import SAM

from download_sequences import DATA, frame_path, frames_of, pick, real_boxes
from segment_origin import MODEL, segment, to_pixels

VIEW = 0.40  # least share of the frame shown, in width and in height
WIDTH = 1000  # crops are resized to this width


def region_around(box):
    """A window centred on the box, at least VIEW wide and high, in the frame."""
    spans = []
    for low, high in ((box[0], box[2]), (box[1], box[3])):
        size = min(1.0, max(VIEW, 1.8 * (high - low)))
        start = min(max(0.0, (low + high) / 2 - size / 2), 1.0 - size)
        spans.append((round(start, 4), round(start + size, 4)))
    return [spans[0][0], spans[1][0], spans[0][1], spans[1][1]]


def outline(mask):
    """Transparent image with the edge of a mask in magenta."""
    inner = mask.copy()
    for axis in (0, 1):
        inner &= np.roll(mask, 1, axis) & np.roll(mask, -1, axis)
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask & ~inner] = (255, 0, 255, 255)
    return Image.fromarray(rgba)


def local_sequences(root):
    """Annotated sequences of a pyro-dataset checkout that hold one track of one
    type, in the shape of the API sequences. Wildfire smoke keeps its label,
    any other smoke is `other_smoke` and a false positive is `other`."""
    sequences = []
    for meta in sorted(root.glob("raw/*/data/*/meta.json")):
        lanes = json.loads(meta.read_text())["lanes"]
        types = lanes[0]["smoke_types"] or lanes[0]["false_positive_types"]
        if len(lanes) != 1 or len(types) != 1:
            continue
        label = "other_smoke" if lanes[0]["kind"] == "smoke" else "other"
        frames = [
            {
                "id": k,
                "boxes": [box["xyxyn"] for box in step["boxes"]],
                "path": meta.parent / "images" / f"{step['frame']}.jpg",
            }
            for k, step in enumerate(lanes[0]["track"])
        ]
        sequences.append(
            {
                "id": meta.parent.name,
                "camera_name": "_".join(meta.parent.name.split("_")[:2]),
                "is_wildfire": "wildfire_smoke" if types == ["wildfire"] else label,
                "kind": types[0],
                "detections": [f for f in frames if f["path"].exists()],
            }
        )
    return sequences


def main():
    parser = argparse.ArgumentParser(description="Batch of images to review")
    parser.add_argument("--dataset", default="sis-67", help="folder under data/")
    parser.add_argument("--pyro-dataset", type=Path, help="pyro-dataset data folder")
    parser.add_argument("--name", required=True, help="batch folder under data/")
    parser.add_argument("--per-label", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sequences", type=int, nargs="+", metavar="SEQUENCE_ID")
    args = parser.parse_args()

    folder = DATA / args.dataset
    if args.pyro_dataset:
        sequences = local_sequences(args.pyro_dataset)
    else:
        data = json.loads((folder / "sequences.json").read_text())
        sequences = [s for s in data["sequences"] if "detections" in s]

    def path_of(seq, frame):
        return frame.get("path") or frame_path(folder, seq, frame)

    if args.sequences:
        chosen = [s for s in sequences if s["id"] in set(args.sequences)]
    else:
        chosen = pick(sequences, args.per_label, args.seed)
    out = DATA / args.name
    if (out / "annotations.json").exists():
        raise SystemExit(f"{out} already holds annotations: delete it to rebuild.")

    missing = [s["id"] for s in chosen if not path_of(s, frames_of(s)[0]).exists()]
    if missing:
        # All of them: frames on disk are skipped, others may lack context.
        ids = " ".join(str(s["id"]) for s in chosen)
        raise SystemExit(
            f"{len(missing)} of {len(chosen)} sequences have no frame yet. Run:\n"
            f"uv run download_sequences.py --dataset {args.dataset} --context "
            f"--images-of {ids}"
        )

    random.Random(args.seed).shuffle(chosen)  # mix the labels
    out.mkdir(parents=True)
    (DATA / "models").mkdir(exist_ok=True)
    model = SAM(str(DATA / "models" / MODEL))
    items = []
    for n, seq in enumerate(chosen, 1):
        reference = frames_of(seq)[0]
        box = real_boxes(reference)[0]
        region = region_around(box)
        frames = [f for f in frames_of(seq, context=True) if path_of(seq, f).exists()]
        names = []
        for k, frame in enumerate(frames):
            image = Image.open(path_of(seq, frame)).convert("RGB")
            scale = (*image.size, *image.size)
            pixels = tuple(round(v * s) for v, s in zip(region, scale, strict=True))
            crop = image.crop(pixels)
            size = (WIDTH, round(WIDTH * crop.height / crop.width))
            if frame is reference:
                # Ultralytics reads numpy images as BGR.
                prompt = [to_pixels(box, region, crop.size)]
                mask = segment(model, np.array(crop)[:, :, ::-1], bboxes=prompt)
                shown = Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)
                outline(np.array(shown)).save(out / f"{n:02d}_mask.png")
            names.append(f"{n:02d}_{k}.jpg")
            crop.resize(size, Image.Resampling.LANCZOS).save(
                out / names[-1], quality=92
            )
        items.append(
            {
                "n": n,
                "dataset": "pyro-dataset" if args.pyro_dataset else args.dataset,
                "seq": seq["id"],
                "label": " / ".join(
                    filter(None, (seq["is_wildfire"], seq.get("kind")))
                ),
                "box": box,
                "region": region,
                "images": names,
                "ref": frames.index(reference),
                "mask": f"{n:02d}_mask.png",
                "blind": n % 2 == 0,
                "claude": None,
                "human": None,
            }
        )
        print(f"\r{n}/{len(chosen)}", end="", flush=True)
    (out / "annotations.json").write_text(json.dumps(items, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()

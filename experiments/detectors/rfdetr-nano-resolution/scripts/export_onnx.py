"""Export a trained RF-DETR-nano to ONNX at a fixed rectangular input shape.

The shape is what a ``--frame-width`` x ``--frame-height`` camera frame becomes
with short side = ``--short-side`` (e.g. 1280x720 @ 576 -> 576x1024), i.e. the
deployment shape for Pyronear's 16:9 cameras. Also writes a dynamic-INT8 copy
(``*_int8.onnx``; ONNX Runtime ``quantize_dynamic``, no calibration data).

    uv run python scripts/export_onnx.py \
        --checkpoint data/06_models/rfdetr-nano-r1024x576/checkpoint_best_total.pth \
        --short-side 576 --frame-width 1280 --frame-height 720 \
        --output-dir data/06_models/rfdetr-nano-r1024x576/onnx
"""

import argparse
import logging
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from rfdetr import RFDETRNano

from rfdetr_nano_resolution.rfdetr_patches import baked_pos_embed
from rfdetr_nano_resolution.shapes import rect_shape

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--short-side", type=int, required=True)
    p.add_argument("--frame-width", type=int, required=True)
    p.add_argument("--frame-height", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    h, w = rect_shape(args.frame_width, args.frame_height, args.short_side)
    model = RFDETRNano.from_checkpoint(
        str(args.checkpoint), resolution=args.short_side, num_classes=1, device="cpu"
    )
    tmp = args.output_dir / "_export"
    # Rectangular shapes: bake the exact (antialiased) pos-embed resize as a
    # constant, since ONNX has no antialiased bicubic op.
    with baked_pos_embed(model.model.model, h, w):
        model.export(output_dir=str(tmp), shape=(h, w), simplify=False, verbose=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fp32 = args.output_dir / f"model_{w}x{h}.onnx"
    shutil.move(str(next(tmp.glob("*.onnx"))), fp32)
    shutil.rmtree(tmp, ignore_errors=True)
    int8 = fp32.with_name(fp32.stem + "_int8.onnx")
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    logger.info("Exported %s and %s (input %dx%d)", fp32.name, int8.name, w, h)


if __name__ == "__main__":
    main()

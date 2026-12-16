"""Input-shape arithmetic for RF-DETR's rectangular (aspect-preserving) mode.

With ``square_resize_div_64=False`` RF-DETR resizes each image so its **short
side** equals ``resolution`` (keeping the aspect ratio) and the batch collator
pads both sides up to a multiple of ``patch_size * num_windows`` (32 for nano).
Inference and ONNX export instead take an explicit ``(height, width)``. This
module computes that shape for a given frame size so training, inference and
export all agree.
"""

import math

#: patch_size (16) * num_windows (2) for RF-DETR-nano: both input sides must be
#: multiples of this.
NANO_BLOCK = 32


def rect_shape(
    frame_w: int, frame_h: int, short_side: int, block: int = NANO_BLOCK
) -> tuple[int, int]:
    """``(height, width)`` RF-DETR sees for a frame resized by its short side.

    The short side is set to ``short_side`` (must be a multiple of ``block``);
    the long side keeps the aspect ratio and is rounded **up** to a multiple of
    ``block`` (the collator pads; inference resizes to the same size).

    >>> rect_shape(1280, 720, 576)
    (576, 1024)
    >>> rect_shape(1280, 720, 448)
    (448, 800)
    """
    if short_side % block:
        raise ValueError(f"short_side={short_side} is not a multiple of {block}")
    if frame_w >= frame_h:
        long_side = frame_w * short_side / frame_h
        return short_side, block * math.ceil(round(long_side, 6) / block)
    long_side = frame_h * short_side / frame_w
    return block * math.ceil(round(long_side, 6) / block), short_side

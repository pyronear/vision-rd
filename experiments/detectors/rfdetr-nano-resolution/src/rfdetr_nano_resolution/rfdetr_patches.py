"""Workaround for rfdetr 1.7.1's rectangular (non-square) resize pipeline.

With ``square_resize_div_64=False`` rfdetr builds its train and val resizes as
``SmallestMaxSize(scale)`` followed by ``LongestMaxSize(1333)``, intended as a
cap on the long side. But Albumentations' ``LongestMaxSize`` resizes *both up and
down* so that the long side equals ``max_size``. Every 16:9 frame therefore ends
up at 1333x750 regardless of ``resolution``, and the multi-scale jitter is
silently discarded (verified in ``tests/test_rfdetr_patches.py``).

:func:`apply` removes that ``LongestMaxSize`` step from the train resize config
and the val/test transforms. For our data it is only a safety cap that never needs
to fire: 16:9 frames at the largest jitter scale (short side 736) reach a long
side of 1308 < 1333. Call it before building the model/dataloaders. The square
pipeline (``square_resize_div_64=True``, used by the 1024x1024 baseline) and
``predict``/ONNX export are unaffected.
"""

from contextlib import contextmanager
from typing import Any

import torch

_APPLIED = False


def _strip_longest_max_size(cfg: Any) -> Any:
    """Recursively drop ``{"LongestMaxSize": ...}`` entries from an Albu config."""
    if isinstance(cfg, list):
        return [_strip_longest_max_size(c) for c in cfg if not _is_lms(c)]
    if isinstance(cfg, dict):
        return {k: _strip_longest_max_size(v) for k, v in cfg.items()}
    return cfg


def _is_lms(entry: Any) -> bool:
    return isinstance(entry, dict) and set(entry) == {"LongestMaxSize"}


def _wraps_only_lms(wrapper: Any) -> bool:
    """True if an ``AlbumentationsWrapper`` holds just a ``LongestMaxSize``.

    The wrapper's ``transform`` is either the op itself or an Albumentations
    ``Compose`` around it.
    """
    t = wrapper.transform
    ops = list(getattr(t, "transforms", [t]))
    return len(ops) == 1 and type(ops[0]).__name__ == "LongestMaxSize"


def apply() -> None:
    """Patch ``rfdetr.datasets.coco`` in place (idempotent)."""
    global _APPLIED
    if _APPLIED:
        return
    import rfdetr.datasets.coco as coco  # noqa: PLC0415
    from rfdetr.datasets.transforms import AlbumentationsWrapper  # noqa: PLC0415

    orig_build = coco._build_train_resize_config
    orig_make = coco.make_coco_transforms

    def build_train_resize_config(scales, *, square, max_size=None):
        return _strip_longest_max_size(
            orig_build(scales, square=square, max_size=max_size)
        )

    def make_coco_transforms(image_set, resolution, *args, **kwargs):
        t = orig_make(image_set, resolution, *args, **kwargs)
        t.transforms = [
            x
            for x in t.transforms
            if not (isinstance(x, AlbumentationsWrapper) and _wraps_only_lms(x))
        ]
        return t

    coco._build_train_resize_config = build_train_resize_config
    coco.make_coco_transforms = make_coco_transforms
    _APPLIED = True


@contextmanager
def baked_pos_embed(module, height: int, width: int):
    """Bake the backbone's resized positional embedding into ``module`` for export.

    RF-DETR resizes DINOv2's square positional-embedding grid to the input's
    patch grid at every forward, with *antialiased* bicubic interpolation. ONNX
    (opset 17) has no antialiased bicubic op, so exporting a rectangular shape
    fails, and plain bicubic is not a substitute: PyTorch's antialiased kernel
    uses a different cubic coefficient even when upsampling, which shifts scores.
    For a fixed export shape the resized embedding is a constant, so compute it
    once here, eagerly and exactly as at train/inference time, and have every
    embeddings layer return it; the exported graph then contains no resize.
    Calls with any other input size fall back to the original method.
    """
    from rfdetr.models.backbone.dinov2_with_windowed_attn import (  # noqa: PLC0415
        WindowedDinov2WithRegistersEmbeddings as Emb,
    )

    patched = []
    for m in module.modules():
        if not isinstance(m, Emb):
            continue
        p = m.config.patch_size
        dim = m.position_embeddings.shape[-1]
        dummy = m.position_embeddings.new_zeros(
            1, 1 + (height // p) * (width // p), dim
        )
        with torch.no_grad():
            pe = m.interpolate_pos_encoding(dummy, height, width).detach().clone()
        orig = m.interpolate_pos_encoding

        def baked(embeddings, h, w, _pe=pe, _orig=orig):
            if int(h) == height and int(w) == width:
                return _pe
            return _orig(embeddings, h, w)

        m.interpolate_pos_encoding = baked
        patched.append((m, orig))
    if not patched:
        raise RuntimeError("no WindowedDinov2WithRegistersEmbeddings found to patch")
    try:
        yield
    finally:
        for m, orig in patched:
            m.interpolate_pos_encoding = orig

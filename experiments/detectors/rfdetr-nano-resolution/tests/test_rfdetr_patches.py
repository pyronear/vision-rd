"""The rectangular resize pipeline must honour ``resolution`` and multi-scale jitter.

Guards the workaround in ``rfdetr_patches``: without it, rfdetr 1.7.1 resizes
every 16:9 frame to 1333x750 regardless of the requested short side.
"""

import collections

import numpy as np
import pytest
import torch
from PIL import Image

rfdetr_coco = pytest.importorskip("rfdetr.datasets.coco")

from rfdetr_nano_resolution import rfdetr_patches  # noqa: E402


def _sample():
    img = Image.fromarray(np.zeros((720, 1280, 3), dtype=np.uint8))
    tgt = {
        "boxes": torch.tensor([[100.0, 100.0, 200.0, 160.0]]),
        "labels": torch.tensor([1]),
        "image_id": torch.tensor(1),
        "area": torch.tensor([6000.0]),
        "iscrowd": torch.tensor([0]),
        "orig_size": torch.tensor([720, 1280]),
        "size": torch.tensor([720, 1280]),
    }
    return img, tgt


def _train_shapes(short, n=150):
    t = rfdetr_coco.make_coco_transforms(
        "train",
        short,
        multi_scale=True,
        expanded_scales=True,
        skip_random_resize=False,
        patch_size=16,
        num_windows=2,
    )
    img, tgt = _sample()
    return collections.Counter(tuple(t(img, dict(tgt))[0].shape[-2:]) for _ in range(n))


@pytest.mark.parametrize(
    ("short", "val_shape"), [(576, (576, 1024)), (448, (448, 796))]
)
def test_patched_pipeline_honours_resolution(short, val_shape):
    rfdetr_patches.apply()
    img, tgt = _sample()
    val = rfdetr_coco.make_coco_transforms("val", short)
    assert tuple(val(img, dict(tgt))[0].shape[-2:]) == val_shape

    shapes = _train_shapes(short)
    rect = [(h, w) for h, w in shapes if h != w]
    # multi-scale jitter: several short sides, all within short +- 5*32
    short_sides = {h for h, _ in rect}
    assert len(short_sides) >= 5
    assert min(short_sides) >= short - 5 * 32 and max(short_sides) <= short + 5 * 32
    assert all(1.7 <= w / h <= 1.8 for h, w in rect)  # 16:9 kept
    assert max(w for _, w in shapes) < 1333  # no forced upscale to 1333

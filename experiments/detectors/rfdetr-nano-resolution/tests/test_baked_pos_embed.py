"""Baking the resized positional embedding must not change the model's output."""

import pytest
import torch

rfdetr = pytest.importorskip("rfdetr")

from rfdetr_nano_resolution.rfdetr_patches import baked_pos_embed  # noqa: E402


@pytest.mark.parametrize(("short", "hw"), [(576, (576, 1024)), (448, (448, 800))])
def test_baked_pos_embed_matches_eager(short, hw):
    net = rfdetr.RFDETRNano(resolution=short, num_classes=1, device="cpu").model.model
    net.eval()
    x = torch.randn(1, 3, *hw, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = net(x)
        with baked_pos_embed(net, *hw):
            baked = net(x)
        restored = net(x)
    for k in ("pred_logits", "pred_boxes"):
        assert torch.allclose(ref[k], baked[k], atol=1e-5), k
        assert torch.equal(ref[k], restored[k]), k  # patch fully undone

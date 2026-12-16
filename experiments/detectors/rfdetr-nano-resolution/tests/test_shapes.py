"""Tests for the rectangular input-shape arithmetic."""

import pytest

from rfdetr_nano_resolution.shapes import rect_shape


@pytest.mark.parametrize(
    ("frame", "short", "expected"),
    [
        ((1280, 720), 576, (576, 1024)),  # 16:9, exact
        ((1280, 720), 448, (448, 800)),  # 796 padded up to 800
        ((1280, 960), 576, (576, 768)),  # 4:3
        ((720, 1280), 576, (1024, 576)),  # portrait
        ((1024, 1024), 576, (576, 576)),  # square
    ],
)
def test_rect_shape(frame, short, expected):
    h, w = rect_shape(*frame, short)
    assert (h, w) == expected
    assert h % 32 == 0 and w % 32 == 0


def test_rect_shape_rejects_non_block_short_side():
    with pytest.raises(ValueError):
        rect_shape(1280, 720, 500)

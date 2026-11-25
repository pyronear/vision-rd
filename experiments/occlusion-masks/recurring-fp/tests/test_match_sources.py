"""Needs OpenCV: uv run --with ultralytics python -m pytest tests/"""

import pytest

np = pytest.importorskip("numpy")
match_sources = pytest.importorskip("match_sources")


def test_shift_recovers_a_known_camera_move():
    scene = np.random.default_rng(0).random((120, 320)).astype(np.float32)
    moved = np.roll(scene, (-3, 7), axis=(0, 1))  # 3 px up, 7 px right
    dx, dy = match_sources.shift(scene, moved)
    assert abs(dx - 7) < 0.5
    assert abs(dy + 3) < 0.5
    # Seen from any of three references, a frame gets the same shift.
    views = [np.roll(scene, (k, 2 * k), axis=(0, 1)) for k in range(5)]
    assert max(max(gap) for gap in match_sources.closure(views)) < 0.5


def test_one_point_per_emitter_once_the_shift_is_removed():
    plant = [(0.69, 0.417), (0.71, 0.417), (0.73, 0.418)]
    (point, group), (other, _) = match_sources.emitters([*plant, (0.30, 0.42)])[::-1]
    assert group == plant
    assert point == (0.71, 0.417)
    assert other == (0.30, 0.42)
    assert all(match_sources.near(o, point, match_sources.TOL) for o in plant)

    # The same plant seen after the camera dropped by 5 px on a 720 px frame.
    seen = (0.71, 0.417 + 5 / 720)
    assert not match_sources.near(seen, point, match_sources.TOL)
    steady = (seen[0], seen[1] - 5 / 720)
    assert match_sources.near(steady, point, match_sources.TOL)

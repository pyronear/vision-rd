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


def test_vertical_shift_is_trusted_when_most_images_agree():
    scene = np.random.default_rng(0).random((120, 320)).astype(np.float32)
    down = np.roll(scene, 4, axis=0)  # the sequence sits 4 px lower
    astray = np.roll(scene, 9, axis=0)  # an image that registers elsewhere
    dy, trusted = match_sources.vertical(scene, [down] * 4)
    assert abs(dy - 4) < 0.5
    assert trusted
    # One image astray out of four changes nothing: the median ignores it.
    dy, trusted = match_sources.vertical(scene, [down, down, astray, down])
    assert abs(dy - 4) < 0.5
    assert trusted
    # Another view: its images agree with each other, not with the reference.
    other = np.random.default_rng(1).random((120, 320)).astype(np.float32)
    assert not match_sources.vertical(scene, [other] * 4)[1]
    # A frame rotated by half a degree: one shift is only right at its centre.
    cv2 = pytest.importorskip("cv2")
    wide = np.random.default_rng(2).random((200, 1280)).astype(np.float32)
    wide = cv2.GaussianBlur(wide, (0, 0), 3)
    turn = cv2.getRotationMatrix2D((640, 100), 0.5, 1)
    tilted = cv2.warpAffine(wide, turn, (1280, 200), borderMode=cv2.BORDER_REFLECT)
    gap, sharp = match_sources.halves(wide, tilted)
    assert sharp >= match_sources.SAME_VIEW and 4 < abs(gap) < 7  # 5.6 px expected
    assert not match_sources.vertical(wide, [tilted] * 4)[1]
    assert match_sources.vertical(wide, [np.roll(wide, 3, axis=0)] * 4)[1]
    # Two out of four: nothing says which pair is right.
    assert not match_sources.vertical(scene, [down, down, astray, astray])[1]
    # Seen from any of three references, a sequence gets the same shift.
    sequences = [[np.roll(scene, k, axis=0)] * 2 for k in range(5)]
    assert all(gap < 0.5 and ok for gap, ok in match_sources.closure(sequences))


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


def test_boxes_are_read_back_from_their_red_outline():
    alert_board = pytest.importorskip("alert_board")
    frame = np.full((720, 1280, 3), 140, np.uint8)
    frame[300:340, 600:603] = frame[300:340, 677:680] = (30, 30, 230)  # BGR red
    frame[300:303, 600:680] = frame[337:340, 600:680] = (30, 30, 230)
    frame[500:520, 100:120] = (30, 30, 230)  # a red patch is not a box
    (box,) = alert_board.red_boxes(frame)
    assert box == pytest.approx(
        [600 / 1280, 300 / 720, 680 / 1280, 340 / 720], abs=0.002
    )


def test_frames_of_a_pose_are_registered_on_its_most_recent_one(tmp_path):
    cv2 = pytest.importorskip("cv2")
    reference_age = pytest.importorskip("reference_age")
    scene = np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8)
    scene[..., 1] //= 3  # coloured: a daylight frame
    for day, move in ((1, 4), (2, 0), (3, 0)):  # day 1 sits 4 px lower
        images = tmp_path / "pose-7" / f"2026-01-0{day}T10-00-00_cam-90_sequence-{day}"
        (images / "images").mkdir(parents=True)
        frame = np.roll(scene, move, axis=0)
        cv2.imwrite(str(images / "images" / "frame.png"), frame)
        (images / "images" / "frame.png").rename(images / "images" / "frame.jpg")
    first, second = reference_age.measure(tmp_path / "pose-7")
    assert round(first["age"]) == 2 and round(second["age"]) == 1
    assert abs(first["dy"] - 4) < 0.5 and abs(second["dy"]) < 0.5
    assert first["sharp"] >= reference_age.SAME_VIEW
    assert abs(second["step"] + 4) < 0.5  # from day 1 to day 2, 4 px back up

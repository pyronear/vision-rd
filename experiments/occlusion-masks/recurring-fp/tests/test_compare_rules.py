from compare_rules import (
    base_band_rule,
    bottom_centre_rule,
    caught,
    ioa_rule,
    iou_rule,
)

SOURCE = [0.49, 0.58, 0.51, 0.61]  # chimney outlet
CALM = [0.49, 0.52, 0.54, 0.60]
WIND = [0.30, 0.54, 0.51, 0.61]  # long plume blown to the left
PUFF = [0.495, 0.585, 0.51, 0.60]
FIRE_IN_FRONT = [0.44, 0.50, 0.56, 0.72]  # starts lower than the chimney
DRIFTED = [0.30, 0.50, 0.40, 0.56]  # detached piece of the plume
DOWNWIND = [0.53, 0.55, 0.56, 0.605]  # on the horizon, just past the source
BELOW = [0.49, 0.60, 0.51, 0.64]  # same column, base lower in the image
NONE = (0.0, 0.0)


def test_base_band_follows_the_source_whatever_the_plume_shape():
    for plume in (CALM, WIND, PUFF):
        assert base_band_rule(plume, SOURCE, NONE)
    assert not base_band_rule(FIRE_IN_FRONT, SOURCE, NONE)
    assert not base_band_rule(DRIFTED, SOURCE, (0.02, 0.02))


def test_other_rules_lose_the_wind_blown_plume():
    assert not iou_rule(WIND, SOURCE, NONE)
    assert not ioa_rule(WIND, SOURCE, NONE)
    assert not bottom_centre_rule(WIND, SOURCE, NONE)
    assert bottom_centre_rule(PUFF, SOURCE, NONE)


def test_sticky_keeps_a_sequence_caught_once_it_touched_the_source():
    tube = [DRIFTED, PUFF, DRIFTED]
    assert caught(tube, [SOURCE], base_band_rule, NONE) == [False, True, False]
    assert caught(tube, [SOURCE], base_band_rule, NONE, sticky=True) == [
        False,
        True,
        True,
    ]


def test_horizontal_tolerance_reaches_downwind_without_reaching_below():
    assert not base_band_rule(DOWNWIND, SOURCE, NONE)
    assert base_band_rule(DOWNWIND, SOURCE, (0.04, 0.005))
    assert not base_band_rule(BELOW, SOURCE, (0.06, 0.005))
    assert base_band_rule(BELOW, SOURCE, (0.06, 0.03))

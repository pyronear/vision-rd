from compare_rules import (
    base_band_rule,
    bottom_centre_rule,
    capped_base_band_rule,
    half_removed,
    ioa_rule,
    iou_rule,
    main_track,
    origin,
    origin_case,
    origin_rule,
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


def test_cap_lets_a_tall_column_through_even_from_the_source():
    column = [0.47, 0.40, 0.53, 0.61]  # seven times the height of the zone
    assert base_band_rule(column, SOURCE, NONE)
    assert not capped_base_band_rule(column, SOURCE, NONE)
    assert capped_base_band_rule(PUFF, SOURCE, NONE)


def test_half_removed_counts_boxes_of_the_sequence():
    assert half_removed([PUFF, DRIFTED], [SOURCE], base_band_rule, NONE)
    assert not half_removed([PUFF, DRIFTED, DRIFTED], [SOURCE], base_band_rule, NONE)


def test_horizontal_tolerance_reaches_downwind_without_reaching_below():
    assert not base_band_rule(DOWNWIND, SOURCE, NONE)
    assert base_band_rule(DOWNWIND, SOURCE, (0.04, 0.005))
    assert not base_band_rule(BELOW, SOURCE, (0.06, 0.005))
    assert base_band_rule(BELOW, SOURCE, (0.06, 0.03))


def test_origin_is_the_edge_that_stays_put():
    # Left edge fixed on the chimney, right edge pushed around by the wind.
    plume = [[0.50, 0.55, 0.50 + w, 0.60] for w in (0.03, 0.06, 0.045, 0.09)]
    assert origin(plume) == (0.50, 0.60)
    assert origin_rule(plume, [SOURCE], NONE)
    assert not half_removed(plume, [SOURCE], bottom_centre_rule, NONE)
    # Two boxes show no stable edge: back to the bottom-centre.
    assert origin(plume[:2])[0] > 0.51


def test_scaled_tolerance_follows_the_width_of_the_plume():
    tol = (0.02, 0.005)
    # Both start 0.03 right of the chimney: too far for the fixed tolerance.
    wide = [[0.54, 0.55, 0.54 + w, 0.60] for w in (0.06, 0.09, 0.08, 0.10)]
    puff = [[0.54, 0.585, 0.55, 0.60]] * 4
    assert not origin_rule(wide, [SOURCE], tol)
    assert origin_rule(wide, [SOURCE], tol, scale=1.0)
    assert not origin_rule(puff, [SOURCE], tol, scale=1.0)


def test_a_box_that_stays_put_is_read_at_its_bottom_centre():
    # A building: the left edge jitters three times less than the right one,
    # but neither really moves, so no edge is taken for a source.
    still = [[0.40 + d, 0.50, 0.50 + 3 * d, 0.60] for d in (0, 0.001, -0.001, 0)]
    assert origin_case(still) == "fixed"
    assert abs(origin(still)[0] - 0.45) < 0.002
    drifting = [[0.40 + d, 0.50, 0.50 + d, 0.60] for d in (0, 0.02, 0.04, 0.06)]
    assert origin_case(drifting) == "unclear"
    assert origin_case(still[:2]) == "unclear"


def test_the_origin_is_read_on_the_detected_smoke_only():
    plume = [[0.50, 0.55, 0.50 + w, 0.60] for w in (0.03, 0.06, 0.045)]
    other = [0.80, 0.50, 0.84, 0.56]  # the box jumped to another smoke once
    mixed = [plume[0], other, *plume[1:]]
    assert main_track(mixed) == plume
    assert origin(main_track(mixed))[0] == 0.50
    assert origin(mixed)[0] > 0.51  # mixing both moves the origin away
    # As many boxes on each smoke: the one the sequence started on.
    assert main_track([other, plume[0], other, plume[1]]) == [other, other]

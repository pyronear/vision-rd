from download_sequences import recurring


def test_recurring_keeps_only_places_seen_on_several_days():
    def seq(i, day, box, pose=1, label=None):
        return {
            "id": i,
            "pose_id": pose,
            "started_at": f"2026-08-{day:02d}T10:00:00",
            "is_wildfire": label,
            "detections": [{"boxes": [box, [0, 0, 0, 0]]}],
        }

    chimney = [
        seq(1, 1, [0.50, 0.50, 0.54, 0.60]),  # calm day
        seq(2, 2, [0.40, 0.55, 0.52, 0.61]),  # wind to the left
        seq(3, 3, [0.51, 0.57, 0.53, 0.60]),  # small puff
    ]
    others = [
        seq(4, 4, [0.10, 0.10, 0.15, 0.15]),  # isolated
        seq(5, 5, [0.50, 0.50, 0.54, 0.60], pose=2),  # other pose
        seq(6, 6, [0.50, 0.50, 0.54, 0.60], label="wildfire_smoke"),
        seq(7, 7, [0.80, 0.50, 0.84, 0.60]),  # same day twice: not recurring
        seq(8, 7, [0.80, 0.50, 0.84, 0.60]),
        seq(9, 8, [0, 0, 0, 0]),  # placeholder box only
    ]
    # A chain a-b-c where a and c do not overlap: only b sees three days.
    chain = [
        seq(10, 9, [0.20, 0.80, 0.24, 0.84]),
        seq(11, 10, [0.25, 0.80, 0.29, 0.84]),
        seq(12, 11, [0.30, 0.80, 0.34, 0.84]),
    ]
    kept = recurring(chimney + others + chain, iou_thr=0.05, margin=0.02, min_days=3)
    assert set(kept) == {1, 2, 3, 11}, kept
    assert kept[1] == "1:0.525:0.600", kept[1]

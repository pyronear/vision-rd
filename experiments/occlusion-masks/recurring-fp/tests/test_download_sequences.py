import json

import download_sequences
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


def test_download_resumes_a_partial_file_and_keeps_it_on_error(tmp_path, monkeypatch):
    raw = tmp_path / "sequences.json"
    partial = [{"id": 1, "detections": []}, {"id": 2}, {"id": 3}]
    raw.write_text(json.dumps({"cameras": [], "masks": {}, "sequences": partial}))

    def fake_pages(path, token, limit, **params):
        if "/3/" in path:
            raise OSError("HTTP 401")  # token expired
        yield {
            "id": 9,
            "recorded_at": "2026-08-01T10:00:00",
            "bucket_key": "key",
            "bbox": "[(0.1, 0.1, 0.2, 0.2, 0.5)]",
        }

    monkeypatch.setattr(download_sequences, "login", lambda: "token")
    monkeypatch.setattr(download_sequences, "pages", fake_pages)
    download_sequences.download(raw, "", days=1)

    saved = json.loads(raw.read_text())["sequences"]
    assert saved[0]["detections"] == []
    assert saved[1]["detections"][0]["boxes"] == [[0.1, 0.1, 0.2, 0.2]]
    assert "detections" not in saved[2]


def test_pick_takes_each_label_and_spreads_over_cameras():
    def seq(i, camera, label):
        return {
            "id": i,
            "camera_name": camera,
            "is_wildfire": label,
            "detections": [{"boxes": [[0.1, 0.1, 0.2, 0.2]]}],
        }

    labels = ("wildfire_smoke", "other_smoke", "other", None)
    sequences = [seq(i, "big" if i < 80 else "small", labels[i % 4]) for i in range(96)]
    chosen = download_sequences.pick(sequences, per_label=4)
    assert [s["is_wildfire"] for s in chosen] == [
        label for label in labels[:3] for _ in range(4)
    ]
    cameras = [s["camera_name"] for s in chosen if s["is_wildfire"] == "other"]
    assert sorted(cameras) == ["big", "big", "small", "small"]
    assert chosen == download_sequences.pick(sequences, per_label=4)

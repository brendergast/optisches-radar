import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar.geometry import focal_px, locate  # noqa: E402


def test_person_center_distance():
    w, h, fov = 3840, 2160, 90.0
    f = focal_px(w, fov)  # 1920 px
    box_h = f * 1.7 / 10.0  # Person in 10 m
    det = {"box": [w / 2 - 50, 500, w / 2 + 50, 500 + box_h], "score": 0.9, "cls": "person"}
    o = locate(det, w, h, fov, heading_deg=30.0)
    assert abs(o["distance_m"] - 10.0) < 1e-6
    assert abs(o["bearing_deg"] - 30.0) < 1e-6
    assert not o["truncated"]


def test_edge_of_fov():
    w, h, fov = 3840, 2160, 90.0
    det = {"box": [w - 20, 1000, w, 1200], "score": 0.9, "cls": "car"}
    o = locate(det, w, h, fov, heading_deg=350.0)
    assert 40 < o["offset_deg"] < 45  # rechter Rand ~ +45°
    assert 30 < o["bearing_deg"] < 35  # über 360° umgebrochen

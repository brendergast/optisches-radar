import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar.geometry import locate  # noqa: E402
from radar.heading import DEFAULTS, optics  # noqa: E402

CURVE = [[0.0, 1.0], [0.5, 1.6], [1.0, 2.85]]


def cam(zoom_t=0.0, heading=0.0, curve=CURVE, lens_k=0.0):
    s = dict(DEFAULTS, zoom_curve=curve, zoom_s_full=12.0, zoom_t=zoom_t, heading_deg=heading, lens_k=lens_k)
    s["focal_rel"], s["distortion_k"], s["hfov_deg"] = optics(s, zoom_t)
    return s


def test_fov_endpoints():
    assert abs(cam(0.0)["hfov_deg"] - 96.0) < 1e-6
    tele = 2 * math.degrees(math.atan(math.tan(math.radians(48)) / 2.85))
    assert abs(cam(12.0)["hfov_deg"] - tele) < 1e-6
    assert abs(cam(0.0, curve=[])["hfov_deg"] - 96.0) < 1e-6


def test_person_center_distance():
    w, h = 3840, 2160
    c = cam(0.0, heading=30.0)
    f = c["focal_rel"] * w / 2
    box_h = f * 1.7 / 10.0  # Person in 10 m
    det = {"box": [w / 2 - 50, 100, w / 2 + 50, 100 + box_h], "score": 0.9, "cls": "person"}
    o = locate(det, w, h, c)
    assert abs(o["distance_m"] - 10.0) < 1e-6
    assert abs(o["bearing_deg"] - 30.0) < 1e-6


def test_edge_bearing_matches_fov():
    w, h = 3840, 2160
    for z in (0.0, 6.0, 12.0):
        c = cam(z, heading=350.0)
        det = {"box": [w - 2, 1000, w + 2, 1200], "score": 0.9, "cls": "car"}  # Mitte genau am Rand
        o = locate(det, w, h, c)
        assert abs(o["offset_deg"] - c["hfov_deg"] / 2) < 1e-6


def test_lens_k_keeps_edge():
    w, h = 3840, 2160
    c = cam(0.0, lens_k=0.1)
    assert abs(c["hfov_deg"] - 96.0) < 1e-6
    det = {"box": [w - 2, 1000, w + 2, 1200], "score": 0.9, "cls": "car"}
    assert abs(locate(det, w, h, c)["offset_deg"] - 48.0) < 1e-6


def test_edge_flags():
    w, h = 3840, 2160
    c = cam(0.0)
    mid = locate({"box": [1800, 500, 2000, 1500], "score": 0.9, "cls": "person"}, w, h, c)
    left = locate({"box": [0, 500, 200, 1500], "score": 0.9, "cls": "person"}, w, h, c)
    bottom = locate({"box": [1800, 500, 2000, h], "score": 0.9, "cls": "person"}, w, h, c)
    assert not mid["edge"] and not mid["truncated"]
    assert left["edge"] and not left["truncated"]
    assert bottom["truncated"] and not bottom["edge"]

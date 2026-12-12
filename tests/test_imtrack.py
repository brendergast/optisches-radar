import random
import statistics

from radar.geometry import locate
from radar.imtrack import ImageTracker, wrap, x_for_offset

W, H = 3840, 2160


def cam(heading=0.0, fr=1.2, k=0.0):
    return {"focal_rel": fr, "distortion_k": k, "heading_deg": heading}


def person_at(bearing, c, h_px=900, noise=0.0, rnd=None):
    """Erkennung einer Person mit Weltpeilung `bearing` bei Kamerastellung c (Boxkanten verrauscht)."""
    cx = x_for_offset(wrap(bearing - c["heading_deg"]), W, c)
    n = (lambda: rnd.gauss(0, noise)) if noise else (lambda: 0.0)
    w = h_px * 0.4
    box = [cx - w / 2 + n(), 900 + n(), cx + w / 2 + n(), 900 + h_px + n()]
    return locate({"cls": "person", "score": 0.8, "box": box}, W, H, c)


def test_inverse_projection():
    for k in (0.0, 0.1):
        c = cam(k=k)
        for off in (-40, -10, 0, 5, 30):
            x = x_for_offset(off, W, c)
            o = locate({"cls": "person", "score": 1, "box": [x - 10, 500, x + 10, 900]}, W, H, c)
            assert abs(wrap(o["offset_deg"] - off)) < 0.01, (k, off, o["offset_deg"])


def test_smooths_jitter():
    rnd = random.Random(1)
    tr, c = ImageTracker(), cam()
    raw, smooth = [], []
    for i in range(60):
        o = person_at(30.0, c, noise=25, rnd=rnd)  # ±25 px Kantenrauschen
        out = tr.update([o], i / 15, W, H, c)
        if i >= 10:
            raw.append(o["bearing_deg"])
            smooth.append(out[0]["bearing_deg"])
    assert statistics.pstdev(smooth) < 0.5 * statistics.pstdev(raw)
    assert abs(statistics.mean(smooth) - 30.0) < 0.3


def test_follows_camera_rotation():
    """Kamera dreht 12 °/s, Objekt steht: im Bild wandert es, die Peilung bleibt."""
    tr = ImageTracker()
    ids = set()
    for i in range(45):
        c = cam(heading=10.0 + 12.0 * i / 15)
        out = tr.update([person_at(30.0, c)], i / 15, W, H, c)
        assert len(out) == 1
        ids.add(out[0]["itid"])
        if i > 3:
            assert abs(wrap(out[0]["bearing_deg"] - 30.0)) < 0.2
    assert len(ids) == 1


def test_single_frame_false_detection_is_tentative():
    tr, c = ImageTracker(), cam()
    out = tr.update([person_at(-20.0, c)], 0.0, W, H, c)
    assert out[0]["tentative"]
    out = tr.update([], 1 / 15, W, H, c)
    out = tr.update([], 2 / 15, W, H, c)
    out = tr.update([], 3 / 15, W, H, c)
    assert out == [] and tr.tracks == []


def test_bridges_short_gap_and_keeps_id():
    tr, c = ImageTracker(), cam()
    t = 0.0
    for _ in range(5):
        out = tr.update([person_at(10.0, c)], t, W, H, c)
        t += 1 / 15
    tid = out[0]["itid"]
    out = tr.update([], t, W, H, c)  # ein Aussetzer
    assert len(out) == 1 and out[0]["coast"] and not out[0]["tentative"]
    t += 1 / 15
    out = tr.update([person_at(10.0, c)], t, W, H, c)
    assert out[0]["itid"] == tid and not out[0]["coast"]


def test_two_objects_keep_identities():
    tr, c = ImageTracker(), cam()
    seen = {}
    for i in range(30):
        a, b = person_at(-15.0 + 0.3 * i, c), person_at(15.0 - 0.3 * i, c)
        for o in tr.update([b, a] if i % 2 else [a, b], i / 15, W, H, c):
            side = "links" if o["bearing_deg"] > 180 or o["bearing_deg"] < 0 else "rechts"
            seen.setdefault(o["itid"], set()).add(side)
    assert len(seen) == 2
    assert all(len(v) == 1 for v in seen.values())


def test_output_is_json_serializable():
    import json
    tr, c = ImageTracker(), cam()
    for i in range(5):
        out = tr.update([person_at(5.0, c)], i / 15, W, H, c)
    json.dumps(out)

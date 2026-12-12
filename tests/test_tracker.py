import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar.tracker import Tracker  # noqa: E402


def obj(bearing, dist=10.0, cls="person"):
    return {"cls": cls, "name": cls, "bearing_deg": bearing, "distance_m": dist, "score": 0.9, "width_deg": 2}


def cam(heading, hfov=96.0):
    return {"heading_deg": heading, "hfov_deg": hfov}


def sweep(tr, objs_at, t0, step=10.0):
    """Eine volle Umdrehung in 10°-Schritten; objs_at(heading) liefert die Erkennungen."""
    t = t0
    for h in range(0, 360, int(step)):
        tr.update(objs_at(h), cam(h), now=t)
        t += 0.5
    return t


def visible(h, b, hfov=96.0):
    return abs((b - h + 180) % 360 - 180) < hfov / 2


def test_same_object_one_track():
    tr = Tracker()
    t = sweep(tr, lambda h: [obj(100.0)] if visible(h, 100) else [], 0)
    t = sweep(tr, lambda h: [obj(100.5, 10.3)] if visible(h, 100) else [], t)
    snap = tr.snapshot(now=t)
    assert len(snap) == 1 and snap[0]["status"] == "aktiv" and snap[0]["hits"] > 5


def test_lost_inactive_dropped():
    tr = Tracker()
    t = sweep(tr, lambda h: [obj(200.0)] if visible(h, 200) else [], 0)
    states = []
    for _ in range(5):
        t = sweep(tr, lambda h: [], t)
        snap = tr.snapshot(now=t)
        states.append((snap[0]["status"], snap[0]["missed"]) if snap else None)
    assert states[:4] == [("verloren", 1), ("verloren", 2), ("inaktiv", 3), ("inaktiv", 4)]
    assert states[4] is None


def test_reacquire_resets():
    tr = Tracker()
    t = sweep(tr, lambda h: [obj(50.0)] if visible(h, 50) else [], 0)
    t = sweep(tr, lambda h: [], t)
    t = sweep(tr, lambda h: [obj(51.0)] if visible(h, 50) else [], t)
    snap = tr.snapshot(now=t)
    assert len(snap) == 1 and snap[0]["status"] == "aktiv" and snap[0]["missed"] == 0


def test_two_objects_and_classes():
    tr = Tracker()
    seen = lambda h: [o for o in (obj(10.0), obj(30.0), obj(10.0, cls="car")) if visible(h, o["bearing_deg"])]  # noqa: E731
    t = sweep(tr, seen, 0)
    assert len(tr.snapshot(now=t)) == 3
    tr.update([], cam(180), now=t, classes=["person"])
    assert {s["cls"] for s in tr.snapshot(now=t)} == {"person"}


def test_duplicates_merged():
    tr = Tracker()
    t = sweep(tr, lambda h: [obj(100.0)] if visible(h, 100) else [], 0)
    # Richtungsfehler von 5°: darf kein zweites Objekt ergeben
    t = sweep(tr, lambda h: [obj(105.0)] if visible(h, 100) else [], t)
    assert len(tr.snapshot(now=t)) == 1


def test_dropped_after_5_minutes():
    tr = Tracker()
    tr.update([obj(0.0)], cam(0), now=0.0)
    tr.update([], cam(180), now=10.0)          # aus dem Blick, kein Scan läuft weiter
    assert len(tr.snapshot(now=299.0)) == 1
    assert tr.snapshot(now=301.0) == []


def test_neighbours_seen_together_stay_separate():
    """7 Bücher im Regal, 2,5° auseinander: auch nach dem Wegdrehen 7 Objekte."""
    tr = Tracker()
    books = [60.0 + 2.5 * i for i in range(7)]
    for k in range(10):  # Kamera schaut aufs Regal
        tr.update([obj(b, dist=2.0, cls="book") for b in books], cam(67.5), now=k * 0.1)
    assert len(tr.snapshot(now=1.0)) == 7
    tr.update([], cam(200.0), now=2.0)  # weggedreht
    tr.update([], cam(250.0), now=3.0)
    assert len(tr.snapshot(now=3.0)) == 7
    # nächste Runde: wiedergefunden, weiterhin 7
    t = sweep(tr, lambda h: [obj(b, dist=2.0, cls="book") for b in books if visible(h, b)], 4.0)
    assert len(tr.snapshot(now=t)) == 7

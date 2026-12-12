"""Objektverfolgung über Scans hinweg.

Erkennungen werden über Klasse, Peilung und Abstand dauerhaften Objekten (Tracks) zugeordnet.
Ein "Durchgang" über ein Objekt beginnt, wenn seine Peilung ins Sehfeld kommt, und endet, wenn sie
es wieder verlässt (beim Scannen) oder spätestens nach static_pass_s (bei stehender Kamera).
Endet ein Durchgang ohne Sichtung, zählt das als verpasster Scan:
  0 verpasst  -> aktiv
  1-2         -> verloren (Countdown)
  ab 3        -> inaktiv
  ab 5        -> verworfen
Außerdem wird ein Objekt verworfen, das seit max_age_s (5 min) nicht wiedergefunden wurde.
"""
import itertools
import math
import time


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


class Track:
    _ids = itertools.count(1)

    def __init__(self, o, now):
        self.id = next(Track._ids)
        self.cls, self.name = o["cls"], o["name"]
        self.bearing, self.dist = o["bearing_deg"], o.get("distance_m")
        self.score = o["score"]
        self.first_seen = self.last_seen = now
        self.hits, self.missed = 1, 0
        self.in_view, self.seen_pass, self.pass_start = True, True, now
        self.current = True
        self.together = set()  # ids von Objekten, die gleichzeitig im selben Bild erkannt wurden

    def update(self, o, now, alpha=0.5):
        self.bearing = (self.bearing + alpha * angdiff(o["bearing_deg"], self.bearing)) % 360
        d = o.get("distance_m")
        if d is not None:
            self.dist = d if self.dist is None else self.dist + alpha * (d - self.dist)
        self.score = max(o["score"], 0.8 * self.score)
        self.last_seen, self.hits, self.missed = now, self.hits + 1, 0
        self.seen_pass = self.current = True

    def status(self, lost_inactive):
        if self.missed == 0:
            return "aktiv"
        return "inaktiv" if self.missed >= lost_inactive else "verloren"

    def as_dict(self, now, lost_inactive, lost_drop, max_age_s=None):
        out = {"tid": self.id, "cls": self.cls, "name": self.name, "bearing_deg": self.bearing,
               "distance_m": self.dist, "score": self.score, "hits": self.hits, "missed": self.missed,
               "status": self.status(lost_inactive), "drop_after": lost_drop,
               "drop_in_s": None if max_age_s is None else max(0.0, max_age_s - (now - self.last_seen)),
               "last_seen_s": now - self.last_seen, "age_s": now - self.first_seen, "current": self.current}
        if self.dist is not None:
            out["x_m"] = self.dist * math.sin(math.radians(self.bearing))
            out["y_m"] = self.dist * math.cos(math.radians(self.bearing))
        return out


class Tracker:
    def __init__(self, gate_deg=6.0, gate_rel=0.4, lost_inactive=3, lost_drop=5, max_age_s=300.0,
                 static_pass_s=10.0,
                 view_frac=0.8):
        self.gate_deg, self.gate_rel = gate_deg, gate_rel
        self.lost_inactive, self.lost_drop, self.max_age_s = lost_inactive, lost_drop, max_age_s
        self.static_pass_s, self.view_frac = static_pass_s, view_frac
        self.tracks = []

    def _cost(self, t, o):
        if t.cls != o["cls"]:
            return None
        da = abs(angdiff(o["bearing_deg"], t.bearing))
        gate = max(self.gate_deg, o.get("width_deg", 0) / 2)
        if da > gate:
            return None
        c = da / gate
        d = o.get("distance_m")
        if d is not None and t.dist is not None:
            rel = abs(d - t.dist) / max(d, t.dist)
            if rel > self.gate_rel:
                return None
            c += rel / self.gate_rel
        return c

    def _close_pass(self, t):
        if not t.seen_pass:
            t.missed += 1
        t.seen_pass = False

    def update(self, objs, cam, now=None, classes=None):
        """objs: Erkennungen dieses Bildes (aus geometry.locate); cam: Kamerazustand."""
        now = time.time() if now is None else now
        if classes is not None:
            allowed = set(classes)
            self.tracks = [t for t in self.tracks if t.cls in allowed]
        for t in self.tracks:
            t.current = False
        # Zuordnung: günstigste Paare zuerst
        pairs = sorted((c, ti, oi) for oi, o in enumerate(objs) for ti, t in enumerate(self.tracks)
                       if (c := self._cost(t, o)) is not None)
        used_t, used_o = set(), set()
        for _, ti, oi in pairs:
            if ti in used_t or oi in used_o:
                continue
            used_t.add(ti)
            used_o.add(oi)
            self.tracks[ti].update(objs[oi], now)
            objs[oi]["tid"] = self.tracks[ti].id
        for oi, o in enumerate(objs):
            if oi not in used_o:
                t = Track(o, now)
                self.tracks.append(t)
                o["tid"] = t.id
        # Gleichzeitig erkannt = sicher verschiedene Objekte (z. B. Bücher nebeneinander im Regal)
        cur = [t for t in self.tracks if t.current]
        if len(cur) > 1:
            ids = {t.id for t in cur}
            for t in cur:
                t.together |= ids - {t.id}
        # Durchgänge: Sehfeld betreten/verlassen
        half = cam["hfov_deg"] / 2 * self.view_frac
        for t in self.tracks:
            inview = abs(angdiff(t.bearing, cam["heading_deg"])) < half
            if inview and not t.in_view:
                t.pass_start, t.seen_pass = now, t.current
            elif inview and now - t.pass_start > self.static_pass_s:
                self._close_pass(t)
                t.pass_start, t.seen_pass = now, t.current
            elif not inview and t.in_view:
                self._close_pass(t)
            t.in_view = inview
        self._expire(now)
        self._merge()

    def _merge(self):
        """Dubletten (gleiche Klasse, gleicher Ort) zusammenführen; das ältere Objekt bleibt.

        Nie zusammengeführt werden Objekte, die irgendwann gleichzeitig im selben Bild erkannt
        wurden: das sind nachweislich verschiedene (früher verschmolzen so nebeneinander stehende
        Bücher beim Wegdrehen zu einem)."""
        keep = []
        for t in sorted(self.tracks, key=lambda t: t.first_seen):
            for k in keep:
                if k.cls != t.cls or (k.current and t.current) or t.id in k.together:
                    continue
                if abs(angdiff(k.bearing, t.bearing)) > self.gate_deg:
                    continue
                if k.dist is not None and t.dist is not None and \
                        abs(k.dist - t.dist) / max(k.dist, t.dist) > self.gate_rel:
                    continue
                newer = t if t.last_seen >= k.last_seen else k
                k.bearing, k.dist = newer.bearing, newer.dist if newer.dist is not None else k.dist
                k.hits += t.hits
                k.last_seen = max(k.last_seen, t.last_seen)
                k.missed = min(k.missed, t.missed)
                k.current = k.current or t.current
                k.seen_pass = k.seen_pass or t.seen_pass
                k.in_view = k.in_view or t.in_view
                k.together |= t.together - {k.id}
                for o in self.tracks:  # Verweise auf das aufgelöste Objekt umschreiben
                    if t.id in o.together:
                        o.together.discard(t.id)
                        if o is not k:
                            o.together.add(k.id)
                break
            else:
                keep.append(t)
        self.tracks = keep

    def clear(self):
        self.tracks = []

    def _expire(self, now):
        """Verwerfen: 5 verpasste Scans oder seit max_age_s nicht wiedergefunden."""
        self.tracks = [t for t in self.tracks if t.missed < self.lost_drop and
                       (self.max_age_s is None or now - t.last_seen < self.max_age_s)]

    def snapshot(self, now=None):
        now = time.time() if now is None else now
        order = {"aktiv": 0, "verloren": 1, "inaktiv": 2}
        self._expire(now)  # auch ohne laufende Erkennung
        out = [t.as_dict(now, self.lost_inactive, self.lost_drop, self.max_age_s) for t in self.tracks]
        out.sort(key=lambda d: (order[d["status"]], d["tid"]))  # stabile Reihenfolge in der Tabelle
        return out

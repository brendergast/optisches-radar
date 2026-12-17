"""Objekterkennung im 360°-Panorama und Abgleich mit der Objektliste der Reolink.

Das Panorama (2560x356, 7,1 px/°) wird in vier überlappende Ausschnitte geteilt (je 760 px breit,
120 px Überlappung, über die Naht bei 360° hinweg) und je zwei davon übereinander in ein
640x640-Eingabebild des Detektors gelegt: zwei Durchläufe je Rundumblick.
Abstand aus der Winkelhöhe der Box (Zylinderbild: Zeile linear in der Elevation):
d = H_typ / (tan e_oben - tan e_unten).
Gleiche Funde in aufeinanderfolgenden Durchläufen werden zu Panorama-Objekten (P1, P2, …)
zusammengefasst; bestätigt ab 2 Treffern, verworfen nach DROP_S ohne Treffer.
Abgleich: je Panorama-Objekt das Objekt der Liste mit gleicher Klasse und kleinstem
Peilungsunterschied (bis MATCH_DEG; die Ausrichtung streut im Raum durch Parallaxe).
"""
import math
import threading
import time

import cv2
import numpy as np

from .geometry import CLASSES_DE, TYPICAL_HEIGHT_M

TILE_W, STEP = 760, 640          # Ausschnittbreite, Schrittweite (Panoramapixel)
SIZE = 640                       # Eingangsgröße des Detektors
GAP = 20                         # grauer Streifen zwischen den beiden Ausschnitten
EDGE_PX = 24                     # Boxen so nah am seitlichen Ausschnittrand: im Nachbarn vollständig
PERIOD_S = 1.0
CONFIRM = 2
DROP_S = 4.0
SAME_DEG = 4.0                   # gleicher Fund im nächsten Durchlauf
MATCH_DEG = 15.0


def wrap180(a):
    return ((a + 180) % 360) - 180


class PanoObject:
    _ids = iter(range(1, 10 ** 9))

    def __init__(self, d, now):
        self.id = next(PanoObject._ids)
        self.cls, self.hits, self.first = d["cls"], 0, now
        self.update(d, now)

    def update(self, d, now):
        if self.hits:
            self.az = (self.az + 0.5 * wrap180(d["pano_az"] - self.az)) % 360
            if d["distance_m"] is not None:
                self.dist = d["distance_m"] if self.dist is None else 0.5 * (self.dist + d["distance_m"])
        else:
            self.az, self.dist = d["pano_az"], d["distance_m"]
        self.d, self.hits, self.last = d, self.hits + 1, now


class PanoDetector:
    def __init__(self, radar):
        self.radar = radar
        self.lock = threading.Lock()
        self.objs = []
        self.ms = None
        self.error = None
        self.match = {}       # tid -> (pano-id, Peilungsunterschied)

    # --- Erkennung ---------------------------------------------------------
    def _tiles(self, pano):
        H, W = pano.shape[:2]
        s = SIZE / TILE_W
        th = int(round(H * s))
        out = []
        for k in range(0, W // STEP):
            x0 = k * STEP - (TILE_W - STEP) // 2
            cols = np.arange(x0, x0 + TILE_W) % W
            out.append((x0, cv2.resize(pano[:, cols], (SIZE, th), interpolation=cv2.INTER_AREA)))
        return out, s, th

    def detect(self, pano, yaw0, el_top, classes):
        H, W = pano.shape[:2]
        ppd = W / 360.0
        tiles, s, th = self._tiles(pano)
        dets = []
        for i in range(0, len(tiles), 2):
            pair = tiles[i:i + 2]
            mosaic = np.full((SIZE, SIZE, 3), 114, np.uint8)
            for j, (_, t) in enumerate(pair):
                mosaic[j * (th + GAP):j * (th + GAP) + th] = t
            for d in self.radar.detect_locked(mosaic, classes):
                x1, y1, x2, y2 = d["box"]
                j = int(((y1 + y2) / 2) // (th + GAP))
                if j >= len(pair):
                    continue
                x0 = pair[j][0]
                if x1 < EDGE_PX or x2 > SIZE - EDGE_PX:
                    continue  # angeschnitten: der Nachbarausschnitt sieht es ganz
                oy = j * (th + GAP)
                px1, px2 = x1 / s + x0, x2 / s + x0
                py1, py2 = max(0.0, (y1 - oy) / s), min(H, (y2 - oy) / s)
                e_top, e_bot = el_top - py1 / ppd, el_top - py2 / ppd
                h_real = TYPICAL_HEIGHT_M.get(d["cls"])
                cut = py1 <= 2 or py2 >= H - 2  # oben/unten abgeschnitten: Abstand unsicher
                dist = None
                if h_real and not cut:
                    den = math.tan(math.radians(e_top)) - math.tan(math.radians(e_bot))
                    dist = h_real / den if den > 1e-3 else None
                dets.append({"cls": d["cls"], "name": CLASSES_DE.get(d["cls"], d["cls"]), "score": d["score"],
                             "pano_az": (yaw0 + ((px1 + px2) / 2 % W) / ppd) % 360,
                             "x": ((px1 % W) / W, (px2 - px1) / W), "y": (py1 / H, (py2 - py1) / H),
                             "el_deg": (e_top + e_bot) / 2, "distance_m": dist, "cut": cut})
        # doppelte Funde aus der Überlappung zusammenfassen
        dets.sort(key=lambda d: -d["score"])
        keep = []
        for d in dets:
            if not any(k["cls"] == d["cls"] and abs(wrap180(k["pano_az"] - d["pano_az"])) < 2.0 and
                       abs(k["el_deg"] - d["el_deg"]) < 4.0 for k in keep):
                keep.append(d)
        return keep

    def _associate(self, dets, now):
        free = list(self.objs)
        for d in dets:
            cand = [o for o in free if o.cls == d["cls"] and abs(wrap180(o.az - d["pano_az"])) < SAME_DEG]
            if cand:
                o = min(cand, key=lambda o: abs(wrap180(o.az - d["pano_az"])))
                o.update(d, now)
                free.remove(o)
            else:
                self.objs.append(PanoObject(d, now))
        self.objs = [o for o in self.objs if now - o.last < DROP_S]

    # --- Abgleich mit der Objektliste -----------------------------------------
    def _match(self, tracks, to_bearing):
        """Paare (Panorama-Objekt, Listenobjekt) gleicher Klasse, kleinste Peilungsunterschiede zuerst."""
        pairs = []
        for o in self.objs:
            if o.hits < CONFIRM or to_bearing is None:
                continue
            b = to_bearing(o.az)
            for t in tracks:
                if t["cls"] == o.cls and t.get("bearing_deg") is not None:
                    dd = abs(wrap180(b - t["bearing_deg"]))
                    if dd < MATCH_DEG:
                        pairs.append((dd, o.id, t["tid"], wrap180(b - t["bearing_deg"])))
        pairs.sort()
        used_o, used_t, res = set(), set(), {}
        for dd, oid, tid, signed in pairs:
            if oid in used_o or tid in used_t:
                continue
            used_o.add(oid)
            used_t.add(tid)
            res[tid] = (oid, signed)
        return res

    def snapshot(self, tracks, to_bearing):
        """Bestätigte Panorama-Objekte als dicts (mit tid des zugeordneten Listenobjekts)."""
        now = time.time()
        with self.lock:
            m = self._match(tracks, to_bearing)
            self.match = m
            by_o = {oid: (tid, dd) for tid, (oid, dd) in m.items()}
            out = []
            for o in self.objs:
                if o.hits < CONFIRM:
                    continue
                tid, dd = by_o.get(o.id, (None, None))
                d = o.d
                out.append({"pid": o.id, "cls": o.cls, "name": d["name"], "score": round(d["score"], 2),
                            "pano_az": round(o.az, 2),
                            "bearing_deg": None if to_bearing is None else round(to_bearing(o.az), 2),
                            "distance_m": None if o.dist is None else round(o.dist, 2),
                            "x": d["x"], "y": d["y"], "el_deg": round(d["el_deg"], 1),
                            "current": now - o.last < 1.5 * PERIOD_S + 0.5,
                            "tid": tid, "diff_deg": None if dd is None else round(dd, 1)})
            return out

    def info(self):
        return {"ms": self.ms, "error": self.error}

    def run(self):
        r = self.radar
        seq = 0
        while True:
            t0 = time.time()
            try:
                p = r.panorama.info()
                if r.detector is None or not p.get("stitched"):
                    time.sleep(2)
                    continue
                seq, jpg = r.panorama.wait_jpeg(seq, 2.0)
                if jpg is None:
                    continue
                pano = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                st = r.heading.current()
                dets = self.detect(pano, p["yaw0_deg"], r.panorama.cfg["el_range"][1], st["classes"])
                with self.lock:
                    self._associate(dets, time.time())
                self.ms, self.error = round((time.time() - t0) * 1000), None
            except Exception as e:  # noqa: BLE001 – Erkennung im Panorama darf den Server nicht stören
                self.error = str(e)
                time.sleep(2)
            time.sleep(max(0.0, PERIOD_S - (time.time() - t0)))

"""Ausrichtung zwischen GMSL-Panorama und Reolink-Blickrichtung (Radar-Peilung).

Peilung (Radar) = Panorama-Azimut + offset_deg; bei gespiegeltem Reolink-Bild (mirror=True)
Peilung = offset_deg - Panorama-Azimut. Die D4K23 liefert hier ein seitenverkehrtes Bild
(Schrift im Panorama lesbar, im Reolink-Bild nicht), damit laufen die beiden Winkel gegenläufig.

Messung: ein Reolink-Bild bei stehender Kamera wird in dieselbe Zylinderprojektion wie das
Panorama umgerechnet (Randkorrektur wie radar/geometry.py), AKAZE-Merkmale beider Bilder werden
verglichen und jede Zuordnung stimmt für einen Versatz ab (1°-Fächer, ±2° geglättet). Gilt nur
bei deutlicher Mehrheit. Reolink und GMSL-Halter stehen nicht am selben Punkt: nahe Gegenstände
verschieben sich je nach Kamera (Parallaxe, im Raum bis ~10°), daher Median vieler Messungen
in verschiedenen Richtungen. Strg+Klick im Panorama setzt den Versatz von Hand.
"""
import json
import math
import threading
import time

import cv2
import numpy as np

from .config import ROOT

ALIGN_FILE = ROOT / "output" / "gmsl_align.json"
MIN_VOTES = 10     # Stimmen im besten Fächer
MIN_RATIO = 1.6    # gegenüber dem zweitbesten Fächer (mehr als 10° entfernt)
KEEP = 15          # so viele Messungen gehen in den Median ein
_CLAHE = cv2.createCLAHE(2.0, (8, 8))


def wrap180(a):
    return ((a + 180) % 360) - 180


def circ_median(v):
    v = np.asarray(v, float)
    ref = v[np.argmin([np.abs(wrap180(v - o)).sum() for o in v])]
    return float((ref + np.median(wrap180(v - ref))) % 360)


def reolink_to_cyl(img, focal_rel, k, px_per_deg, half_w_deg=45.0):
    """Reolink-Bild -> Zylinderbild (Azimut/Elevation relativ zur Bildmitte), Maßstab px_per_deg."""
    h, w = img.shape[:2]
    f = focal_rel * w / 2
    dx = np.linspace(-w / 2, w / 2, 2001)  # Spalte -> Winkel wie geometry.locate, per Tabelle umgekehrt
    ang = np.degrees(np.arctan(dx / f)) * (1 + k * (dx / (w / 2)) ** 2)
    half_w = min(half_w_deg, ang[-1] - 0.5)
    half_h = math.degrees(math.atan((h / 2) / f)) - 0.5
    nx, ny = int(2 * half_w * px_per_deg), int(2 * half_h * px_per_deg)
    A, E = np.meshgrid((np.arange(nx) + 0.5) / px_per_deg - half_w, half_h - (np.arange(ny) + 0.5) / px_per_deg)
    mx = np.interp(A, ang, dx) + w / 2
    my = h / 2 - f * np.tan(np.radians(E)) / np.cos(np.arctan((mx - w / 2) / f))
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def _features(bgr, mask=None):
    g = _CLAHE.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    kp, des = cv2.AKAZE_create(threshold=0.0005).detectAndCompute(g, mask)
    return np.float32([p.pt for p in kp]).reshape(-1, 2), des


def measure(pano_bgr, yaw0, el_top, reo_bgr, heading, focal_rel, k, mirrors=(True, False)):
    """Eine Messung. Ergebnis: dict mit offset_deg, mirror, votes, ratio, el_deg (Bildmitte) oder None."""
    W = pano_bgr.shape[1]
    ppd = W / 360.0
    ppos, pdes = _features(pano_bgr)
    if pdes is None:
        return None
    best = None
    for mirror in mirrors:
        cyl = reolink_to_cyl(cv2.flip(reo_bgr, 1) if mirror else reo_bgr, focal_rel, k, ppd)
        mask = cv2.erode((cyl.max(axis=2) > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) * 255
        pos, des = _features(cyl, mask)
        if des is None or len(pos) < 10:
            continue
        ms = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des, pdes, k=2)
              if len(m) == 2 and m[0].distance < 0.85 * m[1].distance]
        if len(ms) < MIN_VOTES:
            continue
        d = ppos[[m.trainIdx for m in ms]] - pos[[m.queryIdx for m in ms]]
        pano_az = (yaw0 + ((d[:, 0] + cyl.shape[1] / 2) % W) / ppd) % 360  # Bildmitte im Panorama
        offs = ((heading + pano_az) if mirror else (heading - pano_az)) % 360
        hist = np.bincount(np.int32(offs) % 360, minlength=360).astype(float)
        sm = sum(np.roll(hist, s) for s in range(-2, 3))
        i = int(np.argmax(sm))
        far = np.abs(wrap180(np.arange(360) - i)) > 10
        votes, second = sm[i], sm[far].max()
        near = np.abs(wrap180(offs - i)) <= 3
        res = {"offset_deg": round(circ_median(offs[near]), 2), "mirror": mirror, "votes": int(votes),
               "ratio": round(float(votes / max(second, 1)), 2),
               "el_deg": round(float(el_top - np.median(d[near, 1] + cyl.shape[0] / 2) / ppd), 2),
               "heading": round(heading % 360, 2), "t": time.time()}
        if best is None or (res["ratio"], res["votes"]) > (best["ratio"], best["votes"]):
            best = res
    return best


class Aligner:
    """Hält den Versatz aktuell: misst bei stehender Kamera, bis genug Messungen da sind."""

    def __init__(self, radar):
        self.radar = radar
        self.lock = threading.Lock()
        self.busy = False
        self.last = None   # letzte Messung (auch verworfene), für die Anzeige
        self.wake = threading.Event()
        d = {}
        try:
            d = json.loads(ALIGN_FILE.read_text())
        except (OSError, ValueError):
            pass
        self.mirror = d.get("mirror")
        self.offset = d.get("offset_deg")
        self.manual = d.get("manual", False)
        self.meas = d.get("measurements", [])

    def _save(self):
        ALIGN_FILE.parent.mkdir(exist_ok=True)
        ALIGN_FILE.write_text(json.dumps({"offset_deg": self.offset, "mirror": self.mirror, "manual": self.manual,
                                          "measurements": self.meas}, indent=1))

    def info(self):
        with self.lock:
            offs = [m["offset_deg"] for m in self.meas if m["mirror"] == self.mirror]
            spread = (float(np.std(wrap180(np.array(offs) - self.offset)))
                      if len(offs) > 1 and self.offset is not None else None)
            return {"offset_deg": None if self.offset is None else round(self.offset, 2),
                    "mirror": self.mirror, "manual": self.manual, "count": len(self.meas),
                    "spread_deg": None if spread is None else round(spread, 2),
                    "busy": self.busy, "last": self.last}

    def set_manual(self, pano_az):
        """Strg+Klick: dieser Panoramapunkt ist die Mitte des Reolink-Bildes."""
        h = self.radar.heading.current()["heading_deg"]
        with self.lock:
            mirror = True if self.mirror is None else self.mirror
            self.offset = ((h + pano_az) if mirror else (h - pano_az)) % 360
            self.mirror, self.manual, self.meas = mirror, True, []
            self._save()

    def restart(self):
        """Automatisch neu ausrichten (verwirft Handwert und alte Messungen)."""
        with self.lock:
            self.manual, self.meas = False, []
            self._save()
        self.wake.set()

    def _still(self):
        r = self.radar
        s = r.heading.current()
        return not (s["moving"] or r.scanner.running or r.goto.target is not None or r.follow.active), s

    def measure_now(self):
        r = self.radar
        p = r.panorama.info()
        still, s0 = self._still()
        if not still or not p.get("stitched") or not r.panorama.jpeg or not r.cam.jpeg:
            return None
        _, rj = r.cam.wait_jpeg(-1, 0)
        _, pj = r.panorama.wait_jpeg(-1, 0)
        time.sleep(1.0)
        still2, s1 = self._still()
        if not still2 or abs(wrap180(s1["heading_deg"] - s0["heading_deg"])) > 0.05:
            return None
        reo = cv2.imdecode(np.frombuffer(rj, np.uint8), cv2.IMREAD_COLOR)
        pano = cv2.imdecode(np.frombuffer(pj, np.uint8), cv2.IMREAD_COLOR)
        el_top = r.panorama.cfg["el_range"][1]
        with self.lock:
            mirrors = (self.mirror,) if self.mirror is not None and len(self.meas) >= 3 else (True, False)
        res = measure(pano, p["yaw0_deg"], el_top, reo, s0["heading_deg"], s0["focal_rel"],
                      s0["distortion_k"], mirrors)
        if res is None:
            return None
        res["ok"] = res["votes"] >= MIN_VOTES and res["ratio"] >= MIN_RATIO
        with self.lock:
            self.last = res
            if res["ok"] and not self.manual:
                same_dir = [m for m in self.meas if abs(wrap180(m["heading"] - res["heading"])) < 15]
                for m in same_dir:  # je Richtung nur die neueste Messung (sonst zählt eine Stelle mehrfach)
                    self.meas.remove(m)
                self.meas = (self.meas + [res])[-KEEP:]
                mir = [m["mirror"] for m in self.meas]
                self.mirror = max(set(mir), key=mir.count)
                self.offset = circ_median([m["offset_deg"] for m in self.meas if m["mirror"] == self.mirror])
                self._save()
        return res

    def run(self):
        time.sleep(30)  # Kameras und Panorama hochfahren lassen
        while True:
            with self.lock:
                need = not self.manual and len(self.meas) < 6
            if need or self.wake.is_set():
                self.wake.clear()
                self.busy = True
                try:
                    self.measure_now()
                except Exception as e:  # noqa: BLE001 – Messung darf den Dienst nicht beenden
                    self.last = {"ok": False, "error": str(e), "t": time.time()}
                finally:
                    self.busy = False
            self.wake.wait(20 if need else 300)  # neue Blickrichtung abwarten

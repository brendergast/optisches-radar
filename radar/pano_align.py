"""Ausrichtung zwischen GMSL-Panorama und Reolink-Blickrichtung (Radar-Peilung).

Peilung (Radar) = Panorama-Azimut + offset_deg; bei gespiegeltem Reolink-Bild (mirror=True)
Peilung = offset_deg - Panorama-Azimut. Die D4K23 liefert hier ein seitenverkehrtes Bild
(Schrift im Panorama lesbar, im Reolink-Bild nicht), damit laufen die beiden Winkel gegenläufig.

Messung: die Referenzbilder des Scans (bekannte Blickrichtung) werden in dieselbe Zylinder-
projektion wie das Panorama umgerechnet (Randkorrektur wie radar/geometry.py), AKAZE-Merkmale
beider Bilder verglichen, und jede Zuordnung stimmt für einen Versatz ab (1°-Fächer, ±2°
geglättet); ein Bild zählt nur bei deutlicher Mehrheit. Versatz = Median über alle sicheren
Bilder rundherum (Parallaxe naher Gegenstände mittelt sich so heraus).
Strg+Klick im Panorama setzt den Versatz von Hand.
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


def pano_features(pano_bgr):
    return _features(pano_bgr)


def measure(pano_feat, W, yaw0, el_top, reo_bgr, heading, focal_rel, k, mirrors=(True, False)):
    """Eine Messung. pano_feat aus pano_features(), W = Panoramabreite.
    Ergebnis: dict mit offset_deg, mirror, votes, ratio, el_deg (Bildmitte) oder None."""
    ppd = W / 360.0
    ppos, pdes = pano_feat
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
        res["ok"] = res["votes"] >= MIN_VOTES and res["ratio"] >= MIN_RATIO
        if best is None or (res["ok"], res["ratio"], res["votes"]) > (best["ok"], best["ratio"], best["votes"]):
            best = res
    return best


class Aligner:
    """Bestimmt den Versatz aus den Referenzbildern des Scans (radar/vo.py).

    Deren Blickrichtungen sind über die Scan-Uhr und den Ringschluss abgesichert; der Kurs bei
    stehender Kamera nach einer Zielfahrt ist dagegen oft um etliche Grad daneben und taugt
    nicht als Bezug. Gemessen wird neu, sobald sich die Referenzbilder ändern (neuer Scan),
    sonst alle 30 min und auf Knopfdruck. Strg+Klick setzt den Versatz von Hand.
    """

    def __init__(self, radar):
        self.radar = radar
        self.lock = threading.Lock()
        self.busy = False
        self.last = None   # Zusammenfassung der letzten Messrunde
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
        self.ref_sig = d.get("ref_sig")
        self.t_meas = d.get("t", 0)

    def _save(self):
        ALIGN_FILE.parent.mkdir(exist_ok=True)
        ALIGN_FILE.write_text(json.dumps({"offset_deg": self.offset, "mirror": self.mirror, "manual": self.manual,
                                          "ref_sig": self.ref_sig, "t": self.t_meas,
                                          "measurements": self.meas}, indent=1))

    def info(self):
        with self.lock:
            offs = [m["offset_deg"] for m in self.meas if m["ok"] and m["mirror"] == self.mirror]
            spread = (float(np.std(wrap180(np.array(offs) - self.offset)))
                      if len(offs) > 1 and self.offset is not None else None)
            return {"offset_deg": None if self.offset is None else round(self.offset, 2),
                    "mirror": self.mirror, "manual": self.manual, "count": len(offs), "images": len(self.meas),
                    "spread_deg": None if spread is None else round(spread, 2),
                    "busy": self.busy, "last": self.last}

    def bearing_fn(self):
        """Umrechnung Panorama-Azimut -> Radar-Peilung (None, solange nicht ausgerichtet)."""
        with self.lock:
            off, mir = self.offset, self.mirror
        if off is None:
            return None
        return (lambda az: (off - az) % 360) if mir else (lambda az: (az + off) % 360)

    def set_manual(self, pano_az):
        """Strg+Klick: dieser Panoramapunkt ist die Mitte des Reolink-Bildes."""
        h = self.radar.heading.current()["heading_deg"]
        with self.lock:
            mirror = False if self.mirror is None else self.mirror
            self.offset = ((h + pano_az) if mirror else (h - pano_az)) % 360
            self.mirror, self.manual = mirror, True
            self._save()

    def restart(self):
        """Automatisch neu ausrichten (verwirft den Handwert)."""
        with self.lock:
            self.manual, self.ref_sig = False, None
            self._save()
        self.wake.set()

    def measure_refs(self):
        r = self.radar
        p = r.panorama.info()
        if not r.vo or not p.get("stitched") or not r.panorama.jpeg:
            return None
        refs = [(h, img) for _, h, img in r.vo.ref_images() if img]
        if len(refs) < 4:
            return None
        sig = [round(h, 1) for h, _ in refs]
        _, pj = r.panorama.wait_jpeg(-1, 0)
        pano = cv2.imdecode(np.frombuffer(pj, np.uint8), cv2.IMREAD_COLOR)
        feat = pano_features(pano)
        el_top = r.panorama.cfg["el_range"][1]
        from .heading import optics
        fr, k, _ = optics(r.heading.current(), 0.0)  # Referenzbilder entstehen im Scan ohne Zoom
        meas, mirrors = [], (True, False)
        for i, (h, jpg) in enumerate(refs):
            im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            im = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)  # Vorschau 320x180
            res = measure(feat, pano.shape[1], p["yaw0_deg"], el_top, im, h, fr, k, mirrors)
            if res:
                meas.append(res)
            good = [m for m in meas if m["ok"]]
            if len(mirrors) == 2 and len(good) >= 5:  # Spiegelung steht nach ein paar sicheren Bildern fest
                mir = [m["mirror"] for m in good]
                mirrors = (max(set(mir), key=mir.count),)
        good = [m for m in meas if m["ok"]]
        if len(good) < 3:
            with self.lock:
                self.last = {"ok": False, "error": f"nur {len(good)} von {len(refs)} Referenzbildern sicher erkannt",
                             "t": time.time()}
            return None
        mir = [m["mirror"] for m in good]
        mirror = max(set(mir), key=mir.count)
        offs = [m["offset_deg"] for m in good if m["mirror"] == mirror]
        off = circ_median(offs)
        dev = np.abs(wrap180(np.array(offs) - off))
        off = circ_median(np.array(offs)[dev < 8]) if (dev < 8).sum() >= 3 else off  # Ausreißer weglassen
        with self.lock:
            self.meas, self.ref_sig, self.t_meas = meas, sig, time.time()
            if not self.manual:
                self.offset, self.mirror = off, mirror
            self.last = {"ok": True, "t": time.time(), "used": len(offs), "images": len(refs)}
            self._save()
        return off

    def run(self):
        time.sleep(30)  # Kameras und Panorama hochfahren lassen
        while True:
            r = self.radar
            sig = [round(h, 1) for _, h, img in r.vo.ref_images() if img] if r.vo else None
            due = (self.wake.is_set() or (sig and sig != self.ref_sig and not (r.vo and r.vo.mapping))
                   or (sig and time.time() - self.t_meas > 1800))
            if due and not self.manual or self.wake.is_set():
                self.wake.clear()
                self.busy = True
                try:
                    self.measure_refs()
                except Exception as e:  # noqa: BLE001 – Messung darf den Dienst nicht beenden
                    self.last = {"ok": False, "error": str(e), "t": time.time()}
                finally:
                    self.busy = False
            self.wake.wait(30)

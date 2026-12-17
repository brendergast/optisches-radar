"""Blickrichtung aus dem Bild: Drehung von Bild zu Bild + Nachrichten an Referenzbildern.

1. Drehmessung: ORB-Merkmale im Vorschaubild, Zuordnung zum vorigen Bild, Winkel jedes Punkts über
   das Optikmodell; der Median der Winkeldifferenzen ist die Drehung (robust gegen bewegte Objekte).
2. Referenzbilder: Nach "Referenz setzen" wird alle ~20° ein Bild mit seiner Richtung abgelegt.
   Schließt sich die erste volle Runde, wird der Restfehler auf alle Referenzbilder verteilt.
   Danach wird die Blickrichtung bei jedem Vorbeifahren an einem Referenzbild nachgerichtet.
Liefert das Bild nichts (dunkel, kahle Wand, Zoomfahrt), wird mit Tempo x Zeit weitergerechnet.
"""
import math
import pickle
import threading
import time

import cv2
import numpy as np

from .config import ROOT
from .heading import optics

REF_FILE = ROOT / "output" / "reference.pkl"
WORK_W, WORK_H = 640, 360
KF_SPACING_DEG = 20.0
SCAN_KF_SPACING_DEG = 15.0
FIX_WINDOW_DEG = 6.0     # Referenzbild nur nutzen, wenn fast deckungsgleich
FIX_MAX_OFF_DEG = 4.0


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class VisualHeading:
    def __init__(self, cam, heading):
        self.cam, self.heading = cam, heading
        self.orb = cv2.ORB_create(1500, fastThreshold=12)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.mask = np.full((WORK_H, WORK_W), 255, np.uint8)
        self.mask[: int(WORK_H * 0.09), :] = 0                       # Logo + Uhrzeit
        self.mask[int(WORK_H * 0.93):, int(WORK_W * 0.85):] = 0      # "Camera1"
        self.lock = threading.Lock()
        self.prev = None
        self.ref_heading = None
        self.kfs = []          # dicts: acc (Grad seit Referenz), ang (Punktwinkel), des
        self.mapping = False
        self.acc = 0.0         # gemessene Drehung seit Referenz
        self.rate = 0.0        # Drehgeschwindigkeit °/s (geglättet)
        self.last_ok = 0.0
        self.last_fix = None   # (zeit, korrektur_grad)
        self.loop_err = None
        self.fails = 0
        self._next_reloc = 0.0
        self._last_pan = 0.0
        self.gain = 1.0        # Maßstab der Drehmessung, wird beim Rundenschluss gelernt
        self.scan = None       # Scan-Uhr: Richtung = h0 + omega * (t - t0), an Referenzbildern nachgerichtet
        self.omega = {}        # gelernte Drehrate (°/s) je Tempo, Schlüssel "0.050"
        self.fixes = 0
        self.error = None
        self._img_dirty, self._img_saved = False, 0.0
        self._load()

    # --- Merkmale ---
    def _features(self, jpg, st):
        g = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if g is None:
            return None
        if g.shape[1] != WORK_W:
            g = cv2.resize(g, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
        kp, des = self.orb.detectAndCompute(g, self.mask)
        if des is None or len(kp) < 30:
            return None
        x = np.float32([k.pt[0] for k in kp])
        fr, k, _ = optics(st, st["zoom_t"])
        dx = (x - WORK_W / 2) / (WORK_W / 2)
        ang = np.degrees(np.arctan(dx / fr)) * (1 + k * dx * dx)
        return {"ang": ang, "des": des, "jpg": jpg}

    @staticmethod
    def _img(f):
        """Kleines Vorschaubild (320x180) eines Referenzbildes für die Anzeige."""
        im = cv2.imdecode(np.frombuffer(f["jpg"], np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if im is None:
            return None
        if im.shape[1] != 320:
            im = cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)
        ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return b.tobytes() if ok else None

    def _fill_img(self, kf, f, o):
        """Bild zum Referenzbild nachtragen bzw. durch ein deckungsgleicheres ersetzen
        (ältere Referenzen enthalten nur Merkmale)."""
        if kf.get("img") is None or abs(o) < abs(kf.get("img_o", 99.0)) - 0.2:
            if kf.get("img") is None:
                self._img_dirty = True
            kf["img"], kf["img_o"] = self._img(f), o

    def ref_images(self):
        """Referenzbilder für die Anzeige: [(index, Richtung, Bild oder None)], nach Richtung sortiert."""
        with self.lock:
            if self.ref_heading is None:
                return []
            out = [(i, self.kf_heading(k), k.get("img")) for i, k in enumerate(self.kfs) if k.get("acc") is not None]
        return sorted(out, key=lambda x: x[1])

    def _rotation(self, a, b, min_inl=15):
        """Drehung (Grad) von Bild a nach Bild b; + = Kamera nach rechts. None, wenn unsicher."""
        m = self.bf.knnMatch(a["des"], b["des"], k=2)
        good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < min_inl:
            return None, len(good)
        d = np.array([a["ang"][g.queryIdx] - b["ang"][g.trainIdx] for g in good])
        med = float(np.median(d))
        inl = np.abs(d - med) < 0.6
        if inl.sum() < min_inl or inl.mean() < 0.3:
            return None, int(inl.sum())
        return float(np.median(d[inl])), int(inl.sum())

    # --- Referenz ---
    def set_reference(self, heading_deg):
        with self.lock:
            self.ref_heading = heading_deg % 360
            self.kfs, self.acc, self.mapping, self.loop_err = [], 0.0, True, None
            self.prev = None
            if self.scan is not None:  # läuft ein Scan: ab jetzt neue erste Runde
                self.scan["h0"], self.scan["t0"] = heading_deg % 360, time.monotonic()
                self.scan["map"] = {"t_start": None}
        self.heading.set_heading(heading_deg)
        self._save()

    def clear_reference(self):
        with self.lock:
            self.ref_heading, self.kfs, self.mapping = None, [], False
        REF_FILE.unlink(missing_ok=True)

    def shift(self, d):
        """Blickrichtung wurde von Hand geändert: Referenzbilder mitdrehen."""
        with self.lock:
            if self.ref_heading is not None:
                self.ref_heading = (self.ref_heading + d) % 360
        self._save()

    def kf_heading(self, kf):
        return (self.ref_heading + kf["acc"]) % 360

    def _save(self):
        with self.lock:
            data = {"gain": self.gain, "omega": self.omega, "ref_heading": self.ref_heading, "mapping": self.mapping, "loop_err": self.loop_err,
                    "kfs": [{"acc": k["acc"], "ang": k["ang"], "des": k["des"], "img": k.get("img"),
                             "img_o": k.get("img_o", 99.0)} for k in self.kfs]}
        REF_FILE.parent.mkdir(exist_ok=True)
        REF_FILE.write_bytes(pickle.dumps(data))

    def _load(self):
        try:
            d = pickle.loads(REF_FILE.read_bytes())
            self.ref_heading, self.kfs = d["ref_heading"], d["kfs"]
            self.mapping, self.loop_err = d.get("mapping", False), d.get("loop_err")
            self.gain = d.get("gain", 1.0)
            self.omega = d.get("omega", {})
            if self.ref_heading is not None:  # acc aus aktueller Richtung ableiten
                self.acc = wrap(self.heading.current()["heading_deg"] - self.ref_heading)
        except Exception:  # noqa: BLE001  (keine/alte Datei)
            pass

    def _mapping_step(self, f):
        """Erste Runde: Referenzbilder ablegen, beim Rundenschluss Fehler verteilen."""
        if not self.kfs or min(abs(self.acc - k["acc"]) for k in self.kfs) >= KF_SPACING_DEG:
            if abs(self.acc) < 330:
                self.kfs.append({"acc": self.acc, "ang": f["ang"], "des": f["des"], "img": self._img(f), "img_o": 0.0})
                return True
        if abs(self.acc) >= 330 and self.kfs:
            o, n = self._rotation(self.kfs[0], f, min_inl=25)
            if o is not None:
                true_acc = math.copysign(360.0, self.acc) + o
                if 300 < abs(true_acc) < 420:
                    scale = true_acc / self.acc
                    for k in self.kfs:
                        k["acc"] *= scale
                    self.loop_err = self.acc - true_acc
                    self.gain *= max(0.8, min(1.25, scale))
                    self.acc = true_acc
                    self.mapping = False
                    return True
        return False

    def _relocalize(self, f, now):
        """Mit dem nächstgelegenen Referenzbild vergleichen und die Blickrichtung nachrichten."""
        if not self.kfs or self.ref_heading is None or now < self._next_reloc:
            return
        self._next_reloc = now + 0.5
        h = self.heading.current()["heading_deg"]
        kf = min(self.kfs, key=lambda k: abs(wrap(self.kf_heading(k) - h)))
        if abs(wrap(self.kf_heading(kf) - h)) > 15:
            return
        o, n = self._rotation(kf, f, min_inl=30)
        if o is None or abs(o) > 8:  # nur nahe am Referenzbild: dort stört das Objektivmodell nicht
            return
        err = wrap(self.kf_heading(kf) + o - h)
        if abs(err) > 40:  # unplausibel (Verwechslung)
            return
        self.heading.rotate(err)
        self.acc += err
        self.last_fix = (time.time(), err)
        self._fill_img(kf, f, o)

    # --- Scan-Uhr ---
    def scan_begin(self, speed, direction, fallback_rate, known=False, allow_mapping=True, delay=0.3):
        """Scan startet: Richtung ab jetzt aus der Zeit (gleichmäßige Drehung).

        known: aktuelle Richtung ist sicher (z. B. Zielfahrt aus dem Stand) -> nicht erst global suchen.
        allow_mapping: ohne Referenz die erste Runde aufnehmen (nicht bei einer kurzen Zielfahrt).
        delay: Anlaufzeit der Kamera aus dem Stand (beim Tempowechsel in Fahrt ~0)."""
        cur = self.heading.current()
        # Die D4K23 schwenkt gezoomt langsamer (Stufe 14: 5,5 statt 12,2 °/s) -> je Tempo und Zoomstufe lernen
        step = cur.get("zoom_step")
        key = f"{speed:.3f}" + (f"@z{int(step)}" if step else "")
        sign = direction * (-1 if cur["invert_pan"] else 1)
        omega = self.omega.get(key, fallback_rate)
        if not (0.3 * fallback_rate <= omega <= 2.0 * fallback_rate):  # unplausibel gelernt -> verwerfen
            omega = fallback_rate
            self.omega.pop(key, None)
        now = time.monotonic()
        with self.lock:
            self.scan = {"key": key, "sign": sign, "omega": omega, "fallback": fallback_rate,
                         "last_fix_t": now if known else now - 1e4,  # unbekannt: sofort global suchen
                         "t0": now + delay,        # Anlaufverzögerung
                         "h0": self.heading.current()["heading_deg"], "fixes": [], "map": None}
            if self.ref_heading is None and allow_mapping:
                self.ref_heading = self.scan["h0"]
                self.mapping = True
            if self.mapping and allow_mapping:
                self.kfs = []
                self.scan["map"] = {"t_start": None}

    def scan_end(self):
        with self.lock:
            self.scan = None
        self.prev = None

    def _scan_heading(self, sc, t):
        return (sc["h0"] + sc["sign"] * sc["omega"] * max(0.0, t - sc["t0"])) % 360

    def _scan_step(self, f, now):
        sc = self.scan
        h = self._scan_heading(sc, now)
        travel = sc["omega"] * max(0.0, now - sc["t0"])
        mp = sc["map"]
        if mp is not None:  # erste Runde: Referenzbilder mit Zeitstempel ablegen
            if now < sc["t0"] + 0.5:
                return h
            if mp["t_start"] is None:
                mp["t_start"], mp["left"], mp["ref"] = now, False, h
                self.kfs = [{"t": now, "acc": 0.0, "ang": f["ang"], "des": f["des"], "img": self._img(f), "img_o": 0.0}]
                return h
            k0 = self.kfs[0]
            if sc["omega"] * (now - self.kfs[-1]["t"]) >= SCAN_KF_SPACING_DEG:
                self.kfs.append({"t": now, "acc": None, "ang": f["ang"], "des": f["des"], "img": self._img(f), "img_o": 0.0})
            # Rundenschluss rein am Bild: erstes Referenzbild erst aus dem Blick, dann wieder deckungsgleich
            o, n = self._rotation(k0, f, min_inl=30)
            if not mp["left"]:
                if o is None and now - mp["t_start"] > 3.0:
                    mp["left"] = True
            elif o is not None and abs(o) < FIX_MAX_OFF_DEG and \
                    0.5 * sc["fallback"] <= (360.0 + sc["sign"] * o) / (now - k0["t"]) <= 2.0 * sc["fallback"]:
                omega = (360.0 + sc["sign"] * o) / (now - k0["t"])
                self.kfs = [k for k in self.kfs if omega * (k["t"] - k0["t"]) < 360 - SCAN_KF_SPACING_DEG / 2]
                for k in self.kfs:
                    k["acc"] = sc["sign"] * omega * (k["t"] - k0["t"])
                self.loop_err = sc["omega"] * (now - k0["t"]) - 360.0  # Fehler der vorläufigen Drehrate
                self.ref_heading = mp.get("ref", sc["h0"]) % 360
                sc["omega"] = omega
                self.omega[sc["key"]] = omega
                sc["h0"], sc["t0"] = (self.ref_heading + sc["sign"] * o) % 360, now
                sc["map"], self.mapping = None, False
                self.last_fix = (time.time(), 0.0)
                return "saved"
            return h
        # Referenz vorhanden: bei fast deckungsgleichem Referenzbild absolut nachrichten
        if self.ref_heading is None or not self.kfs:  # (Zielfahrt ohne Referenz: nur Zeit x Drehrate)
            return h
        since = now - sc.get("last_fix_t", sc["t0"])
        lost = since > 1.5 * 360.0 / sc["omega"]          # lange keine Korrektur: global suchen
        if lost:
            return self._global_search(sc, f, h, now)
        cands = sorted(self.kfs, key=lambda k: abs(wrap(self.kf_heading(k) - h)))
        cands = [k for k in cands if abs(wrap(self.kf_heading(k) - h)) <= FIX_WINDOW_DEG][:1]
        for kf in cands:
            o, n = self._rotation(kf, f, min_inl=40)
            if o is None or abs(o) > FIX_MAX_OFF_DEG:
                continue
            h_true = (self.kf_heading(kf) + o) % 360
            err = wrap(h_true - h)
            allowed = 25.0 if lost else min(25.0, 2.0 + 0.08 * sc["omega"] * since)
            if abs(err) > allowed:
                continue
            # Drehrate aus dem Wiederbesuch desselben Referenzbildes (eine Runde später)
            last = kf.get("last")
            if last:
                dt = now - last[0]
                T = 360.0 / sc["omega"]
                if 0.8 * T < dt < 1.25 * T:
                    sc.setdefault("omegas", []).append((360.0 + sc["sign"] * (o - last[1])) / dt)
                    del sc["omegas"][:-9]
                    med = float(np.median(sc["omegas"]))
                    if 0.85 * sc["omega"] < med < 1.15 * sc["omega"]:
                        sc["omega"] = med
                        self.omega[sc["key"]] = med
            kf["last"] = (now, o)
            self._fill_img(kf, f, o)
            sc["h0"], sc["t0"], sc["last_fix_t"] = h_true, now, now
            self.fixes += 1
            self.last_fix = (time.time(), err)
            return h_true
        return h

    def _global_search(self, sc, f, h, now):
        """Richtung (und ggf. Drehrate) unbekannt: reihum gegen alle Referenzbilder vergleichen.

        Jeder Treffer liefert eine echte Richtung zu einem Zeitpunkt. Aus zwei Treffern an
        verschiedenen Referenzbildern folgt die Drehrate; übernommen wird erst, wenn ein dritter
        Treffer dazu passt (Schutz vor Verwechslung bei Mustern und vor falscher Drehrate).
        """
        cand = sc.setdefault("cand", [])
        i0 = sc.get("rr", 0)
        for j in range(3):
            kf = self.kfs[(i0 + j) % len(self.kfs)]
            o, n = self._rotation(kf, f, min_inl=40)
            if o is None or abs(o) > FIX_MAX_OFF_DEG:
                continue
            cand.append((now, id(kf), (self.kf_heading(kf) + o) % 360))
        sc["rr"] = (i0 + 3) % len(self.kfs)
        fb = sc["fallback"]
        # Zeitfenster so kurz, dass auch bei 2,5-facher Drehrate weniger als eine halbe Runde dazwischen liegt
        cand[:] = [c for c in cand if now - c[0] < 0.45 * 360.0 / (2.5 * fb)]
        if len(cand) < 3:
            return h
        t3, k3, h3 = cand[-1]
        for i, (t1, k1, h1) in enumerate(cand[:-1]):
            for t2, k2, h2 in cand[i + 1:-1]:
                if len({k1, k2, k3}) < 3 or t3 - t1 < 0.5:
                    continue
                d12, d13 = sc["sign"] * wrap(h2 - h1), sc["sign"] * wrap(h3 - h1)
                if d13 <= 0 or t3 - t1 <= 0:
                    continue
                om = d13 / (t3 - t1)  # Drehrate aus erstem und letztem Treffer
                if not (0.3 * fb < om < 2.5 * fb):
                    continue
                if abs(d12 - om * (t2 - t1)) > 2.0:  # mittlerer Treffer muss passen
                    continue
                err = wrap(h3 - h)
                sc["omega"], sc["h0"], sc["t0"], sc["last_fix_t"] = om, h3, now, now
                self.omega[sc["key"]] = om
                cand.clear()
                self.fixes += 1
                self.last_fix = (time.time(), err)
                return h3
        return h

    # --- Schleife ---
    def run(self):
        """Läuft dauerhaft; ein Fehler in einem Bild darf die Richtungsmessung nicht beenden."""
        import traceback
        while True:
            try:
                self._run()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                self.error = traceback.format_exc().strip().splitlines()[-1]
                time.sleep(0.5)

    def _run(self):
        seq = 0
        self.heading.vo_mode = True
        t_prev = time.monotonic()
        while True:
            seq, jpg = self.cam.wait_jpeg(seq, timeout=1.0)
            if not jpg:
                continue
            now = time.monotonic()
            dt, t_prev = now - t_prev, now
            st = self.heading.current()
            pan, zoom = self.heading.move_info()
            if self.scan is not None:  # Scan: Richtung aus der Zeit, Nachrichten an Referenzbildern
                # Kamera dreht: die nach dem Anhalten noch eintreffenden (verzögerten) Bilder zeigen echte
                # Drehung und müssen noch mitgezählt werden, nicht als "bewegte Objekte" verworfen
                self._last_pan = now
                f = self._features(jpg, st)
                with self.lock:
                    if self.scan is None:
                        continue
                    if f is None:
                        h, res = self._scan_heading(self.scan, now), None
                    else:
                        res = self._scan_step(f, now)
                        h = self._scan_heading(self.scan, now) if res in (None, "saved") else res
                    self.rate = self.scan["sign"] * self.scan["omega"] if self.scan else 0.0
                self.heading.set_heading(h)
                self.last_ok = time.time()
                if res == "saved" or (self._img_dirty and time.monotonic() - self._img_saved > 20):
                    self._img_dirty, self._img_saved = False, time.monotonic()
                    self._save()
                self.prev = None
                continue
            if pan:
                self._last_pan = now
            # Kamera steht (kein Schwenkbefehl seit 1,5 s): bewegte Objekte dürfen keine Drehung vortäuschen
            still = not pan and now - self._last_pan > 1.5
            f = None if zoom else self._features(jpg, st)
            if f is None:
                self.heading.dead_reckon(dt)
                self.prev = None
                self.fails += 1
                continue
            d = None
            if self.prev is not None:
                d, n = self._rotation(self.prev, f)
            if self.prev is not None and d is None:
                self.heading.dead_reckon(dt)
                self.fails += 1
            elif d is not None and still:
                self.rate = 0.7 * self.rate
                self.last_ok = time.time()
            elif d is not None:
                d *= self.gain
                self.heading.rotate(d)
                self.rate = 0.7 * self.rate + 0.3 * d / max(dt, 1e-3)
                self.last_ok = time.time()
                with self.lock:
                    self.acc += d
            self.prev = f
            # Referenzbilder entstehen nur im Scan (erste Runde, zeitgenau); von Hand nur nachrichten
            with self.lock:
                if not self.mapping:
                    self._relocalize(f, now)
            # nur jedes zweite Bild auswerten (~12 Hz)
            seq += 1

    def info(self):
        with self.lock:
            fix = self.last_fix
            return {
                "reference": self.ref_heading is not None,
                "keyframes": len(self.kfs),
                "scan_clock": self.scan is not None,
                "omega_deg_s": self.scan["omega"] if self.scan else None,
                "fixes": self.fixes,
                "error": self.error,
                "gain": self.gain,
                "mapping": self.mapping,
                "loop_err_deg": self.loop_err,
                "rate_deg_s": self.rate,
                "image_ok": time.time() - self.last_ok < 1.5,
                "last_fix_s": None if not fix else time.time() - fix[0],
                "last_fix_deg": None if not fix else fix[1],
            }

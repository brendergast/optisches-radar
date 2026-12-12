"""Verfolgung eines Objekts (Doppelklick in der Objekttabelle).

Die Kamera fährt das Objekt an, hält es per Schwenk und Neigung in der Bildmitte und zoomt
so weit heran, dass es möglichst groß, aber vollständig im Bild ist.
Ein erneuter Doppelklick beendet die Verfolgung: alter Zoom, Ausgangsneigung, Autofokus,
Scan wie zuvor. Die Neigung wird nicht zurückgemeldet; zurückgestellt wird sie deshalb am
Bild: Kamera auf ein Referenzbild drehen und neigen, bis die Bildmerkmale vertikal
deckungsgleich sind (die Referenz gilt für die Ausgangsneigung).
"""
import math
import threading
import time

import cv2
import numpy as np

from .heading import pan_rate

FILL = 0.8            # Objekt soll so viel der Bildhöhe/-breite füllen
MARGIN = 0.04         # Abstand zum oberen/unteren Rand (Anteil der Bildhöhe)
DEADBAND_FRAC = 0.05  # Schwenk-Totzone: 5 % des Sehfelds (mind. 1,5°)
GAIN = 0.8            # Wunsch-Schwenkrate °/s je Grad Ablage
MAX_SPEED = 0.10
LAG_S = 0.35          # Kamera läuft so lange nach (und verzögert an): früher anhalten
ZOOM_EVERY_S = 3.0    # Zoom höchstens so oft neu wählen (jeder Schritt kostet Schärfe)
ZOOM_SETTLE_S = 1.5   # nach einem Zoomschritt warten (Bild/Box ändern sich)
LOST_ZOOM_OUT_S = 2.5 # so lange nicht gesehen: herauszoomen, um es wiederzufinden
REISSUE_S = 3.5
TILT_RATE_PER_SPEED = 200.0  # gemessen: Tempo 0,05 -> ~10 °/s (0,1 -> ~17 °/s)
TILT_MAX_SPEED = 0.08
LEVEL_TOL_DEG = 0.3          # Ausgangsneigung: so genau zurückstellen


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def step_mag(curve, step):
    for (z0, m0), (z1, m1) in zip(curve, curve[1:]):
        if step <= z1:
            return m0 + (m1 - m0) * (max(step, z0) - z0) / max(1e-9, z1 - z0)
    return curve[-1][1]


def zoom_step_for(box, img_w, img_h, cur_step, curve, truncated=False):
    """Zoomstufe, bei der das Objekt (horizontal mittig angenommen) möglichst groß, aber
    vollständig im Bild ist. Gezoomt wird um die Bildmitte."""
    x1, y1, x2, y2 = box
    if truncated:  # oben/unten abgeschnitten: Größe unbekannt -> ein Stück zurück
        m_rel = 0.8
    else:
        cy = img_h / 2
        lim = [FILL * img_h / max(1.0, y2 - y1), FILL * img_w / max(1.0, x2 - x1)]
        if y1 < cy:
            lim.append((cy - MARGIN * img_h) / (cy - y1))
        if y2 > cy:
            lim.append((img_h - MARGIN * img_h - cy) / (y2 - cy))
        m_rel = min(lim)
    target = step_mag(curve, cur_step) * m_rel
    best = int(curve[0][0])
    for step in range(int(curve[0][0]), int(curve[-1][0]) + 1):
        if step_mag(curve, step) <= target + 1e-9:
            best = step
    return best


def tilt_speed(deg_per_s):
    return max(0.02, min(TILT_MAX_SPEED, deg_per_s / TILT_RATE_PER_SPEED))


_orb = cv2.ORB_create(2000, fastThreshold=10)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def _gray320(jpg_or_img):
    if isinstance(jpg_or_img, (bytes, bytearray)):
        g = cv2.imdecode(np.frombuffer(jpg_or_img, np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        g = jpg_or_img
    if g is None:
        return None
    g = cv2.resize(g, (320, 180), interpolation=cv2.INTER_AREA)
    m = np.full(g.shape, 255, np.uint8)
    m[:20, :] = 0          # Einblendungen (Datum/Logo) ausblenden
    m[165:, 260:] = 0
    return _orb.detectAndCompute(g, m)


def image_shift_deg(ref, cur, focal_rel):
    """Verschiebung (dx, dy) in Grad von Bild ref nach cur (beide 320 breit); dy > 0: Inhalt wandert
    nach unten = Kamera steht höher als bei ref. None, wenn zu wenige sichere Treffer."""
    if ref is None or cur is None or ref[1] is None or cur[1] is None:
        return None
    m = [p[0] for p in _bf.knnMatch(ref[1], cur[1], k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(m) < 25:
        return None
    pa = np.float32([ref[0][x.queryIdx].pt for x in m])
    pb = np.float32([cur[0][x.trainIdx].pt for x in m])
    d = pb - pa
    med = np.median(d, axis=0)
    inl = np.all(np.abs(d - med) < 3.0, axis=1)
    if inl.sum() < 20:
        return None
    dx, dy = np.median(d[inl], axis=0)
    f = focal_rel * 160.0
    return math.degrees(math.atan(dx / f)), math.degrees(math.atan(dy / f))


class Follow:
    def __init__(self, radar):
        self.radar = radar
        self.tid = None
        self.info_txt = None
        self.prev = None        # Zustand vor der Verfolgung (Scan, Tempo, Zoomstufe)
        self._gen = 0
        self._lock = threading.Lock()

    def prev_tilted(self):
        """Merken, dass geneigt wurde (beim Beenden Ausgangsneigung wiederherstellen)."""
        if self.prev is not None:
            self.prev["tilted"] = True

    @property
    def active(self):
        return self.tid is not None

    def info(self):
        return {"tid": self.tid, "status": self.info_txt}

    def start(self, tid):
        r = self.radar
        track = next((t for t in r.tracker.snapshot() if t["tid"] == tid), None)
        if track is None:
            raise ValueError(f"Objekt {tid} nicht (mehr) vorhanden")
        with self._lock:
            if self.prev is None:  # Ausgangszustand nur beim ersten Start merken
                lens = r.lens or {}
                self.prev = {"scan": r.scanner.running, "speed": r.scanner.speed,
                             "zoom": lens.get("zoom", 0)}
            self._gen += 1
            gen = self._gen
            self.tid = tid
            self.info_txt = "fährt an"
        r.goto.cancel()
        r.scanner.stop()
        threading.Thread(target=self._run, args=(gen, track), daemon=True).start()

    def stop(self, restore=True):
        """Verfolgung beenden; restore: Zoom und Scan wie vor der Verfolgung."""
        with self._lock:
            was = self.tid is not None
            self._gen += 1
            self.tid, self.info_txt = None, None
            prev, self.prev = self.prev, None
        if not was:
            return
        r = self.radar
        r.ptz_stop()
        if restore and prev:
            threading.Thread(target=self._restore, args=(prev,), daemon=True).start()

    def _set_zoom_wait(self, step):
        r = self.radar
        if not r.reolink or (r.lens or {}).get("zoom") == step:
            return False
        r.reolink.set_zoom(step)
        for _ in range(40):  # bis die Zoomstufe erreicht ist (max. 8 s)
            time.sleep(0.2)
            if r.reolink.zoom_focus()["zoom"] == step:
                break
        r.heading.set_zoom_step(step)
        time.sleep(0.5)
        return True

    def level(self):
        """Ausgangsneigung wiederherstellen: auf das nächste Referenzbild drehen (Weitwinkel) und
        neigen, bis die Bildmerkmale vertikal deckungsgleich sind. Gibt die Restabweichung zurück."""
        r = self.radar
        refs = [x for x in (r.vo.ref_images() if r.vo else []) if x[2]]
        if not refs:
            return None
        self._set_zoom_wait(0)  # Referenzbilder sind im Weitwinkel aufgenommen
        h = r.heading.current()["heading_deg"]
        i, kh, img = min(refs, key=lambda x: abs(wrap(x[1] - h)))
        r.goto.start(kh)
        while r.goto.target is not None:
            time.sleep(0.1)
        ref = _gray320(img if isinstance(img, (bytes, bytearray)) else bytes(img))
        rate = 10.0  # °/s bei Tempo 0,05, wird nachgelernt
        dy = None
        for _ in range(8):
            time.sleep(0.8)
            st = r.heading.current()
            seq, jpg = r.cam.wait_jpeg(0, timeout=2.0)
            sh = image_shift_deg(ref, _gray320(jpg), st["focal_rel"]) if jpg else None
            if sh is None:
                return None
            dy = sh[1]
            if abs(dy) <= LEVEL_TOL_DEG:
                break
            v = 0.05 if abs(dy) > 3 else 0.02
            vr = rate * v / 0.05
            dur = max(0.1, abs(dy) / max(vr, 1.0))
            r.ptz_move(0.0, -v if dy > 0 else v, 0.0)  # Inhalt zu tief -> Kamera steht zu hoch -> runter
            time.sleep(dur)
            r.ptz_stop()
        return dy

    def _restore(self, prev):
        r = self.radar
        try:
            self.info_txt = None
            if prev.get("tilted"):
                r.last_level = self.level()
            self._set_zoom_wait(prev["zoom"])
            r.autofocus()
            if prev["scan"]:
                r.scanner.start(prev["speed"])
        except Exception as e:  # noqa: BLE001
            r.error = f"Zurück zum Scan: {e}"

    # --- Regelung ---
    def _find(self, objs, last_bearing, cls):
        """Das verfolgte Objekt im aktuellen Bild: über die Objektnummer, sonst gleiche Klasse
        mit der kleinsten Peilungsabweichung (nach Zoomschritten springen die Boxen)."""
        for o in objs:
            if o.get("tid") == self.tid and not o.get("tentative"):
                return o
        cands = [o for o in objs if o["cls"] == cls and not o.get("tentative") and not o.get("coast")
                 and abs(wrap(o["bearing_deg"] - last_bearing)) < 10]
        return min(cands, key=lambda o: abs(wrap(o["bearing_deg"] - last_bearing)), default=None)

    def _zoom(self, step):
        """Zoomstufe anfahren und danach bei stehender Kamera scharfstellen. Der Autofokus, den das
        Anfahren auslöst, findet bei laufender Bewegung oft nicht die Schärfe."""
        r = self.radar
        if not r.reolink:
            return
        r.ptz_stop()
        self._set_zoom_wait(step)
        r.autofocus()

    def _run(self, gen, track):
        r = self.radar
        cls, bearing = track["cls"], track["bearing_deg"]
        # 1) anfahren
        r.goto.start(bearing)
        while gen == self._gen and r.goto.target is not None:
            time.sleep(0.1)
        if gen != self._gen:
            return
        self.info_txt = "verfolgt"
        # 2) verfolgen
        seq, last_seen, last_zoom = -1, time.time(), 0.0
        cur_v, cur_t, last_cmd = 0.0, 0.0, 0.0
        while gen == self._gen:
            with r.lock:
                res = r.result
            if res["seq"] == seq:
                time.sleep(0.02)
                continue
            seq = res["seq"]
            st = r.heading.current()
            w, h = res["img"]
            o = self._find(res["objects"], bearing, cls)
            now = time.time()
            step = (r.lens or {}).get("zoom", 0)
            curve = st.get("zoom_step_curve")
            if o is None:
                if cur_v or cur_t:
                    r.ptz_stop()
                    cur_v = cur_t = 0.0
                lost = now - last_seen
                self.info_txt = f"nicht im Bild seit {lost:.0f} s"
                if lost > LOST_ZOOM_OUT_S and step > 0 and now - last_zoom > ZOOM_SETTLE_S and curve:
                    self._zoom(max(0, step - 8))  # herauszoomen und wiederfinden
                    last_zoom = now
                continue
            last_seen, bearing = now, o["bearing_deg"]
            self.info_txt = "verfolgt"
            # Schwenk: Objekt in die Bildmitte (Peilung des Bildtrackers = Weltrichtung, geglättet)
            off = wrap(o["bearing_deg"] - st["heading_deg"])
            mag = step_mag(curve, step) if curve else 1.0
            dead = max(1.5, DEADBAND_FRAC * st["hfov_deg"])
            moving_rate = abs(pan_rate(st, cur_v)) / mag if cur_v else 0.0  # gezoomt langsamer
            if abs(off) < dead + moving_rate * LAG_S or (cur_v and (off > 0) != (cur_v * (-1 if st["invert_pan"] else 1) > 0)):
                v = 0.0  # im Ziel bzw. Nachlauf reicht / übers Ziel hinaus: anhalten
            else:
                want = min(GAIN * abs(off), 30.0) * mag  # gezoomt schwenkt die Kamera langsamer
                v = 0.02
                while v < MAX_SPEED and pan_rate(st, v) < want:
                    v += 0.005
                v = min(v, MAX_SPEED) * (1 if off > 0 else -1) * (-1 if st["invert_pan"] else 1)
            # Neigung: Objekt vertikal in die Bildmitte (Winkel über der Bildmitte, + = oben)
            x1, y1, x2, y2 = o["box"]
            f_px = st["focal_rel"] * w / 2
            el = math.degrees(math.atan((h / 2 - (y1 + y2) / 2) / f_px))
            vdead = max(1.5, DEADBAND_FRAC * st["hfov_deg"] * h / w)
            tilt_rate_now = TILT_RATE_PER_SPEED * abs(cur_t) / mag if cur_t else 0.0
            if o.get("truncated") and not (y1 <= 0.01 * h) == (y2 >= 0.99 * h):
                el = 3.0 if y1 <= 0.01 * h else -3.0  # oben bzw. unten angeschnitten: dorthin neigen
            if abs(el) < vdead + tilt_rate_now * LAG_S or (cur_t and (el > 0) != (cur_t > 0)):
                t = 0.0
            else:
                t = tilt_speed(min(GAIN * abs(el), 20.0) * mag) * (1 if el > 0 else -1)
                self.prev_tilted()
            if v == 0.0 and t == 0.0:
                if cur_v or cur_t:
                    r.ptz_stop()
                    cur_v = cur_t = 0.0
            elif abs(v - cur_v) > 0.01 or abs(t - cur_t) > 0.01 or now - last_cmd > REISSUE_S:
                r.ptz_move(round(v, 3), round(t, 3), 0.0)
                cur_v, cur_t, last_cmd = v, t, now
            # Zoom: wenn das Objekt einigermaßen mittig ist
            if curve and r.reolink and now - last_zoom > max(ZOOM_EVERY_S, ZOOM_SETTLE_S) \
                    and abs(off) < 0.15 * st["hfov_deg"] and abs(el) < 0.15 * st["hfov_deg"] * h / w:
                want_step = zoom_step_for(o["box"], w, h, step, curve, truncated=bool(o.get("truncated")))
                # Hysterese: kleine Änderungen auslassen, sonst pendelt der Zoom und der Fokus läuft ständig nach
                if want_step >= step + 5 or want_step <= step - 3 or (o.get("truncated") and want_step < step):
                    self.info_txt = "zoomt und stellt scharf"
                    self._zoom(want_step)
                    cur_v = cur_t = 0.0
                    self.info_txt = "verfolgt"
                    last_zoom = last_seen = time.time()
                    seq = r.result["seq"]  # Erkennungen aus der Zoomphase verwerfen
        r.ptz_stop()

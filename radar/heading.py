"""Blickrichtung und Zoom der Kamera per Mitzählen (Tempo x Zeit), da die Kamera keine Position meldet.

Zoom: zoom_t = Fahrzeit (s, bei Tempo 1) ab Weitwinkel-Anschlag, 0 .. zoom_s_full.
Optik: siehe optics(); Brennweite der Bildmitte aus Tele-Sehfeld und gemessener Vergrößerungs-
kurve (scripts/zoom_calib.py -> zoom_curve), Randkorrektur für die Weitwinkelverzerrung.

Einstellungen werden in output/state.json gespeichert.
"""
import json
import math
import threading
import time

from .config import ROOT

from .geometry import CLASS_INFO, DEFAULT_CLASSES

STATE_FILE = ROOT / "output" / "state.json"
DEFAULTS = {
    "heading_deg": 0.0,        # aktuelle Blickrichtung (0 = Referenz, z. B. Nord)
    "deg_per_s": 60.0,         # Schwenkgeschwindigkeit bei Tempo 1.0, falls keine Messkurve
    "pan_speed_curve": [],     # gemessen: [[tempo, grad_pro_s], ...] (scripts/pan_calib.py)
    "max_range_m": 30.0,       # Radius der Radaranzeige
    "invert_pan": False,       # falls rechts/links vertauscht
    "hfov_wide_deg": 96.0,     # Sehfeld horizontal bei kleinstem Zoom (Datenblatt)
    "hfov_tele_deg": 27.0,     # Sehfeld horizontal bei größtem Zoom (Datenblatt)
    "zoom_s_full": 5.0,        # Fahrzeit weit -> tele bei Tempo 1 (kalibrieren!)
    "zoom_t": 0.0,             # aktuelle Zoomstellung als Fahrzeit ab weit
    "zoom_curve": [],          # gemessene Vergrößerung [[u, m], ...], leer = linear
    # echte Zoomstufe der Reolink-API (0..34) -> Vergrößerung, gemessen über Bildmerkmale
    "zoom_step_curve": [[0, 1.0], [2, 1.11], [4, 1.22], [6, 1.34], [8, 1.45], [10, 1.55], [12, 1.68],
                        [14, 1.78], [16, 1.89], [18, 2.0], [20, 2.1], [22, 2.22], [24, 2.32], [26, 2.43],
                        [28, 2.55], [30, 2.68], [32, 2.79], [34, 2.88]],
    "lens_k": 0.1,             # Randkorrektur Weitwinkel (scripts/lens_calib.py)
    "classes": list(DEFAULT_CLASSES),  # angezeigte Objektklassen (COCO-Namen)
}
PTZ_TIMEOUT_S = 5.0            # Kamera stoppt selbst nach 5 s (DefaultPTZTimeout)


def magnification(s, u):
    u = max(0.0, min(1.0, u))
    curve = s.get("zoom_curve") or []
    if len(curve) >= 2:
        for (u0, m0), (u1, m1) in zip(curve, curve[1:]):
            if u <= u1:
                return m0 + (m1 - m0) * (u - u0) / max(1e-9, u1 - u0)
        return curve[-1][1]
    return 1.0 + u * (_m_max(s) - 1.0)


def _m_max(s):
    curve = s.get("zoom_curve") or []
    if len(curve) >= 2:
        return curve[-1][1]
    return math.tan(math.radians(s["hfov_wide_deg"]) / 2) / math.tan(math.radians(s["hfov_tele_deg"]) / 2)


def pan_rate(s, v):
    """Schwenkgeschwindigkeit in °/s für ONVIF-Tempo v (-1..1), Vorzeichen = Richtung."""
    a = abs(v)
    curve = s.get("pan_speed_curve") or []
    if len(curve) >= 2:
        pts = [(0.0, 0.0)] + [tuple(p) for p in curve]
        rate = pts[-1][1]
        for (v0, r0), (v1, r1) in zip(pts, pts[1:]):
            if a <= v1:
                rate = r0 + (r1 - r0) * (a - v0) / max(1e-9, v1 - v0)
                break
    else:
        rate = a * s["deg_per_s"]
    return rate if v >= 0 else -rate


def optics(s, zoom_t):
    """Kameramodell (Lochkamera) für die aktuelle Zoomstellung.

    Verankert am Weitwinkel-Sehfeld (hfov_wide_deg, sicher erreichbar), skaliert mit der
    gemessenen Vergrößerung (zoom_curve). Hinweis D4K23: per ONVIF nur ~2,9x erreichbar,
    nicht die 5x aus dem Datenblatt; hfov_tele_deg wird daher nicht verwendet.
    fr: Brennweite relativ zur halben Bildbreite (f_px = fr * W/2); k: Randkorrektur (0).
    """
    u = zoom_t / max(1e-6, s["zoom_s_full"])
    m, m_max = magnification(s, u), _m_max(s)
    k_wide = s.get("lens_k", 0.0)
    fr = m / math.tan(math.radians(s["hfov_wide_deg"] / 2 / (1 + k_wide)))  # Rand bei weit = hfov/2
    k = k_wide * max(0.0, 1 - (m - 1) / max(1e-6, m_max - 1))                 # Verzerrung nimmt mit Zoom ab
    return fr, k, 2 * math.degrees(math.atan(1 / fr)) * (1 + k)


def zoom_t_for_step(s, step):
    """Echte Zoomstufe (Reolink) -> zoom_t: Vergrößerung aus zoom_step_curve, dann die
    Fahrzeit suchen, deren Vergrößerung (zoom_curve) dazu passt."""
    curve = s.get("zoom_step_curve") or []
    if len(curve) < 2:
        return None
    m = curve[-1][1]
    for (z0, m0), (z1, m1) in zip(curve, curve[1:]):
        if step <= z1:
            m = m0 + (m1 - m0) * (max(step, z0) - z0) / max(1e-9, z1 - z0)
            break
    lo, hi = 0.0, 1.0
    for _ in range(40):  # magnification ist monoton steigend
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if magnification(s, mid) < m else (lo, mid)
    return (lo + hi) / 2 * s["zoom_s_full"]


def hfov_for(s, zoom_t):
    return optics(s, zoom_t)[2]


class HeadingState:
    def __init__(self):
        self.lock = threading.Lock()
        self.s = dict(DEFAULTS)
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text())
                data.pop("hfov_deg", None)  # alt: festes Sehfeld, jetzt aus Zoom berechnet
                self.s.update(data)
            except ValueError:
                pass
        self._move = None  # (startzeit, pan-tempo, zoom-tempo)
        self.vo_mode = False  # True: Schwenk misst radar.vo aus dem Bild, keine Rechnung Tempo x Zeit
        self._last_save = 0.0

    def _save(self):
        self._last_save = time.monotonic()
        STATE_FILE.parent.mkdir(exist_ok=True)
        STATE_FILE.write_text(json.dumps(self.s, indent=2))

    def _apply(self, s, move, now):
        """Rechnet eine laufende Bewegung bis now in eine Kopie/den Zustand s ein."""
        t0, pan, zoom = move
        dt = min(now - t0, PTZ_TIMEOUT_S)
        sign = -1 if s["invert_pan"] else 1
        if not self.vo_mode:
            s["heading_deg"] = (s["heading_deg"] + sign * pan_rate(s, pan) * dt) % 360
        s["zoom_t"] = max(0.0, min(s["zoom_s_full"], s["zoom_t"] + zoom * dt))

    def start_move(self, pan=0.0, zoom=0.0):
        with self.lock:
            now = time.monotonic()
            if self._move:
                self._apply(self.s, self._move, now)
            self._move = (now, pan, zoom) if (pan or zoom) else None

    # --- für die bildbasierte Drehmessung (radar.vo) ---
    def move_info(self):
        """(pan-tempo, zoom-tempo) der laufenden Bewegung oder (0, 0)."""
        with self.lock:
            m = self._move
            if not m or time.monotonic() - m[0] > PTZ_TIMEOUT_S:
                return 0.0, 0.0
            return m[1], m[2]

    def rotate(self, d_deg):
        with self.lock:
            self.s["heading_deg"] = (self.s["heading_deg"] + d_deg) % 360
            self._maybe_save()

    def set_heading(self, h):
        with self.lock:
            self.s["heading_deg"] = h % 360
            self._maybe_save()

    def dead_reckon(self, dt):
        """Ersatz, wenn das Bild keine Messung liefert: Tempo x Zeit der laufenden Bewegung."""
        pan, _ = self.move_info()
        if pan:
            with self.lock:
                sign = -1 if self.s["invert_pan"] else 1
                self.s["heading_deg"] = (self.s["heading_deg"] + sign * pan_rate(self.s, pan) * dt) % 360

    def set_zoom_step(self, step):
        """Gemessene Zoomstufe übernehmen (ersetzt die Zeitschätzung)."""
        with self.lock:
            zt = zoom_t_for_step(self.s, step)
            if zt is None:
                return
            self.s["zoom_t"] = zt
            self.s["zoom_step"] = step
            if self._move:  # laufende Fahrt ab jetzt weiterzählen, nicht doppelt
                self._move = (time.monotonic(), self._move[1], self._move[2])
            self._maybe_save()

    def _maybe_save(self):
        if time.monotonic() - self._last_save > 5:
            self._save()

    def stop_move(self):
        with self.lock:
            if self._move:
                self._apply(self.s, self._move, time.monotonic())
                self._move = None
            self._save()

    def current(self):
        """Aktueller Zustand inkl. laufender Bewegung (ohne sie abzuschließen)."""
        with self.lock:
            s = dict(self.s)
            if self._move:
                self._apply(s, self._move, time.monotonic())
            s["focal_rel"], s["distortion_k"], s["hfov_deg"] = optics(s, s["zoom_t"])
            s["zoom_pos"] = s["zoom_t"] / max(1e-6, s["zoom_s_full"])
            s["moving"] = self._move is not None
            return s

    def update(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if k in DEFAULTS and v is not None:
                    self.s[k] = v if isinstance(DEFAULTS[k], list) else type(DEFAULTS[k])(v)
            self.s["classes"] = [c for c in self.s["classes"] if c in CLASS_INFO]
            self.s["heading_deg"] %= 360
            self.s["zoom_t"] = max(0.0, min(self.s["zoom_s_full"], self.s["zoom_t"]))
            self._save()

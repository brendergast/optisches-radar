"""Blickrichtung der Kamera per Mitzählen (Tempo x Zeit), da die Kamera keine Position meldet.

Einstellungen werden in output/state.json gespeichert.
"""
import json
import threading
import time

from .config import ROOT

STATE_FILE = ROOT / "output" / "state.json"
DEFAULTS = {
    "heading_deg": 0.0,        # aktuelle Blickrichtung (0 = Referenz, z. B. Nord)
    "hfov_deg": 90.0,          # horizontales Sehfeld bei aktuellem Zoom
    "deg_per_s": 60.0,         # Schwenkgeschwindigkeit bei Tempo 1.0 (kalibrieren!)
    "max_range_m": 30.0,       # Radius der Radaranzeige
    "invert_pan": False,       # falls rechts/links vertauscht
}
PTZ_TIMEOUT_S = 5.0            # Kamera stoppt selbst nach 5 s (DefaultPTZTimeout)


class HeadingState:
    def __init__(self):
        self.lock = threading.Lock()
        self.s = dict(DEFAULTS)
        if STATE_FILE.exists():
            try:
                self.s.update(json.loads(STATE_FILE.read_text()))
            except ValueError:
                pass
        self._move = None  # (startzeit, pan-tempo)

    def _save(self):
        STATE_FILE.parent.mkdir(exist_ok=True)
        STATE_FILE.write_text(json.dumps(self.s, indent=2))

    def _integrate(self, now):
        if self._move:
            t0, pan = self._move
            dt = min(now - t0, PTZ_TIMEOUT_S)
            sign = -1 if self.s["invert_pan"] else 1
            self.s["heading_deg"] = (self.s["heading_deg"] + sign * pan * self.s["deg_per_s"] * dt) % 360
            self._move = None

    def start_move(self, pan):
        with self.lock:
            now = time.monotonic()
            self._integrate(now)
            if pan:
                self._move = (now, pan)

    def stop_move(self):
        with self.lock:
            self._integrate(time.monotonic())
            self._save()

    def current(self):
        """Aktuelle Richtung inkl. laufender Bewegung (ohne sie abzuschließen)."""
        with self.lock:
            h = self.s["heading_deg"]
            if self._move:
                t0, pan = self._move
                dt = min(time.monotonic() - t0, PTZ_TIMEOUT_S)
                sign = -1 if self.s["invert_pan"] else 1
                h = (h + sign * pan * self.s["deg_per_s"] * dt) % 360
            return dict(self.s, heading_deg=h, moving=self._move is not None)

    def update(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if k in DEFAULTS and v is not None:
                    self.s[k] = type(DEFAULTS[k])(v)
            self.s["heading_deg"] %= 360
            self._save()

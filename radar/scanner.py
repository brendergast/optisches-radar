"""Scanbetrieb: Kamera dreht gleichmäßig weiter; ein Scan = 360° oder ein Schwenk bis zum Anschlag.

Die Kamera stoppt eine ContinuousMove-Bewegung nach 5 s von selbst, daher wird der Befehl alle
3,5 s erneuert. Steht das Bild trotz Fahrbefehl (Drehmessung ~0), ist ein Anschlag erreicht und die
Richtung wird umgekehrt.
"""
import threading
import time

from .tracker import angdiff


class Scanner:
    def __init__(self, radar):
        self.radar = radar
        self.running = False
        self.speed = 0.05
        self.direction = 1
        self.scans = 0
        self.progress = 0.0     # Grad im laufenden Scan
        self.reversals = 0
        self.started = None
        self._thread = None
        self._stop = threading.Event()
        self.reverse_at_stop = False  # D4K23 dreht endlos; Richtungsumkehr am Anschlag nur bei Bedarf

    def start(self, speed=None):
        if speed:
            self.speed = max(0.005, min(1.0, float(speed)))
        if self.running:
            self.radar.ptz_move(self.direction * self.speed, 0, 0)  # neues Tempo sofort
            self._clock()
            return
        self._stop.clear()
        self.running, self.started, self.progress = True, time.time(), 0.0
        self._clock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        if not self.running:
            return
        self._stop.set()
        self.running = False
        if self.radar.vo:
            self.radar.vo.scan_end()
        if self._thread:
            self._thread.join(timeout=2)
        self.radar.ptz_stop()

    def _clock(self):
        if self.radar.vo:
            from .heading import pan_rate
            rate = abs(pan_rate(self.radar.heading.current(), self.speed))
            self.radar.vo.scan_begin(self.speed, self.direction, rate)

    def _run(self):
        last_h = self.radar.heading.current()["heading_deg"]
        while not self._stop.is_set():
            self.radar.ptz_move(self.direction * self.speed, 0, 0)
            t_cmd = time.time()
            moved_since = t_cmd
            while not self._stop.is_set() and time.time() - t_cmd < 3.5:
                self._stop.wait(0.2)
                h = self.radar.heading.current()["heading_deg"]
                d = angdiff(h, last_h)
                last_h = h
                self.progress += abs(d)
                if self.progress >= 360:
                    self.progress -= 360
                    self.scans += 1
                # Anschlag: Bild meldet keine Drehung, obwohl gefahren wird
                vo = self.radar.vo.info() if self.radar.vo else None
                if self.reverse_at_stop and vo and vo["image_ok"] and abs(vo["rate_deg_s"]) < 1.0:
                    if time.time() - moved_since > 2.5:
                        self.direction *= -1
                        self.reversals += 1
                        self.scans += 1
                        self.progress = 0.0
                        self.radar.ptz_stop()
                        self._stop.wait(0.5)
                        break
                else:
                    moved_since = time.time()

    def info(self):
        return {"running": self.running, "speed": self.speed, "direction": self.direction,
                "scans": self.scans, "progress_deg": self.progress, "reversals": self.reversals}

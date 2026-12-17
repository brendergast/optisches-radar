"""Kamera auf eine Blickrichtung fahren (Doppelklick im Radar).

Die D4K23 meldet keine Position zurück. Während der Fahrt kommt die Richtung deshalb aus der
Scan-Uhr (Zeit x kalibrierte Drehrate, an Referenzbildern nachgerichtet, radar.vo) – die
Bild-zu-Bild-Messung unterschätzt schnelle Drehungen. Gestaffelt: weit weg schnell, vor dem
Ziel langsamer, rechtzeitig anhalten. Danach richtet die Bildmessung im Stand nach; liegt
die Kamera noch daneben, folgt eine kurze Korrekturfahrt.
"""
import threading
import time

from .heading import pan_rate

TOL_DEG = 1.0          # Zielfenster
STOP_LEAD_S = 0.25     # so viel früher anhalten (Nachlauf der Kamera)
SETTLE_S = 1.2         # im Stand warten, bis die Bildmessung nachgerichtet hat
MAX_TRIES = 5
TIMEOUT_S = 40.0
REISSUE_S = 3.5        # Schwenkbefehl hält nur 5 s
# (Restweg ab °, Tempo): bis 0,15 bleibt das Bild scharf genug für die Bildmessung
STAGES = [(60.0, 0.15), (20.0, 0.10), (5.0, 0.05), (0.0, 0.02)]
PULSE_BELOW_DEG = 5.0  # Restweg darunter: ein zeitlich bemessener Impuls statt geregelter Fahrt
PULSE_SPEED = 0.02     # gemessen: ~6 °/s, kürzester sinnvoller Impuls ~0,15 s (~1 °)
PULSE_MIN_S = 0.15


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def stage_speed(dist):
    for lim, v in STAGES:
        if dist > lim:
            return v
    return STAGES[-1][1]


class Goto:
    def __init__(self, radar):
        self.radar = radar
        self.target = None
        self.result = None
        self._gen = 0
        self._lock = threading.Lock()
        self.k = 1.0  # tatsächliche / geschätzte Fahrstrecke, aus Panorama-Nachführungen gelernt

    def start(self, bearing):
        with self._lock:
            self._gen += 1
            gen = self._gen
            self.target, self.result = bearing % 360, None
        threading.Thread(target=self._run, args=(gen,), daemon=True).start()

    def cancel(self):
        with self._lock:
            active = self.target is not None
            self._gen += 1
            self.target = None
        if active:
            self._halt()

    def info(self):
        return {"target": self.target, "result": self.result, "k": round(self.k, 3)}

    def _halt(self):
        r = self.radar
        r.ptz_stop()
        if r.vo:
            r.vo.scan_end()

    def _pulse(self, d, s):
        """Kurzer Schwenk um ~d Grad (Feinkorrektur, Dauer aus der Drehrate bei PULSE_SPEED)."""
        r = self.radar
        sign = (1 if d > 0 else -1) * (-1 if s["invert_pan"] else 1)
        dur = max(PULSE_MIN_S, abs(d) / pan_rate(s, PULSE_SPEED))
        r.ptz_move(sign * PULSE_SPEED, 0.0, 0.0)
        time.sleep(dur)
        r.ptz_stop()

    def _drive(self, gen, t_end, aim):
        """Eine Fahrt Richtung aim; endet vor dem Ziel (Nachlauf eingerechnet)."""
        r = self.radar
        s = r.heading.current()
        d = wrap(aim - s["heading_deg"])
        if abs(d) <= PULSE_BELOW_DEG:
            self._pulse(d, s)
            return
        cur_v, last_cmd = None, 0.0
        while gen == self._gen and time.time() < t_end:
            s = r.heading.current()
            d = wrap(aim - s["heading_deg"])
            v = stage_speed(abs(d))
            rate = pan_rate(s, v)
            if abs(d) <= TOL_DEG / 2 + rate * STOP_LEAD_S or (cur_v and (d > 0) != (cur_dir > 0)):
                break
            if v != cur_v or time.time() - last_cmd > REISSUE_S:
                cur_dir = 1 if d > 0 else -1
                cmd = cur_dir * v * (-1 if s["invert_pan"] else 1)
                if r.vo and v != cur_v:  # Richtung ab jetzt aus Zeit x Drehrate
                    r.vo.scan_begin(v, cur_dir, rate, known=True, allow_mapping=False,
                                    delay=0.3 if cur_v is None else 0.1)
                r.ptz_move(cmd, 0.0, 0.0)
                cur_v, last_cmd = v, time.time()
            time.sleep(0.04)
        self._halt()

    def _run(self, gen):
        r = self.radar
        t0 = time.time()
        try:
            for _ in range(MAX_TRIES):
                if gen != self._gen:
                    return
                hb = r.heading.current()["heading_deg"]
                # gelernter Fahrfaktor: so weit zielen, dass die Kamera tatsächlich am Ziel ankommt
                aim = hb + wrap(self.target - hb) / self.k
                self._drive(gen, t0 + TIMEOUT_S, aim)
                time.sleep(SETTLE_S)  # Bildmessung richtet im Stand an Referenzbildern nach
                if r.aligner and gen == self._gen:  # Blickrichtung am 360°-Panorama prüfen und nachführen
                    hd = r.heading.current()["heading_deg"]
                    if r.aligner.correct_now(allow_goto=True) is not None:
                        believed = wrap(hd - hb)
                        actual = wrap(r.heading.current()["heading_deg"] - hb)
                        if abs(believed) > 3 and (believed > 0) == (actual > 0):
                            k = max(0.6, min(2.0, actual / believed))
                            self.k = max(0.6, min(2.0, 0.6 * self.k + 0.4 * k))
                d = wrap(self.target - r.heading.current()["heading_deg"])
                if abs(d) <= TOL_DEG or gen != self._gen:
                    self.result = {"ok": True, "error_deg": round(d, 2), "s": round(time.time() - t0, 1)}
                    return
                if time.time() - t0 > TIMEOUT_S:
                    break
            d = wrap(self.target - r.heading.current()["heading_deg"])
            self.result = {"ok": abs(d) <= 2 * TOL_DEG, "error_deg": round(d, 2), "s": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            self.result = {"ok": False, "reason": str(e)}
            self._halt()
        finally:
            with self._lock:
                if gen == self._gen:
                    self.target = None

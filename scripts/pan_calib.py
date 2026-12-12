#!/usr/bin/env python3
"""Schwenkgeschwindigkeit kalibrieren: ONVIF-Tempo -> Grad pro Sekunde.

Für jede Tempostufe: kurz nach rechts schwenken (Dauer T und 2T), jeweils Bild vorher/nachher
vergleichen und den Drehwinkel über das Optikmodell (Peilung der zugeordneten Bildpunkte)
bestimmen; danach gleich lang zurück. Aus der Differenz (2T - T) fallen Anfahr-/Bremsverzögerung
und Befehlslaufzeit heraus. Ergebnis: pan_speed_curve (und ggf. invert_pan) in output/state.json.
Der Webserver sollte währenddessen nicht laufen. Zoom sollte ganz weit stehen.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from radar.config import load_config  # noqa: E402
from radar.gstcam import GstCamera  # noqa: E402
from radar.heading import STATE_FILE, HeadingState  # noqa: E402
from radar.onvif import Onvif, creds_from_rtsp  # noqa: E402

PTZ_NS = "http://www.onvif.org/ver20/ptz/wsdl"


class Rig:
    def __init__(self, settle):
        cfg = load_config()["camera"]
        host, user, pw = creds_from_rtsp(cfg["url"])
        self.o = Onvif(host, user, pw, port=cfg.get("onvif_port", 8000))
        self.ptz = self.o.services()[PTZ_NS]
        self.cam = GstCamera(cfg)
        self.cam.start()
        self.cam.wait_jpeg(0, 10)
        self.settle = settle
        st = HeadingState().current()
        self.fr, self.k = st["focal_rel"], st["distortion_k"]
        self.orb = cv2.ORB_create(3000)
        self.mask = None
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def pan(self, v, secs):
        self.o.continuous_move(self.ptz, "000", pan=v)
        time.sleep(secs)
        self.o.stop(self.ptz, "000")

    def grab(self):
        time.sleep(self.settle)
        _, jpg = self.cam.wait_jpeg(self.cam.jpeg_seq, 2.0)
        return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)

    def bearing(self, x, w):
        f = self.fr * w / 2
        dx = x - w / 2
        xn = dx / (w / 2)
        return np.degrees(np.arctan(dx / f)) * (1 + self.k * xn * xn)

    def angle(self, a, b):
        """Drehwinkel (Grad, + = Szene wandert nach links = Kamera nach rechts) zwischen a und b."""
        if self.mask is None or self.mask.shape != a.shape:
            # Einblendungen (Logo oben links, Uhrzeit oben, "Camera1" unten rechts) ausblenden:
            # sie bewegen sich nicht mit und würden einen Schwenk von 0° vortäuschen.
            h, w = a.shape
            self.mask = np.full((h, w), 255, np.uint8)
            self.mask[: int(h * 0.09), :] = 0
            self.mask[int(h * 0.93):, int(w * 0.85):] = 0
        ka, da = self.orb.detectAndCompute(a, self.mask)
        kb, db = self.orb.detectAndCompute(b, self.mask)
        if da is None or db is None:
            return None, 0
        m = self.bf.match(da, db)
        if len(m) < 15:
            return None, len(m)
        pa = np.float32([ka[x.queryIdx].pt for x in m])
        pb = np.float32([kb[x.trainIdx].pt for x in m])
        w = a.shape[1]
        d = self.bearing(pa[:, 0], w) - self.bearing(pb[:, 0], w)
        med = np.median(d)
        inl = np.abs(d - med) < 1.0  # konsistente Zuordnungen
        if inl.sum() < 15:
            return None, int(inl.sum())
        return float(np.median(d[inl])), int(inl.sum())

    def measure(self, v, secs):
        a = self.grab()
        self.pan(v, secs)
        b = self.grab()
        ang, n = self.angle(a, b)
        self.pan(-v, secs)  # zurück
        return ang, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", default="0.05,0.1,0.25,0.5,0.75,1.0")
    ap.add_argument("--target", type=float, default=20.0, help="angestrebter Winkel bei 2T (Grad)")
    ap.add_argument("--settle", type=float, default=0.8)
    args = ap.parse_args()

    rig = Rig(args.settle)
    ref = rig.grab()
    results, invert_votes = [], []

    def wrap(x):
        return (x + 180) % 360 - 180

    for v in [float(x) for x in args.speeds.split(",")]:
        probe, n = rig.measure(v, 0.25)
        est = abs(probe) / 0.25 if probe is not None and abs(probe) > 0.3 else 2.5 + 147.5 * v
        if est * 0.5 <= 35:  # T/2T-Verfahren, solange 2T im Sehfeld bleibt
            T = max(0.25, min(3.0, args.target / 2 / est))
            a1, n1 = rig.measure(v, T)
            a2, n2 = rig.measure(v, 2 * T)
            if a1 is None or a2 is None:
                print(f"Tempo {v:4.2f}: keine Zuordnung (T={T:.2f}s, Punkte {n1}/{n2})", flush=True)
                continue
            invert_votes.append(a2 < 0)
            rate = abs(a2 - a1) / T
            print(f"Tempo {v:4.2f}: T={T:.2f}s  {a1:+6.2f}° / {a2:+6.2f}°  ->  {rate:6.1f} °/s  (Punkte {n1}/{n2})",
                  flush=True)
        else:  # Umdrehungsverfahren: ~1 Runde fahren, nur den Rest messen
            rate, tries = est, 0
            while tries < 3:
                tries += 1
                T1 = 360.0 / rate
                T2 = T1 + 15.0 / rate
                if T2 > 4.4:
                    print(f"Tempo {v:4.2f}: Umdrehung dauert zu lange ({T2:.1f}s)", flush=True)
                    break
                r1, n1 = rig.measure(v, T1)
                r2, n2 = rig.measure(v, T2)
                if r1 is None or r2 is None:
                    print(f"Tempo {v:4.2f}: Rest nicht messbar (T={T1:.2f}/{T2:.2f}s, Punkte {n1}/{n2}),"
                          f" Schätzung {rate:.0f}°/s", flush=True)
                    rate *= 1.0 + (0.08 if tries == 1 else -0.16)  # etwas daneben probieren
                    continue
                new = (360.0 + wrap(r2) - wrap(r1)) / (T2 - T1) * 0 + abs(wrap(r2) - wrap(r1)) / (T2 - T1)
                print(f"Tempo {v:4.2f}: Umdrehung T={T1:.2f}/{T2:.2f}s  Rest {wrap(r1):+6.2f}° / {wrap(r2):+6.2f}°"
                      f"  ->  {new:6.1f} °/s  (Punkte {n1}/{n2})", flush=True)
                rate = new
                break
            else:
                continue
            if tries >= 3 and rate == est:
                continue
        results.append((v, rate))

    drift, n = rig.angle(ref, rig.grab())
    rig.cam.stop()
    if not results:
        print("keine Messung gelungen")
        return 1
    invert = sum(invert_votes) > len(invert_votes) / 2
    curve = [[round(v, 3), round(r, 2)] for v, r in sorted(results)]
    HeadingState().update(pan_speed_curve=curve, invert_pan=invert)
    print(json.dumps({"pan_speed_curve": curve, "invert_pan": invert,
                      "restabweichung_zum_start_grad": None if drift is None else round(drift, 2)},
                     ensure_ascii=False))
    print("gespeichert in", STATE_FILE)
    return 0


if __name__ == "__main__":
    assert math
    sys.exit(main())

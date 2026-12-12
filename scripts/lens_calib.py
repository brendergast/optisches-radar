#!/usr/bin/env python3
"""Objektivverzerrung aus dem laufenden Scan bestimmen (Server muss laufen und scannen).

Idee: Dreht sich die Kamera um d Grad, muss sich JEDER ruhende Bildpunkt um genau d Grad verschieben,
egal wo er im Bild liegt. Mit falschem Objektivmodell hängt die Verschiebung von der Bildposition ab.
Gesucht ist die Randkorrektur k (bei festem Gesamtsehfeld hfov_wide_deg), bei der die Verschiebung
überall gleich ist. Ergebnis wird als lens_k in output/state.json gespeichert.
"""
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from radar.heading import HeadingState  # noqa: E402

W, H = 640, 360


def grab(base, after):
    r = urllib.request.urlopen(f"{base}/frame.jpg?after={after}", timeout=5)
    seq = int(r.headers.get("X-Seq", 0))
    g = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    return seq, g


def model(xn, hfov, k):
    """Winkel (Grad) zu normierter Bildposition xn (-1..1); Rand = hfov/2 für jedes k."""
    half = hfov / 2
    fr = 1 / math.tan(math.radians(half / (1 + k)))
    return np.degrees(np.arctan(xn / fr)) * (1 + k * xn * xn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--gap", type=float, default=1.5, help="Sekunden zwischen den Bildern eines Paars")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    st = HeadingState().current()
    hfov = st["hfov_wide_deg"]
    if st["zoom_t"] > 0.05:
        print("Bitte erst ganz herauszoomen (Zoom zurücksetzen).")
        return 1
    mask = np.full((H, W), 255, np.uint8)
    mask[: int(H * 0.09), :] = 0
    mask[int(H * 0.93):, int(W * 0.85):] = 0
    orb = cv2.ORB_create(2000, fastThreshold=12)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    data = []  # (xa, xb) normiert
    seq = 0
    for i in range(args.pairs):
        seq, a = grab(args.url, seq)
        time.sleep(args.gap)
        seq, b = grab(args.url, seq)
        ka, da = orb.detectAndCompute(a, mask)
        kb, db = orb.detectAndCompute(b, mask)
        if da is None or db is None:
            continue
        m = [p[0] for p in bf.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(m) < 30:
            continue
        pa = np.float32([ka[x.queryIdx].pt for x in m])
        pb = np.float32([kb[x.trainIdx].pt for x in m])
        # nur geometrisch konsistente Punkte (reine Drehung ~ kaum vertikale Bewegung)
        ok = np.abs(pa[:, 1] - pb[:, 1]) < 6
        pa, pb = pa[ok], pb[ok]
        if len(pa) < 30:
            continue
        data.append(((pa[:, 0] - W / 2) / (W / 2), (pb[:, 0] - W / 2) / (W / 2)))
        print(f"Paar {i + 1}: {len(pa)} Punkte", flush=True)
    if len(data) < 10:
        print("zu wenige Bildpaare – läuft der Scan?")
        return 1

    def spread(k):
        tot, n = 0.0, 0
        for xa, xb in data:
            d = model(xa, hfov, k) - model(xb, hfov, k)
            med = np.median(d)
            r = np.abs(d - med)
            r = r[r < 3]  # Ausreißer (bewegte Dinge, Fehlzuordnungen)
            tot += float(np.sum(r ** 2))
            n += len(r)
        return math.sqrt(tot / max(n, 1))

    ks = np.round(np.arange(-0.2, 0.81, 0.02), 3)
    res = [(spread(k), k) for k in ks]
    best = min(res)
    for s_, k in res[::5]:
        print(f"  k={k:+.2f}: Streuung {s_:.3f}°")
    print(f"bestes k = {best[1]:+.2f} (Streuung {best[0]:.3f}°, bei k=0: {spread(0.0):.3f}°)")
    xn = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    print("Winkel je Bildposition (k=0 / bestes k):",
          [f"{a:.1f}/{b:.1f}" for a, b in zip(model(xn, hfov, 0.0), model(xn, hfov, best[1]))])
    print(json.dumps({"lens_k": float(best[1])}))
    if args.save:
        HeadingState().update(lens_k=float(best[1]))
        print("gespeichert")
    return 0


if __name__ == "__main__":
    sys.exit(main())

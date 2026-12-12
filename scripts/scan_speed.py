#!/usr/bin/env python3
"""Dauerlauf-Drehgeschwindigkeit je Tempo messen (Webserver muss laufen).

Für jedes Tempo: Scan starten, Bilder vom Server holen und
  a) Bild-zu-Bild-Verschiebung per Phasenkorrelation (Bildmitte) -> °/s über die Zeit
  b) Wiederkehr des Startbildes (ORB + geometrische Prüfung: Verschiebung ~0) -> Umlaufzeit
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

from radar.heading import HeadingState, optics  # noqa: E402

B = "http://localhost:8080"


def post(path, d):
    urllib.request.urlopen(urllib.request.Request(B + path, json.dumps(d).encode(),
                                                  {"Content-Type": "application/json"}), timeout=10)


def grab(after):
    r = urllib.request.urlopen(f"{B}/frame.jpg?after={after}", timeout=5)
    seq = int(r.headers.get("X-Seq", 0))
    g = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    return seq, time.time(), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", default="0.01,0.02,0.05,0.1")
    ap.add_argument("--secs", type=float, default=25)
    args = ap.parse_args()
    st = HeadingState().current()
    fr = optics(st, st["zoom_t"])[0]
    W = 640
    deg_per_px = math.degrees(math.atan(1 / (fr * W / 2)))  # Bildmitte
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    win = cv2.createHanningWindow((256, 256), cv2.CV_32F)
    results = {}
    for v in [float(x) for x in args.speeds.split(",")]:
        post("/api/scan", {"action": "stop"})
        time.sleep(2)
        seq, _, ref = grab(0)
        kr, dr = orb.detectAndCompute(ref, None)
        post("/api/scan", {"action": "start", "speed": v})
        t0 = time.time()
        prev, tp = None, None
        rates, peaks, best = [], [], (0, 0)
        while time.time() - t0 < args.secs:
            seq, t, g = grab(seq)
            c = g[52:308, 192:448].astype(np.float32)
            if prev is not None:
                (dx, dy), resp = cv2.phaseCorrelate(prev, c, win)
                if resp > 0.05:
                    rates.append((t - t0, -dx * deg_per_px / (t - tp)))
            prev, tp = c, t
            # Wiederkehr des Startbildes
            k, d = orb.detectAndCompute(g, None)
            if d is None or t - t0 < 1.5:
                continue
            m = [p[0] for p in bf.knnMatch(dr, d, k=2) if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
            if len(m) >= 25:
                pa = np.float32([kr[x.queryIdx].pt for x in m])
                pb = np.float32([k[x.trainIdx].pt for x in m])
                M, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3)
                if M is not None and inl.sum() >= 25 and abs(M[0, 2]) < 25:
                    if not peaks or t - t0 - peaks[-1] > 1.0:
                        peaks.append(t - t0)
        post("/api/scan", {"action": "stop"})
        r = np.array(rates) if rates else np.zeros((0, 2))
        per = [b - a for a, b in zip([0.0] + peaks, peaks)]
        segs = [f"{a:.0f}-{a + 5:.0f}s: {np.median(r[(r[:, 0] >= a) & (r[:, 0] < a + 5), 1]):.1f}"
                for a in range(0, int(args.secs), 5) if ((r[:, 0] >= a) & (r[:, 0] < a + 5)).sum() > 3]
        print(f"Tempo {v}: Bildverschiebung (°/s je 5 s) [{', '.join(segs)}]", flush=True)
        print(f"          Startbild wieder nach {[round(p, 1) for p in peaks]} s  (Abstände {[round(p, 1) for p in per]})",
              flush=True)
        results[v] = {"rate_median": float(np.median(r[r[:, 0] > 3, 1])) if len(r) else None, "peaks": peaks}
    print(json.dumps(results))


if __name__ == "__main__":
    main()

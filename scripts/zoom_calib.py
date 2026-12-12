#!/usr/bin/env python3
"""Zoom kalibrieren: Fahrzeit weit->tele und Vergrößerung über der Zeit messen.

Ablauf: ganz herauszoomen, dann in Schritten hineinzoomen; nach jedem Schritt die
Vergrößerung gegenüber dem vorigen Bild per ORB-Merkmalen bestimmen. Ändert sich nichts
mehr, ist der Tele-Anschlag erreicht. Ergebnis (zoom_s_full, zoom_curve) in output/state.json.
Der Webserver sollte währenddessen nicht laufen.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from radar.config import ROOT, load_config  # noqa: E402
from radar.gstcam import GstCamera  # noqa: E402
from radar.heading import STATE_FILE, HeadingState  # noqa: E402
from radar.onvif import Onvif, creds_from_rtsp  # noqa: E402

PTZ_NS = "http://www.onvif.org/ver20/ptz/wsdl"


def zoom_for(o, ptz, speed, secs):
    while secs > 0:
        step = min(secs, 4.5)
        o.continuous_move(ptz, "000", zoom=speed)
        time.sleep(step)
        secs -= step
    o.stop(ptz, "000")


def grab(cam, settle):
    time.sleep(settle)
    seq = cam.jpeg_seq
    _, jpg = cam.wait_jpeg(seq, 2.0)  # garantiert ein Bild nach dem Ausschwingen
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)


def rel_scale(a, b, orb, bf):
    """Vergrößerung von b gegenüber a (Ähnlichkeitstransformation, RANSAC)."""
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return None, 0
    m = bf.match(da, db)
    if len(m) < 12:
        return None, len(m)
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None, 0
    return float(np.hypot(M[0, 0], M[1, 0])), int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.5, help="Zoomschritt in s bei Tempo 1")
    ap.add_argument("--settle", type=float, default=1.2, help="Wartezeit nach jedem Schritt (Fokus)")
    ap.add_argument("--max", type=float, default=20.0)
    args = ap.parse_args()

    cfg = load_config()["camera"]
    host, user, pw = creds_from_rtsp(cfg["url"])
    o = Onvif(host, user, pw, port=cfg.get("onvif_port", 8000))
    ptz = o.services()[PTZ_NS]
    cam = GstCamera(cfg)
    cam.start()
    cam.wait_jpeg(0, 10)

    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    print("Zoome ganz heraus …", flush=True)
    zoom_for(o, ptz, -1.0, 9.0)
    prev = grab(cam, 1.5)
    cv2.imwrite(str(ROOT / "output" / "zoom_0_weit.jpg"), prev)

    t, m_total, curve, flat = 0.0, 1.0, [(0.0, 1.0)], 0
    while t < args.max:
        zoom_for(o, ptz, 1.0, args.step)
        t += args.step
        img = grab(cam, args.settle)
        s, n = rel_scale(prev, img, orb, bf)
        if s is None:
            print(f"  t={t:4.1f}s  keine Zuordnung ({n} Treffer) – Schritt übersprungen", flush=True)
            continue
        m_total *= s
        curve.append((t, m_total))
        print(f"  t={t:4.1f}s  Schritt x{s:.3f}  gesamt x{m_total:.2f}  ({n} Punkte)", flush=True)
        flat = flat + 1 if s < 1.01 else 0
        prev = img
        if flat >= 3:
            break
    cv2.imwrite(str(ROOT / "output" / "zoom_1_tele.jpg"), prev)

    # Plateau abschneiden: Ende = letzter Punkt mit echter Änderung
    while len(curve) > 2 and curve[-1][1] / curve[-2][1] < 1.01:
        curve.pop()
    t_full = curve[-1][0]
    m_max = curve[-1][1]
    norm = [[round(tt / t_full, 4), round(mm, 4)] for tt, mm in curve]

    print("Zoome wieder ganz heraus …", flush=True)
    zoom_for(o, ptz, -1.0, t_full + 3.0)
    cam.stop()

    st = HeadingState()
    st.update(zoom_s_full=t_full, zoom_curve=norm, zoom_t=0.0)
    s = st.current()
    import math
    tele_meas = 2 * math.degrees(math.atan(math.tan(math.radians(s["hfov_wide_deg"]) / 2) / m_max))
    print(json.dumps({"zoom_s_full": t_full, "vergroesserung_max": round(m_max, 2),
                      "sehfeld_tele_aus_messung": round(tele_meas, 1),
                      "sehfeld_tele_datenblatt": s["hfov_tele_deg"]}, ensure_ascii=False))
    print("gespeichert in", STATE_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())

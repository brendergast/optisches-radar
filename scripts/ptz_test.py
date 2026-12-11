#!/usr/bin/env python3
"""PTZ-Test: kurz nach rechts schwenken und wieder zurück, mit Bildern vorher/nachher."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from radar.camera import open_camera  # noqa: E402
from radar.config import ROOT, load_config  # noqa: E402
from radar.onvif import Onvif, creds_from_rtsp  # noqa: E402

OUT = ROOT / "output"


def grab(cam_cfg, name):
    cap = open_camera(cam_cfg)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("kein Bild")
    cv2.imwrite(str(OUT / name), frame)
    return cv2.resize(frame, (640, 360))


def move(o, ptz, tok, pan, secs):
    o.continuous_move(ptz, tok, pan=pan)
    try:
        time.sleep(secs)
    finally:
        o.stop(ptz, tok)
    time.sleep(1.5)  # ausschwingen lassen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    args = ap.parse_args()

    cam = load_config()["camera"]
    host, user, pw = creds_from_rtsp(cam["url"])
    o = Onvif(host, user, pw, port=cam.get("onvif_port", 8000))
    ptz = o.services()["http://www.onvif.org/ver20/ptz/wsdl"]
    tok = "000"
    OUT.mkdir(exist_ok=True)

    a = grab(cam, "ptz_0_vorher.jpg")
    print(f"Schwenke rechts: Geschwindigkeit {args.speed}, {args.seconds} s")
    move(o, ptz, tok, args.speed, args.seconds)
    b = grab(cam, "ptz_1_rechts.jpg")
    print("Schwenke zurück")
    move(o, ptz, tok, -args.speed, args.seconds)
    c = grab(cam, "ptz_2_zurueck.jpg")
    cv2.imwrite(str(OUT / "ptz_vergleich.jpg"), np.vstack([np.hstack([a, b]), np.hstack([a, c])]))
    print(f"Vergleich (oben: vorher|rechts, unten: vorher|zurück): {OUT / 'ptz_vergleich.jpg'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

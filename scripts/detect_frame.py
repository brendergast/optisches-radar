#!/usr/bin/env python3
"""Test: ein Kamerabild lesen, Objekte erkennen, Abstand schätzen, Ergebnis als Bild speichern."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from radar.camera import open_camera  # noqa: E402
from radar.config import ROOT, load_config  # noqa: E402
from radar.detector import COCO, Detector, default_engine  # noqa: E402
from radar.geometry import TYPICAL_HEIGHT_M, locate  # noqa: E402
from radar.heading import HeadingState  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="alle COCO-Klassen statt nur Radar-Klassen")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--image", help="Bilddatei statt Kamera")
    args = ap.parse_args()

    det = Detector(str(default_engine()), classes=None if args.all else set(TYPICAL_HEIGHT_M), conf=args.conf)
    if args.image:
        frame = cv2.imread(args.image)
    else:
        cap = open_camera(load_config()["camera"])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print("kein Bild", file=sys.stderr)
            return 1
    det.detect(frame)  # Aufwärmen
    t = time.time()
    n = 10
    for _ in range(n):
        res = det.detect(frame)
    ms = (time.time() - t) / n * 1000
    st = HeadingState().current()
    h, w = frame.shape[:2]
    print(f"Bild {w}x{h}, {len(res)} Objekte, {ms:.1f} ms pro Erkennung (inkl. Vor-/Nachbearbeitung)")
    for i, d in enumerate(res, 1):
        o = locate(d, w, h, st["hfov_deg"], st["heading_deg"]) if d["cls"] in TYPICAL_HEIGHT_M else dict(d, distance_m=None, name=d["cls"])
        dist = f'{o["distance_m"]:.1f} m' if o.get("distance_m") else "-"
        print(f"  {i}. {o['name']:<12} {d['score']*100:4.0f} %  Abstand {dist}")
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 4)
        cv2.putText(frame, f"{i} {o['name']} {dist}", (x1 + 5, max(40, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 220, 255), 4)
    out = ROOT / "output" / "detect.jpg"
    cv2.imwrite(str(out), cv2.resize(frame, (1280, int(h * 1280 / w))))
    print("gespeichert:", out)
    return 0


if __name__ == "__main__":
    assert COCO
    sys.exit(main())

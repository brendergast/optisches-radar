#!/usr/bin/env python3
"""Minimal-Test: ein Bild von der Kamera (oder dem Testbild) lesen und speichern."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from radar.camera import open_camera  # noqa: E402
from radar.config import ROOT, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="GStreamer-Testbild statt Kamera")
    ap.add_argument("--out", default=str(ROOT / "output" / "frame.jpg"))
    args = ap.parse_args()

    cfg = load_config()
    cap = open_camera(cfg["camera"], test=args.test)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print("FEHLER: kein Bild gelesen", file=sys.stderr)
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, frame)
    print(f"OK: Bild {frame.shape[1]}x{frame.shape[0]} gespeichert in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

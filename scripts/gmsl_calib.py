#!/usr/bin/env python3
"""Kalibrierung des GMSL-Rundumblicks (vier NileCAM25) für das entzerrte Panorama.

Aufruf (Webserver vorher beenden, er belegt die Kameras):
    .venv/bin/python scripts/gmsl_calib.py                 # Bilder aufnehmen und kalibrieren
    .venv/bin/python scripts/gmsl_calib.py --bilder DIR    # vorhandene cam_<I2C>.png verwenden

Modell: Fischauge r = f*(a + k1 a^3) (a = Winkel zur optischen Achse), Bildmitte (cx, cy),
Drehung yaw/pitch/roll je Kamera, erste Kamera yaw = 0. Gemessen werden übereinstimmende
ORB-Merkmale in den Überlappungen der Nachbarn; gesucht wird auf Zylinderbildern der
aktuellen Schätzung (dort sind die Überlappungen kaum verzerrt), mehrere Runden.
Neigung/Rollen sind schwach an 0 gebunden, die Gierwinkel schwach an 90°-Schritte; die
Brennweite ergibt sich aus dem Ringschluss (Summe der Abstände = 360°).
Nahe Objekte (< 2 m) erscheinen in Nachbarkameras versetzt (Parallaxe) und stören die
Messung: am besten mit Abstand zu Gegenständen oder im Freien kalibrieren.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radar.config import ROOT  # noqa: E402
from radar.panorama import DEFAULTS, _rot, find_devices  # noqa: E402

W, H = 1920, 1080
RES = 0.08  # Grad je Zylinderpixel bei der Merkmalssuche


def capture(out_dir, cams):
    devs = find_devices()
    out_dir.mkdir(parents=True, exist_ok=True)
    for addr, lab in cams:
        if addr not in devs:
            sys.exit(f"Kamera {lab} ({addr}) nicht gefunden")
        cap = cv2.VideoCapture(int(devs[addr].replace("/dev/video", "")), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        f = None
        for _ in range(40):  # Belichtung einschwingen lassen
            ok, f = cap.read()
        cap.release()
        if f is None or f.shape[:2] != (H, W):
            sys.exit(f"Kamera {lab}: kein Bild")
        cv2.imwrite(str(out_dir / f"cam_{addr}.png"), f)
        print(f"{lab} ({addr}, {devs[addr]}) aufgenommen")
        time.sleep(1.5)  # nacheinander einrichten (siehe radar/panorama.py)


def rays(p, f, k1, cx, cy):
    x, y = p[:, 0] - cx, p[:, 1] - cy
    r = np.hypot(x, y) / f
    a = r.copy()
    for _ in range(10):  # r = a + k1 a^3 nach a auflösen
        a -= (a + k1 * a ** 3 - r) / (1 + 3 * k1 * a ** 2)
    s = np.where(r > 1e-9, np.sin(a) / np.maximum(r, 1e-9), 1.0)
    return np.stack([x / f * s, y / f * s, np.cos(a)], 1)


def project(d, f, k1, cx, cy):
    a = np.arccos(np.clip(d[..., 2] / np.linalg.norm(d, axis=-1), -1, 1))
    rr = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9)
    r = f * (a + k1 * a ** 3)
    u, v = cx + r * d[..., 0] / rr, cy + r * d[..., 1] / rr
    u[a > math.radians(75)] = np.nan
    v[a > math.radians(75)] = np.nan
    return u, v


def world_dir(yaw_deg, el_deg):
    y, e = np.radians(yaw_deg), np.radians(el_deg)
    return np.stack([np.cos(e) * np.sin(y), -np.sin(e), np.cos(e) * np.cos(y)], -1)


def unpack(v):
    ang = [(0.0, v[4], v[5])] + [tuple(v[6 + 3 * k:9 + 3 * k]) for k in range((len(v) - 6) // 3)]
    return v[0], v[1], v[2], v[3], ang


class Calib:
    def __init__(self, imgs, labels):
        self.imgs, self.labels = imgs, labels
        self.n = len(imgs)
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.orb = cv2.ORB_create(8000, fastThreshold=8)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def cyl(self, i, p, y0, y1, e0=-32, e1=32):
        f, k1, cx, cy, ang = p
        Y, E = np.meshgrid(np.arange(y0, y1, RES), np.arange(e1, e0, -RES))
        u, v = project(world_dir(Y, E) @ _rot(*ang[i]), f, k1, cx, cy)
        mx = np.nan_to_num(u, nan=-1).astype(np.float32)
        my = np.nan_to_num(v, nan=-1).astype(np.float32)
        return cv2.remap(self.imgs[i], mx, my, cv2.INTER_LINEAR, borderValue=0), mx, my

    def pairs(self, p):
        out = []
        ang = p[4]
        for i in range(self.n):
            j = (i + 1) % self.n
            seam = ang[i][0] + ((ang[j][0] - ang[i][0]) % 360) / 2
            a, ax, ay = self.cyl(i, p, seam - 22, seam + 22)
            b, bx, by = self.cyl(j, p, seam - 22, seam + 22)
            ok = (ax >= 0) & (bx >= 0) & (ax < W) & (bx < W) & (ay >= 0) & (by >= 0) & (ay < H) & (by < H)
            mask = ok.astype(np.uint8) * 255
            ka, da = self.orb.detectAndCompute(self.clahe.apply(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)), mask)
            kb, db = self.orb.detectAndCompute(self.clahe.apply(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)), mask)
            ca = cb = np.zeros((0, 2))
            if da is not None and db is not None:
                good = [m[0] for m in self.bf.knnMatch(da, db, k=2)
                        if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
                pa = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 2)
                pb = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 2)
                keep = np.linalg.norm(pa - pb, axis=1) * RES < 15.0  # im Zylinder fast deckungsgleich
                pa, pb = pa[keep], pb[keep]
                if len(pa) >= 8:
                    _, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=25)
                    if inl is not None:
                        pa, pb = pa[inl.ravel() == 1], pb[inl.ravel() == 1]
                ia, ib = np.int32(np.round(pa)), np.int32(np.round(pb))
                # Zylinderpixel -> Kamerapixel; doppelte Genauigkeit (sonst sieht der Optimierer nichts)
                ca = np.float64(np.stack([ax[ia[:, 1], ia[:, 0]], ay[ia[:, 1], ia[:, 0]]], 1)).reshape(-1, 2)
                cb = np.float64(np.stack([bx[ib[:, 1], ib[:, 0]], by[ib[:, 1], ib[:, 0]]], 1)).reshape(-1, 2)
            out.append((i, j, ca, cb))
        return out

    @staticmethod
    def angle_resid(v, pairs):
        f, k1, cx, cy, ang = unpack(v)
        R = [_rot(*a) for a in ang]
        out = [np.zeros(0)]
        for i, j, pa, pb in pairs:
            if len(pa):
                ra = rays(pa, f, k1, cx, cy) @ R[i].T
                rb = rays(pb, f, k1, cx, cy) @ R[j].T
                out.append(np.degrees(np.cross(ra, rb)).ravel())
        return np.concatenate(out)

    def resid(self, v, pairs, sig_tilt=3.0, sig_yaw=10.0):
        a = v[4:]
        tilt = np.concatenate([a[0:2]] + [a[2 + 3 * k + 1:2 + 3 * k + 3] for k in range(self.n - 1)])
        yaws = np.array([a[2 + 3 * k] for k in range(self.n - 1)])
        nominal = np.arange(1, self.n) * 360.0 / self.n
        return np.concatenate([self.angle_resid(v, pairs), tilt / sig_tilt, (yaws - nominal) / sig_yaw])

    def run(self, rounds=5):
        n = self.n
        v = [1000.0, 0.0, W / 2, H / 2, 0, 0]
        lo = [800, -0.3, W / 2 - 100, H / 2 - 250, -30, -30]
        hi = [1400, 0.3, W / 2 + 100, H / 2 + 250, 30, 30]
        for k in range(1, n):
            v += [k * 360.0 / n, 0, 0]
            lo += [-400, -30, -30]
            hi += [400, 30, 30]
        v = np.array(v, float)
        for rnd in range(rounds):
            pairs = self.pairs(unpack(v))
            v = least_squares(self.resid, v, args=(pairs,), bounds=(lo, hi), loss="soft_l1",
                              f_scale=0.5, x_scale="jac").x
            err = np.linalg.norm(self.angle_resid(v, pairs).reshape(-1, 3), axis=1)
            f, k1, cx, cy, _ = unpack(v)
            print(f"Runde {rnd + 1}: f={f:.1f} k1={k1:.4f} Mitte=({cx:.0f}, {cy:.0f})  Treffer "
                  f"{[len(p[2]) for p in pairs]}  Fehler Median {np.median(err):.3f}°, 90 % "
                  f"{np.percentile(err, 90):.3f}°")
        return v, float(np.median(err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bilder", help="Ordner mit cam_<I2C-Adresse>.png (sonst neu aufnehmen)")
    ap.add_argument("--aus", default=str(ROOT / DEFAULTS["calib"]))
    args = ap.parse_args()
    cams = DEFAULTS["cameras"]
    d = Path(args.bilder) if args.bilder else ROOT / "output" / "gmsl_calib"
    if not args.bilder:
        capture(d, cams)
    imgs = [cv2.imread(str(d / f"cam_{a}.png")) for a, _ in cams]
    if any(i is None or i.shape[:2] != (H, W) for i in imgs):
        sys.exit(f"Bilder in {d} fehlen oder haben nicht {W}x{H}")
    v, med = Calib(imgs, [lab for _, lab in cams]).run()
    f, k1, cx, cy, ang = unpack(v)
    for (_, lab), a in zip(cams, ang):
        print(f"  {lab}: yaw {a[0]:7.2f}°  pitch {a[1]:6.2f}°  roll {a[2]:6.2f}°")
    cal = {"model": "fisheye_k1", "width": W, "height": H, "f": round(f, 3), "k1": round(k1, 4),
           "cx": round(cx, 3), "cy": round(cy, 3),
           "cameras": [{"addr": ad, "label": lab, "yaw": round(a[0] % 360, 3), "pitch": round(a[1], 3),
                        "roll": round(a[2], 3)} for (ad, lab), a in zip(cams, ang)],
           "median_err_deg": round(med, 3),
           "note": f"Kalibriert {time.strftime('%Y-%m-%d')} mit scripts/gmsl_calib.py (Vollbilder {W}x{H}); "
                   "Fischauge r = f*(a + k1 a^3), Winkel in Grad, yaw rechtsdrehend"}
    Path(args.aus).parent.mkdir(parents=True, exist_ok=True)
    Path(args.aus).write_text(json.dumps(cal, indent=2))
    print("geschrieben:", args.aus)


if __name__ == "__main__":
    main()

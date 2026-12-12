"""Abstand und Peilung aus einem Kamerabild (Lochkameramodell, eine Kamera).

Abstand  d = f_px * H_real / h_px   (H_real = typische Objekthöhe, h_px = Boxhöhe)
Peilung  a = Blickrichtung + atan((x_mitte - W/2) / f_px)
"""
import math

# Typische Höhe in Metern (Box-Höhe im Bild ~ diese Größe)
TYPICAL_HEIGHT_M = {
    "person": 1.70,
    "bicycle": 1.05,
    "car": 1.50,
    "motorcycle": 1.20,
    "bus": 3.00,
    "truck": 3.20,
    "dog": 0.55,
    "cat": 0.30,
}

CLASSES_DE = {
    "person": "Person", "bicycle": "Fahrrad", "car": "Auto", "motorcycle": "Motorrad",
    "bus": "Bus", "truck": "LKW", "dog": "Hund", "cat": "Katze",
}


def locate(det, img_w, img_h, cam):
    """Ergänzt eine Erkennung um Abstand (m), Peilung (Grad) und x/y (m).

    cam: Zustand aus HeadingState.current() mit focal_rel, distortion_k, heading_deg.
    """
    x1, y1, x2, y2 = det["box"]
    f = cam["focal_rel"] * img_w / 2          # Brennweite der Bildmitte in Pixeln
    h_px = max(1.0, y2 - y1)
    cut = y1 <= 2 or y2 >= img_h - 2          # Box am Rand abgeschnitten -> Abstand unsicher
    h_real = TYPICAL_HEIGHT_M.get(det["cls"])
    dist = f * h_real / h_px if h_real else None
    dx = (x1 + x2) / 2 - img_w / 2
    xn = dx / (img_w / 2)
    off = math.degrees(math.atan(dx / f)) * (1 + cam["distortion_k"] * xn * xn)
    bearing = (cam["heading_deg"] + off) % 360
    out = dict(det, offset_deg=off, bearing_deg=bearing, distance_m=dist, truncated=cut,
               name=CLASSES_DE.get(det["cls"], det["cls"]))
    if dist is not None:
        out["x_m"] = dist * math.sin(math.radians(bearing))
        out["y_m"] = dist * math.cos(math.radians(bearing))
    return out

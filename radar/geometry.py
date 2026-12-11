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


def focal_px(width_px, hfov_deg):
    return (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def locate(det, img_w, img_h, hfov_deg, heading_deg):
    """Ergänzt eine Erkennung um Abstand (m), Peilung (Grad, 0 = Nord/Referenz) und x/y (m)."""
    x1, y1, x2, y2 = det["box"]
    f = focal_px(img_w, hfov_deg)
    h_px = max(1.0, y2 - y1)
    # Box am oberen/unteren Bildrand abgeschnitten -> Abstand unsicher
    cut = y1 <= 2 or y2 >= img_h - 2
    h_real = TYPICAL_HEIGHT_M.get(det["cls"])
    dist = f * h_real / h_px if h_real else None
    off = math.degrees(math.atan(((x1 + x2) / 2 - img_w / 2) / f))
    bearing = (heading_deg + off) % 360
    out = dict(det, offset_deg=off, bearing_deg=bearing, distance_m=dist, truncated=cut,
               name=CLASSES_DE.get(det["cls"], det["cls"]))
    if dist is not None:
        out["x_m"] = dist * math.sin(math.radians(bearing))
        out["y_m"] = dist * math.cos(math.radians(bearing))
    return out

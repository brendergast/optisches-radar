"""Abstand und Peilung aus einem Kamerabild (Lochkameramodell, eine Kamera).

Abstand  d = f_px * H_real / h_px   (H_real = typische Objekthöhe, h_px = Boxhöhe)
Peilung  a = Blickrichtung + atan((x_mitte - W/2) / f_px)
"""
import math

# Typische Höhe in Metern (Box-Höhe im Bild ~ diese Größe). Nur für diese Klassen gibt es einen Abstand.
TYPICAL_HEIGHT_M = {
    "person": 1.70, "bicycle": 1.05, "car": 1.50, "motorcycle": 1.20, "bus": 3.00, "truck": 3.20,
    "train": 4.00, "boat": 1.50,
    "dog": 0.55, "cat": 0.30, "bird": 0.25, "horse": 1.60, "sheep": 0.80, "cow": 1.40,
    "bear": 1.00, "elephant": 3.00, "zebra": 1.40, "giraffe": 4.50,
    "traffic light": 0.90, "fire hydrant": 0.70, "stop sign": 0.75, "parking meter": 1.30,
    "bench": 0.85, "chair": 0.90, "potted plant": 0.60, "suitcase": 0.65, "backpack": 0.50,
}

# Standardauswahl (wie bisher)
DEFAULT_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat"]

# Alle 80 COCO-Klassen: (Name deutsch, Gruppe)
CLASS_INFO = {
    "person": ("Person", "Personen & Fahrzeuge"), "bicycle": ("Fahrrad", "Personen & Fahrzeuge"),
    "car": ("Auto", "Personen & Fahrzeuge"), "motorcycle": ("Motorrad", "Personen & Fahrzeuge"),
    "airplane": ("Flugzeug", "Personen & Fahrzeuge"), "bus": ("Bus", "Personen & Fahrzeuge"),
    "train": ("Zug", "Personen & Fahrzeuge"), "truck": ("LKW", "Personen & Fahrzeuge"),
    "boat": ("Boot", "Personen & Fahrzeuge"),
    "bird": ("Vogel", "Tiere"), "cat": ("Katze", "Tiere"), "dog": ("Hund", "Tiere"), "horse": ("Pferd", "Tiere"),
    "sheep": ("Schaf", "Tiere"), "cow": ("Kuh", "Tiere"), "elephant": ("Elefant", "Tiere"),
    "bear": ("Bär", "Tiere"), "zebra": ("Zebra", "Tiere"), "giraffe": ("Giraffe", "Tiere"),
    "traffic light": ("Ampel", "Straße"), "fire hydrant": ("Hydrant", "Straße"),
    "stop sign": ("Stoppschild", "Straße"), "parking meter": ("Parkuhr", "Straße"), "bench": ("Bank", "Straße"),
    "backpack": ("Rucksack", "Gegenstände"), "umbrella": ("Regenschirm", "Gegenstände"),
    "handbag": ("Handtasche", "Gegenstände"), "tie": ("Krawatte", "Gegenstände"),
    "suitcase": ("Koffer", "Gegenstände"), "frisbee": ("Frisbee", "Sport"), "skis": ("Ski", "Sport"),
    "snowboard": ("Snowboard", "Sport"), "sports ball": ("Ball", "Sport"), "kite": ("Drachen", "Sport"),
    "baseball bat": ("Baseballschläger", "Sport"), "baseball glove": ("Baseballhandschuh", "Sport"),
    "skateboard": ("Skateboard", "Sport"), "surfboard": ("Surfbrett", "Sport"),
    "tennis racket": ("Tennisschläger", "Sport"),
    "bottle": ("Flasche", "Küche & Essen"), "wine glass": ("Weinglas", "Küche & Essen"),
    "cup": ("Tasse", "Küche & Essen"), "fork": ("Gabel", "Küche & Essen"), "knife": ("Messer", "Küche & Essen"),
    "spoon": ("Löffel", "Küche & Essen"), "bowl": ("Schüssel", "Küche & Essen"),
    "banana": ("Banane", "Küche & Essen"), "apple": ("Apfel", "Küche & Essen"),
    "sandwich": ("Sandwich", "Küche & Essen"), "orange": ("Orange", "Küche & Essen"),
    "broccoli": ("Brokkoli", "Küche & Essen"), "carrot": ("Karotte", "Küche & Essen"),
    "hot dog": ("Hotdog", "Küche & Essen"), "pizza": ("Pizza", "Küche & Essen"),
    "donut": ("Donut", "Küche & Essen"), "cake": ("Kuchen", "Küche & Essen"),
    "chair": ("Stuhl", "Möbel & Haushalt"), "couch": ("Sofa", "Möbel & Haushalt"),
    "potted plant": ("Topfpflanze", "Möbel & Haushalt"), "bed": ("Bett", "Möbel & Haushalt"),
    "dining table": ("Tisch", "Möbel & Haushalt"), "toilet": ("Toilette", "Möbel & Haushalt"),
    "tv": ("Fernseher", "Elektronik"), "laptop": ("Laptop", "Elektronik"), "mouse": ("Maus", "Elektronik"),
    "remote": ("Fernbedienung", "Elektronik"), "keyboard": ("Tastatur", "Elektronik"),
    "cell phone": ("Handy", "Elektronik"), "microwave": ("Mikrowelle", "Möbel & Haushalt"),
    "oven": ("Ofen", "Möbel & Haushalt"), "toaster": ("Toaster", "Möbel & Haushalt"),
    "sink": ("Spüle", "Möbel & Haushalt"), "refrigerator": ("Kühlschrank", "Möbel & Haushalt"),
    "book": ("Buch", "Gegenstände"), "clock": ("Uhr", "Gegenstände"), "vase": ("Vase", "Gegenstände"),
    "scissors": ("Schere", "Gegenstände"), "teddy bear": ("Teddybär", "Gegenstände"),
    "hair drier": ("Föhn", "Gegenstände"), "toothbrush": ("Zahnbürste", "Gegenstände"),
}
CLASSES_DE = {k: v[0] for k, v in CLASS_INFO.items()}


def locate(det, img_w, img_h, cam):
    """Ergänzt eine Erkennung um Abstand (m), Peilung (Grad) und x/y (m).

    cam: Zustand aus HeadingState.current() mit focal_rel, distortion_k, heading_deg.
    """
    x1, y1, x2, y2 = det["box"]
    f = cam["focal_rel"] * img_w / 2          # Brennweite der Bildmitte in Pixeln
    h_px = max(1.0, y2 - y1)
    my, mx = 0.01 * img_h, 0.01 * img_w
    cut = y1 <= my or y2 >= img_h - my        # oben/unten abgeschnitten -> Abstand unsicher
    edge = x1 <= mx or x2 >= img_w - mx       # links/rechts abgeschnitten -> Mitte und Größe falsch
    h_real = TYPICAL_HEIGHT_M.get(det["cls"])
    dist = f * h_real / h_px if h_real else None
    dx = (x1 + x2) / 2 - img_w / 2
    xn = dx / (img_w / 2)
    off = math.degrees(math.atan(dx / f)) * (1 + cam["distortion_k"] * xn * xn)
    bearing = (cam["heading_deg"] + off) % 360
    width_deg = math.degrees(math.atan((x2 - x1) / f))
    out = dict(det, offset_deg=off, bearing_deg=bearing, distance_m=dist, truncated=cut, edge=edge, width_deg=width_deg,
               name=CLASSES_DE.get(det["cls"], det["cls"]))
    if dist is not None:
        out["x_m"] = dist * math.sin(math.radians(bearing))
        out["y_m"] = dist * math.cos(math.radians(bearing))
    return out

"""Bildtracker: verfolgt Erkennungen von Bild zu Bild und glättet sie.

Die reine Erkennung springt von Bild zu Bild (Boxkanten wackeln, einzelne Aussetzer,
vereinzelte Fehlerkennungen). Jedes Objekt bekommt hier einen Kalman-Filter
(konstante Geschwindigkeit) über

    b  - Peilung in Weltrichtung (Grad)  -> Kameradrehung ist damit schon herausgerechnet
    y  - Boxmitte vertikal (Pixel)

dazu geglättete Boxbreite/-höhe. Zuordnung neuer Erkennungen über die Überlappung (IoU)
der vorhergesagten Box, beste Paare zuerst.

- bestätigt erst nach MIN_HITS Treffern  -> einzelne Fehlerkennungen fallen weg
- kurze Aussetzer werden bis MAX_COAST_S überbrückt (Box aus der Vorhersage)
- links/rechts angeschnittene Erkennungen (edge) verlängern einen Track nur, korrigieren
  aber nicht Peilung und Größe (ihre Mitte ist falsch)
"""
import math

import numpy as np

from .geometry import locate

MIN_HITS = 3          # Treffer bis „bestätigt“
MAX_COAST_S = 0.6     # so lange ohne Treffer weiterführen
SHOW_COAST_S = 0.35   # so lange eine nur vorhergesagte Box noch anzeigen
IOU_GATE = 0.15       # Mindestüberlappung für eine Zuordnung
ACC_B = 15.0          # Prozessrauschen Peilung (°/s²), an Scan-Aufzeichnung abgestimmt
ACC_Y = 0.25          # Prozessrauschen vertikal (Bildhöhen/s²)
MEAS_B = 1.0          # Messrauschen Peilung (°)
MEAS_Y = 0.012        # Messrauschen vertikal (Bildhöhen)
SIZE_ALPHA = 0.25     # Glättung der Boxgröße


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def x_for_offset(off_deg, w, cam):
    """Umkehrung der Peilungsformel aus geometry.locate: Winkel zur Bildmitte -> Pixel-x."""
    f = cam["focal_rel"] * w / 2
    k = cam["distortion_k"]
    dx = f * math.tan(math.radians(max(-89.0, min(89.0, off_deg))))
    for _ in range(6):  # off = atan(dx/f)·(1 + k·xn²) per Fixpunkt lösen
        xn = dx / (w / 2)
        dx = f * math.tan(math.radians(max(-89.0, min(89.0, off_deg / (1 + k * xn * xn)))))
    return w / 2 + dx


class ImTrack:
    _next = 1

    def __init__(self, o, t, img_h):
        self.id = ImTrack._next
        ImTrack._next += 1
        self.cls, self.name = o["cls"], o.get("name", o["cls"])
        x1, y1, x2, y2 = o["box"]
        self.x = np.array([o["bearing_deg"], (y1 + y2) / 2, 0.0, 0.0])
        sb, sy = MEAS_B, MEAS_Y * img_h
        self.P = np.diag([sb ** 2, sy ** 2, 30.0 ** 2, (0.5 * img_h) ** 2])
        self.bw, self.bh = x2 - x1, y2 - y1
        self.score = o.get("score", 0.0)
        self.hits, self.t_seen, self.t_pred = 1, t, t
        self.last = o              # letzte zugeordnete Erkennung (Rohdaten)
        self.edge_only = o.get("edge", False)
        self.confirmed = False

    def predict(self, t, img_h):
        dt = max(0.0, t - self.t_pred)
        self.t_pred = t
        if dt == 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        qb, qy = ACC_B ** 2, (ACC_Y * img_h) ** 2
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = g @ np.diag([qb, qy]) @ g.T
        self.x = F @ self.x
        self.x[0] %= 360.0
        self.P = F @ self.P @ F.T + Q

    def update(self, o, t, img_h):
        self.hits += 1
        self.t_seen = t
        self.last = o
        self.score = float(0.7 * self.score + 0.3 * o.get("score", 0.0))
        if self.hits >= MIN_HITS:
            self.confirmed = True
        if o.get("edge"):
            return  # Mitte/Größe angeschnittener Boxen sind falsch: nur am Leben halten
        x1, y1, x2, y2 = o["box"]
        z = np.array([o["bearing_deg"], (y1 + y2) / 2])
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1
        R = np.diag([MEAS_B ** 2, (MEAS_Y * img_h) ** 2])
        innov = z - H @ self.x
        innov[0] = wrap(innov[0])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[0] %= 360.0
        self.P = (np.eye(4) - K @ H) @ self.P
        if o.get("truncated"):
            # oben/unten angeschnitten: Höhe unsicher, nur die Breite nachführen
            self.bw += SIZE_ALPHA * ((x2 - x1) - self.bw)
        else:
            self.bw += SIZE_ALPHA * ((x2 - x1) - self.bw)
            self.bh += SIZE_ALPHA * ((y2 - y1) - self.bh)
        self.edge_only = False

    def box(self, w, cam):
        cx = x_for_offset(wrap(float(self.x[0]) - cam["heading_deg"]), w, cam)
        cy, bw, bh = float(self.x[1]), float(self.bw), float(self.bh)
        return [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]


class ImageTracker:
    def __init__(self):
        self.tracks = []

    def clear(self):
        self.tracks = []

    def update(self, objs, t, w, h, cam):
        """objs: Erkennungen dieses Bildes (aus geometry.locate). Gibt geglättete Objekte zurück:
        jedes mit itid, tentative (noch nicht bestätigt), coast (nur vorhergesagt), raw (Rohbox)."""
        for tr in self.tracks:
            tr.predict(t, h)
        preds = [tr.box(w, cam) for tr in self.tracks]
        # Zuordnung je Klasse über die Überlappung der vorhergesagten Box
        cost = np.ones((len(self.tracks), len(objs)))
        for i, tr in enumerate(self.tracks):
            for j, o in enumerate(objs):
                if o["cls"] == tr.cls:
                    cost[i, j] = 1.0 - iou(preds[i], o["box"])
        pairs, used_t, used_o = [], set(), set()
        cand = sorted((cost[i, j], i, j) for i in range(len(self.tracks)) for j in range(len(objs))
                      if cost[i, j] <= 1.0 - IOU_GATE)
        for _, i, j in cand:  # beste Überlappung zuerst, jede Seite nur einmal
            if i not in used_t and j not in used_o:
                pairs.append((i, j))
                used_t.add(i)
                used_o.add(j)
        for i, j in pairs:
            self.tracks[i].update(objs[j], t, h)
        for j, o in enumerate(objs):
            if j not in used_o:
                self.tracks.append(ImTrack(o, t, h))
        # aufräumen: zu lange ohne Treffer, unbestätigte schon nach einem Aussetzer
        self.tracks = [tr for tr in self.tracks
                       if t - tr.t_seen <= (MAX_COAST_S if tr.confirmed else 0.15)]

        out = []
        for tr in self.tracks:
            age = t - tr.t_seen
            if age > 0 and (not tr.confirmed or age > SHOW_COAST_S):
                continue
            if tr.edge_only and not tr.confirmed:
                det = dict(tr.last)  # nur angeschnitten gesehen: Rohdaten zeigen
            else:
                det = locate({"cls": tr.cls, "score": tr.score, "box": tr.box(w, cam)}, w, h, cam)
                det["edge"] = tr.last.get("edge", False) if age == 0 else False
                if tr.last.get("truncated") and age == 0:
                    det["truncated"] = True
                    det["distance_m"] = None
                    det.pop("x_m", None)
                    det.pop("y_m", None)
            det.update(itid=tr.id, tentative=not tr.confirmed, coast=age > 0, raw=tr.last["box"],
                       raw_bearing_deg=tr.last["bearing_deg"])
            out.append(det)
        return out

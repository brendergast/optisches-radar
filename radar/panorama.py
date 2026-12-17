"""360°-Panoramastreifen aus den vier GMSL-Kameras (e-con NileCAM25).

Die Kameras werden über ihre feste I2C-Adresse zugeordnet, nicht über /dev/videoN: die
Nummern vergibt der Treiber beim Start der Reihe nach, fehlt eine Kamera, rutschen die
übrigen nach. Eine fehlende Kamera erscheint als schwarze Kachel, der Streifen bleibt gleich.

Jede Kamera hat eine eigene Pipeline (UYVY -> Bildratenfilter -> nvvidconv verkleinert in
Hardware -> kleines BGRx-Bild); zusammengesetzt und als JPEG kodiert wird hier.
Die Kameras werden nacheinander gestartet: gleichzeitig eingerichtet lehnt die Kamera-MCU
die MIPI-Konfiguration manchmal ab (Kernel: "MCU Get CMD Error ... RET = 0x03"), die Kamera
liefert dann nur eine grüne Fläche. Eine solche Kamera wird allein neu gestartet.
Die Kameras laufen fest mit 60 Bildern/s (keine Bildratensteuerung im Treiber).

Mit Kalibrierung (calib/gmsl_panorama.json, scripts/gmsl_calib.py) werden die Bilder entzerrt
und zu einem Zylinderpanorama (360° Azimut x Elevationsbereich) zusammengesetzt; an den Nähten
wird weich überblendet. Ohne Kalibrierung: vier Kacheln nebeneinander.
"""
import glob
import json
import logging
import math
import os
import threading
import time

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from .config import ROOT

Gst.init(None)

DEFAULTS = {
    "enabled": True,
    # Reihenfolge von links nach rechts: [I2C-Adresse, Beschriftung]. K1–K4 = video0–3 beim ersten Start.
    "cameras": [["30-0043", "K1"], ["32-0044", "K4"], ["32-0043", "K3"], ["31-0044", "K2"]],
    "width": 1920, "height": 1080,  # Kameramodus (1920x1200 scheitert bei einer Kamera an der MCU-Konfiguration)
    "tile_w": 640, "tile_h": 360,
    "fps": 10,
    "jpeg_quality": 80,
    "stagger_s": 1.5,  # Pause zwischen zwei Kamerastarts
    "calib": "calib/gmsl_panorama.json",  # leer: ohne Entzerrung
    "out_w": 2560,               # Breite des entzerrten Streifens (360°)
    "el_range": [-25.0, 25.0],   # Elevationsbereich (Grad)
    "input_scale": 0.5,          # Kamerabild verkleinert auf 960x540 vor dem Entzerren
    "seam_deg": 0.7,             # Weichheit der Naht (Übergang etwa 4x so breit)
}
log = logging.getLogger(__name__)
_start_lock = threading.Lock()  # immer nur eine Kamera auf einmal einrichten


def find_devices():
    """{I2C-Adresse: /dev/videoN} der vorhandenen GMSL-Kameras."""
    out = {}
    for v in glob.glob("/sys/class/video4linux/video*"):
        try:
            name = open(os.path.join(v, "name")).read().strip()
        except OSError:
            continue
        if "ecam_gmsl" in name:
            out[name.split()[-1]] = "/dev/" + os.path.basename(v)
    return out


def is_green(tile):
    """Gleichmäßig grüne Fläche = Kamera liefert Nullen (falsch eingerichtet)."""
    t = tile[::8, ::8, :3].reshape(-1, 3).astype(np.float32)
    b, g, r = t.mean(0)
    return t.std(0).max() < 6 and g > r + 40 and g > b + 40


def _rot(yaw, pitch, roll):
    """Kamera -> Welt. Welt: x rechts, y unten, z vorn (yaw 0); yaw rechtsdrehend, pitch + = nach unten."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(-pitch)), math.sin(math.radians(-pitch))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return ry @ rx @ rz


class Stitcher:
    """Entzerrt und verbindet die Kamerabilder zu einem Zylinderpanorama.

    Für jede Kamera werden einmal Abbildungstabellen (Panoramapixel -> Kamerapixel) und
    Überblendgewichte berechnet; je Bild bleibt nur remap + gewichtetes Mischen.
    """

    def __init__(self, cal, cfg):
        s = cfg["input_scale"]
        self.in_w, self.in_h = int(round(cal["width"] * s)), int(round(cal["height"] * s))
        e0, e1 = cfg["el_range"]
        OW = cfg["out_w"]
        OH = int(round(OW * (e1 - e0) / 360.0))
        self.size = (OW, OH)
        cams = cal["cameras"]
        # Bildanfang: Mitte zwischen der letzten und der ersten Kamera (Naht am Rand)
        y_last, y_first = cams[-1]["yaw"], cams[0]["yaw"]
        self.y0 = (y_last + ((y_first - y_last) % 360) / 2) % 360
        ys = self.y0 + (np.arange(OW) + 0.5) / OW * 360.0
        es = e1 - (np.arange(OH) + 0.5) / OH * (e1 - e0)
        Y, E = np.meshgrid(np.radians(ys), np.radians(es))
        dw = np.stack([np.cos(E) * np.sin(Y), -np.sin(E), np.cos(E) * np.cos(Y)], -1)
        f, k1, cx, cy = cal["f"], cal["k1"], cal["cx"], cal["cy"]
        W, H, tau = cal["width"], cal["height"], math.radians(cfg["seam_deg"])
        self.parts = {}  # Adresse -> [(x0, x1, map1, map2, Maske, Mischgewicht)]
        weights, self.centers = {}, {}
        for c in cams:
            dc = dw @ _rot(c["yaw"], c["pitch"], c["roll"])  # Welt -> Kamera
            a = np.arccos(np.clip(dc[..., 2], -1, 1))
            rr = np.hypot(dc[..., 0], dc[..., 1])
            r = f * (a + k1 * a ** 3)
            u = cx + r * dc[..., 0] / np.maximum(rr, 1e-9)
            v = cy + r * dc[..., 1] / np.maximum(rr, 1e-9)
            ok = (a < math.radians(80)) & (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2)
            # Jedes Pixel gehört der Kamera, deren Bildmitte es am nächsten liegt (kleinster Winkel a);
            # an der Grenze weicher Übergang. Am Bildrand zusätzlich ausblenden.
            edge = np.clip(np.minimum.reduce([u, W - 1 - u, v, H - 1 - v]) / 15.0, 0, 1)
            w = np.where(ok, np.exp(-(a - a.min()) / tau) * edge, 0.0)  # a.min(): nur gegen Unterlauf
            weights[c["addr"]] = (w, a, u * s, v * s)
            self.centers[c["addr"]] = ((c["yaw"] - self.y0) % 360) / 360.0
        # gemeinsamer Bezug, damit exp() nicht unterläuft: kleinster Winkel über alle Kameras
        amin = np.minimum.reduce([a for _, a, _, _ in weights.values()])
        ws = {k: np.where(w > 0, np.exp(-(a - amin) / tau) * (w > 0), 0.0) for k, (w, a, _, _) in weights.items()}
        for k, (w, a, _, _) in weights.items():  # Randausblendung wieder anwenden
            edge_part = np.where(w > 0, w / np.maximum(np.exp(-(a - a.min()) / tau), 1e-300), 0.0)
            ws[k] = ws[k] * np.clip(edge_part, 0, 1)
        total = sum(ws.values())
        wn = {k: np.where(total > 0, w / np.maximum(total, 1e-30), 0.0) for k, w in ws.items()}
        for k in wn:  # fast 0 / fast 1 runden: dort wird nur kopiert
            wn[k][wn[k] < 0.01] = 0.0
            wn[k][wn[k] > 0.99] = 1.0
        mixed = np.zeros(OW, bool)
        for w in wn.values():
            mixed |= ((w > 0) & (w < 1)).any(0)
        self.mix_cols = np.where(mixed)[0]
        for addr, (_, _, u, v) in weights.items():
            w = wn[addr]
            cols = np.where(w.max(0) > 0)[0]
            runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1) if len(cols) else []
            parts = []
            for run in runs:
                x0, x1 = int(run[0]), int(run[-1]) + 1
                m1, m2 = cv2.convertMaps(u[:, x0:x1].astype(np.float32), v[:, x0:x1].astype(np.float32),
                                         cv2.CV_16SC2)
                wr = w[:, x0:x1]
                copy = ((wr == 1.0) & ~mixed[None, x0:x1]).astype(np.uint8)  # nur kopieren
                mc = np.where(mixed[x0:x1])[0]  # Spalten mit Mischung, als zusammenhängende Blöcke
                blocks = []
                for b in (np.split(mc, np.where(np.diff(mc) > 1)[0] + 1) if len(mc) else []):
                    b0, b1 = int(b[0]), int(b[-1]) + 1
                    wb = np.ascontiguousarray(wr[:, b0:b1], dtype=np.float32)
                    blocks.append((b0, b1, cv2.merge([wb, wb, wb])))
                parts.append((x0, x1, m1, m2, copy, blocks))
            self.parts[addr] = parts

    def stitch(self, frames):
        """frames: {Adresse: BGR-Bild in_w x in_h oder None} -> Panorama (BGR)."""
        OW, OH = self.size
        out = np.zeros((OH, OW, 3), np.uint8)
        mix = np.zeros((OH, OW, 3), np.float32) if len(self.mix_cols) else None
        for addr, parts in self.parts.items():
            f = frames.get(addr)
            if f is None or f.shape[1] != self.in_w or f.shape[0] != self.in_h:
                continue  # fehlende Kamera: ihr Anteil bleibt schwarz
            for x0, x1, m1, m2, copy, blocks in parts:
                im = cv2.remap(f, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                cv2.copyTo(im, copy, out[:, x0:x1])
                for b0, b1, wb in blocks:  # Naht: gewichtet aufsummieren
                    cv2.accumulateProduct(im[:, b0:b1].astype(np.float32), wb, mix[:, x0 + b0:x0 + b1])
        if mix is not None:
            c = self.mix_cols
            for b in np.split(c, np.where(np.diff(c) > 1)[0] + 1):
                out[:, b[0]:b[-1] + 1] = np.clip(mix[:, b[0]:b[-1] + 1], 0, 255).astype(np.uint8)
        return out


def load_stitcher(cfg):
    path = cfg.get("calib")
    if not path:
        return None
    p = ROOT / path
    if not p.exists():
        log.warning("Panorama: keine Kalibrierung %s, zeige Kacheln", p)
        return None
    return Stitcher(json.loads(p.read_text()), cfg)


class _Cam:
    """Eine Kamera mit eigener Pipeline; hält das neueste verkleinerte Bild (BGR)."""

    def __init__(self, label, device, c, size):
        self.label, self.device, self.c = label, device, c
        self.out_w, self.out_h = size
        self.frame, self.t = None, 0.0
        self.error = None
        self.pipeline = None
        self.green_since = None
        self.restarts = 0       # insgesamt
        self.fails = 0          # hintereinander (für die Wartezeit)
        self.started = 0.0

    def start(self):
        c = self.c
        with _start_lock:
            self.stop()
            self.error = None
            self.green_since = None
            self.pipeline = Gst.parse_launch(
                f"v4l2src device={self.device} io-mode=2 ! "
                f"video/x-raw,format=UYVY,width={c['width']},height={c['height']} ! "
                f"videorate drop-only=true max-rate={c['fps']} ! "
                f"nvvidconv ! video/x-raw,format=BGRx,width={self.out_w},height={self.out_h} ! "
                "appsink name=out drop=true max-buffers=1 sync=false emit-signals=true")
            self.pipeline.get_by_name("out").connect("new-sample", self._on_sample)
            bus = self.pipeline.get_bus()
            bus.add_signal_watch()  # Meldungen laufen über die GLib-Schleife der Hauptkamera
            bus.connect("message", self._on_bus)
            self.pipeline.set_state(Gst.State.PLAYING)
            time.sleep(c["stagger_s"])  # Kamera in Ruhe einrichten lassen, bevor die nächste startet
            self.started = time.time()

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None

    def _on_sample(self, sink):
        s = sink.emit("pull-sample")
        caps = s.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        buf = s.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if ok:
            try:
                stride = info.size // h
                self.frame = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, :w * 4] \
                    .reshape(h, w, 4)[:, :, :3].copy()
                self.t = time.time()
            finally:
                buf.unmap(info)
        return Gst.FlowReturn.OK

    def _on_bus(self, bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            self.error = msg.parse_error()[0].message
        elif msg.type == Gst.MessageType.EOS:
            self.error = "Stream beendet"
        return True

    def check(self, stale_s=5.0):
        """Grund für einen Neustart oder None."""
        now = time.time()
        if self.error:
            return self.error
        last = max(self.t, self.started)
        if now - last > stale_s:
            return f"keine Bilder seit {now - last:.0f} s"
        f = self.frame
        if f is not None and is_green(f):
            self.green_since = self.green_since or now
            if now - self.green_since > 5:
                return "nur grüne Fläche"
        else:
            self.green_since = None
        return None


class Panorama:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.cond = threading.Condition()
        self.jpeg, self.seq, self.t = None, 0, 0.0
        self.error = None
        self.fps = 0.0
        self.devs = {}
        self.cams = {}  # Adresse -> _Cam
        self.restarts = 0
        self.stitcher = None
        try:
            self.stitcher = load_stitcher(self.cfg)
        except Exception as e:  # noqa: BLE001 - kaputte Kalibrierung: Kacheln statt Absturz
            log.warning("Panorama: Kalibrierung unbrauchbar (%s), zeige Kacheln", e)

    def _present(self):
        return {a: d for a, d in find_devices().items() if a in {x[0] for x in self.cfg["cameras"]}}

    @property
    def available(self):
        return bool(self.cfg["enabled"] and self.devs)

    def info(self):
        c = self.cfg
        st = self.stitcher
        n = len(c["cameras"])
        tiles = [{"label": lab, "addr": a, "device": self.devs.get(a),
                  # Lage der Bildmitte im Streifen (0..1); bei Kacheln die Kachelmitte
                  "x": round(st.centers[a], 4) if st and a in st.centers else (i + 0.5) / n}
                 for i, (a, lab) in enumerate(c["cameras"])]
        size = list(st.size) if st else [n * c["tile_w"], c["tile_h"]]
        return {"available": self.available, "fps": round(self.fps, 1), "error": self.error,
                "restarts": self.restarts, "stitched": st is not None, "tiles": tiles, "size": size,
                "yaw0_deg": round(st.y0, 2) if st else None}

    def _cam_size(self):
        st = self.stitcher
        return (st.in_w, st.in_h) if st else (self.cfg["tile_w"], self.cfg["tile_h"])

    def _compose(self):
        """Setzt die neuesten Bilder zusammen (fehlend oder veraltet: schwarz) und kodiert JPEG."""
        c = self.cfg
        now = time.time()
        frames = {}
        for addr, _ in c["cameras"]:
            cam = self.cams.get(addr)
            f = cam.frame if cam else None
            frames[addr] = f if f is not None and now - cam.t < 2.0 else None
        if self.stitcher:
            canvas = self.stitcher.stitch(frames)
        else:
            W, H = c["tile_w"], c["tile_h"]
            canvas = np.zeros((H, W * len(c["cameras"]), 3), np.uint8)
            for i, (addr, _) in enumerate(c["cameras"]):
                f = frames[addr]
                if f is not None and f.shape[:2] == (H, W):
                    canvas[:, i * W:(i + 1) * W] = f
        ok, jpg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, c["jpeg_quality"]])
        if ok:
            with self.cond:
                self.jpeg, self.t = jpg.tobytes(), now
                self.seq += 1
                self.cond.notify_all()

    def _set_cameras(self, devs):
        for a in list(self.cams):
            if a not in devs or self.cams[a].device != devs[a]:
                self.cams.pop(a).stop()
        self.devs = devs
        for addr, lab in self.cfg["cameras"]:  # nacheinander (start() wartet stagger_s)
            if addr in devs and addr not in self.cams:
                cam = _Cam(lab, devs[addr], self.cfg, self._cam_size())
                self.cams[addr] = cam
                cam.start()

    def run_forever(self):
        """Hält die Kameras am Laufen; startet einzelne Kameras neu, wenn sie ausfallen."""
        threading.Thread(target=self._compose_loop, daemon=True).start()
        while True:
            devs = self._present() if self.cfg["enabled"] else {}
            if devs != self.devs:
                self._set_cameras(devs)
            if not devs:
                self.error = "GMSL-Kameras nicht gefunden"
                time.sleep(10)
                continue
            problems = []
            for cam in list(self.cams.values()):
                why = cam.check()
                if not why and cam.fails and time.time() - cam.started > 30:
                    cam.fails = 0  # läuft wieder stabil
                if why:
                    cam.restarts += 1
                    cam.fails += 1
                    self.restarts += 1
                    problems.append(f"{cam.label}: {why}")
                    log.warning("Panorama: Kamera %s: %s, starte neu (%d.)", cam.label, why, cam.restarts)
                    cam.stop()
                    time.sleep(min(10, cam.fails))  # bei Dauerfehlern seltener versuchen
                    cam.start()
            if problems:
                self.error = "; ".join(problems) + " – neu gestartet"
            elif all(c.fails == 0 for c in self.cams.values()):
                self.error = None
            time.sleep(1)

    def _compose_loop(self):
        period = 1.0 / self.cfg["fps"]
        cnt, t0 = 0, time.time()
        while True:
            t = time.time()
            if self.cams:
                self._compose()
                cnt += 1
            if t - t0 >= 2:
                self.fps = cnt / (t - t0)
                cnt, t0 = 0, t
            time.sleep(max(0.0, period - (time.time() - t)))

    def wait_jpeg(self, after_seq, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after_seq, timeout=timeout)
            return self.seq, self.jpeg

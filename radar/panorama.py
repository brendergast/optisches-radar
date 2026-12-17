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
"""
import glob
import logging
import os
import threading
import time

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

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


class _Cam:
    """Eine Kamera mit eigener Pipeline; hält das neueste verkleinerte Bild (BGR)."""

    def __init__(self, label, device, c):
        self.label, self.device, self.c = label, device, c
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
                f"nvvidconv ! video/x-raw,format=BGRx,width={c['tile_w']},height={c['tile_h']} ! "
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

    def _present(self):
        return {a: d for a, d in find_devices().items() if a in {x[0] for x in self.cfg["cameras"]}}

    @property
    def available(self):
        return bool(self.cfg["enabled"] and self.devs)

    def info(self):
        c = self.cfg
        return {"available": self.available, "fps": round(self.fps, 1), "error": self.error,
                "restarts": self.restarts,
                "tiles": [{"label": lab, "addr": a, "device": self.devs.get(a)} for a, lab in c["cameras"]],
                "size": [len(c["cameras"]) * c["tile_w"], c["tile_h"]]}

    def _compose(self):
        """Setzt die neuesten Bilder zusammen (fehlend oder veraltet: schwarz) und kodiert JPEG."""
        c = self.cfg
        W, H = c["tile_w"], c["tile_h"]
        canvas = np.zeros((H, W * len(c["cameras"]), 3), np.uint8)
        now = time.time()
        for i, (addr, _) in enumerate(c["cameras"]):
            cam = self.cams.get(addr)
            f = cam.frame if cam else None
            if f is not None and now - cam.t < 2.0 and f.shape[:2] == (H, W):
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
                cam = _Cam(lab, devs[addr], self.cfg)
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

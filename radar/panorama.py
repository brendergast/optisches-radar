"""360°-Panoramastreifen aus den vier GMSL-Kameras (e-con NileCAM25).

Die Kameras werden über ihre feste I2C-Adresse zugeordnet, nicht über /dev/videoN: die
Nummern vergibt der Treiber beim Start der Reihe nach, fehlt eine Kamera, rutschen die
übrigen nach. Eine fehlende Kamera erscheint als schwarze Kachel, der Streifen bleibt gleich.

Alles in Hardware: jede Kamera liefert UYVY, nach dem Bildratenfilter (nur Verwerfen,
kostet fast nichts) skaliert nvvidconv in den GPU-Speicher, nvcompositor setzt die vier
Kacheln nebeneinander, nvjpegenc kodiert. Die CPU sieht nur das fertige JPEG.
Die Kameras laufen fest mit 60 Bildern/s (keine Bildratensteuerung im Treiber).
"""
import glob
import os
import threading
import time

import gi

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
}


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


def build_pipeline(c, devs):
    n = len(c["cameras"])
    W, H = c["tile_w"], c["tile_h"]
    pads = " ".join(f"sink_{i}::xpos={i * W} sink_{i}::ypos=0 sink_{i}::width={W} sink_{i}::height={H}"
                    for i in range(n))
    pipe = (f"nvcompositor name=comp {pads} ! nvvidconv ! "
            f"video/x-raw(memory:NVMM),format=I420,width={n * W},height={H} ! "
            f"nvjpegenc quality={c['jpeg_quality']} ! "
            "appsink name=out drop=true max-buffers=1 sync=false emit-signals=true ")
    for addr, _ in c["cameras"]:
        if addr in devs:
            pipe += (f"v4l2src device={devs[addr]} io-mode=2 ! "
                     f"video/x-raw,format=UYVY,width={c['width']},height={c['height']} ! "
                     f"videorate drop-only=true max-rate={c['fps']} ! ")
        else:  # Kamera fehlt: schwarze Kachel
            pipe += (f"videotestsrc is-live=true pattern=black ! "
                     f"video/x-raw,width={W},height={H},framerate={c['fps']}/1 ! ")
        pipe += f"nvvidconv ! video/x-raw(memory:NVMM),format=RGBA,width={W},height={H} ! comp. "
    return pipe


class Panorama:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.cond = threading.Condition()
        self.jpeg, self.seq, self.t = None, 0, 0.0
        self.error = None
        self.fps = 0.0
        self._cnt = [0, time.time()]
        self.pipeline = None
        self.devs = {}

    def _present(self):
        return {a: d for a, d in find_devices().items() if a in {x[0] for x in self.cfg["cameras"]}}

    @property
    def available(self):
        return bool(self.cfg["enabled"] and self.devs)

    def info(self):
        c = self.cfg
        return {"available": self.available, "fps": round(self.fps, 1), "error": self.error,
                "tiles": [{"label": lab, "addr": a, "device": self.devs.get(a)} for a, lab in c["cameras"]],
                "size": [len(c["cameras"]) * c["tile_w"], c["tile_h"]]}

    def _on_sample(self, sink):
        s = sink.emit("pull-sample")
        buf = s.get_buffer()
        data = buf.extract_dup(0, buf.get_size())
        with self.cond:
            self.jpeg, self.t = data, time.time()
            self.seq += 1
            self.cond.notify_all()
        c = self._cnt
        c[0] += 1
        if time.time() - c[1] >= 2:
            self.fps = c[0] / (time.time() - c[1])
            c[0], c[1] = 0, time.time()
        return Gst.FlowReturn.OK

    def _on_bus(self, bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            self.error = msg.parse_error()[0].message
        elif msg.type == Gst.MessageType.EOS:
            self.error = "Panorama-Stream beendet"
        return True

    def start(self):
        self.stop()
        self.error = None
        self.pipeline = Gst.parse_launch(build_pipeline(self.cfg, self.devs))
        self.pipeline.get_by_name("out").connect("new-sample", self._on_sample)
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()  # Meldungen laufen über die GLib-Schleife der Hauptkamera
        bus.connect("message", self._on_bus)
        self.pipeline.set_state(Gst.State.PLAYING)

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None

    def run_forever(self, stale_s=5.0):
        """Startet die Pipeline und startet sie neu, wenn Fehler auftreten oder keine Bilder kommen
        (z. B. Kamera kurz ohne Strom). Ohne Kameras wird nur gelegentlich nachgesehen."""
        while True:
            self.devs = self._present() if self.cfg["enabled"] else {}
            if not self.devs:
                self.stop()
                self.error = "GMSL-Kameras nicht gefunden"
                time.sleep(10)
                continue
            self.start()
            started = time.time()
            while True:
                time.sleep(1)
                if self._present() != self.devs:  # Kamera hinzugekommen oder weggefallen
                    break
                last = max(self.t, started)
                if self.error or time.time() - last > stale_s:
                    if not self.error:
                        self.error = f"keine Panoramabilder seit {time.time() - last:.0f} s"
                    time.sleep(2)
                    break

    def wait_jpeg(self, after_seq, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after_seq, timeout=timeout)
            return self.seq, self.jpeg

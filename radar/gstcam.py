"""Kamera mit geringer Latenz über GStreamer (PyGObject).

Ein Decoder, zwei Zweige:
  - Vorschau: Hardware-Skalierung (VIC) + Hardware-JPEG (nvjpegenc) -> fertige JPEG-Bytes
  - Erkennung: volle Auflösung als BGRx (ohne CPU-Farbumwandlung)
Vor jedem Zweig eine "leaky" Queue: Ist ein Abnehmer zu langsam, werden alte Bilder
verworfen statt gestaut. So kann sich keine wachsende Verzögerung aufbauen.
"""
import threading
import time

import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

from .camera import mask_credentials  # noqa: E402

Gst.init(None)

LEAKY = "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0"


def build_pipeline(cam_cfg, test=False, preview_w=1280, preview_h=720, jpeg_quality=80):
    if test:
        src = ("videotestsrc is-live=true pattern=ball ! video/x-raw,width=1920,height=1080,framerate=25/1 ! "
               "nvvidconv ! video/x-raw(memory:NVMM),format=NV12")
    else:
        url = cam_cfg["url"]
        depay = "rtph265depay ! h265parse" if cam_cfg.get("codec") == "h265" else "rtph264depay ! h264parse"
        src = (f"rtspsrc location={url} latency={cam_cfg.get('latency_ms', 0)} protocols=tcp "
               f"drop-on-latency=true name=src "
               f"src. ! application/x-rtp,media=video ! {depay} ! nvv4l2decoder enable-max-performance=true")
    size = ""
    if cam_cfg.get("width") and cam_cfg.get("height"):
        size = f",width={cam_cfg['width']},height={cam_cfg['height']}"
    pipe = (
        f"{src} ! tee name=t "
        f"t. ! {LEAKY} ! nvvidconv ! video/x-raw(memory:NVMM),format=I420,width={preview_w},height={preview_h} ! "
        f"nvjpegenc quality={jpeg_quality} ! appsink name=preview drop=true max-buffers=1 sync=false emit-signals=true "
        f"t. ! {LEAKY} ! nvvidconv ! video/x-raw,format=BGRx{size} ! "
        "appsink name=detect drop=true max-buffers=1 sync=false emit-signals=true"
    )
    if not test:
        pipe += " src. ! application/x-rtp,media=audio ! fakesink sync=false"
    return pipe


class GstCamera:
    """Startet die Pipeline, hält jeweils das neueste Vorschau-JPEG und Vollbild bereit."""

    def __init__(self, cam_cfg, test=False, **kw):
        self.cam_cfg, self.test, self.kw = cam_cfg, test, kw
        self.cond = threading.Condition()
        self.jpeg, self.jpeg_seq, self.jpeg_t = None, 0, 0.0
        self._sample, self.frame_seq, self.frame_t = None, 0, 0.0
        self.error = None
        self.fps = {"preview": 0.0, "detect": 0.0}
        self._cnt = {"preview": [0, time.time()], "detect": [0, time.time()]}
        self.pipeline = None
        self._loop = GLib.MainLoop()
        threading.Thread(target=self._loop.run, daemon=True).start()

    # --- Callbacks (laufen im GStreamer-Streaming-Thread, daher kurz halten) ---
    def _count(self, name):
        c = self._cnt[name]
        c[0] += 1
        dt = time.time() - c[1]
        if dt >= 2:
            self.fps[name] = c[0] / dt
            c[0], c[1] = 0, time.time()

    def _on_preview(self, sink):
        s = sink.emit("pull-sample")
        buf = s.get_buffer()
        data = buf.extract_dup(0, buf.get_size())
        with self.cond:
            self.jpeg, self.jpeg_t = data, time.time()
            self.jpeg_seq += 1
            self.cond.notify_all()
        self._count("preview")
        return Gst.FlowReturn.OK

    def _on_detect(self, sink):
        # Nur das Sample merken (keine 4K-Kopie hier); kopiert wird erst, wenn die Erkennung es abholt.
        s = sink.emit("pull-sample")
        with self.cond:
            self._sample, self.frame_t = s, time.time()
            self.frame_seq += 1
            self.cond.notify_all()
        self._count("detect")
        return Gst.FlowReturn.OK

    @staticmethod
    def _sample_to_array(s):
        caps = s.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        buf = s.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            stride = info.size // h
            return np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, : w * 4].reshape(h, w, 4).copy()
        finally:
            buf.unmap(info)

    def _on_bus(self, bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            err, _ = msg.parse_error()
            self.error = mask_credentials(f"{err.message}")
        elif msg.type == Gst.MessageType.EOS:
            self.error = "Stream beendet (EOS)"
        return True

    # --- Steuerung ---
    def start(self):
        self.stop()
        self.error = None
        self.pipeline = Gst.parse_launch(build_pipeline(self.cam_cfg, self.test, **self.kw))
        self.pipeline.get_by_name("preview").connect("new-sample", self._on_preview)
        self.pipeline.get_by_name("detect").connect("new-sample", self._on_detect)
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus)
        self.pipeline.set_state(Gst.State.PLAYING)

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None

    def run_forever(self, stale_s=5.0):
        """Überwacht die Pipeline und startet sie neu, wenn Fehler oder keine Bilder kommen."""
        self.start()
        started = time.time()
        while True:
            time.sleep(1)
            last = max(self.jpeg_t, started)
            if self.error or time.time() - last > stale_s:
                if not self.error:
                    self.error = f"keine Bilder seit {time.time() - last:.0f} s"
                time.sleep(2)
                self.start()
                started = time.time()

    def wait_jpeg(self, after_seq, timeout=2.0):
        """Wartet auf ein Vorschaubild, das neuer als after_seq ist."""
        with self.cond:
            self.cond.wait_for(lambda: self.jpeg_seq > after_seq, timeout=timeout)
            return self.jpeg_seq, self.jpeg

    def wait_frame(self, after_seq, timeout=1.0):
        """Wartet auf ein Vollbild (BGRx, HxWx4), das neuer als after_seq ist."""
        with self.cond:
            self.cond.wait_for(lambda: self.frame_seq > after_seq, timeout=timeout)
            seq, s = self.frame_seq, self._sample
        return seq, (self._sample_to_array(s) if s is not None else None)

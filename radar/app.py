"""Weboberfläche: Kamerabild, Radarkegel, Objekttabelle, PTZ-Steuerung.

Start: scripts/run_web.sh  ->  http://<jetson>:8080
"""
import argparse
import threading
import time

from flask import Flask, Response, jsonify, request, send_from_directory

from .config import ROOT, load_config
from .geometry import TYPICAL_HEIGHT_M, locate
from .gstcam import GstCamera
from .heading import HeadingState
from .onvif import Onvif, creds_from_rtsp

PTZ_NS = "http://www.onvif.org/ver20/ptz/wsdl"


class Radar:
    def __init__(self, cfg, engine=None, test=False):
        self.cam_cfg = cfg["camera"]
        self.test = test
        self.heading = HeadingState()
        self.lock = threading.Lock()
        self.cam = GstCamera(self.cam_cfg, test=test)
        self.result = {"objects": [], "t": 0.0, "infer_ms": None, "img": [0, 0], "seq": 0}
        self.det_fps = 0.0
        self.error = None
        self.detector = None
        if engine:
            from .detector import Detector
            self.detector = Detector(engine, classes=set(TYPICAL_HEIGHT_M))
        self.onvif = self.ptz_url = None
        if not test:
            host, user, pw = creds_from_rtsp(self.cam_cfg["url"])
            self.onvif = Onvif(host, user, pw, port=self.cam_cfg.get("onvif_port", 8000))
            try:
                self.ptz_url = self.onvif.services().get(PTZ_NS)
            except Exception as e:  # noqa: BLE001
                self.error = f"ONVIF: {e}"

    # --- Threads ---
    def detect_loop(self):
        seq, n, t0 = 0, 0, time.time()
        while True:
            if self.detector is None:
                time.sleep(1)
                continue
            seq, frame = self.cam.wait_frame(seq, timeout=1.0)
            if frame is None:
                continue
            ts = time.time()
            dets = self.detector.detect(frame)
            ms = (time.time() - ts) * 1000
            st = self.heading.current()
            h, w = frame.shape[:2]
            objs = [locate(d, w, h, st) for d in dets]
            objs.sort(key=lambda o: o["distance_m"] if o["distance_m"] is not None else 1e9)
            for i, o in enumerate(objs, 1):
                o["id"] = i
            with self.lock:
                self.result = {"objects": objs, "t": time.time(), "infer_ms": ms, "img": [w, h], "seq": seq}
            n += 1
            if time.time() - t0 >= 2:
                self.det_fps = n / (time.time() - t0)
                n, t0 = 0, time.time()

    def start(self):
        threading.Thread(target=self.cam.run_forever, daemon=True).start()
        threading.Thread(target=self.detect_loop, daemon=True).start()

    def state(self):
        with self.lock:
            res = dict(self.result)
        age = time.time() - self.cam.jpeg_t if self.cam.jpeg_t else None
        objs = [{k: o.get(k) for k in ("id", "name", "cls", "score", "distance_m", "bearing_deg",
                                       "offset_deg", "x_m", "y_m", "truncated", "box")} for o in res["objects"]]
        stats = {"cam_fps": self.cam.fps["preview"], "det_fps": self.det_fps}
        return {"settings": self.heading.current(), "objects": objs, "infer_ms": res["infer_ms"],
                "img": res["img"], "frame_age_s": age, "stats": stats,
                "error": self.error or self.cam.error,
                "detector": self.detector is not None, "ptz": self.ptz_url is not None}

    # --- PTZ ---
    def ptz_move(self, pan, tilt, zoom):
        if not self.ptz_url:
            raise RuntimeError("PTZ nicht verfügbar")
        self.onvif.continuous_move(self.ptz_url, "000", pan=pan, tilt=tilt, zoom=zoom)
        self.heading.start_move(pan=pan, zoom=zoom)

    def zoom_reset(self):
        """Ganz herauszoomen (über den Anschlag hinaus) und Zoomzähler auf 0 setzen."""
        if not self.ptz_url:
            raise RuntimeError("PTZ nicht verfügbar")
        total = self.heading.current()["zoom_s_full"] + 1.5
        self.heading.start_move()  # laufende Zählung abschließen
        while total > 0:  # Kamera stoppt nach 5 s von selbst, daher in Etappen
            step = min(total, 4.5)
            self.onvif.continuous_move(self.ptz_url, "000", zoom=-1.0)
            time.sleep(step)
            total -= step
        self.onvif.stop(self.ptz_url, "000")
        self.heading.stop_move()
        self.heading.update(zoom_t=0.0)

    def ptz_stop(self):
        if self.ptz_url:
            self.onvif.stop(self.ptz_url, "000")
        self.heading.stop_move()


def create_app(radar):
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="/static")

    @app.route("/")
    def index():
        return send_from_directory(ROOT / "web", "index.html")

    @app.route("/frame.jpg")
    def frame():
        """Liefert das nächste Vorschaubild, das neuer als ?after=<seq> ist (wartet bis 2 s)."""
        after = request.args.get("after", default=0, type=int)
        seq, jpg = radar.cam.wait_jpeg(after, timeout=2.0)
        if not jpg:
            return Response(status=503)
        return Response(jpg, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Seq": str(seq)})

    @app.route("/api/state")
    def state():
        return jsonify(radar.state())

    @app.route("/api/ptz", methods=["POST"])
    def ptz():
        d = request.get_json(force=True)
        try:
            if d.get("action") == "stop":
                radar.ptz_stop()
            else:
                clamp = lambda v: max(-1.0, min(1.0, float(v or 0)))  # noqa: E731
                radar.ptz_move(clamp(d.get("pan")), clamp(d.get("tilt")), clamp(d.get("zoom")))
        except Exception as e:  # noqa: BLE001
            return jsonify(ok=False, error=str(e)), 500
        return jsonify(ok=True)

    @app.route("/api/zoom_reset", methods=["POST"])
    def zoom_reset():
        threading.Thread(target=radar.zoom_reset, daemon=True).start()
        return jsonify(ok=True)

    @app.route("/api/settings", methods=["POST"])
    def settings():
        radar.heading.update(**request.get_json(force=True))
        return jsonify(radar.heading.current())

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine", default=None, help="TensorRT-Engine (Standard: models/yolox_s_fp16.engine)")
    ap.add_argument("--no-detect", action="store_true")
    ap.add_argument("--test", action="store_true", help="Testbild statt Kamera")
    args = ap.parse_args()

    engine = None
    if not args.no_detect:
        from .detector import default_engine
        engine = args.engine or str(default_engine())
    radar = Radar(load_config(), engine=engine, test=args.test)
    radar.start()
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # keine Zeile pro Bildabruf
    create_app(radar).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()

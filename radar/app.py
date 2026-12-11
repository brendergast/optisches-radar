"""Weboberfläche: Kamerabild, Radarkegel, Objekttabelle, PTZ-Steuerung.

Start: scripts/run_web.sh  ->  http://<jetson>:8080
"""
import argparse
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

from .camera import open_camera
from .config import ROOT, load_config
from .geometry import TYPICAL_HEIGHT_M, locate
from .heading import HeadingState
from .onvif import Onvif, creds_from_rtsp

PREVIEW_W = 1280  # nur für die Anzeige im Browser; Erkennung nutzt das volle Bild
PTZ_NS = "http://www.onvif.org/ver20/ptz/wsdl"


class Radar:
    def __init__(self, cfg, engine=None, test=False):
        self.cam_cfg = cfg["camera"]
        self.test = test
        self.heading = HeadingState()
        self.lock = threading.Lock()
        self.frame, self.frame_t, self.frame_n = None, 0.0, 0
        self.result = {"objects": [], "t": 0.0, "infer_ms": None, "img": [0, 0]}
        self.stats = {"cam_fps": 0.0, "det_fps": 0.0}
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
    def camera_loop(self):
        while True:
            try:
                cap = open_camera(self.cam_cfg, test=self.test)
                n, t0 = 0, time.time()
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        if self.test:
                            cap.release()
                            cap = open_camera(self.cam_cfg, test=True)
                            continue
                        raise RuntimeError("Stream unterbrochen")
                    with self.lock:
                        self.frame, self.frame_t = frame, time.time()
                        self.frame_n += 1
                    n += 1
                    if time.time() - t0 >= 2:
                        self.stats["cam_fps"] = n / (time.time() - t0)
                        n, t0 = 0, time.time()
                    if self.test:
                        time.sleep(0.04)
            except Exception as e:  # noqa: BLE001
                self.error = f"Kamera: {e}"
                time.sleep(3)

    def detect_loop(self):
        last_n, n, t0 = -1, 0, time.time()
        while True:
            with self.lock:
                frame, fn = self.frame, self.frame_n
            if frame is None or fn == last_n or self.detector is None:
                time.sleep(0.01)
                continue
            last_n = fn
            ts = time.time()
            dets = self.detector.detect(frame)
            ms = (time.time() - ts) * 1000
            st = self.heading.current()
            h, w = frame.shape[:2]
            objs = [locate(d, w, h, st["hfov_deg"], st["heading_deg"]) for d in dets]
            objs.sort(key=lambda o: o["distance_m"] if o["distance_m"] is not None else 1e9)
            for i, o in enumerate(objs, 1):
                o["id"] = i
            with self.lock:
                self.result = {"objects": objs, "t": time.time(), "infer_ms": ms, "img": [w, h]}
            n += 1
            if time.time() - t0 >= 2:
                self.stats["det_fps"] = n / (time.time() - t0)
                n, t0 = 0, time.time()

    def start(self):
        threading.Thread(target=self.camera_loop, daemon=True).start()
        threading.Thread(target=self.detect_loop, daemon=True).start()

    # --- Anzeige ---
    def preview_jpeg(self):
        with self.lock:
            frame, res = self.frame, self.result
        if frame is None:
            return None
        h, w = frame.shape[:2]
        s = PREVIEW_W / w
        img = cv2.resize(frame, (PREVIEW_W, int(h * s)), interpolation=cv2.INTER_AREA)
        for o in res["objects"]:
            x1, y1, x2, y2 = [int(v * s) for v in o["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
            d = f'{o["distance_m"]:.1f} m' if o["distance_m"] is not None else "?"
            label = f'{o["id"]} {o["name"]} {d}'
            cv2.putText(img, label, (x1 + 3, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(img, label, (x1 + 3, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    def state(self):
        with self.lock:
            res = dict(self.result)
            age = time.time() - self.frame_t if self.frame_t else None
        objs = [{k: o.get(k) for k in ("id", "name", "cls", "score", "distance_m", "bearing_deg",
                                       "offset_deg", "x_m", "y_m", "truncated")} for o in res["objects"]]
        return {"settings": self.heading.current(), "objects": objs, "infer_ms": res["infer_ms"],
                "img": res["img"], "frame_age_s": age, "stats": self.stats, "error": self.error,
                "detector": self.detector is not None, "ptz": self.ptz_url is not None}

    # --- PTZ ---
    def ptz_move(self, pan, tilt, zoom):
        if not self.ptz_url:
            raise RuntimeError("PTZ nicht verfügbar")
        self.onvif.continuous_move(self.ptz_url, "000", pan=pan, tilt=tilt, zoom=zoom)
        self.heading.start_move(pan)

    def ptz_stop(self):
        if self.ptz_url:
            self.onvif.stop(self.ptz_url, "000")
        self.heading.stop_move()


def create_app(radar):
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="/static")

    @app.route("/")
    def index():
        return send_from_directory(ROOT / "web", "index.html")

    @app.route("/stream.mjpg")
    def stream():
        def gen():
            while True:
                jpg = radar.preview_jpeg()
                if jpg:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.15)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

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
    create_app(radar).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()

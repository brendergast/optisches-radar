"""Weboberfläche: Kamerabild, Radarkegel, Objekttabelle, PTZ-Steuerung.

Start: scripts/run_web.sh  ->  http://<jetson>:8080
"""
import argparse
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

from .config import ROOT, load_config
from .geometry import CLASS_INFO, TYPICAL_HEIGHT_M, locate
from .gstcam import GstCamera
from .follow import Follow
from .goto import Goto
from .panorama import Panorama
from .pano_align import Aligner
from .pano_detect import PanoDetector
from .imu import Imu
from .heading import HeadingState
from .imtrack import ImageTracker
from .onvif import Onvif, creds_from_rtsp
from .reolink import Reolink
from .scanner import Scanner
from .tracker import Tracker
from .vo import VisualHeading

PTZ_NS = "http://www.onvif.org/ver20/ptz/wsdl"


class Radar:
    def __init__(self, cfg, engine=None, test=False):
        self.cam_cfg = cfg["camera"]
        self.test = test
        self.heading = HeadingState()
        self.lock = threading.Lock()
        self.cam = GstCamera(self.cam_cfg, test=test)
        self.panorama = Panorama(cfg.get("panorama"))  # 360°-Streifen aus den GMSL-Kameras
        self.imu = Imu(cfg.get("imu"))  # Lage und Neigung (SBG Ellipse-D)
        self.result = {"objects": [], "t": 0.0, "infer_ms": None, "img": [0, 0], "seq": 0}
        self.det_fps = 0.0
        self.error = None
        self.detector = None
        if engine:
            from .detector import Detector
            self.detector = Detector(engine)
        self.tracker = Tracker()
        self.imtracker = ImageTracker()
        self.thumbs = {}  # tid -> (jpeg, version, oben/unten angeschnitten, Schärfe)
        self.vo = None if test else VisualHeading(self.cam, self.heading)
        self.scanner = Scanner(self)
        self.goto = Goto(self)
        self.follow = Follow(self)
        self.aligner = None if test else Aligner(self)  # Panorama <-> Reolink-Peilung
        self.det_lock = threading.Lock()  # ein Detektor für Reolink und Panorama
        self.pano_det = PanoDetector(self) if engine and not test else None
        self.onvif = self.ptz_url = self.reolink = None
        self.lens = None  # letzte Zoom-/Fokusstellung der Kamera
        if not test:
            host, user, pw = creds_from_rtsp(self.cam_cfg["url"])
            self.onvif = Onvif(host, user, pw, port=self.cam_cfg.get("onvif_port", 8000))
            self.reolink = Reolink(host, user, pw)  # Fokus (ONVIF bietet keinen)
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
            st = self.heading.current()
            ts = time.time()
            dets = self.detect_locked(frame, st["classes"])
            ms = (time.time() - ts) * 1000
            h, w = frame.shape[:2]
            raw = [locate(d, w, h, st) for d in dets]
            # Bildtracker: glättet die Erkennungen von Bild zu Bild, filtert Einzelbild-Fehlerkennungen
            objs = self.imtracker.update(raw, ts, w, h, st)
            objs.sort(key=lambda o: o["distance_m"] if o["distance_m"] is not None else 1e9)
            # Objektverfolgung (Radar) nur mit bestätigten, in diesem Bild gesehenen Objekten
            usable = [None if (o["tentative"] or o["coast"]) else self._for_tracking(o, w) for o in objs]
            with self.lock:
                self.tracker.update([u for u in usable if u is not None], st, classes=st["classes"])
            for u in usable:
                if u is not None and u.get("tid"):
                    self._thumb(frame, u, w, h)
            for o, u in zip(objs, usable):
                o["tid"] = u.get("tid") if u is not None else None
                o["id"] = o["tid"]
                o["ignored"] = u is None and not (o["tentative"] or o["coast"])
            with self.lock:
                self.result = {"objects": objs, "t": time.time(), "infer_ms": ms, "img": [w, h], "seq": seq,
                               "raw": [{k: r[k] for k in ("cls", "score", "box", "bearing_deg", "edge", "truncated")}
                                       for r in raw], "t_frame": ts, "cam": {k: st[k] for k in
                                       ("heading_deg", "focal_rel", "distortion_k")}}
            n += 1
            if time.time() - t0 >= 2:
                self.det_fps = n / (time.time() - t0)
                n, t0 = 0, time.time()

    def detect_locked(self, img, classes):
        with self.det_lock:
            return self.detector.detect(img, classes=classes)

    THUMB_H = 360        # Höhe der Vorschaubilder in Pixeln (in der Tabelle klein, beim Überfahren groß)
    THUMB_EVERY_S = 1.0     # Vorschaubild höchstens so oft erneuern
    THUMB_MAX_AGE_S = 15.0  # spätestens dann auch ein unschärferes nehmen (aktueller Anblick)

    def _thumb(self, frame, o, w, h):
        """Vorschaubild eines verfolgten Objekts aus dem Vollbild ausschneiden.

        Ein neues ersetzt das alte nur, wenn es ähnlich scharf ist (beim Scan verwischt das Bild)
        und nicht schlechter angeschnitten; spätestens nach THUMB_MAX_AGE_S wird erneuert."""
        tid, cut = o["tid"], bool(o.get("truncated"))
        old = self.thumbs.get(tid)
        now = time.time()
        if old and now - old[1] < self.THUMB_EVERY_S:
            return
        x1, y1, x2, y2 = o["box"]
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        crop = frame[y1:y2, x1:x2, :3]
        th = min(self.THUMB_H, y2 - y1)  # nicht hochskalieren
        s = th / (y2 - y1)
        tw = max(1, min(2 * th, int((x2 - x1) * s)))
        small = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        # Schärfe immer in derselben Größe messen, sonst sind verschieden große Ausschnitte nicht vergleichbar
        probe = cv2.resize(small, (max(1, tw * 120 // th), 120), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        if old and now - old[1] < self.THUMB_MAX_AGE_S:
            if sharp < 0.7 * old[3] or (cut and not old[2]):
                return
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.thumbs[tid] = (jpg.tobytes(), now, cut, sharp)

    EDGE_ZONE = 0.8  # im Scan nur Erkennungen aus den inneren 80 % der Bildbreite verwenden

    def _for_tracking(self, o, w):
        """Erkennung für die Objektverfolgung aufbereiten oder verwerfen (None).

        - links/rechts angeschnitten: Boxmitte und -größe falsch -> nicht verwenden
          (beim Scan kommt das Objekt ohnehin gleich vollständig ins Bild)
        - im Scan zusätzlich nur aus der Bildmitte: am Rand ist die Peilung (Objektivverzerrung)
          am ungenauesten, und das Objekt wird ohnehin weiter innen gesehen
        - oben/unten angeschnitten: Peilung gut, Abstand nicht -> ohne Abstand verwenden
        """
        if o["edge"]:
            return None
        if self.scanner.running:
            x1, _, x2, _ = o["box"]
            if abs((x1 + x2) / 2 - w / 2) / (w / 2) > self.EDGE_ZONE:
                return None
        if o["truncated"]:
            return dict(o, distance_m=None)
        return o

    def start(self):
        if self.ptz_url:  # Bewegung aus einem früheren Lauf (Stopp nie angekommen) anhalten
            try:
                self.onvif.stop(self.ptz_url, "000")
            except Exception as e:  # noqa: BLE001
                print("PTZ-Stopp beim Start fehlgeschlagen:", e)
        threading.Thread(target=self.cam.run_forever, daemon=True).start()
        threading.Thread(target=self.panorama.run_forever, daemon=True).start()
        threading.Thread(target=self.imu.run, daemon=True).start()
        if self.aligner:
            threading.Thread(target=self.aligner.run, daemon=True).start()
        if self.pano_det:
            threading.Thread(target=self.pano_det.run, daemon=True).start()
        threading.Thread(target=self.detect_loop, daemon=True).start()
        if self.vo:
            threading.Thread(target=self.vo.run, daemon=True).start()
        if self.reolink:
            threading.Thread(target=self.lens_loop, daemon=True).start()

    def state(self):
        with self.lock:
            res = dict(self.result)
            tracks = self.tracker.snapshot()
            alive = {t["tid"] for t in tracks}
            for tid in [k for k in list(self.thumbs) if k not in alive]:  # list(): Erkennung schreibt parallel
                self.thumbs.pop(tid, None)  # verworfene Objekte
            for t in tracks:
                th = self.thumbs.get(t["tid"])
                t["thumb_v"] = int(th[1] * 1000) if th else None
        pano_objs = []
        if self.pano_det:  # Panorama-Funde, mit der Objektliste abgeglichen
            pano_objs = self.pano_det.snapshot(tracks, self.aligner.bearing_fn() if self.aligner else None)
            seen = {p["tid"]: p for p in pano_objs if p["tid"] is not None}
            for t in tracks:
                p = seen.get(t["tid"])
                t["pano"] = None if p is None else {"pid": p["pid"], "diff_deg": p["diff_deg"],
                                                    "distance_m": p["distance_m"], "current": p["current"]}
        age = time.time() - self.cam.jpeg_t if self.cam.jpeg_t else None
        objs = [{k: o.get(k) for k in ("id", "name", "cls", "score", "distance_m", "bearing_deg",
                                       "offset_deg", "x_m", "y_m", "truncated", "edge", "ignored", "box",
                                       "itid", "tentative", "coast", "raw_bearing_deg")} for o in res["objects"]]
        stats = {"cam_fps": self.cam.fps["preview"], "det_fps": self.det_fps}
        objs = [dict(o, tid=r.get("tid")) for o, r in zip(objs, res["objects"])]
        return {"settings": self.heading.current(), "objects": objs, "infer_ms": res["infer_ms"],
                "img": res["img"], "frame_age_s": age, "stats": stats,
                "error": self.error or self.cam.error,
                "detector": self.detector is not None, "ptz": self.ptz_url is not None,
                "ui_version": int((ROOT / "web" / "index.html").stat().st_mtime),
                "tracks": tracks, "scan": self.scanner.info(),
                "vo": self.vo.info() if self.vo else None,
                "lens": self.lens,
                "goto": self.goto.info(),
                "panorama": self.panorama.info(),
                "pano_align": self.aligner.info() if self.aligner else None,
                "pano_objects": pano_objs, "pano_detect": self.pano_det.info() if self.pano_det else None,
                "imu": self.imu.info(),
                "follow": self.follow.info(),
                "raw": {"seq": res["seq"], "t_frame": res.get("t_frame"), "cam": res.get("cam"),
                        "dets": res.get("raw", [])}}

    # --- PTZ ---
    def ptz_move(self, pan, tilt, zoom):
        if not self.ptz_url:
            raise RuntimeError("PTZ nicht verfügbar")
        self.onvif.continuous_move(self.ptz_url, "000", pan=pan, tilt=tilt, zoom=zoom)
        self.heading.start_move(pan=pan, zoom=zoom)

    def zoom_reset(self):
        """Ganz herauszoomen (über den Anschlag hinaus) und Zoomzähler auf 0 setzen."""
        if self.reolink:
            try:
                self.reolink.set_zoom(0)
                self.heading.set_zoom_step(0)
                return
            except Exception:  # noqa: BLE001 - sonst wie früher über ONVIF
                pass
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

    def autofocus(self):
        """Autofokus auslösen: Die D4K23 fokussiert neu, wenn ihre Zoomstellung angefahren wird.
        Daher die aktuelle Zoomstellung erneut anfahren und warten, bis der Fokus ruht."""
        if not self.reolink:
            raise RuntimeError("Reolink-Schnittstelle nicht verfügbar")
        zf = self.reolink.zoom_focus()
        before = zf["focus"]
        self.reolink.set_zoom(zf["zoom"])
        last, still, t0 = None, 0, time.time()
        while time.time() - t0 < 8.0:
            time.sleep(0.4)
            f = self.reolink.zoom_focus()["focus"]
            still = still + 1 if f == last else 0
            last = f
            if still >= 3 and time.time() - t0 > 1.5:
                break
        return {"focus_before": before, "focus": last, "zoom_pos": zf["zoom"], "zoom_max": zf["zoom_max"]}

    def lens_loop(self):
        """Zoom- und Fokusstellung der Kamera abfragen; die echte Zoomstufe ersetzt die Zeitschätzung."""
        while True:
            try:
                zf = self.reolink.zoom_focus()
                self.lens = zf
                self.heading.set_zoom_step(zf["zoom"])
            except Exception as e:  # noqa: BLE001
                self.lens = {"error": str(e)}
            _, zoom = self.heading.move_info()
            time.sleep(0.3 if zoom or self.follow.active else 2.0)  # beim Verfolgen zoomt die Kamera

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

    @app.route("/panorama.jpg")
    def panorama():
        """Nächster Panoramastreifen, neuer als ?after=<seq> (wartet bis 2 s)."""
        after = request.args.get("after", default=0, type=int)
        seq, jpg = radar.panorama.wait_jpeg(after, timeout=2.0)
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
            radar.scanner.stop()  # Handsteuerung beendet den Scan
            radar.goto.cancel()   # und eine laufende Zielfahrt
            radar.follow.stop(restore=False)  # Hand übernimmt
            if d.get("action") == "stop":
                radar.ptz_stop()
            else:
                clamp = lambda v: max(-1.0, min(1.0, float(v or 0)))  # noqa: E731
                radar.ptz_move(clamp(d.get("pan")), clamp(d.get("tilt")), clamp(d.get("zoom")))
        except Exception as e:  # noqa: BLE001
            return jsonify(ok=False, error=str(e)), 500
        return jsonify(ok=True)

    @app.route("/api/pano_align", methods=["POST"])
    def pano_align():
        """Panorama ausrichten: {"action": "manual", "pano_az": Grad} (Strg+Klick) oder {"action": "auto"}."""
        if not radar.aligner:
            return jsonify(ok=False, error="nicht verfügbar"), 500
        d = request.get_json(force=True)
        if d.get("action") == "manual":
            radar.aligner.set_manual(float(d["pano_az"]))
        else:
            radar.aligner.restart()
        return jsonify(ok=True, align=radar.aligner.info())

    @app.route("/api/pano_align/fixes")
    def pano_align_fixes():
        return jsonify(radar.aligner.fix_hist if radar.aligner else [])

    @app.route("/api/goto", methods=["POST"])
    def goto():
        """Kamera auf eine Blickrichtung fahren (Doppelklick im Radar); beendet einen laufenden Scan."""
        d = request.get_json(force=True)
        if d.get("action") == "stop":
            radar.goto.cancel()
            return jsonify(ok=True)
        if not radar.ptz_url:
            return jsonify(ok=False, error="PTZ nicht verfügbar"), 500
        radar.follow.stop(restore=False)
        radar.scanner.stop()
        radar.goto.start(float(d["bearing_deg"]))
        return jsonify(ok=True)

    @app.route("/api/follow", methods=["POST"])
    def follow():
        """Objekt verfolgen (Doppelklick in der Tabelle); action=stop: zurück zum vorherigen Betrieb."""
        d = request.get_json(force=True)
        try:
            if d.get("action") == "stop":
                radar.follow.stop(restore=True)
            else:
                if not radar.ptz_url:
                    raise RuntimeError("PTZ nicht verfügbar")
                radar.follow.start(int(d["tid"]))
        except Exception as e:  # noqa: BLE001
            return jsonify(ok=False, error=str(e)), 400
        return jsonify(ok=True, follow=radar.follow.info())

    @app.route("/api/level", methods=["POST"])
    def level():
        """Ausgangsneigung (die der Referenzbilder) wiederherstellen; Ergebnis: Restabweichung in Grad."""
        radar.scanner.stop()
        radar.follow.stop(restore=False)
        try:
            dy = radar.follow.level()
        except Exception as e:  # noqa: BLE001
            return jsonify(ok=False, error=str(e)), 500
        return jsonify(ok=dy is not None, residual_deg=dy)

    @app.route("/api/scan", methods=["POST"])
    def scan():
        d = request.get_json(force=True)
        try:
            if d.get("action") == "start":
                radar.goto.cancel()
                radar.follow.stop(restore=False)
                radar.scanner.start(d.get("speed"))
            else:
                radar.scanner.stop()
        except Exception as e:  # noqa: BLE001
            return jsonify(ok=False, error=str(e)), 500
        return jsonify(ok=True, scan=radar.scanner.info())

    @app.route("/api/reference", methods=["POST"])
    def reference():
        """Aktuelles Bild wird Referenz; Blickrichtung = heading_deg (oder die aktuelle)."""
        d = request.get_json(force=True)
        if not radar.vo:
            return jsonify(ok=False, error="keine Kamera"), 400
        if d.get("action") == "clear":
            radar.vo.clear_reference()
        else:
            h = d.get("heading_deg")
            radar.vo.set_reference(float(h) if h is not None else radar.heading.current()["heading_deg"])
        return jsonify(ok=True, vo=radar.vo.info())

    @app.route("/api/tracks/clear", methods=["POST"])
    def tracks_clear():
        with radar.lock:
            radar.tracker.clear()
            radar.imtracker.clear()
        return jsonify(ok=True)

    @app.route("/api/reference/images")
    def reference_images():
        """Referenzbilder (nach Richtung sortiert) für die Vorschau an „Referenz setzen“."""
        if not radar.vo:
            return jsonify(images=[])
        h = radar.heading.current()["heading_deg"]
        return jsonify(heading=h, images=[{"i": i, "heading": round(hd, 1), "img": img is not None}
                                          for i, hd, img in radar.vo.ref_images()])

    @app.route("/api/reference/img/<int:i>.jpg")
    def reference_img(i):
        imgs = {k: img for k, _, img in (radar.vo.ref_images() if radar.vo else [])}
        if not imgs.get(i):
            return Response(status=404)
        return Response(imgs[i], mimetype="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.route("/api/thumb/<int:tid>.jpg")
    def thumb(tid):
        th = radar.thumbs.get(tid)
        if not th:
            return Response(status=404)
        # URL enthält die Version (?v=…), daher darf der Browser lange zwischenspeichern
        return Response(th[0], mimetype="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.route("/api/autofocus", methods=["POST"])
    def autofocus():
        try:
            return jsonify(ok=True, **radar.autofocus())
        except Exception as e:  # noqa: BLE001
            return jsonify(ok=False, error=str(e)), 500

    @app.route("/api/zoom_reset", methods=["POST"])
    def zoom_reset():
        threading.Thread(target=radar.zoom_reset, daemon=True).start()
        return jsonify(ok=True)

    @app.route("/api/classes")
    def classes():
        """Alle Klassen mit deutschem Namen, Gruppe und ob es einen Abstand gibt."""
        return jsonify([{"cls": k, "name": n, "group": g, "distance": k in TYPICAL_HEIGHT_M}
                        for k, (n, g) in CLASS_INFO.items()])

    @app.route("/api/settings", methods=["POST"])
    def settings():
        d = request.get_json(force=True)
        old = radar.heading.current()["heading_deg"]
        radar.heading.update(**d)
        if radar.vo and d.get("heading_deg") is not None:  # Handkorrektur: Referenzbilder mitdrehen
            radar.vo.shift((radar.heading.current()["heading_deg"] - old + 180) % 360 - 180)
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

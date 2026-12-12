"""Reolink-HTTP-API (https://<kamera>/api.cgi): Fokus und Zoomposition.

ONVIF bietet bei der D4K23 keine Fokussteuerung; die Reolink-API schon:
  GetZoomFocus   -> echte Zoom- (0..34) und Fokusposition (0..1150)
  StartZoomFocus -> Zoom-/Fokusposition anfahren
  Get/SetAutoFocus
Zugangsdaten kommen aus der RTSP-URL der lokalen Konfiguration.
"""
import json
import ssl
import threading
import time
import urllib.request


class ReolinkError(RuntimeError):
    pass


class Reolink:
    def __init__(self, host, user, password, timeout=5):
        self.base = f"https://{host}/api.cgi"
        self.user, self.password, self.timeout = user, password, timeout
        self.ctx = ssl._create_unverified_context()  # Kamera hat ein selbstsigniertes Zertifikat
        self.token, self.token_t = None, 0.0
        self.lock = threading.Lock()

    def _post(self, cmd, param, action=0, token=None):
        url = f"{self.base}?cmd={cmd}" + (f"&token={token}" if token else "")
        req = urllib.request.Request(url, json.dumps([{"cmd": cmd, "action": action, "param": param}]).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as r:
            res = json.loads(r.read())[0]
        if res.get("code") != 0:
            raise ReolinkError(f"{cmd}: {res.get('error', res)}")
        return res

    def _token(self):
        if not self.token or time.time() - self.token_t > 1800:  # Token gilt 3600 s
            r = self._post("Login", {"User": {"userName": self.user, "password": self.password}})
            self.token, self.token_t = r["value"]["Token"]["name"], time.time()
        return self.token

    def cmd(self, cmd, param, action=0):
        with self.lock:
            try:
                return self._post(cmd, param, action, self._token())
            except ReolinkError:
                self.token = None  # evtl. abgelaufen: einmal neu anmelden
                return self._post(cmd, param, action, self._token())

    def zoom_focus(self):
        v = self.cmd("GetZoomFocus", {"channel": 0}, action=1)
        zf, rg = v["value"]["ZoomFocus"], v["range"]["ZoomFocus"]
        return {"zoom": zf["zoom"]["pos"], "focus": zf["focus"]["pos"],
                "zoom_max": rg["zoom"]["pos"]["max"], "focus_max": rg["focus"]["pos"]["max"]}

    def set_focus(self, pos):
        self.cmd("StartZoomFocus", {"ZoomFocus": {"channel": 0, "op": "FocusPos", "pos": int(pos)}})

    def set_zoom(self, pos):
        self.cmd("StartZoomFocus", {"ZoomFocus": {"channel": 0, "op": "ZoomPos", "pos": int(pos)}})

    def set_autofocus(self, enabled):
        self.cmd("SetAutoFocus", {"AutoFocus": {"channel": 0, "disable": 0 if enabled else 1}})

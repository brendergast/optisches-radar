"""Lage und Neigung aus der SBG Ellipse-D (seriell, sbgECom-Binärprotokoll).

Beim Verbinden wird die Ausgabe der Lagewinkel (SBG_ECOM_LOG_EKF_EULER) auf Port A
eingeschaltet, nur im laufenden Betrieb, nicht dauerhaft gespeichert: die Einstellung
der IMU bleibt sonst unverändert, die NMEA-Ausgabe läuft daneben weiter und wird übersprungen.
Kein pyserial nötig (termios). Der Nutzer braucht Zugriff auf die Schnittstelle (Gruppe dialout).
"""
import math
import os
import select
import struct
import termios
import threading
import time

DEFAULTS = {
    "enabled": True,
    "port": "/dev/serial/by-id/usb-FTDI_USB-RS232_Cable_FT3JWREP-if00-port0",
    "baud": 230400,
    "rate_div": 20,  # 200 Hz / 20 = 10 Hz
}

CLASS_LOG, CLASS_CMD = 0x00, 0x10
CMD_ACK, CMD_INFO, CMD_OUTPUT_CONF = 0, 4, 30
LOG_EKF_EULER = 6
MODES = {0: "nicht initialisiert", 1: "Vertikalkreisel", 2: "AHRS", 3: "Nav. Geschwindigkeit", 4: "Nav. Position"}
BAUDS = {9600: termios.B9600, 19200: termios.B19200, 38400: termios.B38400, 57600: termios.B57600,
         115200: termios.B115200, 230400: termios.B230400, 460800: termios.B460800, 921600: termios.B921600}


def crc16(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc


def frame(msg_id, msg_class, payload=b""):
    body = bytes([msg_id, msg_class]) + struct.pack("<H", len(payload)) + payload
    return b"\xff\x5a" + body + struct.pack("<H", crc16(body)) + b"\x33"


def parse_frames(buf):
    """Zerlegt den Puffer in (msg_id, class, payload); gibt (Frames, Rest) zurück."""
    out = []
    while True:
        i = buf.find(b"\xff\x5a")
        if i < 0:
            return out, buf[-1:]
        if len(buf) < i + 6:
            return out, buf[i:]
        mid, cls, n = buf[i + 2], buf[i + 3], struct.unpack_from("<H", buf, i + 4)[0]
        if n > 4086:
            buf = buf[i + 2:]
            continue
        if len(buf) < i + 9 + n:
            return out, buf[i:]
        ok = (struct.unpack_from("<H", buf, i + 6 + n)[0] == crc16(buf[i + 2:i + 6 + n])
              and buf[i + 8 + n] == 0x33)
        if ok:
            out.append((mid, cls, buf[i + 6:i + 6 + n]))
            buf = buf[i + 9 + n:]
        else:
            buf = buf[i + 2:]


class Imu:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.lock = threading.Lock()
        self.att = None      # letzte Lage
        self.t = 0.0
        self.product = None
        self.error = None
        self.fd = None

    @property
    def available(self):
        return self.cfg["enabled"] and os.path.exists(self.cfg["port"])

    def info(self):
        with self.lock:
            a = dict(self.att) if self.att else None
        return {"available": self.available, "product": self.product, "error": self.error,
                "age_s": round(time.time() - self.t, 1) if self.t else None, "attitude": a}

    def _open(self):
        fd = os.open(self.cfg["port"], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        a = termios.tcgetattr(fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = BAUDS[self.cfg["baud"]]
        termios.tcsetattr(fd, termios.TCSANOW, a)
        termios.tcflush(fd, termios.TCIOFLUSH)
        return fd

    def _read(self, timeout):
        if select.select([self.fd], [], [], timeout)[0]:
            try:
                return os.read(self.fd, 4096)
            except BlockingIOError:
                pass
        return b""

    def _command(self, msg_id, payload=b"", timeout=1.5):
        """Sendet ein Kommando, wartet auf Antwort mit gleicher ID oder ACK."""
        os.write(self.fd, frame(msg_id, CLASS_CMD, payload))
        buf, end = b"", time.time() + timeout
        while time.time() < end:
            buf += self._read(0.1)
            frames, buf = parse_frames(buf)
            for mid, cls, pl in frames:
                if cls == CLASS_LOG:
                    self._on_log(mid, pl)
                elif cls == CLASS_CMD and (mid == msg_id or (mid == CMD_ACK and pl[:1] == bytes([msg_id]))):
                    return mid, pl
        return None

    def _on_log(self, mid, pl):
        if mid != LOG_EKF_EULER or len(pl) < 32:
            return
        _, roll, pitch, yaw, sr, sp, sy, st = struct.unpack_from("<I3f3fI", pl)
        att = {"roll_deg": round(math.degrees(roll), 2), "pitch_deg": round(math.degrees(pitch), 2),
               "yaw_deg": round(math.degrees(yaw), 1),
               "roll_std_deg": round(math.degrees(sr), 2), "pitch_std_deg": round(math.degrees(sp), 2),
               "yaw_std_deg": round(math.degrees(sy), 1),
               "valid": bool(st & 0x10), "heading_valid": bool(st & 0x20),
               "mode": MODES.get(st & 0xF, str(st & 0xF))}
        with self.lock:
            self.att, self.t = att, time.time()

    def _session(self):
        self.fd = self._open()
        try:
            r = self._command(CMD_INFO)
            if r and r[0] == CMD_INFO and len(r[1]) >= 32:
                self.product = r[1][:32].split(b"\0")[0].decode(errors="replace")
            r = self._command(CMD_OUTPUT_CONF, bytes([0, LOG_EKF_EULER, CLASS_LOG])
                              + struct.pack("<H", self.cfg["rate_div"]))
            if not r or r[0] != CMD_ACK or struct.unpack_from("<H", r[1], 2)[0] != 0:
                raise IOError("IMU nimmt die Ausgabeeinstellung nicht an")
            self.error = None
            buf, started = b"", time.time()
            while True:
                buf += self._read(0.5)
                frames, buf = parse_frames(buf)
                for mid, cls, pl in frames:
                    if cls == CLASS_LOG:
                        self._on_log(mid, pl)
                last = max(self.t, started)
                if time.time() - last > 5:
                    raise IOError(f"keine Lagedaten seit {time.time() - last:.0f} s")
        finally:
            os.close(self.fd)
            self.fd = None

    def run(self):
        while True:
            if not self.available:
                self.error = "IMU nicht angeschlossen"
                time.sleep(10)
                continue
            try:
                self._session()
            except PermissionError:
                self.error = "kein Zugriff auf die IMU-Schnittstelle (Gruppe dialout)"
            except Exception as e:  # Kabel gezogen, Störung: neu verbinden
                self.error = f"IMU: {e}"
            time.sleep(3)

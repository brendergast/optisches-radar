# Optisches Radar

Erkennt Objekte im Bild einer IP-/RTSP-Kamera und verfolgt ihre Bewegungsrichtung.
Läuft direkt auf dem Jetson AGX Xavier (L4T R35.6, Python 3.8), ohne Container.

## Aufbau

```
radar/
  config.py     Konfiguration laden (config.yaml)
  camera.py     Kameraquelle: RTSP über GStreamer (HW-Decoder nvv4l2decoder) oder Testbild
  detector.py   Objekterkennung (später YOLO + TensorRT)       – Platzhalter
  tracker.py    Tracking und Bewegungsrichtung                 – Platzhalter
scripts/
  grab_frame.py Minimal-Test: ein Bild lesen und als JPEG speichern
config.yaml     Kamera-URL und Einstellungen
output/         Ausgaben (nicht in git)
```

## Einrichtung

```bash
python3 -m venv --system-site-packages .venv   # nutzt das System-OpenCV mit GStreamer
. .venv/bin/activate
```

## Minimal-Test

Ohne Kamera (GStreamer-Testbild):

```bash
python3 scripts/grab_frame.py --test
```

Mit Kamera: `camera.url` in `config.yaml` eintragen, dann:

```bash
python3 scripts/grab_frame.py
```

Das Bild landet in `output/frame.jpg`.

Zugangsdaten gehören in `config.local.yaml` (nicht in git, überschreibt `config.yaml`).

### Kamera (Reolink, 192.168.0.199)

- RTSP muss in der Weboberfläche aktiviert sein.
- Hauptstream `h264Preview_01_main` liefert trotz Namen **H.265, 3840×2160, 25 fps** → `codec: h265`.
- Dekodiert wird per Hardware (`nvv4l2decoder`), ohne Skalierung (volle 4K-Auflösung).
  Optional lässt sich mit `width`/`height` in der Konfiguration skalieren.
- ONVIF auf Port 8000 (`python3 scripts/onvif_check.py`): Modell D4K23, PTZ mit
  kontinuierlichem Schwenken/Neigen/Zoom (keine Absolutpositionen), bis 64 Presets,
  Imaging (Helligkeit, Kontrast, IR-Filter …), Events. Uhr per NTP.
  ONVIF meldet den Hauptstream als H264, tatsächlich ist er H.265.

## Nächste Schritte

1. RTSP-Kamera anbinden und Stream prüfen
2. Erkennung: YOLO-Modell nach ONNX exportieren, mit TensorRT als Engine bauen
3. Tracking (z. B. ByteTrack/SORT) und Richtungsberechnung
4. Später: Container/k3s, sobald die SD-Karte wieder läuft

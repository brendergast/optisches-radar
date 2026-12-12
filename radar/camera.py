import re

import cv2


def mask_credentials(text):
    """Benutzer/Passwort in rtsp://-URLs verdecken (für Logs und Fehlermeldungen)."""
    return re.sub(r"(rtsps?://)[^/@\s]*@", r"\1***@", text)


def rtsp_pipeline(url, codec="h264", width=None, height=None, latency_ms=200):
    """GStreamer-Pipeline für RTSP mit Jetson-Hardware-Decoder.

    Ohne width/height bleibt die native Auflösung der Kamera erhalten.
    nvvidconv holt das Bild nur aus dem GPU-Speicher (NVMM) und wandelt das Farbformat.
    """
    depay = "rtph265depay ! h265parse" if codec == "h265" else "rtph264depay ! h264parse"
    size = f",width={width},height={height}" if width and height else ""
    # Video explizit auswählen; Tonspur (Reolink: AAC) in fakesink, sonst bricht
    # der Stream je nach Reihenfolge der Pads mit "not-linked" ab. TCP ist robuster als UDP.
    return (
        f"rtspsrc location={url} latency={latency_ms} protocols=tcp name=src "
        f"src. ! application/x-rtp,media=video ! {depay} ! nvv4l2decoder ! "
        f"nvvidconv ! video/x-raw,format=BGRx{size} ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false "
        "src. ! application/x-rtp,media=audio ! fakesink sync=false"
    )


def test_pipeline(width=1280, height=720):
    """Synthetisches Testbild, um die Kette ohne Kamera zu prüfen."""
    return (
        f"videotestsrc num-buffers=30 pattern=ball ! video/x-raw,width={width},height={height} ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink"
    )


def open_camera(cam_cfg, test=False):
    w, h = cam_cfg.get("width"), cam_cfg.get("height")
    if test:
        pipe = test_pipeline(w or 1280, h or 720)
    else:
        if not cam_cfg.get("url"):
            raise ValueError("camera.url in config.yaml ist leer (oder --test verwenden)")
        pipe = rtsp_pipeline(cam_cfg["url"], cam_cfg.get("codec", "h264"), w, h,
                             cam_cfg.get("latency_ms", 200))
    cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("Kamera/Pipeline konnte nicht geöffnet werden:\n" + mask_credentials(pipe))
    return cap

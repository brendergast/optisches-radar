import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar.camera import open_camera, rtsp_pipeline  # noqa: E402


def test_rtsp_pipeline_contains_url():
    p = rtsp_pipeline("rtsp://x/y", codec="h265")
    assert "rtsp://x/y" in p and "rtph265depay" in p and "nvv4l2decoder" in p


def test_testsource_delivers_frame():
    cap = open_camera({"width": 320, "height": 240}, test=True)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (240, 320, 3)

from radar.follow import step_mag, zoom_step_for
from radar.heading import DEFAULTS

CURVE = DEFAULTS["zoom_step_curve"]
W, H = 3840, 2160


def test_step_mag_interpolates():
    assert step_mag(CURVE, 0) == 1.0
    assert abs(step_mag(CURVE, 34) - 2.88) < 1e-9
    assert step_mag(CURVE, 1) == (1.0 + 1.11) / 2


def test_small_object_zooms_fully():
    box = [1880, 1000, 1960, 1160]  # klein, mittig
    assert zoom_step_for(box, W, H, 0, CURVE) == 34


def test_large_object_stays_wide():
    box = [1500, 200, 2340, 1950]  # füllt schon ~81 % der Höhe
    assert zoom_step_for(box, W, H, 0, CURVE) == 0


def test_fits_vertically_without_tilt():
    """Objekt sitzt tief im Bild: Zoom nur so weit, dass der Fuß nicht aus dem Bild läuft."""
    box = [1800, 1500, 2040, 2000]  # 500 px hoch, Unterkante 2000
    step = zoom_step_for(box, W, H, 0, CURVE)
    m = step_mag(CURVE, step)
    assert (2000 - H / 2) * m + H / 2 <= H * 0.96 + 1
    assert step < 34


def test_relative_to_current_zoom():
    """Bei Zoomstufe 16 (×1,89) und halber Bildhöhe: noch ~×1,6 möglich -> Stufe nahe am Maximum."""
    box = [1700, 540, 2140, 1620]
    step = zoom_step_for(box, W, H, 16, CURVE)
    assert 26 <= step <= 34


def test_truncated_zooms_out():
    box = [1700, 0, 2140, 1800]
    assert zoom_step_for(box, W, H, 20, CURVE, truncated=True) < 20

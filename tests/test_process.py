import numpy as np
import pytest

from dimage5400.models import ELITE_5400, ELITE_5400_II
from dimage5400.process import (
    CEILING_GAIN,
    EXPOSURE_CEILING,
    ScannerProfile,
    _bin_to_window,
    applied_exposure,
    correct,
    exposure_gain,
    profile_from_flip,
    to_uint16,
)
from dimage5400.protocol import SENSOR_PIXELS, Window
from dimage5400.scanner import Calibration, Exposure, RawScan, _parabola_peak, line_sharpness


def _calibration() -> Calibration:
    x = np.linspace(-1, 1, SENSOR_PIXELS)[:, None]
    white = 30_000 + 25_000 * (1 - x**2) * np.ones((1, 3))
    dark = np.full((SENSOR_PIXELS, 3), 550.0)
    return Calibration(exposure=Exposure(), white=white, dark=dark, ir_white=white * 0.8, ir_dark=dark)


def _window(dpi: int, pixels: int, lines: int, exposure=(100, 100, 100)) -> Window:
    step = 5400 // dpi
    return Window(dpi=dpi, x=0, y=0, width=pixels * step, length=lines * step, pixels=pixels, lines=lines, exposure=exposure)


def test_exposure_gain_is_linear_to_the_ceiling_then_flat() -> None:
    assert exposure_gain(50) == pytest.approx(0.5)
    assert exposure_gain(100) == pytest.approx(1.0)
    assert exposure_gain(EXPOSURE_CEILING) == pytest.approx(CEILING_GAIN)
    assert exposure_gain(511) == exposure_gain(EXPOSURE_CEILING)


def test_bin_to_window_averages_sensor_pixels() -> None:
    per_sensor = np.arange(16, dtype=float)[:, None]
    assert _bin_to_window(per_sensor, 4, 4, 2)[:, 0].tolist() == [5.5, 9.5]


@pytest.mark.parametrize("dpi", (1350, 5400))
def test_correct_recovers_transmission_through_lamp_falloff(dpi: int) -> None:
    cal = _calibration()
    step = 5400 // dpi
    pixels = SENSOR_PIXELS // step
    exposure = (200, 200, 200)
    white = _bin_to_window(cal.white, 0, step, pixels)
    dark = _bin_to_window(cal.dark, 0, step, pixels)
    transmission = np.array([0.4, 0.2, 0.1])
    rgb = dark + (white - dark) * transmission * exposure_gain(200)
    raw = RawScan(
        rgb=np.broadcast_to(rgb, (8, pixels, 3)).astype(np.float32),
        ir=np.broadcast_to(dark + (white * 0.8 - dark) * 0.9, (8, pixels, 3)).astype(np.float32),
        window=_window(dpi, pixels, 8, exposure),
        exposure=Exposure(*exposure, 100),
        focus=None,
    )
    out, ir = correct(raw, cal, None)
    assert np.allclose(out, transmission, rtol=1e-4)
    assert np.allclose(ir, 0.9, rtol=1e-4)


def test_profile_from_flip_keeps_the_sensor_part_and_cancels_the_film_part() -> None:
    width = 1000
    cols = np.arange(width)
    sensor = np.where(cols > 700, -0.05, 0.02)[:, None] * np.ones((1, 4))
    film = (np.linspace(-0.03, 0.03, width))[:, None] * np.ones((1, 4))
    a = np.exp(sensor + film)[None].repeat(40, 0)
    b = np.exp(sensor + film[::-1])[None].repeat(40, 0)
    profile = profile_from_flip(a, b, x=0, step=4, aperture=(0, width - 1), smooth_px=1)
    got = profile.log_gain[: width * 4 : 4]
    want = sensor - sensor.mean(axis=0)
    assert np.allclose(got, want, atol=1e-9)


def test_profile_divides_out_of_film_scans_only() -> None:
    cal = _calibration()
    pixels = 64
    raw = RawScan(
        rgb=np.full((4, pixels, 3), 10_000, np.float32),
        ir=None,
        window=_window(5400, pixels, 4),
        exposure=Exposure(),
        focus=None,
    )
    log_gain = np.zeros((SENSOR_PIXELS, 4))
    log_gain[:32] = 0.1
    profile = ScannerProfile(log_gain)
    with_film, _ = correct(raw, cal, profile)
    without, _ = correct(raw, cal, profile, film_in_path=False)
    assert np.allclose(with_film[:, :32] * np.exp(0.1), without[:, :32])
    assert np.allclose(with_film[:, 32:], without[:, 32:])


def test_to_uint16_clips() -> None:
    assert to_uint16(np.array([-0.1, 1.0, 2.0])).tolist() == [0, 60_000, 65_535]


def test_parabola_peak_lands_between_steps() -> None:
    samples = [(p, -((p - 13.0) ** 2)) for p in range(0, 30, 8)]
    assert _parabola_peak(samples) == 13


def test_line_sharpness_prefers_sharp_lines() -> None:
    rng = np.random.default_rng(0)
    edge = np.repeat([1000.0, 4000.0], 64)
    blurred = np.convolve(edge, np.ones(15) / 15, mode="same")
    lines = np.stack([edge, blurred]) + rng.normal(0, 5, (2, 128))
    sharp, soft = line_sharpness(lines)
    assert sharp > soft


def test_the_5400_ii_exposes_every_colour_at_the_lowest_setting() -> None:
    cal = _calibration()
    pixels = SENSOR_PIXELS // 4
    white = _bin_to_window(cal.white, 0, 4, pixels)
    dark = _bin_to_window(cal.dark, 0, 4, pixels)
    transmission = np.array([0.4, 0.2, 0.1])
    asked = (100, 300, 300)
    # What the unit delivers for this window: every colour at exposure 100.
    rgb = dark + (white - dark) * transmission
    raw = RawScan(
        rgb=np.broadcast_to(rgb, (8, pixels, 3)).astype(np.float32),
        ir=None,
        window=_window(1350, pixels, 8, asked),
        exposure=Exposure(*asked, 100),
        focus=None,
    )
    out, _ = correct(raw, cal, None)
    assert np.allclose(out, transmission, rtol=1e-4)


def test_applied_exposure_follows_the_model() -> None:
    asked = Exposure(391, 511, 511, 100)
    assert applied_exposure(asked, ELITE_5400_II) == Exposure(391, 391, 391, 100)
    assert applied_exposure(asked, ELITE_5400) == asked

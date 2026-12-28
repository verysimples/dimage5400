"""A scanner with its original lamp keeps its results, and no lamp can lock one up.

The white and dark reference and the film-path profile come from a 5400 II with its original
lamp, before its light was changed. The fake scanner gives readings shaped like that unit's;
the same fake also plays a lamp that fails at long exposures.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import usb.core

from dimage5400 import paths, workflow
from dimage5400.models import ELITE_5400, ELITE_5400_II
from dimage5400.process import ScannerProfile, _bin_to_window, applied_exposure, correct, exposure_gain
from dimage5400.protocol import SENSOR_PIXELS, Window
from dimage5400.response import EXPOSURES, ExposureResponse, fit, response_path, signal_above_dark, with_response
from dimage5400.scanner import Calibration, Exposure, RawScan, Scanner
from dimage5400.workflow import OPEN_FLOOR, OPEN_RATIO, _describe, measure_exposure_response, pick_profile_slots, scan_frame

STOCK = np.load(Path(__file__).parent / "data" / "stock_5400ii.npz")
FILM = np.array([0.15, 0.06, 0.03])  # a colour negative's base: the orange mask holds back blue


def _stock_calibration() -> Calibration:
    white, dark = STOCK["white"].astype(np.float64), STOCK["dark"].astype(np.float64)
    return Calibration(exposure=Exposure(), white=white, dark=dark, ir_white=white * 0.8, ir_dark=dark)


def _raw(cal: Calibration, exposure: Exposure, model, transmission=FILM, step=8) -> RawScan:
    pixels = SENSOR_PIXELS // step
    white = _bin_to_window(cal.white, 0, step, pixels)
    dark = _bin_to_window(cal.dark, 0, step, pixels)
    given = applied_exposure(exposure, model)
    gains = np.array([exposure_gain(v, model) for v in given.rgb])
    rgb = dark + (white - dark) * transmission * gains
    window = Window(
        dpi=5400 // step, x=0, y=0, width=pixels * step, length=16 * step, pixels=pixels, lines=16, exposure=exposure.rgb
    )
    return RawScan(
        rgb=np.broadcast_to(rgb, (16, pixels, 3)).astype(np.float32), ir=None, window=window, exposure=exposure, focus=None
    )


# --- correction -------------------------------------------------------------------------------


@pytest.mark.parametrize("exposure", [Exposure(), Exposure(250, 250, 250, 100)])
def test_equal_exposures_on_the_5400_ii_correct_as_before(exposure) -> None:
    # Auto exposure on a 5400 II now always asks for equal exposures, and then the shared-exposure
    # handling must change nothing: same output as a model without it (the 0.1.0 behaviour).
    cal, profile = _stock_calibration(), ScannerProfile(STOCK["profile"].astype(np.float64))
    old_model = replace(ELITE_5400_II, shared_exposure=False)
    new, _ = correct(_raw(cal, exposure, ELITE_5400_II), cal, profile)
    old, _ = correct(_raw(cal, exposure, old_model), cal, profile)
    assert np.array_equal(new, old)


def test_the_5400_is_untouched() -> None:
    asked = Exposure(120, 300, 450, 100)
    assert applied_exposure(asked, ELITE_5400) == asked


def test_a_colour_negative_on_the_5400_ii_comes_out_at_its_true_colour() -> None:
    # A colour negative wants far more green and blue than red. The unit gives all three the
    # lowest exposure, and the driver corrects for that: 0.1.0 left green and blue dark here.
    cal = _stock_calibration()
    asked = Exposure(160, 390, 511, 100)
    out, _ = correct(_raw(cal, asked, ELITE_5400_II), cal, None)
    assert np.allclose(np.median(out, axis=(0, 1)), FILM, rtol=1e-3)


# --- empty-slot survey ------------------------------------------------------------------------


def test_on_a_stock_unit_the_open_slot_threshold_is_the_old_fixed_one() -> None:
    # Calibration divides by this unit's own white, so an open slot reads 1.0 with stock-like
    # pixel noise; the relative rule then lands on 0.9, the fixed figure 0.1.0 used.
    rng = np.random.default_rng(7)
    cal = _stock_calibration()
    noise = 1 + rng.normal(0, 1, (200, 400)) * np.sqrt(1 / (cal.white[:400, 1] - cal.dark[:400, 1]))
    empty = noise
    base = 0.62 * (1 + rng.normal(0, 0.003, (200, 400)))
    image = np.clip(0.3 + 0.2 * np.sin(np.linspace(0, 20, 400))[None, :] + rng.normal(0, 0.01, (200, 400)), 0.03, 0.85)
    greens = [image, base, empty]
    open_level = max(OPEN_FLOOR, OPEN_RATIO * max(float(np.median(g)) for g in greens))
    assert open_level == pytest.approx(0.9, abs=0.005)
    old = [_describe(s, g, 0.9) for s, g in enumerate(greens, start=1)]
    new = [_describe(s, g, open_level) for s, g in enumerate(greens, start=1)]
    assert [(s.open_rows, s.level) for s in new] == [(s.open_rows, s.level) for s in old]
    assert pick_profile_slots(new) == pick_profile_slots(old) == (2, 3)


# --- exposure measurement ---------------------------------------------------------------------


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


class _FakeUnit:
    """Scans a clear-ish slot. `lamp(e)` is the signal gain the lamp really gives at exposure e,
    or "flat" for a colourless quick scan, or "hang" for a unit that stops answering."""

    def __init__(self, clock: _Clock, lamp) -> None:
        self.model = ELITE_5400
        self.clock, self.lamp = clock, lamp
        self.cal = _stock_calibration()
        self.asked: list[int] = []

    max_lines = 4000

    def calibration_for(self, gd):
        return self.cal

    def select_frame(self, slot):
        pass

    def frame_window(self, dpi, *, y, length, exposure):
        pixels = SENSOR_PIXELS // (5400 // dpi)
        return Window(dpi=dpi, x=0, y=y, width=SENSOR_PIXELS, length=length, pixels=pixels, lines=16, exposure=exposure.rgb)

    def scan(self, window, cancel=None):
        e = window.exposure[0]
        self.asked.append(e)
        result = self.lamp(e)
        if result == "hang":
            raise usb.core.USBTimeoutError("Operation timed out", 110, 110)
        step = SENSOR_PIXELS // window.pixels
        white = _bin_to_window(self.cal.white, 0, step, window.pixels)
        dark = _bin_to_window(self.cal.dark, 0, step, window.pixels)
        if result == "flat":
            self.clock.now += 6.0
            rgb = dark + (white - dark) * 0.13 * 3
        else:
            self.clock.now += 4.0 + 2.0 * e / 100  # longer exposures scan slower
            rgb = dark + (white - dark) * FILM * result
        return RawScan(
            rgb=np.broadcast_to(rgb, (16, window.pixels, 3)).astype(np.float32),
            ir=None,
            window=window,
            exposure=Exposure(e, e, e, 100),
            focus=None,
        )


def _stock_lamp(e: int) -> float:
    # Linear to a ceiling near 380, flat above: the shape of a lamp that drives every exposure.
    return e / 100 if e <= 100 else min(1 + (e - 100) * 0.0105, 1 + 280 * 0.0105)


@pytest.fixture
def unit_with(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    clock = _Clock()
    monkeypatch.setattr(workflow.time, "monotonic", clock)
    return lambda lamp: _FakeUnit(clock, lamp)


def test_a_stock_lamp_measures_exactly_as_before(unit_with) -> None:
    unit = unit_with(_stock_lamp)
    r = measure_exposure_response(unit, 1)
    assert unit.asked == list(EXPOSURES)
    assert r.failed_at is None and r.dropped == ()
    # The 0.1.0 measurement: fit over every exposure.
    cal = unit.cal
    raws = [unit.scan(unit.frame_window(675, y=0, length=1, exposure=Exposure(e, e, e, 100))).rgb for e in EXPOSURES]
    dark = _bin_to_window(cal.dark, 0, 8, SENSOR_PIXELS // 8)
    assert replace(r, failed_at=None, failure="") == fit(EXPOSURES, signal_above_dark(raws, dark))
    assert ExposureResponse.load(response_path(ELITE_5400)) == r


def test_a_lamp_that_goes_flat_at_long_exposures_stops_there(unit_with) -> None:
    # A lamp that drives exposure 320 but returns flat grey from 350 up.
    unit = unit_with(lambda e: e / 100 if e < 330 else "flat")
    r = measure_exposure_response(unit, 1)
    assert unit.asked == [100, 150, 200, 250, 300, 350]  # nothing above the first failure
    assert r.failed_at == 350
    assert r.ceiling == 300 and r.ceiling_gain == pytest.approx(3.0, abs=1e-3)
    assert unit.model.exposure_ceiling == 300


def test_a_scan_quicker_than_a_shorter_exposure_is_a_failure(unit_with) -> None:
    unit = unit_with(_stock_lamp)
    real = unit.scan

    def quick_at_400(window, cancel=None):
        out = real(window, cancel)
        if window.exposure[0] == 400:
            unit.clock.now -= 7.0  # colours fine, but done in about half the time
        return out

    unit.scan = quick_at_400
    r = measure_exposure_response(unit, 1)
    assert r.failed_at == 400 and "quicker" in r.failure
    assert r.ceiling == 350


def test_a_unit_that_stops_answering_keeps_what_was_measured(unit_with) -> None:
    unit = unit_with(lambda e: e / 100 if e < 330 else "hang")
    with pytest.raises(usb.core.USBTimeoutError):
        measure_exposure_response(unit, 1)
    saved = ExposureResponse.load(response_path(ELITE_5400))
    assert saved.failed_at == 350 and saved.ceiling == 300


def test_a_lamp_that_fails_almost_at_once_keeps_the_models_figures(unit_with) -> None:
    unit = unit_with(lambda e: e / 100 if e <= 100 else "flat")
    with pytest.raises(ValueError, match="no real scan above exposure 100"):
        measure_exposure_response(unit, 1)
    assert not response_path(ELITE_5400).exists()


def test_readings_that_make_no_sense_are_not_saved(unit_with) -> None:
    # Every scan looks real on its own, but together they are no straight line and plateau.
    gains = {100: 1.0, 150: 1.05, 200: 1.1, 250: 1.2, 300: 1.4, 350: 2.4, 400: 3.6, 450: 4.8, 511: 6.0}
    unit = unit_with(gains.get)
    with pytest.raises(ValueError, match="stray"):
        measure_exposure_response(unit, 1)
    assert not response_path(ELITE_5400).exists()


# --- the 5400 II's fixed limit ----------------------------------------------------------------


def _old_file(model, ceiling: int, gain: float, misfit: float) -> None:
    ExposureResponse(ceiling=ceiling, ceiling_gain=gain, exposures=(100,), gains=(1.0,), misfit=misfit).save(response_path(model))


@pytest.mark.parametrize("ceiling, gain, misfit", [(511, 3.9807, 0.8504), (511, 4.9492, 0.0036), (404, 3.9729, 0.0076)])
def test_a_limit_saved_by_an_older_version_is_ignored_on_the_5400_ii(monkeypatch, tmp_path, ceiling, gain, misfit) -> None:
    # The three files 0.1.0 and its fixes wrote for a 5400 II that then locked up.
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    _old_file(ELITE_5400_II, ceiling, gain, misfit)
    assert with_response(ELITE_5400_II) == ELITE_5400_II


def test_the_5400_keeps_a_good_measurement_and_ignores_a_bad_one(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    _old_file(ELITE_5400, 380, 3.9, 0.01)
    assert with_response(ELITE_5400).exposure_ceiling == 380
    _old_file(ELITE_5400, 511, 3.98, 0.85)
    assert with_response(ELITE_5400) == ELITE_5400


def test_the_5400_ii_is_never_measured(unit_with) -> None:
    unit = unit_with(_stock_lamp)
    unit.model = ELITE_5400_II
    with pytest.raises(ValueError, match="fixed limit of 200"):
        measure_exposure_response(unit, 1)
    assert unit.asked == []


class _FrameUnit(Scanner):
    """A 5400 II with film in, for whole-frame scans; records every exposure it is sent."""

    def __init__(self, film, model=ELITE_5400_II) -> None:
        self.model, self.film = model, np.asarray(film)
        self.calibrations = {False: _stock_calibration()}
        self.sent: list[tuple[int, int, int]] = []

    def holder(self):
        return SimpleNamespace(loaded=True)

    def select_frame(self, frame):
        pass

    def scan(self, window, *, focus=None, progress=lambda f, m: None, cancel=None):
        self.sent.append(window.exposure)
        progress(0.5, "Scanning")
        return replace(_raw(self.calibrations[False], Exposure(*window.exposure, 100), self.model, self.film), focus=focus)


@pytest.mark.parametrize("film", [(0.45, 0.18, 0.11), (0.23, 0.09, 0.05), (0.02, 0.008, 0.004), (1.0, 1.0, 1.0)])
def test_no_film_makes_auto_exposure_pass_200_on_the_5400_ii(film) -> None:
    unit = _FrameUnit(film)
    result = scan_frame(unit, 1, dpi=675, autofocus=False)
    assert len(unit.sent) == 2 and max(max(e) for e in unit.sent) <= 200
    assert len(set(result.exposure.rgb)) == 1
    assert np.allclose(np.median(result.rgb, axis=(0, 1)), film, rtol=5e-3)


def test_a_fixed_exposure_over_the_limit_is_lowered_to_it() -> None:
    film = (0.23, 0.09, 0.05)
    unit = _FrameUnit(film)
    result = scan_frame(unit, 1, dpi=675, autofocus=False, exposure=Exposure(400, 400, 400, 100))
    assert unit.sent == [(200, 200, 200)] and result.exposure.rgb == (200, 200, 200)
    assert np.allclose(np.median(result.rgb, axis=(0, 1)), film, rtol=5e-3)


def test_metering_reports_its_progress() -> None:
    seen = []
    scan_frame(_FrameUnit((0.2, 0.1, 0.05)), 1, dpi=675, autofocus=False, progress=lambda f, m: seen.append((f, m)))
    assert (0.5, "Metering") in seen

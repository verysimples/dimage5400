"""The parts of profiling that measure the unit instead of trusting the model: detail kept in the
film profile, the exposure response, and which slots to profile from."""

import numpy as np
import pytest

from dimage5400 import paths
from dimage5400.models import ELITE_5400, ELITE_5400_II
from dimage5400.process import band_weights, profile_from_flip
from dimage5400.response import ExposureResponse, fit, response_path, signal_above_dark, with_response
from dimage5400.workflow import OPEN_FLOOR, OPEN_RATIO, SlotSurvey, _describe, pick_profile_slots

W, STEP = 1300, 4
COLS = np.arange(W)


def _flip_pair(light: str, seed: int):
    """Two scans of clear base, the second turned, over a known sensor pattern."""
    rng = np.random.default_rng(seed)
    sensor = 0.03 * np.cos(COLS / W * np.pi)[:, None] * np.ones((1, 4))
    if light == "led":
        # Narrow streaks fixed to the sensor, strongest in blue, none in red.
        for c, amp in enumerate((0.0, 0.004, 0.01, 0.002)):
            for p in rng.choice(W, 60, replace=False):
                sensor[:, c] += amp * rng.normal() * np.exp(-0.5 * ((COLS - p) / rng.uniform(0.7, 2.5)) ** 2)
        noise = 0.0015
    else:
        # An aged lamp behind its diffuser: smooth, and noisier for being dim.
        sensor += 0.01 * np.sin(COLS / 90.0)[:, None]
        noise = 0.004
    film = np.cumsum(rng.normal(0, 0.0003, (W, 4)), axis=0) + rng.normal(0, 0.002, (W, 4))

    def scan(f):
        return np.exp(sensor + f + rng.normal(0, noise, (W, 4)))[None].repeat(8, 0)

    return sensor - sensor.mean(axis=0), scan(film), scan(film[::-1])


def _error(truth, a, b, smooth_px):
    p = profile_from_flip(a, b, x=0, step=STEP, aperture=(0, W - 1), smooth_px=smooth_px, sensor_pixels=W * STEP)
    got = p.log_gain[1::STEP][:W]
    return np.sqrt(np.mean((got - got.mean(axis=0) - truth) ** 2))


@pytest.mark.parametrize("light", ("led", "ccfl"))
def test_the_automatic_profile_beats_any_one_fixed_smoothing(light: str) -> None:
    truth, a, b = _flip_pair(light, 0)
    auto = _error(truth, a, b, None)
    assert auto < _error(truth, a, b, 5)
    assert auto < _error(truth, a, b, 61)


def test_detail_that_repeats_between_the_scans_is_kept_and_noise_is_not() -> None:
    rng = np.random.default_rng(1)
    streaks = np.zeros(W)
    streaks[rng.choice(W, 80, replace=False)] = rng.normal(0, 0.01, 80)
    la = np.stack([rng.normal(0, 0.002, W), streaks + rng.normal(0, 0.002, W)], axis=1)
    lb = np.stack([rng.normal(0, 0.002, W), streaks + rng.normal(0, 0.002, W)], axis=1)
    w = band_weights(la, lb)
    assert w[0, 0] == 0.0  # noise only: smoothed away
    assert w[0, 1] > 0.5  # single-column streaks in both scans: mostly kept


def _signal(gain, channels=3):
    from dimage5400.response import EXPOSURES

    return np.array([[1000.0 * gain(e)] * channels for e in EXPOSURES])


def test_a_response_that_stops_at_200_is_measured_there() -> None:
    from dimage5400.response import EXPOSURES

    r = fit(EXPOSURES, _signal(lambda e: e / 100 if e <= 100 else min(1 + (e - 100) * 0.00975, 1.975)))
    assert r.ceiling == 200
    assert r.ceiling_gain == pytest.approx(1.975, abs=1e-3)
    assert r.misfit < 0.01


def test_a_response_still_rising_at_the_top_runs_to_the_field_maximum() -> None:
    from dimage5400.response import EXPOSURES

    r = fit(EXPOSURES, _signal(lambda e: 1 + (e - 100) * (4.36 / 411)))
    assert r.ceiling == 511
    assert r.ceiling_gain == pytest.approx(5.36, abs=1e-3)


def test_clipped_channels_are_left_out_and_all_clipped_is_an_error() -> None:
    from dimage5400.response import EXPOSURES

    raws = [np.full((4, 8, 3), 600.0 + 400 * e / 100) for e in EXPOSURES]
    for r in raws:
        r[..., 0] = 65535
    sig = signal_above_dark(raws, np.full((8, 3), 600.0))
    assert np.isnan(sig[:, 0]).all() and not np.isnan(sig[:, 1:]).any()
    assert fit(EXPOSURES, sig).ceiling == 511
    with pytest.raises(ValueError):
        fit(EXPOSURES, np.full((len(EXPOSURES), 3), np.nan))


def test_a_measured_response_replaces_the_models_figures(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    assert with_response(ELITE_5400) == ELITE_5400
    ExposureResponse(ceiling=380, ceiling_gain=4.1, exposures=(100,), gains=(1.0,), misfit=0.0).save(response_path(ELITE_5400))
    model = with_response(ELITE_5400)
    assert (model.exposure_ceiling, model.ceiling_gain) == (380, 4.1)
    assert with_response(ELITE_5400_II) == ELITE_5400_II


def _slot(slot, level, open_rows, unevenness):
    return SlotSurvey(slot=slot, level=level, open_rows=open_rows, unevenness=unevenness)


def test_the_slots_are_found_from_the_survey() -> None:
    survey = [
        _slot(1, 0.04, 0.0, 0.29),  # a picture
        _slot(2, 0.15, 0.0, 0.034),  # clear base behind a bare LED strip
        _slot(3, 0.01, 0.0, 0.5),  # a black frame
        _slot(4, 0.99, 0.62, float("inf")),  # the strip's end covers part of it
    ]
    assert pick_profile_slots(survey) == (2, 4)


def test_a_holder_with_no_clear_base_or_no_open_slot_says_so() -> None:
    with pytest.raises(ValueError, match="clear film base"):
        pick_profile_slots([_slot(1, 0.04, 0.0, 0.29), _slot(2, 0.99, 1.0, float("inf"))])
    with pytest.raises(ValueError, match="empty"):
        pick_profile_slots([_slot(1, 0.15, 0.0, 0.03), _slot(2, 0.04, 0.0, 0.29)])


def test_an_empty_slot_is_found_below_the_calibration_light() -> None:
    # The holder's opening passed 82% of the calibration light on a 5400 II with an LED strip.
    rng = np.random.default_rng(2)
    empty = 0.82 + rng.normal(0, 0.01, (200, 300))
    base = 0.11 + rng.normal(0, 0.002, (200, 300))
    level = max(OPEN_FLOOR, OPEN_RATIO * float(np.median(empty)))
    survey = [_describe(1, base, level), _describe(2, empty, level)]
    assert survey[1].open_rows > 0.9 and survey[0].open_rows == 0.0
    assert pick_profile_slots(survey) == (1, 2)


def test_a_reading_that_falls_under_an_earlier_one_is_left_out() -> None:
    # A glitched reading at 350 among steady ones.
    from dimage5400.response import EXPOSURES

    gains = [1.0, 1.4921, 1.9817, 2.4684, 2.9521, 0.3016, 3.9639, 3.9741, 3.9807]
    r = fit(EXPOSURES, np.array(gains)[:, None])
    assert r.dropped == (350,)
    assert r.ceiling == 404
    assert r.ceiling_gain == pytest.approx(3.973, abs=1e-3)
    assert r.misfit < 0.01

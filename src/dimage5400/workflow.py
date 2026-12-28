"""One frame from holder slot to corrected transmission: the sequence every front end shares."""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from dimage5400.models import ELITE_5400_II, Model
from dimage5400.paths import readable
from dimage5400.process import (
    ScannerProfile,
    _bin_to_window,
    applied_exposure,
    correct,
    default_profile_path,
    exposure_gain,
)
from dimage5400.protocol import EXPOSURE_NOMINAL, OPTICAL_DPI
from dimage5400.response import (
    EXPOSURES,
    MAX_MISFIT,
    ExposureResponse,
    failed_reading,
    fit,
    response_path,
    signal_above_dark,
)
from dimage5400.scanner import Calibration, Exposure, Progress, Scanner, ScannerError, ScanStopped, _noop

# Raw counts the clearest metered film may reach: the converter clips at 65535 and the
# calibration white peaks near 63000 at nominal exposure.
METER_TARGET = 60_000

# The holder's frame pitch along the feed, for clamping a per-strip offset.
FRAME_PITCH_MM = 38.0


@dataclass(frozen=True)
class FrameScan:
    rgb: np.ndarray  # (H, W, 3) float32 transmission, 1.0 = clear
    ir: np.ndarray | None  # (H, W) float32 transmission
    dpi: int
    exposure: Exposure
    focus: int | None
    focus_curve: list[tuple[int, float]] | None


def load_profile(model: Model = ELITE_5400_II, grain_dissolver: bool = False) -> ScannerProfile | None:
    path = readable(default_profile_path(model, grain_dissolver))
    return ScannerProfile.load(path) if path is not None else None


def calibration_for(scanner: Scanner, grain_dissolver: bool) -> Calibration:
    cal = scanner.calibration_for(grain_dissolver)
    if cal is None:
        raise ScannerError("no calibration: power the scanner on with the holder out, then insert it")
    return cal


def _exposure_for_gain(gain: float, model: Model = ELITE_5400_II) -> int:
    lo, hi = 1, model.exposure_ceiling
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exposure_gain(mid, model) <= gain:
            lo = mid
        else:
            hi = mid - 1
    return lo


def meter(
    scanner: Scanner,
    profile: ScannerProfile | None,
    *,
    y: int = 0,
    length: int | None = None,
    grain_dissolver: bool = False,
    progress: Progress = _noop,
    cancel: threading.Event | None = None,
) -> Exposure:
    """Per-channel exposure that puts the frame's clearest film just under full scale."""
    cal = calibration_for(scanner, grain_dissolver)
    window = scanner.frame_window(675, y=y, length=length, exposure=Exposure(), grain_dissolver=grain_dissolver)
    raw = scanner.scan(window, progress=lambda f, message: progress(f, "Metering"), cancel=cancel)
    rgb, _ = correct(raw, cal, profile)
    h, w = rgb.shape[:2]
    inner = rgb[h // 20 : h - h // 20, w // 20 : w - w // 20]
    bright = np.percentile(inner.reshape(-1, 3), 99.5, axis=0)
    gains = METER_TARGET / np.maximum(bright * cal.white.max(axis=0), 1.0)
    r, g, b = (_exposure_for_gain(float(x), scanner.model) for x in gains)
    return applied_exposure(Exposure(r, g, b, 100), scanner.model)


def mm_to_units(mm: float) -> int:
    return int(round(mm / 25.4 * OPTICAL_DPI))


def scan_frame(
    scanner: Scanner,
    frame: int | None,
    *,
    dpi: int,
    window: tuple[float, float, float, float] | None = None,
    feed_offset_mm: float = 0.0,
    autofocus: bool = True,
    focus: int | None = None,
    exposure: Exposure | None = None,
    profile: ScannerProfile | None = None,
    grain_dissolver: bool = False,
    progress: Progress = _noop,
    cancel: threading.Event | None = None,
) -> FrameScan:
    """Scan one holder slot. `grain_dissolver` (Elite 5400 only) diffuses the light; `profile`
    must be the one measured in the same position. `window` is normalized (x1, y1, x2, y2) inside the slot, x across
    the film; `feed_offset_mm` slides it along the feed for a strip seated short of the
    holder's frame marks. `exposure=None` meters the frame first.

    A stop finishes the pass under way, ejects the holder and recalibrates, then raises
    ScanStopped: the unit is ready for the holder again. With no holder in, it waits for one.
    """
    if frame is not None and not scanner.holder().loaded:
        scanner.wait_for_holder(progress=progress, cancel=cancel)
    try:
        return _scan_frame(
            scanner,
            frame,
            dpi=dpi,
            window=window,
            feed_offset_mm=feed_offset_mm,
            autofocus=autofocus,
            focus=focus,
            exposure=exposure,
            profile=profile,
            grain_dissolver=grain_dissolver,
            progress=progress,
            cancel=cancel,
        )
    except ScanStopped:
        scanner.recover_after_stop(progress)
        raise


def _scan_frame(
    scanner: Scanner,
    frame: int | None,
    *,
    dpi: int,
    window: tuple[float, float, float, float] | None,
    feed_offset_mm: float,
    autofocus: bool,
    focus: int | None,
    exposure: Exposure | None,
    profile: ScannerProfile | None,
    grain_dissolver: bool,
    progress: Progress,
    cancel: threading.Event | None,
) -> FrameScan:
    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise ScanStopped("scan stopped")

    cal = calibration_for(scanner, grain_dissolver)
    if frame is not None:
        progress(0.0, "Loading frame")
        scanner.select_frame(frame)

    max_lines, sensor_pixels = scanner.max_lines, scanner.sensor_pixels
    offset = max(0, min(mm_to_units(feed_offset_mm), max_lines - 16))
    x1, y1, x2, y2 = window or (0.0, 0.0, 1.0, 1.0)
    width = max(16, int(abs(x2 - x1) * sensor_pixels))
    left = min(x1, x2)
    if scanner.model.mirrored:
        # `window` is in image coordinates; the sensor reads them right to left.
        left = 1.0 - max(x1, x2)
    x = int(left * sensor_pixels)
    span = max_lines - offset
    y = offset + int(min(y1, y2) * span)
    length = max(16, int(abs(y2 - y1) * span))

    check()
    if exposure is None:
        progress(0.0, "Metering")
        exposure = meter(scanner, profile, y=y, length=length, grain_dissolver=grain_dissolver, progress=progress, cancel=cancel)
    # Signal stops rising at the ceiling, and a unit can lock up beyond it.
    top = scanner.model.exposure_ceiling
    exposure = replace(exposure, r=min(exposure.r, top), g=min(exposure.g, top), b=min(exposure.b, top))

    curve = None
    if autofocus and focus is None:
        check()
        focus, curve = scanner.autofocus(x=x + width // 2, y=y + length // 2, exposure=exposure, progress=progress, cancel=cancel)
    check()
    raw = scanner.scan(
        scanner.frame_window(dpi, x=x, y=y, width=width, length=length, exposure=exposure, grain_dissolver=grain_dissolver),
        focus=focus,
        progress=progress,
        cancel=cancel,
    )
    rgb, ir = correct(raw, cal, profile)
    if scanner.model.mirrored:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
        ir = np.ascontiguousarray(ir[:, ::-1]) if ir is not None else None
    return FrameScan(rgb=rgb, ir=ir, dpi=dpi, exposure=raw.exposure, focus=focus, focus_curve=curve)


@dataclass(frozen=True)
class SlotSurvey:
    """What one holder slot holds, from a quick scan with no film profile."""

    slot: int
    level: float  # median green transmission over the slot, 1.0 = the calibration's light
    open_rows: float  # share of the slot's rows with no film in them
    unevenness: float  # spread of block means over the film part, relative to its level


# A slot counts as clear film base when its film part is this even, and as the open reference
# when this much of it has no film. Clear base measured 3.4% behind a bare LED strip, before
# the profile it is for; a picture 29%.
BASE_UNEVENNESS = 0.10
OPEN_SHARE = 0.2
# A row has no film in it when it reaches this share of the brightest slot's level, and at
# least OPEN_FLOOR. The holder's opening passes less light than the calibration, which reads
# with no holder, so open rows sit below 1.0; colour negative base sits far below the floor.
OPEN_RATIO = 0.9
OPEN_FLOOR = 0.5


def survey_slots(scanner: Scanner, *, progress: Progress = _noop, cancel: threading.Event | None = None) -> list[SlotSurvey]:
    """Scan every slot of the loaded holder at 675 dpi and describe each."""
    cal = calibration_for(scanner, False)
    holder = scanner.holder()
    greens = []
    for slot in range(1, holder.frames + 1):
        if cancel is not None and cancel.is_set():
            raise ScanStopped("survey stopped")
        progress((slot - 1) / holder.frames, f"Looking at slot {slot}")
        scanner.select_frame(slot)
        raw = scanner.scan(scanner.frame_window(675, exposure=Exposure()), cancel=cancel)
        rgb, _ = correct(raw, cal, None, film_in_path=False)
        green = rgb[..., 1]
        w = green.shape[1]
        greens.append(green[:, w // 10 : w - w // 10])
    progress(1.0, "Looking at slots")
    open_level = max(OPEN_FLOOR, OPEN_RATIO * max(float(np.median(g)) for g in greens))
    return [_describe(slot, inner, open_level) for slot, inner in enumerate(greens, start=1)]


def _describe(slot: int, inner: np.ndarray, open_level: float) -> SlotSurvey:
    film_rows = np.median(inner, axis=1) < open_level
    film = inner[film_rows]
    if film.shape[0] >= 32:
        bh = film.shape[0] // 16 * 16
        bw = film.shape[1] // 16 * 16
        blocks = film[:bh, :bw].reshape(16, bh // 16, 16, bw // 16).mean(axis=(1, 3))
        unevenness = float(blocks.std() / max(blocks.mean(), 1e-6))
    else:
        unevenness = float("inf")
    return SlotSurvey(slot=slot, level=float(np.median(inner)), open_rows=float(1 - film_rows.mean()), unevenness=unevenness)


def pick_profile_slots(survey: list[SlotSurvey]) -> tuple[int, int]:
    """(clear film base slot, open slot) for the film profile, or ValueError saying what is missing.

    The open slot is the one with most rows clear of film; the base is the most even of the
    rest, dense enough to be film and with no picture on it.
    """
    empty = max(survey, key=lambda s: s.open_rows)
    if empty.open_rows < OPEN_SHARE:
        raise ValueError("no slot is empty, or open over enough of its length: leave one slot without film")
    candidates = [s for s in survey if s.slot != empty.slot and 0.03 < s.level < OPEN_RATIO * empty.level and s.open_rows < 0.5]
    if not candidates:
        raise ValueError("no slot holds film: put a strip with a clear frame in the holder")
    base = min(candidates, key=lambda s: s.unevenness)
    if base.unevenness > BASE_UNEVENNESS:
        raise ValueError(
            f"no slot holds clear film base (the most even, slot {base.slot}, varies {base.unevenness:.1%}):"
            " use developed film with no image on it, such as the unexposed end of a negative roll"
        )
    return base.slot, empty.slot


def measure_exposure_response(
    scanner: Scanner, slot: int, *, progress: Progress = _noop, cancel: threading.Event | None = None
) -> ExposureResponse:
    """Scan `slot` at each of EXPOSURES and save the unit's own exposure response.

    Any film that leaves light through works; clear film base or an empty slot may clip at the
    top exposures, and the channels that do are left out. The measurement stops at the first
    exposure that gives no real scan, and the ceiling goes no higher than the last good one.
    If the unit stops answering, what was measured up to then is saved before the error goes on.
    """
    if not scanner.model.measured_ceiling:
        raise ValueError(f"the {scanner.model.name} uses a fixed limit of {scanner.model.exposure_ceiling}")
    cal = calibration_for(scanner, False)
    scanner.select_frame(slot)
    y, length = scanner.max_lines // 4, scanner.max_lines // 2
    raws: list[np.ndarray] = []
    seconds: list[float] = []
    dark = None
    failed_at, failure = None, ""
    try:
        for i, e in enumerate(EXPOSURES):
            if cancel is not None and cancel.is_set():
                raise ScanStopped("measurement stopped")
            progress(i / len(EXPOSURES), "Measuring exposure")
            window = scanner.frame_window(675, y=y, length=length, exposure=Exposure(e, e, e, EXPOSURE_NOMINAL))
            if dark is None:
                dark = _bin_to_window(cal.dark, window.x, OPTICAL_DPI // window.dpi, window.pixels)
            start = time.monotonic()
            rgb = scanner.scan(window, cancel=cancel).rgb
            seconds.append(time.monotonic() - start)
            why = failed_reading(raws[0], rgb, dark, seconds) if raws else None
            if why is not None:
                failed_at, failure = e, why
                break
            raws.append(rgb)
    except InterruptedError:
        raise
    except (ScannerError, OSError) as exc:
        # A USB timeout is an OSError. The unit needs switching off and on after one.
        if len(raws) >= 3:
            with contextlib.suppress(ValueError):
                _save_response(scanner, raws, dark, EXPOSURES[len(raws)], f"the scanner stopped answering ({exc})")
        raise
    progress(1.0, "Measuring exposure")
    if len(raws) < 3:
        raise ValueError(f"no real scan above exposure {EXPOSURES[len(raws) - 1]}: {failure}")
    return _save_response(scanner, raws, dark, failed_at, failure)


def _save_response(
    scanner: Scanner, raws: list[np.ndarray], dark: np.ndarray, failed_at: int | None, failure: str
) -> ExposureResponse:
    response = fit(EXPOSURES[: len(raws)], signal_above_dark(raws, dark))
    response = replace(response, failed_at=failed_at, failure=failure)
    if response.misfit > MAX_MISFIT:
        raise ValueError(f"the readings stray {response.misfit:.0%} from a straight line")
    response.save(response_path(scanner.model))
    scanner.model = replace(scanner.model, exposure_ceiling=response.ceiling, ceiling_gain=response.ceiling_gain)
    return response

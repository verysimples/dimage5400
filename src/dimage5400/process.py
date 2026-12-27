"""Turn raw sensor data into linear transmission images.

Output is film transmission: 1.0 is the light with nothing in the path, at any exposure.
Every step works on float data from the unit's flat-shaded, identity-gamma output.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from dimage5400.models import ELITE_5400_II, Model
from dimage5400.paths import model_file
from dimage5400.protocol import OPTICAL_DPI
from dimage5400.scanner import Calibration, Exposure, RawScan

# The 5400 II's: signal stops rising past exposure 200, where the measured gain is a hair under
# the 2.0 the field implies. Each model carries its own (`Model.exposure_ceiling`).
EXPOSURE_CEILING = ELITE_5400_II.exposure_ceiling
CEILING_GAIN = ELITE_5400_II.ceiling_gain

# Scales of the automatic film profile, in scan columns: each band holds the detail between two
# box widths. Detail coarser than the last stays whole.
PROFILE_BANDS = (1, 3, 5, 9, 17, 33, 65, 129)

# uint16 code for transmission 1.0. The headroom above it keeps specular highlights through
# clear film and a slightly hot calibration from clipping.
UNITY_CODE = 60_000


def applied_exposure(exposure: Exposure, model: Model) -> Exposure:
    """The exposure the unit gives each colour for a window asking for `exposure`."""
    if not model.shared_exposure:
        return exposure
    e = min(exposure.rgb)
    return replace(exposure, r=e, g=e, b=e)


def exposure_gain(value: int, model: Model = ELITE_5400_II) -> float:
    """Signal relative to exposure 100: linear to the model's ceiling, flat beyond it."""
    v = min(max(int(value), 1), model.exposure_ceiling)
    if v <= 100:
        return v / 100.0
    return 1.0 + (v - 100) / (model.exposure_ceiling - 100) * (model.ceiling_gain - 1.0)


@dataclass(frozen=True)
class ScannerProfile:
    """The unit's own light-path signature with film in it, per sensor pixel: (sensor pixels, 4)
    for R, G, B, IR, in log transmission, zero-mean.

    Fixed to the sensor, constant along the feed, absent with no film in the path; it comes
    from the angular structure of the light source. Each model and Grain Dissolver position has
    its own. Measure it with `profile_from_flip`.
    """

    log_gain: np.ndarray
    # (bands, 4) share of each PROFILE_BANDS band kept, when the profile chose its own smoothing.
    detail: np.ndarray | None = field(default=None, compare=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.log_gain.astype(np.float32))

    @classmethod
    def load(cls, path: Path) -> "ScannerProfile":
        return cls(np.load(path).astype(np.float64))

    @classmethod
    def flat(cls, sensor_pixels: int = ELITE_5400_II.sensor_pixels) -> "ScannerProfile":
        return cls(np.zeros((sensor_pixels, 4)))


def default_profile_path(model: Model = ELITE_5400_II, grain_dissolver: bool = False) -> Path:
    return model_file("film_profile", ".npy", model, grain_dissolver)


def _bin_to_window(per_sensor: np.ndarray, x: int, step: int, pixels: int) -> np.ndarray:
    """Average a (sensor pixels, ...) line array over each output pixel's `step` sensor pixels."""
    start = x
    end = start + pixels * step
    seg = per_sensor[start:end]
    if seg.shape[0] < pixels * step:
        pad = np.repeat(seg[-1:], pixels * step - seg.shape[0], axis=0)
        seg = np.concatenate([seg, pad], axis=0)
    return seg.reshape(pixels, step, *per_sensor.shape[1:]).mean(axis=1)


def dark_at(cal: Calibration, exposure: Exposure) -> np.ndarray:
    """Dark level per sensor pixel and channel at the scan's exposure.

    The cycle reads darks at nominal exposure; dark current grows with integration time,
    so the excess is scaled from the per-exposure darks when the calibration holds them.
    """
    dark = cal.dark
    extra = cal.dark_by_exposure
    if not extra:
        return dark
    ref = np.array([exposure.r, exposure.g, exposure.b], dtype=float)
    keys = sorted(extra)
    out = np.empty_like(dark)
    for c in range(3):
        e = ref[c]
        lo = max([k for k in [100, *keys] if k <= e], default=100)
        hi = min([k for k in [100, *keys] if k >= e], default=keys[-1])
        d_lo = dark if lo == 100 else extra[lo]
        d_hi = dark if hi == 100 else extra[hi]
        t = 0.0 if hi == lo else (e - lo) / (hi - lo)
        out[:, c] = d_lo[:, c] * (1 - t) + d_hi[:, c] * t
    return out


def correct(
    raw: RawScan,
    cal: Calibration,
    profile: ScannerProfile | None = None,
    *,
    film_in_path: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Raw scan to linear transmission: (rgb float32 (H, W, 3), ir float32 (H, W) or None)."""
    w = raw.window
    step = OPTICAL_DPI // w.dpi
    exposure = applied_exposure(raw.exposure, raw.model)
    dark = _bin_to_window(dark_at(cal, exposure), w.x, step, w.pixels)
    white = _bin_to_window(cal.white, w.x, step, w.pixels)
    gain = np.array([exposure_gain(v, raw.model) for v in exposure.rgb])
    rgb = (raw.rgb - dark) / np.maximum(white - dark, 1.0) / gain

    ir = None
    if raw.ir is not None and cal.ir_white is not None:
        ir_dark = _bin_to_window(cal.ir_dark, w.x, step, w.pixels)
        ir_white = _bin_to_window(cal.ir_white, w.x, step, w.pixels)
        signal = np.maximum(ir_white - ir_dark, 1.0)
        planes = (raw.ir - ir_dark) / signal
        # Three reads of the same IR line through the three colour rows, weighted by signal
        # squared: equal on the 5400 II, nearly all red on the Elite 5400, whose green and blue
        # filters pass little infrared.
        weights = signal.mean(axis=0) ** 2
        ir = (planes * (weights / weights.sum())).sum(axis=-1) / exposure_gain(raw.exposure.ir, raw.model)

    if film_in_path and profile is not None:
        g = np.exp(-_bin_to_window(profile.log_gain, w.x, step, w.pixels))
        rgb = rgb * g[None, :, :3]
        if ir is not None:
            ir = ir * g[None, :, 3]
    return rgb.astype(np.float32), (ir.astype(np.float32) if ir is not None else None)


def to_uint16(transmission: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(transmission * UNITY_CODE), 0, 65535).astype(np.uint16)


def profile_from_flip(
    base_a: np.ndarray,
    base_b: np.ndarray,
    *,
    x: int,
    step: int,
    aperture: tuple[int, int],
    smooth_px: int | None = None,
    sensor_pixels: int = ELITE_5400_II.sensor_pixels,
) -> ScannerProfile:
    """The scanner's film profile from one piece of clear film base scanned twice, the second
    time turned end for end in the holder.

    Inputs are corrected (H, W, 4) transmission without a profile applied. The film's own
    density across its width mirrors between the two scans and cancels in the mean of their
    log column profiles; the part fixed to the sensor adds. `aperture` is the (first, last)
    output column inside the holder opening, found on an empty-slot scan: behind the frame
    edges both scans are dark and their ratio means nothing.

    With `smooth_px` (sensor pixels) the profile is box-smoothed by that much. Without it, each
    channel keeps detail at each scale in proportion to how well the two scans agree there
    (`band_weights`): fine streaks fixed to the sensor stay, noise and film texture go.
    """

    def column_log(a: np.ndarray) -> np.ndarray:
        rows = slice(a.shape[0] // 20, -a.shape[0] // 20)
        return np.log(np.maximum(np.median(a[rows], axis=0), 1e-6))

    la, lb = column_log(base_a), column_log(base_b)
    lo, hi = aperture
    fixed = 0.5 * (la + lb)
    detail = None
    if smooth_px is None:
        inside = slice(lo, hi + 1)
        detail = band_weights(la[inside], lb[inside])
        fixed[inside] = _weighted_bands(fixed[inside], detail)
    fixed[:lo] = fixed[lo]
    fixed[hi + 1 :] = fixed[hi]
    fixed -= fixed[lo : hi + 1].mean(axis=0)
    if smooth_px is None:
        # Each scan column covers `step` sensor pixels: interpolate between their centres.
        centres = x + step * np.arange(fixed.shape[0]) + (step - 1) / 2
        pixels = np.arange(sensor_pixels)
        full = np.stack([np.interp(pixels, centres, fixed[:, c]) for c in range(fixed.shape[1])], axis=1)
        return ScannerProfile(full, detail=detail)
    per_sensor = np.repeat(fixed, step, axis=0)
    full = np.zeros((sensor_pixels, fixed.shape[1]))
    end = min(sensor_pixels, x + per_sensor.shape[0])
    full[x:end] = per_sensor[: end - x]
    full[:x] = per_sensor[0]
    full[end:] = per_sensor[end - x - 1]
    k = max(1, smooth_px)
    kernel = np.ones(k) / k
    padded = np.pad(full, ((k // 2, k // 2), (0, 0)), mode="edge")
    smoothed = np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(full.shape[1])], axis=1)
    # Centred over the aperture above; outside it the profile only extends its edge values.
    return ScannerProfile(smoothed)


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """Running mean of width `k` down axis 0 of (n, channels), edges repeated."""
    if k <= 1:
        return a
    padded = np.pad(a, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), padded]), axis=0)
    return (c[k:] - c[:-k]) / k


def _bands(a: np.ndarray) -> list[np.ndarray]:
    """`a` split into PROFILE_BANDS detail bands plus the coarse rest; they sum back to `a`."""
    smooth = [_box(a, k) for k in PROFILE_BANDS]
    return [smooth[i] - smooth[i + 1] for i in range(len(smooth) - 1)] + [smooth[-1]]


def band_weights(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """(bands, channels) share of each detail band to keep in the average of two log column
    profiles of the same film base, the second turned end for end.

    The part fixed to the sensor sits at the same columns in both and correlates; noise does
    not, and the film's own texture lands mirrored. Correlation r between the scans is the
    signal's share of one scan's power, so in their average it is 2r/(1+r): keep that share. A
    correlation no larger than chance for the band's independent samples keeps nothing.
    """
    n = la.shape[0]
    weights = np.zeros((len(PROFILE_BANDS) - 1, la.shape[1]))
    for i, (ba, bb) in enumerate(zip(_bands(la)[:-1], _bands(lb)[:-1], strict=True)):
        margin = PROFILE_BANDS[i + 1]
        if n <= 4 * margin:
            weights[i] = 1.0
            continue
        ba, bb = ba[margin:-margin], bb[margin:-margin]
        chance = 2.0 / np.sqrt(ba.shape[0] / PROFILE_BANDS[i])
        for c in range(la.shape[1]):
            sa, sb = ba[:, c].std(), bb[:, c].std()
            r = (
                float(np.mean((ba[:, c] - ba[:, c].mean()) * (bb[:, c] - bb[:, c].mean())) / (sa * sb))
                if sa > 0 and sb > 0
                else 0.0
            )
            weights[i, c] = 0.0 if r <= chance else min(1.0, 2 * r / (1 + r))
    return weights


def _weighted_bands(a: np.ndarray, weights: np.ndarray) -> np.ndarray:
    *detail, coarse = _bands(a)
    return coarse + sum(w[None] * band for w, band in zip(weights, detail, strict=True))

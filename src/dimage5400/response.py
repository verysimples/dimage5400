"""The unit's own exposure response, measured instead of taken from the model.

Signal is proportional to exposure up to 100 and rises in a straight line above it until it
stops at a ceiling. Where that ceiling sits and how much signal it gives depend on the lamp:
an aged CCFL and a replacement LED differ from the scanner they came in. `measure` scans one
slot at a row of exposures; `with_response` puts the result in place of the model's figures.

The 5400 II is left out (`Model.measured_ceiling`): long exposures can lock it up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from dimage5400.models import Model
from dimage5400.paths import model_file, readable

# Exposures the measurement scans, nominal first. The top is the window field's maximum.
EXPOSURES = (100, 150, 200, 250, 300, 350, 400, 450, 511)

# Raw counts above which a pixel may be clipped by the converter.
CLIP = 62_000

# Gains this close to the highest one count as on the plateau.
PLATEAU = 0.97

# A fit whose points stray further than this from its line is not a response: some scans failed.
MAX_MISFIT = 0.10

# Signal never falls as exposure rises: a reading this far under an earlier one is a bad scan.
DROP = 0.97

# A longer exposure never scans faster: a scan quicker than this share of the slowest earlier
# one (not counting the first, which also moves the carriage) did not expose as asked.
SLOWER = 0.85

# The film is the same in every scan, so each colour's gain over exposure 100 is the same;
# colours whose gains differ by more than this ratio mean the scan did not read the film.
AGREE = 1.10


@dataclass(frozen=True)
class ExposureResponse:
    ceiling: int
    ceiling_gain: float
    # What was measured: gain relative to exposure 100, averaged over the usable channels.
    exposures: tuple[int, ...]
    gains: tuple[float, ...]
    # Largest departure of a measured gain from the fitted line, as a fraction.
    misfit: float
    # Exposures whose reading fell under an earlier one and was left out of the fit.
    dropped: tuple[int, ...] = ()
    # The first exposure that gave no real scan, and why; the exposures above it were not tried.
    failed_at: int | None = None
    failure: str = ""

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "ExposureResponse":
        d = json.loads(path.read_text())
        return cls(
            ceiling=int(d["ceiling"]),
            ceiling_gain=float(d["ceiling_gain"]),
            exposures=tuple(int(v) for v in d["exposures"]),
            gains=tuple(float(v) for v in d["gains"]),
            misfit=float(d["misfit"]),
            dropped=tuple(int(v) for v in d.get("dropped", ())),
            failed_at=d.get("failed_at"),
            failure=str(d.get("failure", "")),
        )


def response_path(model: Model) -> Path:
    return model_file("exposure_response", ".json", model)


def with_response(model: Model) -> Model:
    """`model` with this unit's measured ceiling, when one has been measured and makes sense.

    0.1.0 measured the 5400 II too, and saved failed scans as readings; such files are ignored.
    """
    path = readable(response_path(model)) if model.measured_ceiling else None
    if path is None:
        return model
    r = ExposureResponse.load(path)
    if r.misfit > MAX_MISFIT:
        return model
    return replace(model, exposure_ceiling=r.ceiling, ceiling_gain=r.ceiling_gain)


def fit(exposures: list[int] | tuple[int, ...], signal: np.ndarray) -> ExposureResponse:
    """The response from (exposures, channels) median signals above dark, exposure 100 first.

    Channels that clipped are already NaN. The line through the gains below the plateau,
    pinned at 1.0 for exposure 100, meets the plateau at the ceiling.
    """
    e = np.asarray(exposures, dtype=float)
    usable = ~np.isnan(signal).any(axis=0) & (signal[0] > 0)
    if not usable.any():
        raise ValueError("every channel clipped or read no signal; measure on a denser slot")
    gains = (signal[:, usable] / signal[0, usable]).mean(axis=1)
    earlier = np.maximum.accumulate(gains)
    keep = gains >= DROP * earlier
    dropped = tuple(int(v) for v in e[~keep])
    e, gains = e[keep], gains[keep]
    top = float(gains.max())
    rising = (e > 100) & (gains < PLATEAU * top)
    if rising.any():
        slope = float(np.sum((e[rising] - 100) * (gains[rising] - 1)) / np.sum((e[rising] - 100) ** 2))
    else:
        # Already flat at the first step above 100: the line runs to the first plateau sample.
        first = int(np.argmax((e > 100) & (gains >= PLATEAU * top)))
        slope = (top - 1) / (e[first] - 100)
    plateau = float(gains[gains >= PLATEAU * top].mean())
    if plateau < PLATEAU * (1 + slope * (e[-1] - 100)):
        # Flat before the top exposure: the line meets the plateau between two samples.
        ceiling = int(round(min(e[-1], max(e[1], 100 + (plateau - 1) / slope))))
    else:
        # Still rising at the top exposure: the field's maximum is the ceiling.
        plateau, ceiling = top, int(e[-1])
    predicted = np.where(e <= ceiling, 1 + slope * (e - 100), plateau)
    predicted[e <= 100] = e[e <= 100] / 100
    misfit = float(np.max(np.abs(gains / predicted - 1)))
    return ExposureResponse(
        ceiling=ceiling,
        ceiling_gain=round(plateau, 4),
        exposures=tuple(int(v) for v in e),
        gains=tuple(round(float(g), 4) for g in gains),
        misfit=round(misfit, 4),
        dropped=dropped,
    )


def failed_reading(first: np.ndarray, latest: np.ndarray, dark: np.ndarray, seconds: list[float]) -> str | None:
    """Why the latest scan of the measurement is not a real reading of the film, or None.

    `first` and `latest` are the (lines, pixels, 3) raw scans at exposure 100 and at the newest
    exposure; `seconds` the time each scan so far took, newest last. Some lamps cannot drive a
    long exposure: the unit then returns a flat, colourless image, quicker than a shorter
    exposure took, or stops answering altogether.
    """
    if len(seconds) > 2 and seconds[-1] < SLOWER * max(seconds[1:-1]):
        return f"it took {seconds[-1]:.1f} s, quicker than the {max(seconds[1:-1]):.1f} s of a shorter exposure"
    pair = signal_above_dark([first, latest], dark)
    usable = ~np.isnan(pair).any(axis=0) & (pair[0] > 0)
    if usable.sum() >= 2:
        gains = pair[1, usable] / pair[0, usable]
        if gains.min() <= 0 or gains.max() / gains.min() > AGREE:
            return "its colours no longer follow the film (gains " + " ".join(f"{g:.2f}" for g in gains) + ")"
    return None


def signal_above_dark(raws: list[np.ndarray], dark: np.ndarray) -> np.ndarray:
    """(exposures, 3) median signal over the pixels no exposure clipped; NaN for a channel with
    too few of them. `raws` are (lines, pixels, 3) at the same window; `dark` is (pixels, 3)."""
    stack = np.stack(raws).astype(float)
    ok = (stack < CLIP).all(axis=0)
    out = np.full((len(raws), 3), np.nan)
    for c in range(3):
        mask = ok[..., c]
        if mask.mean() < 0.02:
            continue
        out[:, c] = [np.median(r[..., c][mask] - np.broadcast_to(dark[:, c], mask.shape)[mask]) for r in stack]
    return out

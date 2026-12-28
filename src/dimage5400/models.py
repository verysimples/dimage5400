"""The two scanners this driver runs, and what differs between them.

Both speak the same Avision-derived command set. The original Elite 5400 adds a flag byte to the
scan window (bit 0 moves the Grain Dissolver into the light path) and asks the host for the feed
motor's acceleration ramp at the start of every pass.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    vendor: str
    name: str
    vendor_id: int
    product_id: int
    sensor_pixels: int  # across the film, at 5400 dpi
    max_lines: int  # along the feed, at 5400 dpi
    # Window `bitset3` for the stationary focus reads.
    mode_focus_probe: int
    mode_focus_sweep: int
    focus_sweep_autofocus: int
    # Window flag byte on image and focus windows; the Grain Dissolver ORs in GRAIN_DISSOLVER.
    image_flags: int
    grain_dissolver: bool
    # The unit asks for the feed motor's ramp tables after SCAN (data type 0x6C).
    motor_ramps: bool
    # File-name stem of this model's calibration and profile under the data directory.
    data_stem: str
    # Window exposure past which signal stops rising, and the measured gain there relative to
    # exposure 100. Below 100 signal is proportional to exposure; between, linear.
    exposure_ceiling: int
    ceiling_gain: float
    # The sensor reads across the film right to left: images are flipped after correction.
    mirrored: bool = False
    # The unit exposes all three colours at the lowest of the window's three exposures.
    shared_exposure: bool = False
    # Whether a unit's own ceiling may be measured and used in place of `exposure_ceiling`.
    measured_ceiling: bool = True


GRAIN_DISSOLVER = 0x01

ELITE_5400_II = Model(
    vendor="Konica Minolta",
    name="DiMAGE Scan Elite 5400 II",
    vendor_id=0x132B,
    product_id=0x0012,
    sensor_pixels=5328,
    max_lines=7920,
    mode_focus_probe=0x90,
    mode_focus_sweep=0x14,
    focus_sweep_autofocus=3,
    image_flags=0x00,
    grain_dissolver=False,
    motor_ramps=False,
    data_stem="",
    exposure_ceiling=200,
    # The same within 2% with the original lamp and two LED conversions. The unit can lock up
    # well above this (seen after 394, and at 320 and 330), while the extra signal gains almost
    # nothing over film grain, so nothing measures or uses a higher setting.
    ceiling_gain=1.975,
    shared_exposure=True,
    measured_ceiling=False,
)

ELITE_5400 = Model(
    vendor="Minolta",
    name="DiMAGE Scan Elite 5400",
    vendor_id=0x0686,
    product_id=0x400E,
    sensor_pixels=5232,
    max_lines=7800,
    mode_focus_probe=0x00,
    mode_focus_sweep=0x08,
    focus_sweep_autofocus=1,
    image_flags=0x10,
    grain_dissolver=True,
    motor_ramps=True,
    data_stem="5400",
    # Clear film base, 675 dpi: 2.03-2.08 at 200, 3.02-3.15 at 300, 5.32-5.43 at 511.
    exposure_ceiling=511,
    ceiling_gain=5.36,
    mirrored=True,
)

MODELS = (ELITE_5400_II, ELITE_5400)

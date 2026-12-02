"""High-level control of the DiMAGE Scan Elite 5400 and 5400 II.

The unit returns sensor data untouched (flat shading, identity gamma and matrix are sent before
every scan), so every correction is done here, in floating point, from calibration lines this
module reads itself. The Elite 5400 keeps one calibration per Grain Dissolver position.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from dimage5400.models import ELITE_5400_II, GRAIN_DISSOLVER, Model
from dimage5400.paths import model_file, readable
from dimage5400.protocol import (
    DTC_DARK_CALIB,
    DTC_WHITE_CALIB,
    EXPOSURE_MAX,
    EXPOSURE_NOMINAL,
    IDENTITY_MATRIX,
    MODE_CALIB,
    MODE_CALIB_IR,
    MODE_IMAGE,
    OPTICAL_DPI,
    HolderState,
    Inquiry,
    Protocol,
    Window,
    flat_shading,
    linear_gamma,
)
from dimage5400.response import with_response
from dimage5400.transport import ScannerError, Transport

Progress = Callable[[float, str], None]

CALIB_LINES = 30

# Elite 5400 calibration window flags per Grain Dissolver position, (dark, white), as seen
# in USB traces. Bit 0 is the Grain Dissolver; the other bits are copied, not understood.
CALIB_FLAGS_5400 = {True: (0x11, 0x05), False: (0x10, 0x00)}


def default_calibration_path(model: Model = ELITE_5400_II, grain_dissolver: bool = False) -> Path:
    return model_file("calibration", ".npz", model, grain_dissolver)


# Exposures, besides nominal, at which the cycle also reads a dark line.
DARK_EXPOSURES = (200,)
# Focus motor travel swept on the 5400 II, one SEND per step.
FOCUS_MIN = -170
FOCUS_MAX = 165
# The Elite 5400 steps the motor itself, one position per line read, from this one down.
FOCUS_SWEEP_START = 170
FOCUS_SWEEP_LINES = 344
# Data type read after the Elite 5400's focus probe SCAN, instead of an image line.
DTC_FOCUS_PROBE = 0x10

SUPPORTED_DPI = (675, 1350, 2700, 5400)


class HolderRequired(ScannerError):
    pass


class HolderPresent(ScannerError):
    pass


class ScanStopped(InterruptedError):
    """The user stopped the scan. The unit finished the pass it had started, so it is in a known state."""


class HolderWaitStopped(InterruptedError):
    """The user stopped waiting for a holder. Nothing moved, so nothing needs undoing."""


@dataclass(frozen=True)
class Exposure:
    """Per-channel exposure in the unit's own scale (100 = nominal, 511 = maximum)."""

    r: int = EXPOSURE_NOMINAL
    g: int = EXPOSURE_NOMINAL
    b: int = EXPOSURE_NOMINAL
    ir: int = EXPOSURE_NOMINAL

    def clamp(self) -> "Exposure":
        def c(v: int) -> int:
            return max(1, min(EXPOSURE_MAX, int(round(v))))

        return Exposure(c(self.r), c(self.g), c(self.b), c(self.ir))

    @property
    def rgb(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)


@dataclass
class Calibration:
    """Per-pixel sensor response measured with no film in the light path, at full width.

    `white` and `dark` are (pixels, 3) means of CALIB_LINES lines; `ir_white`/`ir_dark` the
    same for the infrared line, read through all three colour rows.
    """

    exposure: Exposure
    white: np.ndarray
    dark: np.ndarray
    ir_white: np.ndarray | None = None
    ir_dark: np.ndarray | None = None
    white_noise: np.ndarray | None = None
    # Lamp-off darks at exposures above nominal, keyed by exposure: dark current grows with it.
    dark_by_exposure: dict[int, np.ndarray] = field(default_factory=dict)
    taken_at: float = field(default_factory=time.time)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            exposure=np.array([self.exposure.r, self.exposure.g, self.exposure.b, self.exposure.ir]),
            white=self.white,
            dark=self.dark,
            ir_white=self.ir_white if self.ir_white is not None else np.zeros(0),
            ir_dark=self.ir_dark if self.ir_dark is not None else np.zeros(0),
            taken_at=self.taken_at,
            **{f"dark_{e}": d for e, d in self.dark_by_exposure.items()},
        )

    @classmethod
    def load(cls, path) -> "Calibration":
        z = np.load(path)
        r, g, b, ir = (int(v) for v in z["exposure"])
        return cls(
            exposure=Exposure(r, g, b, ir),
            white=z["white"],
            dark=z["dark"],
            ir_white=z["ir_white"] if z["ir_white"].size else None,
            ir_dark=z["ir_dark"] if z["ir_dark"].size else None,
            taken_at=float(z["taken_at"]),
            dark_by_exposure={int(k[5:]): z[k] for k in z.files if k.startswith("dark_")},
        )


@dataclass
class RawScan:
    """Uncorrected sensor data: `rgb` (lines, pixels, 3) and `ir` (lines, pixels, 3), float32."""

    rgb: np.ndarray
    ir: np.ndarray | None
    window: Window
    exposure: Exposure
    focus: int | None
    info: bytes = b""
    model: Model = ELITE_5400_II


def _noop(_f: float, _p: str = "") -> None:
    pass


class Scanner:
    def __init__(self, transport: Transport) -> None:
        self.t = transport
        self.p = Protocol(transport)
        # The model's figures, with this unit's measured exposure response when there is one.
        self.model: Model = with_response(transport.model)
        self.inquiry: Inquiry | None = None
        # Keyed by Grain Dissolver position; the 5400 II has only False.
        self.calibrations: dict[bool, Calibration] = {}

    @property
    def calibration(self) -> Calibration | None:
        return self.calibrations.get(False)

    @calibration.setter
    def calibration(self, cal: Calibration | None) -> None:
        if cal is None:
            self.calibrations.pop(False, None)
        else:
            self.calibrations[False] = cal

    def calibration_for(self, grain_dissolver: bool) -> Calibration | None:
        return self.calibrations.get(grain_dissolver)

    @property
    def sensor_pixels(self) -> int:
        return self.model.sensor_pixels

    @property
    def max_lines(self) -> int:
        return self.model.max_lines

    def _gd_states(self) -> tuple[bool, ...]:
        return (False, True) if self.model.grain_dissolver else (False,)

    @classmethod
    def open(cls, *, reset: bool = False) -> "Scanner":
        s = cls(Transport.open(reset=reset))
        s.initialize()
        return s

    def close(self) -> None:
        self.t.close()

    def __enter__(self) -> "Scanner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- bring-up ---------------------------------------------------------------------------

    def wait_ready(self, timeout_s: float = 120.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.p.test_unit_ready()
                return
            except ScannerError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)

    def _tolerating_not_ready(self):
        """TEST UNIT READY that accepts ASC 80 02, which the unit reports until the cycle has run."""
        protocol = self.p
        saved = protocol.test_unit_ready

        def tur(timeout_s: float = 60.0) -> None:
            saved(timeout_s, accept_not_ready=True)

        class _Ctx:
            def __enter__(self_inner):
                self_inner.saved = protocol.test_unit_ready
                protocol.test_unit_ready = tur

            def __exit__(self_inner, *exc):
                protocol.test_unit_ready = self_inner.saved

        return _Ctx()

    def initialize(self, timeout_s: float = 60.0) -> None:
        """Wait out power-on initialization (firmware status 01), read the identity and, with the
        slot empty, run the calibration cycle the unit requires before it takes a holder."""
        deadline = time.monotonic() + timeout_s
        while self.p.firmware_status()[0] != 0x00:
            if time.monotonic() > deadline:
                raise ScannerError("scanner did not finish initializing")
            time.sleep(0.5)
        self.inquiry = self.p.inquiry()
        if self.p.holder().loaded:
            # The cycle needs an empty slot; reuse the last one taken this power-on or before.
            self.wait_ready(timeout_s)
            for gd in self._gd_states():
                path = readable(default_calibration_path(self.model, gd))
                if path is not None:
                    self.calibrations[gd] = Calibration.load(path)
            return
        with self._tolerating_not_ready():
            self.calibrate()

    def lamp_on(self) -> None:
        """Start-up lamp switch-on, for the empty-slot calibration cycle only.

        With a holder inside, the lamp comes on through a probe read instead: this command
        then stalls the unit.
        """
        self.p.set_focus(0)
        self.p.test_unit_ready()
        self.p.send_92()
        self.p.test_unit_ready()
        if self.model.motor_ramps:
            # The Elite 5400's start-up cycle.
            self.p.lamp_status()
            self.p.test_unit_ready()
            self.p.read_unknown_70()
            self.p.test_unit_ready()
            self.p.read_unknown_71()
            self.p.send_92()
            self.p.test_unit_ready()

    def park(self) -> None:
        """Return the carriage home; this also switches the lamp off."""
        self.p.test_unit_ready()
        self.p.go_home()
        self.p.test_unit_ready()

    def holder(self) -> HolderState:
        return self.p.holder()

    def wait_for_holder(self, *, timeout_s: float = 300.0, progress: Progress = _noop, cancel=None) -> HolderState:
        """Ask for the holder state twice a second until one is in and seated at a frame.

        The Elite 5400 pulls a holder in only while the host keeps asking; the
        5400 II takes it either way.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            # A long timeout on purpose: cancelling a read while the holder loads wedges the unit.
            state = self.p.holder(timeout_ms=300_000)
            if state.loaded and state.frame not in (0x00, 0x80):
                self.wait_ready()
                return state
            if cancel is not None and cancel.is_set():
                raise HolderWaitStopped("stopped waiting for the film holder")
            if time.monotonic() > deadline:
                raise HolderRequired("no film holder inserted")
            progress(0.0, "Insert the film holder")
            time.sleep(0.5)

    def select_frame(self, frame: int) -> HolderState:
        state = self.p.holder()
        if not state.loaded:
            raise HolderRequired("no film holder inserted")
        if not 1 <= frame <= state.frames:
            raise ValueError(f"frame {frame} outside 1..{state.frames}")
        self.p.test_unit_ready()
        self.p.move_to_frame(state, frame)
        self._wait_holder(frame)
        return self.p.holder()

    def eject(self) -> None:
        state = self.p.holder()
        if state.loaded:
            self.p.move_to_frame(state, 0xFF)

    def recover_after_stop(self, progress: Progress = _noop, timeout_s: float = 60.0) -> None:
        """Eject the holder and run the calibration cycle again, so the unit takes the holder back."""
        progress(0.0, "Ejecting")
        with self._tolerating_not_ready():
            if self.p.holder().loaded:
                self.p.test_unit_ready()
                self.eject()
            deadline = time.monotonic() + timeout_s
            while self.p.holder().loaded:
                if time.monotonic() > deadline:
                    raise ScannerError("the holder did not eject")
                time.sleep(1.0)
            self.calibrate(progress=progress)

    def _wait_holder(self, frame: int, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                self.p.test_unit_ready()
                if self.p.holder().frame == frame:
                    return
            except ScannerError:
                pass
            time.sleep(0.25)
        raise ScannerError(f"holder did not reach frame {frame}")

    # --- calibration ------------------------------------------------------------------------

    def _calib_window(self, exposure: Exposure, infrared: bool, flags: int | None = None) -> Window:
        """The 5400 II reads visible and infrared calibration separately (window modes 0x10 and
        0x11); the Elite 5400 always reads both, in image mode, with `flags` saying which."""
        if flags is not None:
            mode, ir_exposure = MODE_IMAGE, exposure.ir
        else:
            mode, ir_exposure = (MODE_CALIB_IR, exposure.ir) if infrared else (MODE_CALIB, 0)
        return Window(
            dpi=OPTICAL_DPI,
            x=0,
            y=0,
            width=self.sensor_pixels,
            length=1,
            pixels=self.sensor_pixels,
            lines=1,
            bits=12,
            infrared=infrared,
            exposure=exposure.rgb,
            ir_exposure=ir_exposure,
            mode=mode,
            bitset1=0x60,
            flags=flags or 0,
        )

    def read_calibration_lines(self, dtc: int, exposure: Exposure, infrared: bool, *, flags: int | None = None) -> np.ndarray:
        """Raw calibration lines: (CALIB_LINES, pixels, 3), or (CALIB_LINES, 2, pixels, 3) with IR,
        where index 0 of axis 1 is the infrared line."""
        self.p.set_window(self._calib_window(exposure, infrared, flags))
        self.p.test_unit_ready()
        if flags is not None:
            self.p.calib_format()
            self.p.test_unit_ready()
        n = CALIB_LINES * self.sensor_pixels * 3 * 2 * (2 if infrared else 1)
        data = np.frombuffer(self.p.read(dtc, n, timeout_ms=120_000), dtype="<u2").astype(np.float32)
        if infrared:
            return data.reshape(CALIB_LINES, 2, self.sensor_pixels, 3)
        return data.reshape(CALIB_LINES, self.sensor_pixels, 3)

    def calibrate(self, exposure: Exposure = Exposure(), *, progress: Progress = _noop) -> Calibration:
        """The start-up cycle: white and dark lines, visible and infrared, then park twice.

        The unit refuses a film holder until this cycle has run since power-on.
        """
        if self.p.holder().loaded:
            raise HolderPresent("remove the film holder before calibrating")
        exposure = exposure.clamp()
        self.lamp_on()
        progress(0.0, "Calibrating")
        if self.model.grain_dissolver:
            return self._calibrate_both(exposure, progress)
        white = self.read_calibration_lines(DTC_WHITE_CALIB, exposure, False)
        self.p.test_unit_ready()
        white_ir = self.read_calibration_lines(DTC_WHITE_CALIB, exposure, True)
        progress(0.5, "Calibrating")
        self.park()
        dark = self.read_calibration_lines(DTC_DARK_CALIB, exposure, False)
        self.p.test_unit_ready()
        dark_ir = self.read_calibration_lines(DTC_DARK_CALIB, exposure, True)
        extra_darks = {}
        for e in DARK_EXPOSURES:
            self.p.test_unit_ready()
            extra_darks[e] = self.read_calibration_lines(DTC_DARK_CALIB, Exposure(e, e, e, e), False).mean(0)
        self.park()
        self.p.go_home()
        self.p.test_unit_ready()
        progress(1.0, "Calibrating")
        self.calibration = Calibration(
            exposure=exposure,
            white=white.mean(0),
            dark=dark.mean(0),
            ir_white=white_ir[:, 0].mean(0),
            ir_dark=dark_ir[:, 0].mean(0),
            white_noise=white.std(0),
            dark_by_exposure=extra_darks,
        )
        self._save_calibration(False)
        return self.calibration

    def _calibrate_both(self, exposure: Exposure, progress: Progress) -> Calibration:
        """Calibration on the Elite 5400: dark then white lines with the Grain Dissolver in
        and out, all read with the lamp on and visible and infrared together, then one park."""
        lines: dict[tuple[str, bool], np.ndarray] = {}
        steps = [(kind, gd) for kind in ("dark", "white") for gd in (True, False)]
        for i, (kind, gd) in enumerate(steps):
            dark_flags, white_flags = CALIB_FLAGS_5400[gd]
            dtc, flags = (DTC_DARK_CALIB, dark_flags) if kind == "dark" else (DTC_WHITE_CALIB, white_flags)
            if i:
                self.p.test_unit_ready()
            lines[kind, gd] = self.read_calibration_lines(dtc, exposure, True, flags=flags)
            progress((i + 1) / len(steps), "Calibrating")
        self.park()
        for gd in (False, True):
            white, dark = lines["white", gd], lines["dark", gd]
            self.calibrations[gd] = Calibration(
                exposure=exposure,
                white=white[:, 1].mean(0),
                dark=dark[:, 1].mean(0),
                ir_white=white[:, 0].mean(0),
                ir_dark=dark[:, 0].mean(0),
                white_noise=white[:, 1].std(0),
            )
            self._save_calibration(gd)
        return self.calibrations[False]

    def _save_calibration(self, grain_dissolver: bool) -> None:
        try:
            self.calibrations[grain_dissolver].save(default_calibration_path(self.model, grain_dissolver))
        except OSError:
            pass

    # --- scanning ---------------------------------------------------------------------------

    def frame_window(
        self,
        dpi: int,
        *,
        x: int = 0,
        y: int = 0,
        width: int | None = None,
        length: int | None = None,
        exposure: Exposure = Exposure(),
        infrared: bool = True,
        grain_dissolver: bool = False,
    ) -> Window:
        """A window in 1/5400 inch units, sized to whole output pixels at `dpi`; full width and
        length when not given.

        Moving scans always read infrared: a visible-only moving scan stalls the unit (IR is
        dropped only on stationary focus reads). Callers that do not want IR discard it.
        """
        if grain_dissolver and not self.model.grain_dissolver:
            raise ValueError(f"the {self.model.name} has no Grain Dissolver")
        width = self.sensor_pixels if width is None else width
        length = self.max_lines if length is None else length
        if dpi not in SUPPORTED_DPI:
            raise ValueError(f"dpi {dpi} not in {SUPPORTED_DPI}")
        step = OPTICAL_DPI // dpi
        # Window edges and sizes sit on 16-unit boundaries; the unit accepts nothing finer.
        x, y = (v // 16 * 16 for v in (x, y))
        width = max(16, width // (16 * step) * 16 * step)
        length = max(16, length // (16 * step) * 16 * step)
        width = min(width, self.sensor_pixels - x)
        exposure = exposure.clamp()
        return Window(
            dpi=dpi,
            x=x,
            y=y,
            width=width,
            length=length,
            pixels=width // step,
            lines=length // step,
            infrared=True,
            exposure=exposure.rgb,
            ir_exposure=exposure.ir,
            mode=MODE_IMAGE,
            flags=self.model.image_flags | (GRAIN_DISSOLVER if grain_dissolver else 0),
        )

    def _prepare(self, window: Window) -> None:
        self.p.test_unit_ready()
        self.p.set_window(window)
        self.p.lamp_status()
        self.p.calib_format()
        dark, gain = flat_shading(window.pixels)
        self.p.send_shading(dark, gain)
        self.p.send_color_matrix(IDENTITY_MATRIX)
        self.p.send_gamma(linear_gamma())
        self.p.send_color_matrix(IDENTITY_MATRIX)

    def scan(self, window: Window, *, focus: int | None = None, progress: Progress = _noop, cancel=None) -> RawScan:
        if focus is not None:
            self.p.test_unit_ready()
            self.p.set_focus(focus if focus != 0 else 1)
        self._prepare(window)
        bytes_per_line = window.pixels * 3 * 2 * (2 if window.infrared else 1)
        lines_per_read = max(1, (1 << 16) // bytes_per_line)
        out = np.empty((window.lines, bytes_per_line // 2), dtype=np.uint16)
        stopping = False
        self.p.reserve()
        try:
            self.p.start_scan()
            info = self._after_scan_command()
            done = 0
            while done < window.lines:
                # A stop reads the pass out to its end and discards it: releasing the unit with
                # lines still queued is what locks it up.
                stopping = stopping or (cancel is not None and cancel.is_set())
                n = min(lines_per_read, window.lines - done)
                chunk = self.p.read_image(n * bytes_per_line)
                if not stopping:
                    out[done : done + n] = np.frombuffer(chunk, dtype="<u2").reshape(n, -1)
                done += n
                progress(done / window.lines, "Stopping" if stopping else "Scanning")
        finally:
            self.p.release()
            self.park()
        if stopping:
            raise ScanStopped("scan stopped")
        if window.infrared:
            planes = out.reshape(window.lines, 2, window.pixels, 3).astype(np.float32)
            exposure = _exposure_of(window)
            return RawScan(
                rgb=planes[:, 1], ir=planes[:, 0], window=window, exposure=exposure, focus=focus, info=info, model=self.model
            )
        rgb = out.reshape(window.lines, window.pixels, 3).astype(np.float32)
        return RawScan(rgb=rgb, ir=None, window=window, exposure=_exposure_of(window), focus=focus, info=info, model=self.model)

    def _after_scan_command(self) -> bytes:
        """The 5400 II reports the pass; the Elite 5400 asks for its feed motor ramps instead."""
        if self.model.motor_ramps:
            self.p.test_unit_ready()
            self.p.send_motor_ramps()
            return b""
        return self.p.scan_info()

    # --- focus ------------------------------------------------------------------------------

    def focus_sweep(
        self,
        *,
        x: int,
        y: int,
        width: int = 1072,
        exposure: Exposure = Exposure(),
        progress: Progress = _noop,
        cancel=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The in-place sweep, command for command as seen in USB traces: the film stays put while
        the focus motor steps through its travel and one 5400 dpi line is read per step.

        The probe read lights and settles the lamp. Returns (positions, lines (steps, width, 3)).
        """
        if self.model.motor_ramps:
            return self._focus_sweep_5400(x=x, y=y, width=width, progress=progress, cancel=cancel)
        positions = np.arange(FOCUS_MIN, FOCUS_MAX + 1)
        width = width // 16 * 16
        base = Window(
            dpi=OPTICAL_DPI,
            x=x // 16 * 16,
            y=y // 16 * 16,
            width=width,
            length=1,
            pixels=width,
            lines=len(positions),
            infrared=False,
            ir_exposure=0,
            exposure=exposure.clamp().rgb,
        )
        line_bytes = width * 3 * 2
        self.p.test_unit_ready()
        self.p.set_focus(FOCUS_MIN)
        self._prepare(replace(base, mode=self.model.mode_focus_probe))
        self.p.reserve()
        try:
            self.p.start_scan()
            self.p.read_image(line_bytes)
        finally:
            self.p.release()
        self.p.test_unit_ready()
        self.p.set_window(
            replace(base, mode=self.model.mode_focus_sweep, bitset2=0x02, autofocus=self.model.focus_sweep_autofocus)
        )
        self.p.lamp_status()
        self.p.reserve()
        lines = np.empty((len(positions), width, 3), dtype=np.float32)
        try:
            self.p.start_scan()
            self.p.scan_info()
            stopping = False
            for i, pos in enumerate(positions):
                stopping = stopping or (cancel is not None and cancel.is_set())
                if i:
                    self.p.test_unit_ready()
                    self.p.set_focus(int(pos))
                lines[i] = np.frombuffer(self.p.read_image(line_bytes), dtype="<u2").reshape(width, 3)
                progress((i + 1) / len(positions), "Stopping" if stopping else "Focusing")
        finally:
            self.p.release()
            # Return the motor to 0 before parking; a 0 sent after parking ejects the holder.
            self.p.test_unit_ready()
            self.p.set_focus(0)
            self.p.go_home()
            self.p.test_unit_ready()
        if stopping:
            raise ScanStopped("focus stopped")
        return positions, lines

    def _focus_sweep_5400(
        self, *, x: int, y: int, width: int, progress: Progress = _noop, cancel=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The Elite 5400's sweep, as seen in USB traces: the motor starts at FOCUS_SWEEP_START and
        the unit steps it down one position per line of a single 8-bit read, film in place.

        Exposures are the fixed focus exposures seen in USB traces; the sweep never uses the Grain Dissolver.
        """
        width = width // 16 * 16
        n = FOCUS_SWEEP_LINES
        positions = FOCUS_SWEEP_START - np.arange(n)
        base = Window(
            dpi=OPTICAL_DPI,
            x=x // 16 * 16,
            y=y // 16 * 16,
            width=width,
            length=0,
            pixels=width,
            lines=n,
            bits=8,
            infrared=False,
            ir_exposure=0,
            exposure=(100, 250, 350),
            mode=self.model.mode_focus_probe,
            flags=self.model.image_flags,
        )
        line_bytes = width * 3
        self.p.test_unit_ready()
        self.p.set_focus(FOCUS_SWEEP_START)
        self.p.test_unit_ready()
        self._prepare(base)
        lines = np.empty((n, width, 3), dtype=np.float32)
        stopping = False
        self.p.reserve()
        try:
            self.p.start_scan()
            self.p.read(DTC_FOCUS_PROBE, 0x100)
            self.p.set_window(
                replace(base, mode=self.model.mode_focus_sweep, bitset2=0x02, autofocus=self.model.focus_sweep_autofocus)
            )
            self.p.start_scan()
            self._after_scan_command()
            per_read = max(1, (1 << 16) // line_bytes)
            done = 0
            while done < n:
                stopping = stopping or (cancel is not None and cancel.is_set())
                k = min(per_read, n - done)
                chunk = self.p.read_image(k * line_bytes)
                lines[done : done + k] = np.frombuffer(chunk, dtype=np.uint8).reshape(k, width, 3)
                done += k
                progress(done / n, "Stopping" if stopping else "Focusing")
        finally:
            self.p.release()
            self.p.test_unit_ready()
            self.p.set_focus(0)
            self.p.go_home()
            self.p.test_unit_ready()
        if stopping:
            raise ScanStopped("focus stopped")
        return positions, lines

    def autofocus(
        self, *, x: int, y: int, exposure: Exposure = Exposure(), progress: Progress = _noop, cancel=None
    ) -> tuple[int, list[tuple[int, float]]]:
        """In-place focus sweep around (x, y) in 1/5400 inch: the best motor position and the
        (position, sharpness) curve, for display."""
        width = 1072
        left = max(0, min(self.sensor_pixels - width, x - width // 2))
        positions, lines = self.focus_sweep(x=left, y=y, width=width, exposure=exposure, progress=progress, cancel=cancel)
        curve = line_sharpness(lines[..., 1])
        smoothed = np.convolve(np.pad(curve, 4, mode="edge"), np.ones(9) / 9, mode="valid")
        samples = [(int(p), float(v)) for p, v in zip(positions, smoothed, strict=True)]
        return _parabola_peak(samples), samples


def _exposure_of(window: Window) -> Exposure:
    r, g, b = window.exposure
    return Exposure(r, g, b, window.ir_exposure)


def line_sharpness(green_lines: np.ndarray) -> np.ndarray:
    """Band-pass gradient energy per line, in log space: (steps, width) -> (steps,).

    A 3-pixel box before a 3-pixel difference keeps the detail that defocus removes and drops
    the single-pixel noise that otherwise swamps it; log space makes it independent of
    exposure and film density.
    """
    g = np.log(np.maximum(green_lines, 1.0))
    k = np.ones(3) / 3
    boxed = np.stack([np.convolve(row, k, mode="valid") for row in g])
    d = boxed[:, 3:] - boxed[:, :-3]
    return np.mean(d * d, axis=1)


def _parabola_peak(samples: list[tuple[int, float]]) -> int:
    i = int(np.argmax([v for _, v in samples]))
    if 0 < i < len(samples) - 1:
        (x0, y0), (x1, y1), (x2, y2) = samples[i - 1 : i + 2]
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if denom:
            a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
            if a < 0:
                return int(round(-b / (2 * a)))
    return samples[i][0]

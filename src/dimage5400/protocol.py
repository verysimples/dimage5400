"""Command set of the DiMAGE Scan Elite 5400 and 5400 II (Avision SCSI dialect, Minolta extensions).

Field layouts come from USB traces of existing scanning software; names follow SANE's avision
backend where the two agree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from dimage5400.transport import DeviceBusy, ScannerError, Transport

OP_TEST_UNIT_READY = 0x00
OP_INQUIRY = 0x12
OP_RESERVE = 0x16
OP_RELEASE = 0x17
OP_SCAN = 0x1B
OP_SET_WINDOW = 0x24
OP_READ = 0x28
OP_SEND = 0x2A
OP_OBJECT_POSITION = 0x31

DTC_IMAGE = 0x00
DTC_CALIB_FORMAT = 0x60
DTC_WHITE_CALIB = 0x62
DTC_DARK_CALIB = 0x66
DTC_SCAN_INFO = 0x6C
DTC_GAMMA = 0x81
DTC_SHADING = 0x82
DTC_COLOR_MATRIX = 0x83
DTC_FILM_HOLDER = 0x87
DTC_FOCUS = 0x88
DTC_FIRMWARE = 0x90
DTC_UNKNOWN_92 = 0x92
DTC_LAMP = 0xA0
# Elite 5400 only, read once in the start-up cycle. Their contents are not used here.
DTC_UNKNOWN_70 = 0x70
DTC_UNKNOWN_71 = 0x71

# Read data-type qualifier the unit expects on every READ.
READ_QUALIFIER = 0x0A0D

OPTICAL_DPI = 5400
SENSOR_PIXELS = 5328  # across the film, at OPTICAL_DPI
MAX_LINES = 7920  # along the feed, at OPTICAL_DPI

# Window `bitset3` values seen per scan kind.
MODE_IMAGE = 0x01
MODE_CALIB = 0x10
MODE_CALIB_IR = 0x11
MODE_FOCUS_SWEEP = 0x14
MODE_FOCUS_PROBE = 0x90

EXPOSURE_NOMINAL = 100
EXPOSURE_MAX = 511

HOLDER_EMPTY = 0xFF
HOLDER_35MM = 0x02
HOLDER_SLIDE = 0x03
HOLDER_NAMES = {0x01: "APS", 0x02: "35mm film", 0x03: "slide mount", 0xFF: "none"}


def _be(value: int, n: int) -> bytes:
    return int(value).to_bytes(n, "big")


def read_cdb(dtc: int, length: int, qualifier: int = READ_QUALIFIER) -> bytes:
    return bytes([OP_READ, 0, dtc, 0]) + _be(qualifier, 2) + _be(length, 3) + b"\0"


def send_cdb(dtc: int, length: int, qualifier: int = 0) -> bytes:
    return bytes([OP_SEND, 0, dtc, 0]) + _be(qualifier, 2) + _be(length, 3) + b"\0"


@dataclass(frozen=True)
class Window:
    """One scan window. Positions and sizes are in 1/5400 inch; `lines` and `pixels` are at `dpi`."""

    dpi: int
    x: int
    y: int
    width: int
    length: int
    pixels: int
    lines: int
    bits: int = 16
    infrared: bool = True
    exposure: tuple[int, int, int] = (EXPOSURE_NOMINAL,) * 3
    ir_exposure: int = EXPOSURE_NOMINAL
    mode: int = MODE_IMAGE
    bitset1: int = 0x61
    bitset2: int = 0x00
    autofocus: int = 0
    # Elite 5400 only: 0x10 on image and focus windows, bit 0 for the Grain Dissolver.
    flags: int = 0x00

    def encode(self) -> bytes:
        bytes_per_sample = 2 if self.bits > 8 else 1
        line_width = self.pixels * 3 * bytes_per_sample
        r, g, b = (max(0, min(EXPOSURE_MAX, int(e))) for e in self.exposure)
        desc = (
            bytes([0, 0])
            + _be(self.dpi, 2)
            + _be(self.dpi, 2)
            + _be(self.x, 4)
            + _be(self.y, 4)
            + _be(self.width, 4)
            + _be(self.length, 4)
            + bytes([0x80, 0x80, 0x80, 0x05, self.bits, 0x00, 0x7F, 0x03])
            + bytes(10)
            + bytes([0xFF, 0x14])
        )
        vendor = (
            bytes([self.bitset1, 0xFF, 0x00])
            + _be(line_width & 0xFFFF, 2)
            + _be(self.lines & 0xFFFF, 2)
            + bytes([self.bitset2, self.ir_exposure if self.infrared else 0])
            + _be(r, 2)
            + _be(g, 2)
            + _be(b, 2)
            + bytes([self.mode, self.autofocus, line_width >> 16, self.lines >> 16, 0, self.flags, 0])
        )
        out = bytes(6) + _be(0x0B33, 2) + desc + vendor
        assert len(out) == 72, len(out)
        return out


@dataclass
class Inquiry:
    raw: bytes
    vendor: str = field(init=False)
    product: str = field(init=False)
    revision: str = field(init=False)

    def __post_init__(self) -> None:
        ident = self.raw[8:32].decode("ascii", "replace")
        # The 5400 II's 14-letter vendor overruns the standard 8-byte field into the product
        # field; the Elite 5400 keeps to the standard fields.
        self.vendor, _, product = ident.partition("  ")
        self.product = product.strip()
        if not self.product:
            self.vendor, self.product = ident[:8].strip(), ident[8:].strip()
        self.revision = self.raw[32:36].decode("ascii", "replace")

    @property
    def max_pixels(self) -> int:
        return int.from_bytes(self.raw[81:83], "big")

    @property
    def max_lines(self) -> int:
        return int.from_bytes(self.raw[83:85], "big")

    @property
    def optical_dpi(self) -> int:
        return int.from_bytes(self.raw[89:91], "big")


@dataclass(frozen=True)
class HolderState:
    holder: int
    frame: int
    frames: int
    raw: bytes

    @property
    def name(self) -> str:
        return HOLDER_NAMES.get(self.holder, f"unknown ({self.holder:#04x})")

    @property
    def loaded(self) -> bool:
        return self.holder != HOLDER_EMPTY


@dataclass(frozen=True)
class CalibFormat:
    pixels: int
    bytes_per_channel: int
    lines: int
    flags: int
    analog_gain: tuple[int, int, int]
    raw: bytes


class Protocol:
    def __init__(self, transport: Transport) -> None:
        self.t = transport

    def test_unit_ready(self, timeout_s: float = 60.0, *, accept_not_ready: bool = False) -> None:
        """Wait while the unit reports BUSY or ASC 80 02 (mechanism still moving), polling once a
        second. `accept_not_ready` returns on 80 02 instead, which the unit reports until the
        start-up calibration cycle has run."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.t.command(bytes([OP_TEST_UNIT_READY]), timeout_ms=15_000)
                return
            except DeviceBusy:
                if time.monotonic() > deadline:
                    raise
            except ScannerError as exc:
                if exc.asc != (0x80, 0x02) or time.monotonic() > deadline:
                    raise
                if accept_not_ready:
                    return
            time.sleep(1.0)

    def inquiry(self) -> Inquiry:
        return Inquiry(self.t.command(bytes([OP_INQUIRY, 0, 0, 0, 0x60, 0]), data_in=0x60, timeout_ms=3000))

    def read(self, dtc: int, length: int, *, timeout_ms: int = 30_000) -> bytes:
        return self.t.command(read_cdb(dtc, length), data_in=length, timeout_ms=timeout_ms)

    def send(self, dtc: int, data: bytes, qualifier: int = 0) -> None:
        self.t.command(send_cdb(dtc, len(data), qualifier), data_out=data)

    def firmware_status(self) -> bytes:
        """Byte 0 is 01 while the unit initializes after power-on, 00 once ready.

        SEND with this data type is the flash updater; this driver never issues it.
        """
        return self.read(DTC_FIRMWARE, 8)

    def holder(self, *, timeout_ms: int = 30_000) -> HolderState:
        try:
            raw = self.read(DTC_FILM_HOLDER, 8, timeout_ms=timeout_ms)
        except ScannerError as exc:
            # ASC 80 05 is a one-shot notice that the holder changed; the next read answers.
            if exc.asc != (0x80, 0x05):
                raise
            raw = self.read(DTC_FILM_HOLDER, 8, timeout_ms=timeout_ms)
        return HolderState(holder=raw[0], frame=raw[1], frames=raw[2], raw=raw)

    def move_to_frame(self, state: HolderState, frame: int) -> None:
        """Send the holder record back with a new frame number; 0xFF parks the holder."""
        raw = bytearray(state.raw)
        raw[1] = frame
        self.send(DTC_FILM_HOLDER, bytes(raw))

    def set_focus(self, position: int) -> None:
        """Focus motor position, sign-magnitude: byte 0 bit 7 marks a negative value."""
        magnitude = min(abs(int(position)), 0xFF)
        self.send(DTC_FOCUS, bytes([0x80 if position < 0 else 0x00, magnitude]) + bytes(6))

    def send_92(self, data: bytes = bytes(8)) -> None:
        self.send(DTC_UNKNOWN_92, data)

    def lamp_status(self) -> bool:
        return self.read(DTC_LAMP, 1)[0] == 0x01

    def set_window(self, window: Window) -> None:
        self.t.command(bytes([OP_SET_WINDOW, 0, 0, 0, 0, 0, 0, 0, 72, 0]), data_out=window.encode())

    def calib_format(self) -> CalibFormat:
        raw = self.read(DTC_CALIB_FORMAT, 32)
        return CalibFormat(
            pixels=int.from_bytes(raw[0:2], "big"),
            bytes_per_channel=raw[2],
            lines=raw[3],
            flags=raw[4],
            analog_gain=(raw[6], raw[7], raw[8]),
            raw=raw,
        )

    def send_shading(self, dark: list[bytes], gain: list[bytes]) -> None:
        for q, table in ((3, dark[0]), (4, dark[1]), (5, dark[2]), (0, gain[0]), (1, gain[1]), (2, gain[2])):
            self.send(DTC_SHADING, table, qualifier=q)

    def send_gamma(self, tables: list[bytes]) -> None:
        for q, table in enumerate(tables):
            self.send(DTC_GAMMA, table, qualifier=q)

    def send_color_matrix(self, matrix: bytes) -> None:
        self.send(DTC_COLOR_MATRIX, matrix)

    def reserve(self) -> None:
        self.t.command(bytes([OP_RESERVE]))

    def release(self) -> None:
        self.t.command(bytes([OP_RELEASE]))

    def start_scan(self) -> None:
        self.t.command(bytes([OP_SCAN, 0, 0, 0, 0x01, 0x80]), timeout_ms=60_000)

    def scan_info(self) -> bytes:
        return self.read(DTC_SCAN_INFO, 24)

    def send_motor_ramps(self) -> None:
        """Answer the Elite 5400's two requests for the feed motor's ramp tables after SCAN.

        Each SCAN_INFO read names the table it wants (length in bytes 0-1) and the step
        intervals it ramps between (start and plateau in bytes 12-15).
        """
        for q in (0, 1):
            info = self.scan_info()
            self.send(DTC_SCAN_INFO, motor_ramp(info), qualifier=q)

    def read_unknown_70(self) -> bytes:
        return self.read(DTC_UNKNOWN_70, 16)

    def read_unknown_71(self) -> bytes:
        return self.read(DTC_UNKNOWN_71, 0xAD2)

    def read_image(self, length: int, *, timeout_ms: int = 60_000) -> bytes:
        return self.t.command(read_cdb(DTC_IMAGE, length), data_in=length, timeout_ms=timeout_ms)

    def go_home(self) -> None:
        self.t.command(bytes([OP_OBJECT_POSITION, 0x02]), timeout_ms=60_000)


# Feed motor ramps the Elite 5400 asks for, from USB traces of existing scanning software: step intervals falling from
# start to plateau, as offsets above the plateau, keyed by (start - plateau, table length).
# Run-length encoded (offset, count); the last entry, one below the plateau, ends the table.
# fmt: off
_RAMPS_RLE: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    (16, 220): ((16, 1), (15, 1), (14, 5), (13, 4), (12, 5), (11, 5), (10, 6), (9, 6), (8, 7), (7, 8), (6, 9),
                (5, 11), (4, 12), (3, 16), (2, 21), (1, 33), (0, 69), (-1, 1)),
    (16, 252): ((16, 1), (15, 2), (14, 5), (13, 5), (12, 5), (11, 6), (10, 7), (9, 7), (8, 8), (7, 9), (6, 11),
                (5, 12), (4, 14), (3, 18), (2, 25), (1, 37), (0, 79), (-1, 1)),
    (64, 220): ((64, 1), (62, 1), (60, 1), (59, 1), (58, 1), (56, 1), (55, 1), (54, 1), (53, 1), (51, 1), (50, 1),
                (49, 1), (48, 1), (47, 1), (46, 1), (45, 1), (44, 1), (43, 1), (42, 1), (41, 1), (40, 1), (39, 1),
                (38, 1), (37, 2), (36, 1), (35, 1), (34, 1), (33, 2), (32, 1), (31, 1), (30, 2), (29, 1), (28, 2),
                (27, 2), (26, 1), (25, 2), (24, 2), (23, 2), (22, 2), (21, 2), (20, 2), (19, 2), (18, 2), (17, 3),
                (16, 3), (15, 2), (14, 3), (13, 4), (12, 3), (11, 4), (10, 4), (9, 4), (8, 5), (7, 6), (6, 6), (5, 8),
                (4, 9), (3, 11), (2, 15), (1, 23), (0, 50), (-1, 1)),
    (64, 236): ((64, 1), (62, 1), (60, 1), (59, 1), (58, 1), (57, 1), (56, 1), (54, 1), (53, 1), (52, 1), (51, 1),
                (50, 1), (49, 1), (48, 1), (47, 1), (46, 1), (45, 1), (44, 1), (43, 1), (42, 1), (41, 1), (40, 2),
                (39, 1), (38, 1), (37, 1), (36, 2), (35, 1), (34, 1), (33, 2), (32, 1), (31, 2), (30, 1), (29, 2),
                (28, 2), (27, 1), (26, 2), (25, 2), (24, 2), (23, 2), (22, 2), (21, 2), (20, 2), (19, 3), (18, 2),
                (17, 3), (16, 3), (15, 3), (14, 3), (13, 4), (12, 3), (11, 4), (10, 5), (9, 5), (8, 5), (7, 6),
                (6, 7), (5, 8), (4, 10), (3, 12), (2, 16), (1, 25), (0, 53), (-1, 1)),
    (64, 252): ((64, 1), (62, 1), (61, 1), (59, 1), (58, 1), (57, 1), (56, 1), (55, 1), (54, 1), (53, 1), (52, 1),
                (51, 1), (50, 1), (49, 1), (48, 1), (47, 1), (46, 1), (45, 1), (44, 1), (43, 1), (42, 2), (41, 1),
                (40, 1), (39, 1), (38, 2), (37, 1), (36, 2), (35, 1), (34, 1), (33, 2), (32, 2), (31, 1), (30, 2),
                (29, 2), (28, 1), (27, 2), (26, 2), (25, 2), (24, 2), (23, 2), (22, 3), (21, 2), (20, 2), (19, 3),
                (18, 3), (17, 2), (16, 4), (15, 3), (14, 3), (13, 4), (12, 4), (11, 4), (10, 5), (9, 5), (8, 6),
                (7, 6), (6, 8), (5, 8), (4, 11), (3, 13), (2, 17), (1, 26), (0, 57), (-1, 1)),
}
# fmt: on


def _ramp_offsets(span: int, length: int) -> list[int]:
    rle = _RAMPS_RLE.get((span, length))
    if rle is not None:
        return [v for v, n in rle for _ in range(n)]
    # A size not in the recorded set: stretch the nearest recorded shape, scaled to the span.
    near_span, near_len = min(_RAMPS_RLE, key=lambda k: (abs(k[0] - span), abs(k[1] - length)))
    ref = _ramp_offsets(near_span, near_len)[:-1]
    body = [int(ref[min(len(ref) - 1, i * len(ref) // (length - 1))] * span / near_span) for i in range(length - 1)]
    return body + [-1]


def motor_ramp(info: bytes) -> bytes:
    """The ramp table a SCAN_INFO block asks for."""
    length = int.from_bytes(info[0:2], "big")
    start = int.from_bytes(info[12:14], "big")
    plateau = int.from_bytes(info[14:16], "big")
    return bytes(max(0, min(0xFE, plateau + v)) for v in _ramp_offsets(start - plateau, length))


# Identity tables: the unit returns sensor data untouched, and all correction happens on the host.
def flat_shading(pixels: int) -> tuple[list[bytes], list[bytes]]:
    dark = [bytes(pixels * 2)] * 3
    gain = [b"\x00\x40" * pixels] * 3
    return dark, gain


def linear_gamma() -> list[bytes]:
    table = bytes(i // 4 for i in range(1024))
    return [table] * 3


IDENTITY_MATRIX = bytes.fromhex("0400 0000 0000 0000 0400 0000 0000 0000 0400")

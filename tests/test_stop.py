import threading

import numpy as np
import pytest

from dimage5400.models import ELITE_5400_II
from dimage5400.protocol import Window
from dimage5400.scanner import Scanner, ScanStopped


class _FakeProtocol:
    def __init__(self, cancel: threading.Event, stop_after_reads: int) -> None:
        self.log: list[str] = []
        self.cancel = cancel
        self.stop_after = stop_after_reads
        self.reads = 0

    def __getattr__(self, name):
        def record(*_args, **_kwargs):
            self.log.append(name)
            if name == "calib_format":
                return None
            if name == "scan_info":
                return b"\0" * 24
            return None

        return record

    def read_image(self, length: int) -> bytes:
        self.reads += 1
        self.log.append("read_image")
        if self.reads == self.stop_after:
            self.cancel.set()
        return bytes(length)


def _scanner(protocol: _FakeProtocol) -> Scanner:
    s = Scanner.__new__(Scanner)
    s.p = protocol
    s.t = None
    s.model = ELITE_5400_II
    s.calibrations = {}
    return s


def test_a_stop_reads_the_pass_to_its_end_before_releasing() -> None:
    cancel = threading.Event()
    p = _FakeProtocol(cancel, stop_after_reads=2)
    window = Window(dpi=5400, x=0, y=0, width=1024, length=40, pixels=1024, lines=40)
    phases: list[str] = []
    with pytest.raises(ScanStopped):
        _scanner(p).scan(window, progress=lambda _f, phase="": phases.append(phase), cancel=cancel)
    lines_per_read = max(1, (1 << 16) // (1024 * 12))
    assert p.reads == -(-40 // lines_per_read)
    last_read = len(p.log) - 1 - p.log[::-1].index("read_image")
    assert p.log.index("release") > last_read
    assert p.log[-2:] == ["go_home", "test_unit_ready"]
    assert phases[0] == "Scanning" and phases[-1] == "Stopping"


def test_a_scan_with_no_stop_returns_the_image() -> None:
    p = _FakeProtocol(threading.Event(), stop_after_reads=10_000)
    window = Window(dpi=5400, x=0, y=0, width=64, length=8, pixels=64, lines=8)
    raw = _scanner(p).scan(window)
    assert raw.rgb.shape == (8, 64, 3) and raw.ir.shape == (8, 64, 3)
    assert np.all(raw.rgb == 0)

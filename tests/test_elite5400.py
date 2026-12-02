"""What the original Elite 5400 adds: the window flag byte, motor ramps, per-model data files."""

from pathlib import Path

from dimage5400 import paths
from dimage5400.models import ELITE_5400, ELITE_5400_II
from dimage5400.protocol import Window, motor_ramp
from dimage5400.scanner import Scanner

# A SCAN_INFO block from a 2700 dpi preview and the ramp table sent in reply, from a USB trace; this one
# carries no start kick, so every byte is the ramp itself.
INFO = bytes.fromhex("00fc000100008556003252d0005800180002000000000000")
SENT = bytes.fromhex(
    "585655535251504f4e4d4c4b4a49484746454443424241403f3e3e3d3c3c3b3a3939383837363635353433333232"
    "313130302f2f2e2e2e2d2d2c2c2b2b2b2a2a2a292928282828272727262626252525252424242423232323222222"
    "222221212121212020202020201f1f1f1f1f1f1e1e1e1e1e1e1e1e1d1d1d1d1d1d1d1d1c1c1c1c1c1c1c1c1c1c1c"
    "1b1b1b1b1b1b1b1b1b1b1b1b1b1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a19191919191919191919191919191919"
    "19191919191919191919181818181818181818181818181818181818181818181818181818181818181818181818"
    "18181818181818181818181818181818181818181817"
)


def test_the_ramp_matches_the_recorded_table() -> None:
    assert motor_ramp(INFO) == SENT


def test_an_unrecorded_ramp_size_still_runs_from_start_to_plateau() -> None:
    info = bytearray(INFO)
    info[0:2] = (240).to_bytes(2, "big")
    table = motor_ramp(bytes(info))
    assert len(table) == 240
    assert table[0] == 0x58 and table[-2] == 0x18 and table[-1] == 0x17
    assert all(a >= b for a, b in zip(table, table[1:], strict=False))


def test_the_flag_byte_sits_second_from_the_end_of_the_window() -> None:
    w = Window(dpi=675, x=0, y=0, width=5232, length=7800, pixels=654, lines=975, flags=0x11)
    raw = w.encode()
    assert raw[70] == 0x11 and raw[71] == 0
    assert Window(dpi=675, x=0, y=0, width=16, length=16, pixels=2, lines=2).encode()[70] == 0


class _Transport:
    def __init__(self, model) -> None:
        self.model = model


def test_frame_windows_carry_the_grain_dissolver_bit_only_when_asked() -> None:
    s = Scanner(_Transport(ELITE_5400))
    assert s.frame_window(675).flags == 0x10
    assert s.frame_window(675, grain_dissolver=True).flags == 0x11


def test_the_5400_ii_refuses_the_grain_dissolver() -> None:
    s = Scanner(_Transport(ELITE_5400_II))
    assert s.frame_window(675).flags == 0
    try:
        s.frame_window(675, grain_dissolver=True)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_each_model_and_grain_dissolver_position_has_its_own_files(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    assert paths.model_file("film_profile", ".npy", ELITE_5400_II) == tmp_path / "film_profile.npy"
    assert paths.model_file("film_profile", ".npy", ELITE_5400) == tmp_path / "film_profile-5400.npy"
    assert paths.model_file("calibration", ".npz", ELITE_5400, True) == tmp_path / "calibration-5400-gd.npz"


def test_the_5400_keeps_gaining_past_the_5400_ii_ceiling() -> None:
    from dimage5400.process import exposure_gain
    from dimage5400.workflow import _exposure_for_gain

    assert exposure_gain(511, ELITE_5400) == 5.36
    assert exposure_gain(511, ELITE_5400_II) == exposure_gain(200, ELITE_5400_II)
    assert _exposure_for_gain(4.0, ELITE_5400) > 350
    assert _exposure_for_gain(4.0, ELITE_5400_II) == 200


class _HolderSequence:
    """Answers holder reads from a script of (holder, frame) states; the last one repeats."""

    def __init__(self, states) -> None:
        self.states = list(states)
        self.reads = 0

    def holder(self, *, timeout_ms: int = 30_000):
        from dimage5400.protocol import HolderState

        holder, frame = self.states[min(self.reads, len(self.states) - 1)]
        self.reads += 1
        return HolderState(holder=holder, frame=frame, frames=6, raw=bytes([holder, frame, 6, 0, 0, 0, 0, 0]))

    def test_unit_ready(self, timeout_s: float = 60.0) -> None:
        pass


def _scanner_with(protocol) -> Scanner:
    s = Scanner(_Transport(ELITE_5400))
    s.p = protocol
    return s


def test_waiting_for_a_holder_keeps_asking_until_it_is_seated(monkeypatch) -> None:
    monkeypatch.setattr("dimage5400.scanner.time.sleep", lambda _s: None)
    p = _HolderSequence([(0xFF, 0x70), (0xFF, 0xFF), (0x02, 0x80), (0x02, 0x01)])
    phases: list[str] = []
    state = _scanner_with(p).wait_for_holder(progress=lambda _f, phase="": phases.append(phase))
    assert (state.loaded, state.frame, p.reads) == (True, 1, 4)
    assert phases == ["Insert the film holder"] * 3


def test_a_stop_while_waiting_for_a_holder_moves_nothing(monkeypatch) -> None:
    import threading

    from dimage5400.scanner import HolderWaitStopped

    monkeypatch.setattr("dimage5400.scanner.time.sleep", lambda _s: None)
    cancel = threading.Event()
    cancel.set()
    try:
        _scanner_with(_HolderSequence([(0xFF, 0xFF)])).wait_for_holder(cancel=cancel)
    except HolderWaitStopped:
        return
    raise AssertionError("expected HolderWaitStopped")

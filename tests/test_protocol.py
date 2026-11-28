from pathlib import Path

import pytest

from dimage5400.protocol import Inquiry, Window, read_cdb, send_cdb

DATA = Path(__file__).parent / "data"

# A real INQUIRY reply from an FS-V5 with firmware 1.08.
INQUIRY = bytes.fromhex(
    "06 80 02 42 5b 00 00 00 4b 4f 4e 49 43 41 20 4d 49 4e 4f 4c 54 41 20 20 46 53 2d 56 35 20 20 20"
    " 31 2e 30 38 20 03 06 67 02 58 02 58 02 58 02 58 00 00 d9 96 fa 08 08 08 08 08 08 08 c0 d2 a8 05"
    " 01 01 02 03 04 05 00 00 00 00 00 0f ff 00 00 00 00 14 d0 1e f0 14 d0 1e f0 15 18 06 00 20 00 00"
)


def _decode(raw: bytes) -> Window:
    d = raw[8:]
    a = d[42:]

    def be(b: bytes) -> int:
        return int.from_bytes(b, "big")

    bits = d[26]
    return Window(
        dpi=be(d[2:4]),
        x=be(d[6:10]),
        y=be(d[10:14]),
        width=be(d[14:18]),
        length=be(d[18:22]),
        pixels=be(a[3:5]) // (6 if bits > 8 else 3),
        lines=be(a[5:7]),
        bits=bits,
        infrared=a[8] > 0,
        exposure=(be(a[9:11]), be(a[11:13]), be(a[13:15])),
        ir_exposure=a[8],
        mode=a[15],
        bitset1=a[0],
        bitset2=a[7],
        autofocus=a[16],
    )


@pytest.mark.parametrize("hexline", (DATA / "recorded_windows.txt").read_text().split())
def test_window_encoding_round_trips_recorded_windows(hexline: str) -> None:
    raw = bytes.fromhex(hexline)
    assert _decode(raw).encode() == raw


def test_inquiry_identity() -> None:
    inq = Inquiry(INQUIRY)
    assert inq.vendor == "KONICA MINOLTA"
    assert inq.product == "FS-V5"
    assert inq.revision == "1.08"
    assert (inq.max_pixels, inq.max_lines, inq.optical_dpi) == (5328, 7920, 5400)


def test_cdbs_carry_type_qualifier_and_length() -> None:
    assert read_cdb(0x87, 8) == bytes.fromhex("28 00 87 00 0a 0d 00 00 08 00")
    assert send_cdb(0x82, 2176, 3) == bytes.fromhex("2a 00 82 00 00 03 00 08 80 00")

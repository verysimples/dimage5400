"""Avision-style SCSI-over-USB transport for the Konica Minolta DiMAGE Scan Elite 5400 and 5400 II.

A command is a 10-byte CDB on bulk OUT, then the data phase (bulk OUT or bulk IN), then one
status byte on bulk IN. The interrupt endpoint stays silent on this unit.
"""

from __future__ import annotations

import time

import usb.core
import usb.util

try:
    # Windows has no system libusb; this package ships one. Elsewhere pyusb finds the host's.
    import libusb_package
except ImportError:
    libusb_package = None

from dimage5400.models import MODELS, Model

EP_OUT = 0x01
EP_IN = 0x83

STATUS_GOOD = 0x00
STATUS_CHECK = 0x02
STATUS_BUSY = 0x08

# One bulk read at most this size; the unit streams a line in one transfer.
_MAX_CHUNK = 1 << 20


class ScannerError(RuntimeError):
    """The device rejected a command. `sense` holds the REQUEST SENSE bytes when read."""

    def __init__(self, message: str, sense: bytes | None = None) -> None:
        super().__init__(message)
        self.sense = sense

    @property
    def sense_key(self) -> int | None:
        return self.sense[2] & 0x0F if self.sense and len(self.sense) > 2 else None

    @property
    def asc(self) -> tuple[int, int] | None:
        return (self.sense[12], self.sense[13]) if self.sense and len(self.sense) > 13 else None


class DeviceBusy(ScannerError):
    pass


class Transport:
    def __init__(self, device: usb.core.Device, model: Model, *, reset: bool = True) -> None:
        if reset:
            device.reset()
            device = _find_again(model)
        self.dev = device
        self.model = model
        try:
            if self.dev.is_kernel_driver_active(0):
                self.dev.detach_kernel_driver(0)
        except (NotImplementedError, usb.core.USBError):
            pass
        self.dev.set_configuration()
        usb.util.claim_interface(self.dev, 0)
        self._drain()

    @classmethod
    def open(cls, *, reset: bool = True) -> "Transport":
        found = find_device()
        if found is None:
            raise ScannerError("no DiMAGE Scan Elite 5400 or 5400 II found on USB")
        return cls(*found, reset=reset)

    def close(self) -> None:
        try:
            usb.util.release_interface(self.dev, 0)
        finally:
            usb.util.dispose_resources(self.dev)

    def _drain(self) -> None:
        for _ in range(16):
            try:
                self.dev.read(EP_IN, _MAX_CHUNK, 100)
            except usb.core.USBError:
                return

    def _status(self, timeout_ms: int) -> int:
        buf = self.dev.read(EP_IN, 512, timeout_ms)
        if len(buf) != 1:
            raise ScannerError(f"expected a status byte, got {len(buf)} bytes")
        return buf[0]

    def command(
        self,
        cdb: bytes,
        data_out: bytes = b"",
        data_in: int = 0,
        *,
        timeout_ms: int = 30_000,
        check: bool = True,
    ) -> bytes:
        """Run one command. Returns the data-in payload. Raises ScannerError on CHECK CONDITION."""
        cdb = bytes(cdb).ljust(10, b"\0")
        self.dev.write(EP_OUT, cdb, timeout_ms)
        if data_out:
            self.dev.write(EP_OUT, data_out, timeout_ms)
        payload = bytearray()
        while len(payload) < data_in:
            chunk = bytes(self.dev.read(EP_IN, min(_MAX_CHUNK, data_in - len(payload)), timeout_ms))
            if not chunk:
                raise ScannerError("empty read in data phase")
            if len(chunk) == 1 and data_in - len(payload) > 1:
                # The unit aborted the data phase and sent its status instead.
                status = chunk[0]
                return self._finish(cdb, status, check, bytes(payload))
            payload += chunk
        status = self._status(timeout_ms)
        return self._finish(cdb, status, check, bytes(payload))

    def _finish(self, cdb: bytes, status: int, check: bool, payload: bytes) -> bytes:
        if status == STATUS_GOOD or not check:
            return payload
        sense = self.request_sense() if status == STATUS_CHECK else None
        name = f"command {cdb[0]:#04x} (dtc {cdb[2]:#04x})"
        if status == STATUS_BUSY:
            raise DeviceBusy(f"{name}: device busy", sense)
        raise ScannerError(f"{name}: status {status:#04x}, sense {sense.hex(' ') if sense else '-'}", sense)

    def request_sense(self) -> bytes:
        self.dev.write(EP_OUT, bytes([0x03, 0, 0, 0, 22, 0, 0, 0, 0, 0]), 5000)
        sense = bytes(self.dev.read(EP_IN, 22, 5000))
        try:
            self._status(5000)
        except usb.core.USBError:
            pass
        return sense


def find_device(models: tuple[Model, ...] = MODELS) -> tuple[usb.core.Device, Model] | None:
    """The first supported scanner on the bus, with its model."""
    backend = libusb_package.get_libusb1_backend() if libusb_package is not None else None
    for model in models:
        dev = usb.core.find(idVendor=model.vendor_id, idProduct=model.product_id, backend=backend)
        if dev is not None:
            return dev, model
    return None


def _find_again(model: Model, attempts: int = 50) -> usb.core.Device:
    for _ in range(attempts):
        found = find_device((model,))
        if found is not None:
            return found[0]
        time.sleep(0.1)
    raise ScannerError("scanner did not come back after USB reset")

"""Command line: python -m dimage5400 {info,calibrate,eject,scan,profile}."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from dimage5400.paths import readable
from dimage5400.process import PROFILE_BANDS, correct, default_profile_path, profile_from_flip, to_uint16
from dimage5400.protocol import OPTICAL_DPI
from dimage5400.scanner import Exposure, Scanner, ScannerError
from dimage5400.workflow import load_profile, measure_exposure_response, pick_profile_slots, scan_frame, survey_slots


def _progress(fraction: float, phase: str = "Scanning") -> None:
    sys.stderr.write(f"\r{phase}: {fraction * 100:5.1f}%")
    sys.stderr.flush()
    if fraction >= 1.0:
        sys.stderr.write("\n")


def cmd_info(scanner: Scanner, _args) -> None:
    inq = scanner.inquiry
    h = scanner.holder()
    print(f"{inq.vendor} {inq.product} firmware {inq.revision}")
    print(f"holder: {h.name}" + (f", frame {h.frame} of {h.frames}" if h.loaded else ""))
    print(f"model: {scanner.model.name}")
    for gd in (False, True) if scanner.model.grain_dissolver else (False,):
        label = " (Grain Dissolver)" if gd else ""
        print(f"calibration{label}: {'loaded' if scanner.calibration_for(gd) else 'none'}")
        print(f"film profile{label}: {readable(default_profile_path(scanner.model, gd)) or 'none'}")


def cmd_eject(scanner: Scanner, _args) -> None:
    scanner.eject()


def cmd_scan(scanner: Scanner, args) -> None:
    profile = None if args.no_profile else load_profile(scanner.model, args.grain_dissolver)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    import tifffile

    for frame in args.frames:
        t0 = time.time()
        result = scan_frame(
            scanner,
            frame,
            dpi=args.dpi,
            feed_offset_mm=args.offset_mm,
            autofocus=args.autofocus,
            focus=args.focus,
            exposure=Exposure(*args.exposure, 100) if args.exposure else None,
            profile=profile,
            grain_dissolver=args.grain_dissolver,
            progress=_progress,
        )
        stem = out / f"frame{frame:02d}"
        tifffile.imwrite(
            f"{stem}.tif",
            to_uint16(result.rgb),
            photometric="rgb",
            compression="zlib",
            predictor=True,
            resolution=(args.dpi, args.dpi),
            resolutionunit="INCH",
        )
        if result.ir is not None:
            tifffile.imwrite(f"{stem}_IR.tif", to_uint16(result.ir), photometric="minisblack", compression="zlib", predictor=True)
        h, w = result.rgb.shape[:2]
        print(
            f"frame {frame}: {w}x{h} at {args.dpi} dpi, exposure {result.exposure.rgb}"
            + (f", focus {result.focus}" if result.focus is not None else "")
            + f", {time.time() - t0:.0f}s -> {stem}.tif"
        )


def open_reference(empty: np.ndarray) -> np.ndarray:
    """One (1, W, C) line from the rows of an "empty" slot scan that really are empty.

    A strip too short for the holder covers part of its last slot; those rows read near black.
    """
    rows = np.median(empty[..., 1], axis=1)
    open_rows = rows > 0.8 * rows.max()
    if open_rows.sum() < 0.2 * rows.size:
        raise SystemExit("the empty slot has too little open area; use a slot with no film in it")
    return np.median(empty[open_rows], axis=0)[None]


def cmd_profile(scanner: Scanner, args) -> None:
    """Measure the film profile from clear film base and an empty slot, found in the holder or
    given with `--frame` and `--empty`; then turn the strip and run again. The first pass also
    measures the exposure response of a model that allows it."""

    gd = args.grain_dissolver
    cal = scanner.calibration_for(gd)
    if cal is None:
        raise SystemExit("no calibration: power the scanner on with the holder out, then insert it")
    target = default_profile_path(scanner.model, gd)

    def grab(frame: int):
        scanner.select_frame(frame)
        raw = scanner.scan(scanner.frame_window(1350, exposure=Exposure(), grain_dissolver=gd), progress=_progress)
        rgb, ir = correct(raw, cal, None, film_in_path=False)
        return np.concatenate([rgb, ir[..., None]], axis=-1)

    store = Path(args.work or target.parent / f"{target.stem}_work")
    store.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        _finish_profile(scanner, store, target, args.smooth)
        return
    # A finished pair starts over; a lone first pass waits for its second.
    tag = "b" if (store / "a_base.npy").is_file() and not (store / "b_base.npy").is_file() else "a"
    if tag == "a":
        for old in store.glob("?_*.npy"):
            old.unlink()
    if not scanner.holder().loaded:
        scanner.wait_for_holder(progress=_progress)
    base, empty = _profile_slots(scanner, args)
    if base is None or empty is None:
        return
    if tag == "a" and not gd and not args.keep_exposure and scanner.model.measured_ceiling:
        _measure_exposure(scanner, base)
    np.save(store / f"{tag}_base.npy", grab(base))
    np.save(store / f"{tag}_empty.npy", grab(empty))
    if tag == "a":
        print(
            "first pass stored. Eject the holder, turn the strip flat half a turn so the other end goes in"
            " first (same side down), insert it and run the same command again."
        )
        return
    _finish_profile(scanner, store, target, args.smooth)


def _profile_slots(scanner: Scanner, args) -> tuple[int | None, int | None]:
    """The (clear base, open) slots: as given, else found by scanning the holder and confirmed."""
    if args.frame is not None and args.empty is not None:
        return args.frame, args.empty
    survey = survey_slots(scanner, progress=_progress)
    for slot in survey:
        print(f"  slot {slot.slot}: transmission {slot.level:.2f}, {slot.open_rows:.0%} open, {slot.unevenness:.1%} uneven")
    try:
        found_base, found_empty = pick_profile_slots(survey)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    base = args.frame if args.frame is not None else found_base
    empty = args.empty if args.empty is not None else found_empty
    print(f"clear film base in slot {base}, open slot {empty}")
    if not args.yes and input("go ahead? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        print("stopped: give the slots with --frame and --empty")
        return None, None
    return base, empty


def _measure_exposure(scanner: Scanner, slot: int) -> None:
    try:
        r = measure_exposure_response(scanner, slot, progress=_progress)
    except ValueError as exc:
        print(f"exposure response not measured ({exc}); keeping the {scanner.model.name}'s figures")
        return
    except InterruptedError:
        raise
    except (ScannerError, OSError) as exc:
        raise SystemExit(
            f"the scanner stopped answering while measuring exposure ({exc}). What was measured before"
            " that is saved. Switch the scanner off and on with the holder out, then run the same"
            " command with --keep-exposure."
        ) from None
    print(f"exposure response: signal rises {r.ceiling_gain:.2f}x by exposure {r.ceiling}, then stops")
    if r.failed_at is not None:
        print(f"  note: stopped at exposure {r.failed_at}, which gave no real scan: {r.failure}")
        print("  this lamp can't drive longer exposures; auto exposure stays below that")
    if r.dropped:
        print(f"  note: left out the reading at exposure {', '.join(map(str, r.dropped))}: it fell under an earlier one")
    if r.misfit > 0.05:
        points = dict(zip(r.exposures, r.gains, strict=True))
        print(f"  note: the measured points stray up to {r.misfit:.0%} from a straight line: {points}")


def _finish_profile(scanner: Scanner, store: Path, target: Path, smooth_px: int | None = None) -> None:
    empty_a, empty_b = (open_reference(np.load(store / f"{t}_empty.npy")) for t in "ab")
    a = np.load(store / "a_base.npy") / empty_a
    b = np.load(store / "b_base.npy") / empty_b
    flat = empty_a[0, :, 1]
    open_cols = np.where(flat > 0.8 * np.median(flat))[0]
    aperture = (int(open_cols[0]) + 12, int(open_cols[-1]) - 12)
    profile = profile_from_flip(
        a,
        b,
        x=0,
        step=OPTICAL_DPI // 1350,
        aperture=aperture,
        smooth_px=smooth_px,
        sensor_pixels=scanner.sensor_pixels,
    )
    profile.save(target)
    if profile.detail is not None:
        print("finest detail kept, in scan columns at 1350 dpi:")
        for c, name in enumerate(("red", "green", "blue", "infrared")):
            print(f"  {name:8s} {_finest_kept(profile.detail[:, c])}")
    print(f"film profile saved to {target}")


def _finest_kept(weights: np.ndarray) -> str:
    """The finest band the profile keeps at least half of, as a width in scan columns."""
    for i, w in enumerate(weights):
        if w >= 0.5:
            return f"{PROFILE_BANDS[i]}-{PROFILE_BANDS[i + 1]} ({w:.0%} of it)"
    return f"over {PROFILE_BANDS[-1]} (smooth)"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dimage5400")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("eject")
    sc = sub.add_parser("scan")
    sc.add_argument("frames", type=int, nargs="+")
    sc.add_argument("--dpi", type=int, default=5400, choices=(675, 1350, 2700, 5400))
    sc.add_argument("--exposure", type=int, nargs=3, metavar=("R", "G", "B"))
    sc.add_argument("--autofocus", action="store_true")
    sc.add_argument("--focus", type=int, help="fixed focus motor position (-170..165)")
    sc.add_argument("--no-profile", action="store_true")
    sc.add_argument("--offset-mm", type=float, default=0.0, help="slide the frame along the feed")
    sc.add_argument("-o", "--output", default=".")
    sc.add_argument("--grain-dissolver", action="store_true", help="Elite 5400: diffuse the light")
    pr = sub.add_parser("profile")
    pr.add_argument("--frame", type=int, help="slot holding clear film base (found if not given)")
    pr.add_argument("--empty", type=int, help="slot with no film, or film over part of it only (found if not given)")
    pr.add_argument("--rebuild", action="store_true", help="recompute from the two stored passes")
    pr.add_argument("--work", help="where the two passes are kept between runs")
    pr.add_argument("--grain-dissolver", action="store_true", help="Elite 5400: profile with the light diffused")
    pr.add_argument("--yes", action="store_true", help="use the slots found without asking")
    pr.add_argument("--keep-exposure", action="store_true", help="skip measuring the exposure response (the 5400 II never does)")
    pr.add_argument(
        "--smooth", type=int, metavar="PX", help="fixed smoothing in sensor pixels instead of choosing it from the scans"
    )
    args = ap.parse_args(argv)

    with Scanner.open() as scanner:
        {"info": cmd_info, "eject": cmd_eject, "scan": cmd_scan, "profile": cmd_profile}[args.cmd](scanner, args)


if __name__ == "__main__":
    main()

# Changelog

## 0.1.1

- **5400 II: green and blue no longer come out dark with auto exposure.** The 5400 II gives all
  three colours the lowest of the exposures a window asks for. The driver now asks for that
  exposure and corrects for it. On colour negatives, where green and blue want much more
  exposure than red, 0.1.0 left them about a quarter too dark. The 5400 is unchanged.
- **Profile: the empty slot is found relative to the brightest slot**, not to a fixed 90% of
  the calibration light. On a stock unit this is the same 90%; it also works on units whose
  light is dimmer through the holder.
- **Exposure measurement: failed scans are caught.** Some replacement lamps can't drive long
  exposures, and the unit then returns a flat grey scan, a scan quicker than a shorter
  exposure took, or stops answering. The measurement stops at the first such scan and keeps
  the ceiling at the last good exposure, and a reading that falls under an earlier one is left
  out of the fit. If the unit stops answering, what was measured is saved first.
- Tests built from a stock 5400 II's calibration and profile check that none of this changes
  the results on a unit with its original lamp.

## 0.1.0

First release.

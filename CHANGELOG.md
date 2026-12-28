# Changelog

## 0.1.1

- **5400 II: auto exposure no longer freezes the scanner.** Profiling used to measure how far the
  exposure could go and could save failed scans as good ones; auto exposure then asked for more
  than the scanner can do. The 5400 II can lock up on long exposures, so it now has a fixed
  limit of 200. An `exposure_response.json` from 0.1.0 is ignored; there is nothing to delete.
- **5400 II: green and blue no longer come out dark with auto exposure.** The 5400 II gives all
  three colours the lowest of the exposures a window asks for. The driver now asks for that
  exposure and corrects for it.
- **Profile: the empty slot is found relative to the brightest slot**, not to a fixed 90% of
  the calibration light. On a unit whose empty slots read as bright as the calibration this is
  the same 90%; it also works when less light comes through the holder.
- **5400: failed scans in the exposure measurement are caught**: a flat grey scan, one quicker
  than a shorter exposure took, or a unit that stops answering. The measurement stops there and
  keeps to the last good exposure. Results that make no sense are not saved or used.
- A fixed exposure above the scanner's limit is lowered to the limit.
- The progress bar moves while auto exposure meters the frame.

## 0.1.0

First release.

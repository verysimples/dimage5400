# dimage5400

A USB driver for the Minolta DiMAGE Scan Elite 5400 (`0686:400e`) and the Konica Minolta DiMAGE
Scan Elite 5400 II (`132b:0012`) film scanners, written in Python on pyusb. It needs no vendor
software and no firmware file, and runs on Linux, Windows and macOS.

It is the scanner backend for [NegPy](https://github.com/marcinz606/NegPy), and also works on its
own from the command line.

Supported: preview and full scans at 675–5400 dpi, 16-bit RGB plus infrared, autofocus, auto
exposure, the 5400's Grain Dissolver, and a per-scanner film-path profile that removes uneven
light (useful on units with an aged lamp or an LED conversion).

Tested on one Elite 5400 (LED-converted) and one Elite 5400 II (with its original lamp, then with
two LED conversions). Reports from other units are very welcome.

## Install

```bash
pip install dimage5400
```

**Linux:** let your user open the scanner without root, then reconnect it:

```bash
sudo sh tools/udev-5400.sh
```

**Windows:** assign the WinUSB driver to the scanner once with [Zadig](https://zadig.akeo.ie).
Choose **Options > List All Devices**, select the scanner (`0686 400E` for the 5400, `132B 0012`
for the 5400 II), set the driver to **WinUSB** and click **Replace Driver**. libusb comes with the
package. While WinUSB is assigned the Minolta software can't see the scanner; to undo it, uninstall
the device in Device Manager with **Delete the driver software** ticked.

**macOS:** nothing extra.

## Use

Switch the scanner on with no holder inside and wait for the lamp to stop blinking. The driver
calibrates when it opens the scanner, and the scanner only accepts a holder after that.

```bash
dimage5400 info                       # model, firmware, holder state
dimage5400 scan 1 2 3 --autofocus     # scan frames 1-3 at 5400 dpi to TIFF
dimage5400 scan 4 --dpi 2700 -o ~/scans
dimage5400 eject
```

`dimage5400 scan --help` lists the rest (fixed exposure, focus, frame offset, Grain Dissolver).

## Film-path profile

Every scanner's light is a little different. Some of the unevenness only shows with film in the
light path, so the normal calibration can't remove it. The profile measures it once on your own
unit.

You need a strip with a clear frame on it: developed film with no image, such as the unexposed
end of a negative roll (not the leader, which comes out dark on negatives). Load it so that at
least one slot has no film, or is only partly covered by the end of the strip. No picture is
needed.

```bash
dimage5400 profile
```

The driver surveys the holder, finds the clear frame and the open slot, and asks before going on.
When it's done, eject the holder, turn the strip end for end flat on the table (same side down),
put it back and run the same command again. The film's own density swaps sides between the two
scans and cancels out; what stays put belongs to the scanner. Each colour keeps the detail that
repeats between the two passes and drops what doesn't, so no settings are needed for different
lamps.

On the 5400, the first pass also measures the unit's exposure response, which auto exposure then
uses, and you run the profile once more with `--grain-dissolver`. The 5400 II uses a fixed exposure
limit instead, because long exposures can lock that scanner up.

Profiles and calibrations are saved in `~/.local/share/dimage5400/` (`%LOCALAPPDATA%\dimage5400\`
on Windows). They describe one physical scanner, so don't share them between units.
`dimage5400 profile --rebuild` recomputes from the stored passes without scanning.

## Development

```bash
pip install -e '.[test]'
pytest
```

The tests run without a scanner.

## Licence

GPL-3.0-or-later. Not affiliated with Konica Minolta.

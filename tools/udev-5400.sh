#!/bin/sh
# Lets the logged-in user open both DiMAGE Scan Elite 5400 models without root. Run with sudo.
#   Elite 5400 II: USB 132b:0012    Elite 5400: USB 0686:400e
set -e
cat > /etc/udev/rules.d/60-dimage5400.rules <<'RULES'
SUBSYSTEM=="usb", ATTR{idVendor}=="132b", ATTR{idProduct}=="0012", MODE="0666", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="0686", ATTR{idProduct}=="400e", MODE="0666", TAG+="uaccess"
RULES
udevadm control --reload-rules
udevadm trigger --subsystem-match=usb
echo "Rule installed: /etc/udev/rules.d/60-dimage5400.rules"

#!/usr/bin/env bash
# Install (or with --uninstall, remove) the webcam capture timer for the current user.
# Uninstalling keeps the captured frames.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="$HOME/.local/share/badger-snow"
units="$HOME/.config/systemd/user"

if [[ "${1:-}" == "--uninstall" ]]; then
    systemctl --user disable --now badger-capture.timer || true
    rm -f "$units"/badger-capture.{service,timer} "$data/capture.py"
    systemctl --user daemon-reload
    echo "Removed the timer. Frames are still in $data/frames"
    exit 0
fi

mkdir -p "$data" "$units"
install -m 644 "$here/../src/badger_snow/capture.py" "$data/capture.py"
install -m 644 "$here"/badger-capture.{service,timer} "$units/"
systemctl --user daemon-reload
systemctl --user enable --now badger-capture.timer
systemctl --user start badger-capture.service
systemctl --user list-timers badger-capture.timer --no-pager
echo "Frames: $data/frames    Logs: journalctl --user -u badger-capture"

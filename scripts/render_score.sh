#!/usr/bin/env bash
# Render a MusicXML score to PDF with MuseScore, for looking at what was written.
#
# usage: scripts/render_score.sh <score.musicxml> [<out.pdf>]
#
# Expects MuseScore Studio's AppImage unpacked under tools/musescore/ (download the AppImage
# from the MuseScore releases page into that folder and run it once with --appimage-extract).
# MuseScore needs a display even to export, so it is given a virtual one (xvfb-run).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
in=$1; out=${2:-${1%.*}.pdf}
xvfb-run -a "$root/tools/musescore/squashfs-root/AppRun" -o "$out" "$in" > /dev/null 2>&1
echo "wrote $out"

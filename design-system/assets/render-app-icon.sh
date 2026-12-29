#!/usr/bin/env bash
# Render app-icon-1024.png from app-icon.svg: 1024 x 1024, opaque, square.
# Needs Google Chrome (or Chromium, set CHROME) and ImageMagick 7 (magick).
# Usage: design-system/assets/render-app-icon.sh [output.png]
set -euo pipefail

dir=$(cd "$(dirname "$0")" && pwd)
out=${1:-$dir/app-icon-1024.png}
chrome=${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$chrome" --headless --disable-gpu --hide-scrollbars --force-device-scale-factor=1 \
  --user-data-dir="$tmp/profile" --window-size=1024,1024 \
  --screenshot="$tmp/shot.png" "file://$dir/app-icon.svg"
# Drop the alpha channel: iOS refuses a transparent app icon.
magick "$tmp/shot.png" -alpha off -strip "PNG24:$out"

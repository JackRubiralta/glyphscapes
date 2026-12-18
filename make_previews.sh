#!/usr/bin/env bash
# Rebuild the README previews: previews/<scene>.gif (6 s, small) + previews/<scene>.png (best moment)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p previews
declare -A BEST=([waves]=5.5 [snowlight]=10 [sakura]=12 [fireworks]=5 [christmas]=14 [hangang]=6 [canal]=9 [aurora]=6 [rain]=10.5)
for f in scenes/*.py; do
  s=$(basename "$f" .py); t=${BEST[$s]:-6}
  python3 "$f" --png "previews/$s.png" --size 160x56 --t "$t" >/dev/null
  python3 "$f" --record "previews/$s.gif" --size 96x32 --seconds 6 --fps 10 --t "$(python3 -c "print(max(0.01, $t-3))")" >/dev/null
  echo "$s $(du -h previews/$s.gif | cut -f1)"
done

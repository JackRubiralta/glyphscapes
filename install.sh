#!/usr/bin/env bash
# Install glyphscapes: links the `glyphscapes` command (alias `ascii-art`) into ~/.local/bin.
# Needs python3 + numpy; ffmpeg for `play` and --record; pillow for --png/--record.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python3 -c "import numpy" 2>/dev/null || { echo "needs numpy: pip install --user numpy  (Arch: sudo pacman -S python-numpy)"; exit 1; }
mkdir -p "$HOME/.local/bin"
chmod +x "$here/ascii-art"
ln -sf "$here/ascii-art" "$HOME/.local/bin/glyphscapes"
ln -sf "$here/ascii-art" "$HOME/.local/bin/ascii-art"
command -v ffmpeg >/dev/null || echo "note: install ffmpeg for 'glyphscapes play' and --record"
python3 -c "import PIL" 2>/dev/null || echo "note: install pillow (python-pillow) for --png and --record"
echo "installed: run 'glyphscapes' (or 'ascii-art')"

"""Play any video, GIF or image as coloured ASCII in the terminal (the doom.py method:
each cell takes the picture's colour, its character comes from the brightness).

  ascii-art play clip.mp4            loop a video
  ascii-art play photo.jpg           show an image (Ctrl-C to quit)
  ascii-art play clip.mp4 --chars " .:-=+*#%@" --no-loop
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine

RAMP = " .,:;i1tfLCG08@"


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(out[0]), int(out[1])
    num, _, den = out[2].partition("/")
    fps = float(num) / float(den or 1) if float(num or 0) else 25.0
    return w, h, fps


def fit(w, h, cols, rows):
    """Largest cols x rows box with the picture's shape (cells are 2:1)."""
    c = cols
    r = int(round(c * h / w / engine.CELL_ASPECT))
    if r > rows:
        r = rows
        c = int(round(r * engine.CELL_ASPECT * w / h))
    return max(c, 1), max(r, 1)


def frame_to_cells(rgb, chars, boost, gain=1.6):
    rgb = rgb.astype(np.float32)
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
    ch = engine.ramp(np.clip(lum * boost, 0, 1), chars)
    # a glyph covers only part of its cell, so draw it brighter than the pixel
    return ch, np.clip(rgb * gain + 12, 0, 255)


def place(ch, rgb, cols, rows):
    """Centre a smaller frame in the terminal."""
    C, R = cols, rows
    out_c, out_rgb = engine.blank(C, R)
    r, c = ch.shape
    oy, ox = (R - r) // 2, (C - c) // 2
    out_c[oy:oy + r, ox:ox + c] = ch
    out_rgb[oy:oy + r, ox:ox + c] = rgb
    return out_c, out_rgb


def _decode(path, c, r, start=0.0, realtime=True):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", *(["-re"] if realtime else []), "-ss", f"{start:.3f}", "-i", path,
         "-vf", f"scale={c}:{r}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(prog="glyphscapes play", description="play a video/GIF/image as coloured ASCII")
    ap.add_argument("file")
    ap.add_argument("--chars", default=RAMP, help="dark -> bright character ramp")
    ap.add_argument("--boost", type=float, default=1.15, help="brightness boost for the ramp")
    ap.add_argument("--gain", type=float, default=1.6, help="colour brightness gain")
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--png", help="save the first frame as a PNG and exit")
    ap.add_argument("--size", default="160x56")
    ap.add_argument("--keep-background", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.file):
        ap.error(f"no such file: {a.file}")
    if len(a.chars) < 2:
        ap.error("--chars needs at least 2 characters")
    w, h, _fps = probe(a.file)
    still = _is_still(a.file)

    def cells(buf, c, r, cols, rows):
        rgb = np.frombuffer(buf, np.uint8).reshape(r, c, 3)
        ch, col = frame_to_cells(rgb, a.chars, a.boost, a.gain)
        return place(ch, col, cols, rows)

    if a.png:
        cols, rows = map(int, a.size.split("x"))
        c, r = fit(w, h, cols, rows)
        p = _decode(a.file, c, r, realtime=False)
        buf = p.stdout.read(c * r * 3)
        p.kill()
        engine.to_png(*cells(buf, c, r, cols, rows), a.png)
        print(a.png)
        return

    with engine.Screen(border=not a.keep_background) as scr:
        pos = 0.0                                   # seconds into the video
        while True:
            cols, rows = scr.stable_size()
            c, r = fit(w, h, cols, rows)
            p = _decode(a.file, c, r, pos)
            n = c * r * 3
            t0 = time.monotonic() - pos
            resized = False
            got = 0
            last = None
            while True:
                buf = p.stdout.read(n)
                if len(buf) < n:
                    break
                got += 1
                last = buf
                scr.draw(cells(buf, c, r, cols, rows))
                if shutil.get_terminal_size() != (cols, rows):
                    resized = True
                    pos = 0.0 if still else time.monotonic() - t0
                    break
            p.kill()
            p.wait()
            if resized:
                continue
            if still and last is not None:
                # keep the picture up; redraw it at the new size when the window changes
                while shutil.get_terminal_size() == (cols, rows):
                    time.sleep(0.1)
                continue
            if got == 0 or a.no_loop:
                return
            pos = 0.0


def _is_still(path):
    return os.path.splitext(path)[1].lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".heic", ".tif", ".tiff"}


if __name__ == "__main__":
    main()

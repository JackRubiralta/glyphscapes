"""Shared engine for the scenes: draws a frame in the terminal, saves stills,
records videos and checks that a scene loops cleanly.

A scene module defines
  LOOP = 20.0                         seconds; scene(t) must equal scene(t + LOOP)
  def scene(cols, rows, t):
      return chars, fg               or   chars, fg, bg
    chars : (rows, cols) array of single characters ('<U1'); ' ' = empty
    fg    : (rows, cols, 3) glyph colour, 0..255
    bg    : (rows, cols, 3) cell background colour, 0..255 (optional; default black)
Terminal cells are about twice as tall as wide: engine.grid() gives square units.
"""
import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

CELL_ASPECT = 2.0  # cell height / width


# ---------------------------------------------------------------- helpers

def grid(cols, rows):
    """x in 0..1 across, y in 0..(rows*aspect/cols) down, so a unit is the same length both ways."""
    x = np.linspace(0, 1, cols, dtype=np.float32)[None, :].repeat(rows, 0)
    y = (np.arange(rows, dtype=np.float32)[:, None] * CELL_ASPECT / cols).repeat(cols, 1)
    return x, y


def ramp(level, chars):
    """Map level 0..1 to characters of `chars` (dark -> bright)."""
    a = np.array(list(chars))
    i = np.clip((np.asarray(level) * (len(chars) - 1)).round().astype(int), 0, len(chars) - 1)
    return a[i]


def hash2(x, y, seed=0.0):
    """Cheap stable pseudo-random 0..1 per cell."""
    return (np.sin(x * 12.9898 + y * 78.233 + seed * 37.719) * 43758.5453) % 1.0


def blank(cols, rows):
    return np.full((rows, cols), " ", dtype="<U1"), np.zeros((rows, cols, 3), dtype=np.float32)


def loop_phase(t, loop):
    """Angle 0..2pi that goes round exactly once per loop (use for anything periodic)."""
    return 2 * np.pi * ((t % loop) / loop)


def unpack(frame):
    chars, fg = frame[0], frame[1]
    bg = frame[2] if len(frame) > 2 else None
    return chars, fg, bg


# ---------------------------------------------------------------- terminal output

def _quant(a, q):
    return (np.clip(np.asarray(a, np.float32), 0, 255) + q / 2).astype(np.int32) // q * q


_FG, _BG = {}, {}


def _fgcode(v):
    s = _FG.get(v)
    if s is None:
        s = _FG[v] = "\x1b[38;2;%d;%d;%dm" % (v >> 16, (v >> 8) & 255, v & 255)
    return s


def _bgcode(v):
    s = _BG.get(v)
    if s is None:
        s = _BG[v] = "\x1b[48;2;%d;%d;%dm" % (v >> 16, (v >> 8) & 255, v & 255)
    return s


def _pack(rgb):
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def to_ansi(chars, fg, bg=None, q=4, prev=None):
    """ANSI for a frame. With `prev` (the state returned last time) only changed cells
    are written. Returns (text, state)."""
    rows, cols = chars.shape
    F = _pack(_quant(fg, q))
    B = _pack(_quant(bg, q)) if bg is not None else np.zeros((rows, cols), np.int32)
    blankc = chars == " "
    F = np.where(blankc, -1, F)               # colour of an empty cell doesn't matter
    if prev is not None and prev[0].shape == chars.shape:
        pc, pF, pB = prev
        changed = (chars != pc) | (F != pF) | (B != pB)
    else:
        changed = np.ones((rows, cols), bool)
    out = []
    lf = lb = None
    rows_with = np.nonzero(changed.any(1))[0]
    for r in rows_with:
        cs = np.nonzero(changed[r])[0]
        cr, Fr, Br = chars[r], F[r], B[r]
        nxt = -1
        for c in cs:
            if c != nxt:
                out.append("\x1b[%d;%dH" % (r + 1, c + 1))
            b = Br[c]
            if b != lb:
                out.append(_bgcode(int(b)))
                lb = b
            f = Fr[c]
            if f >= 0 and f != lf:
                out.append(_fgcode(int(f)))
                lf = f
            out.append(cr[c] or " ")
            nxt = c + 1
    return "".join(out), (chars.copy(), F, B)


ENTER = ("\x1b[?1049h"        # alternate screen
         "\x1b[?25l"          # hide cursor
         "\x1b[?7l"           # no auto-wrap (the last cell can't scroll the screen)
         "\x1b[48;2;0;0;0m\x1b[2J")
BORDER_ON = "\x1b]11;rgb:00/00/00\x1b\\"   # window background black -> the padding border matches
BORDER_OFF = "\x1b]111\x1b\\"              # restore the terminal's own background
LEAVE = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l"
SYNC_ON, SYNC_OFF = "\x1b[?2026h", "\x1b[?2026l"   # draw each frame in one go (no tearing)


class Screen:
    """The terminal for the whole run: set up once, always restored (Ctrl-C, errors, kill)."""

    def __init__(self, border=True):
        self.border = border and not os.environ.get("GLYPHSCAPES_KEEP_BACKGROUND")
        self.prev = None
        self.size = None

    def __enter__(self):
        self._old = {}
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                self._old[sig] = signal.signal(sig, _interrupt)
            except (ValueError, OSError):
                pass
        sys.stdout.write(ENTER + (BORDER_ON if self.border else ""))
        sys.stdout.flush()
        return self

    def __exit__(self, *exc):
        sys.stdout.write(SYNC_OFF + (BORDER_OFF if self.border else "") + LEAVE)
        sys.stdout.flush()
        for sig, h in self._old.items():
            signal.signal(sig, h)
        return exc[0] is KeyboardInterrupt      # Ctrl-C ends quietly

    def stable_size(self):
        """Terminal size, waiting out a resize drag so scenes rebuild once, not every frame."""
        size = shutil.get_terminal_size()
        if size != self.size and self.size is not None:
            while True:
                time.sleep(0.08)
                again = shutil.get_terminal_size()
                if again == size:
                    break
                size = again
        return size

    def draw(self, frame):
        chars, fg, bg = unpack(frame)
        cols, rows = chars.shape[1], chars.shape[0]
        clear = ""
        if (cols, rows) != self.size:
            clear = "\x1b[0m\x1b[48;2;0;0;0m\x1b[2J"
            self.prev = None
            self.size = (cols, rows)
        text, self.prev = to_ansi(chars, fg, bg, prev=self.prev)
        sys.stdout.write(SYNC_ON + clear + text + SYNC_OFF)
        sys.stdout.flush()

    def blank(self):
        cols, rows = shutil.get_terminal_size()
        self.draw(blank(max(cols, 1), max(rows, 1)))


def _interrupt(*_):
    raise KeyboardInterrupt


def safe_frame(scene, cols, rows, t):
    """Tiny windows get a blank frame instead of a crash."""
    if cols < 4 or rows < 2:
        return blank(cols, rows)
    try:
        return scene(cols, rows, t)
    except Exception:
        if cols < 24 or rows < 8:
            return blank(cols, rows)
        raise


def run(scene, screen, fps=30, speed=1.0, seconds=None):
    """Play a scene on an open Screen for `seconds` (None = until Ctrl-C)."""
    t0 = time.monotonic()
    while True:
        start = time.monotonic()
        if seconds is not None and start - t0 > seconds:
            return
        cols, rows = screen.stable_size()
        screen.draw(safe_frame(scene, cols, rows, (start - t0) * speed))
        time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - start)))


def play(scene, fps=30, speed=1.0, seconds=None, border=True):
    """Run one scene live until Ctrl-C (or for `seconds`). Returns True if Ctrl-C stopped it."""
    stopped = [True]
    with Screen(border) as scr:
        run(scene, scr, fps, speed, seconds)
        stopped[0] = False
    return stopped[0]


# ---------------------------------------------------------------- images and video

_FONT = None


def _font(size=13):
    global _FONT
    if _FONT is None or _FONT[0] != size:
        from PIL import ImageFont
        paths = (glob.glob("/usr/share/fonts/**/JetBrainsMonoNerdFont-Regular.ttf", recursive=True)
                 or sorted(glob.glob("/usr/share/fonts/**/*Mono*Regular*.ttf", recursive=True)))
        f = ImageFont.truetype(paths[0], size)
        cw = round(f.getlength("M"))
        _FONT = (size, f, cw, cw * 2)
    return _FONT[1:]


_ATLAS = {}


def _glyph_mask(chars, size):
    """(rows, cols, ch, cw) coverage masks 0..1 for every cell, from a per-glyph cache."""
    from PIL import Image, ImageDraw
    font, cw, ch = _font(size)
    atlas = _ATLAS.setdefault(size, {})
    uniq, inv = np.unique(chars, return_inverse=True)
    stack = []
    for g in uniq:
        m = atlas.get(g)
        if m is None:
            im = Image.new("L", (cw, ch), 0)
            if g.strip():
                ImageDraw.Draw(im).text((0, ch * 0.12), g, fill=255, font=font)
            m = atlas[g] = np.asarray(im, np.float32) / 255.0
        stack.append(m)
    return np.stack(stack)[inv.reshape(chars.shape)]


def to_image(chars, fg, bg=None, size=13):
    """Render a frame like the terminal does (JetBrains Mono, black window)."""
    from PIL import Image
    font, cw, ch = _font(size)
    rows, cols = chars.shape
    m = _glyph_mask(chars, size)[..., None]                      # rows, cols, ch, cw, 1
    f = np.clip(np.asarray(fg, np.float32), 0, 255)[:, :, None, None, :]
    b = 0.0 if bg is None else np.clip(np.asarray(bg, np.float32), 0, 255)[:, :, None, None, :]
    px = b * (1 - m) + f * m                                     # rows, cols, ch, cw, 3
    img = px.transpose(0, 2, 1, 3, 4).reshape(rows * ch, cols * cw, 3)
    return Image.fromarray(img.astype(np.uint8), "RGB")


def to_png(chars, fg, path, bg=None):
    to_image(chars, fg, bg).save(path)


def record(scene, path, seconds, cols=160, rows=56, fps=30, start=0.0):
    """Write `seconds` of the scene to a video (mp4/webm/gif by extension)."""
    font, cw, ch = _font()
    W, H = cols * cw, rows * ch
    W -= W % 2
    H -= H % 2
    vf = "fps=12,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" if path.endswith(".gif") else "format=yuv420p"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-vf", vf,
                          *([] if path.endswith(".gif") else ["-crf", "20"]), path],
                         stdin=subprocess.PIPE)
    n = int(seconds * fps)
    for i in range(n):
        im = to_image(*unpack(scene(cols, rows, start + i / fps)))
        p.stdin.write(np.asarray(im)[:H, :W].tobytes())
    p.stdin.close()
    p.wait()
    return path


# ---------------------------------------------------------------- loop check

def faded(scene, seconds, fade=0.8):
    """Wrap a scene so it fades in from black and out to black over `seconds`."""
    def wrapped(cols, rows, t):
        chars, fg, bg = unpack(scene(cols, rows, t))
        k = float(np.clip(min(t / fade, (seconds - t) / fade), 0.0, 1.0))
        k = k * k * (3 - 2 * k)
        return (chars, fg * k) if bg is None else (chars, fg * k, bg * k)
    return wrapped


def frame_diff(a, b):
    """Share of cells that visibly change between two frames (0..1)."""
    ca, fa, ba = unpack(a)
    cb, fb, bb = unpack(b)
    vis_a = np.where((ca != " ")[..., None], fa, 0)
    vis_b = np.where((cb != " ")[..., None], fb, 0)
    d = (ca != cb) | (np.abs(vis_a - vis_b).max(-1) > 24)
    if ba is not None and bb is not None:
        d |= np.abs(np.asarray(ba, float) - np.asarray(bb, float)).max(-1) > 24
    return float(d.mean())


def check_loop(scene, loop, cols=160, rows=56, fps=30):
    """Is scene(t) == scene(t+LOOP); is the last frame -> first frame jump no bigger than an
    ordinary step; and is there any sudden pop anywhere in the loop (every frame is compared
    with the next one)?"""
    dt = 1.0 / fps
    same = max(frame_diff(scene(cols, rows, t), scene(cols, rows, t + loop)) for t in (0.0, 3.3, loop * 0.61))
    n = int(round(loop * fps))
    frames = [scene(cols, rows, i * dt) for i in range(n)] + [scene(cols, rows, n * dt)]
    steps = np.array([frame_diff(frames[i], frames[i + 1]) for i in range(n)])
    typical = float(np.median(steps))
    limit = max(typical * 4, 0.03)
    pops = [(round(i * dt, 2), round(float(v), 3)) for i, v in enumerate(steps) if v > limit]
    seam = float(steps[-1])
    ok = same < 0.002 and seam <= max(typical * 3, 0.01) and not pops
    return {"periodic_diff": round(same, 4), "seam_jump": round(seam, 4),
            "typical_step": round(typical, 4), "worst_step": round(float(steps.max()), 4),
            "pops": pops[:8], "ok": bool(ok)}


def time_frames(scene, cols=200, rows=60, n=40):
    scene(cols, rows, 0.0)  # build caches
    ts = []
    for i in range(n):
        s = time.perf_counter()
        scene(cols, rows, i * 0.37)
        ts.append((time.perf_counter() - s) * 1000)
    return round(float(np.mean(ts)), 1), round(float(np.max(ts)), 1)


# ---------------------------------------------------------------- command line

def main(scene, description="", loop=None):
    """Standard command line for a scene file."""
    loop = loop or scene.__globals__.get("LOOP") or scene.__globals__.get("SECONDS")
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--png", help="save one still frame here instead of playing")
    ap.add_argument("--t", type=float, default=5.0, help="time of the still frame / recording start")
    ap.add_argument("--size", default="160x56", help="cols x rows for --png / --record / --check")
    ap.add_argument("--record", help="save a video (.mp4/.webm/.gif) of --seconds (default one loop)")
    ap.add_argument("--check", action="store_true", help="check the loop and the speed")
    ap.add_argument("--keep-background", action="store_true",
                    help="don't turn the terminal's own background (window border) black")
    a = ap.parse_args()
    try:
        cols, rows = map(int, a.size.lower().split("x"))
    except ValueError:
        ap.error("--size must look like 160x56")
    if a.fps <= 0 or a.speed <= 0 or (a.seconds is not None and a.seconds <= 0) or cols < 1 or rows < 1:
        ap.error("--fps, --speed, --seconds and --size must be positive")
    if a.png:
        chars, fg, bg = unpack(safe_frame(scene, cols, rows, a.t))
        to_png(chars, fg, a.png, bg=bg)
        print(a.png)
    elif a.record:
        print(record(scene, a.record, a.seconds or loop or 10, cols, rows, int(a.fps), a.t if a.t != 5.0 else 0.0))
    elif a.check:
        res = check_loop(scene, loop, cols, rows) if loop else {"loop": "no LOOP defined"}
        res["ms_200x60"] = time_frames(scene)
        print(res)
    else:
        play(scene, a.fps, a.speed, a.seconds, border=not a.keep_background)

# glyphscapes

Living scenes drawn in characters, right in your terminal: surf breaking on a beach, snow under a street lamp, a cherry tree blooming, fireworks over a river, northern lights, a rainy neon street. Every scene loops forever, fills any window size and runs in a few milliseconds a frame.

<p align="center">
  <img src="previews/hangang.gif" width="49%"> <img src="previews/fireworks.gif" width="49%">
  <img src="previews/sakura.gif" width="49%"> <img src="previews/aurora.gif" width="49%">
</p>

## Scenes

| Scene | What it is |
|---|---|
| `waves` | Surf rolling up a beach, seen from above: foam, backwash, wet sand |
| `snowlight` | Snow falling past an old street lamp with a flickering lantern |
| `sakura` | A cherry tree grows from a sapling into full bloom and sheds its petals |
| `fireworks` | A huge golden chrysanthemum shell over a lit bridge and river |
| `christmas` | A pine grows under the snow, then garlands, baubles and a star light up |
| `hangang` | A winter evening by the river: bridge, passing train, lamp, a cat in the snow |
| `canal` | A night-time canal with lit balconies and a colour-changing fountain show |
| `aurora` | Northern lights rippling over snowy mountains and a mirror lake |
| `rain` | Rain on a neon city street, with reflections and a passing car |

The first seven are inspired by the ASCII reels of [@leo.code.art](https://www.instagram.com/leo.code.art/); all code here is original.

## Gallery

| | | |
|---|---|---|
| ![waves](previews/waves.gif) | ![snowlight](previews/snowlight.gif) | ![christmas](previews/christmas.gif) |
| `waves` | `snowlight` | `christmas` |
| ![canal](previews/canal.gif) | ![rain](previews/rain.gif) | ![hangang](previews/hangang.png) |
| `canal` | `rain` | `hangang` |

Previews are rebuilt with `./make_previews.sh`.

## Install

Needs Python 3 and numpy. ffmpeg and Pillow are only needed for `play`, `--png` and `--record`.

```sh
git clone https://github.com/JackRubiralta/glyphscapes
cd glyphscapes && ./install.sh
```

## Use

```sh
glyphscapes                 # menu
glyphscapes aurora          # one scene; Ctrl-C quits
glyphscapes all             # every scene in turn, with fades (--each 30)
glyphscapes play clip.mp4   # any video, GIF or picture as coloured characters
glyphscapes list
```

Options for a scene: `--speed 0.6`, `--fps 60`, `--seconds 30`, `--png still.png --t 4`, `--record loop.mp4`, `--check` (loop seam, sudden pops, speed). While a scene runs, the terminal's own background turns black so the window border matches; `--keep-background` (or `GLYPHSCAPES_KEEP_BACKGROUND=1`) leaves it alone.

Use a truecolour terminal (Ghostty, Kitty, WezTerm, Alacritty, iTerm2, Windows Terminal) with a dark theme. Bigger windows look better: make it full screen and shrink the font a little.

## Writing a scene

A scene is one file in `scenes/` with a loop length and a function:

```python
LOOP = 20.0                      # seconds; scene(t) must equal scene(t + LOOP)

def scene(cols, rows, t):
    ...
    return chars, fg, bg         # (rows, cols) characters, glyph colours, background colours
```

`engine.py` handles the terminal (alternate screen, black border, tear-free frames), stills, video recording and `--check`, which checks that the scene really loops and how fast a frame is.

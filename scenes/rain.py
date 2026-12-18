#!/usr/bin/env python3
"""Rainy night in a neon city: lit towers, glowing signs, a street lamp, wet reflections, a passing car.

Original scene. Run: glyphscapes rain
Everything repeats every LOOP seconds: rain drops wrap a whole number of times,
neon pulses and flickers use whole-loop frequencies, the car drives through once.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 20.0
TAU = 2 * np.pi
Y0 = 0.60            # where the building fronts meet the pavement (fraction of height)
YK = 0.665           # kerb line; the road runs from here to the bottom
_cache = {}
RAIN_SLOPE = -0.42          # columns per row (rain falls towards the left)

# ---------------------------------------------------------------- small neon font (3 rows)
FONT = {
    "A": [" __ ", "|__|", "|  |"], "B": [" __ ", "|__)", "|__)"], "C": [" __ ", "|   ", "|__ "],
    "D": [" __ ", "|  \\", "|__/"], "E": [" __ ", "|__ ", "|__ "], "F": [" __ ", "|__ ", "|   "],
    "H": ["    ", "|__|", "|  |"], "I": [" ", "|", "|"], "K": ["    ", "|_/ ", "| \\ "],
    "L": ["   ", "|  ", "|__"], "M": ["    ", "|\\/|", "|  |"], "N": ["    ", "|\\ |", "| \\|"],
    "O": [" __ ", "|  |", "|__|"], "P": [" __ ", "|__)", "|   "], "R": [" __ ", "|__)", "|  \\"],
    "S": [" __ ", "(__ ", " __)"], "T": ["___", " | ", " | "], "U": ["    ", "|  |", "|__|"],
    "Y": ["    ", "\\__/", " |  "], "2": [" _ ", " _)", "(_ "], "4": ["    ", "|__|", "   |"],
    " ": ["  ", "  ", "  "],
}

NEON = {
    "pink": (255, 70, 175), "cyan": (60, 230, 255), "red": (255, 62, 58), "amber": (255, 170, 50),
    "violet": (175, 95, 255), "green": (70, 255, 140), "blue": (80, 140, 255), "orange": (255, 120, 40),
}

# animation channels: 0 steady, 1 slow breathing, 2 faulty tube (flickers), 3 other breathing
NCH = 4


def chan_levels(t):
    ph = TAU * t / LOOP
    I = np.ones(NCH, np.float32)
    I[1] = 0.9 + 0.1 * np.sin(ph * 3)
    I[3] = 0.9 + 0.1 * np.sin(ph * 4 + 2.0)
    # faulty tube: two stutters per loop, otherwise on
    f = 1.0
    for tc in (5.2, 15.6):
        d = t - tc
        if 0 <= d < 0.9:
            f = 1.0 if np.sin(d * 47 + np.sin(d * 23) * 3) > 0.15 - d * 0.4 else 0.08
        if 0.9 <= d < 1.3:
            f = 0.08 if d < 1.05 else 1.0
    I[2] = f * (0.92 + 0.08 * np.sin(ph * 5))
    return I


# ---------------------------------------------------------------- helpers
def smooth(e0, e1, x):
    s = np.clip((x - e0) / (e1 - e0), 0, 1)
    return s * s * (3 - 2 * s)


def box(a, r, axis):
    r = int(r)
    if r < 1:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(p, axis=axis, dtype=np.float32)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def blur(a, rx, ry):
    """Near-gaussian blur (3 box passes) with radii in cells."""
    for _ in range(3):
        a = box(a, max(0, round(rx / 1.7)), 1)
        a = box(a, max(0, round(ry / 1.7)), 0)
    return a


# ---------------------------------------------------------------- static layer
def build(cols, rows):
    R = cols / (2.0 * rows)                     # width in height units
    cw = 1.0 / (2 * rows)                       # one cell width in height units
    rh = 1.0 / rows                             # one cell height
    ci, ri = np.meshgrid(np.arange(cols), np.arange(rows))
    X = (((ci + 0.5) - cols / 2) * cw).astype(np.float32)
    Y = ((ri + 0.5) / rows).astype(np.float32)
    h1 = engine.hash2(ci.astype(np.float32), ri.astype(np.float32), 1.0)
    h2 = engine.hash2(ci.astype(np.float32), ri.astype(np.float32), 2.0)

    def col_of(x):
        return int(np.floor(x / cw + cols / 2))

    def row_of(y):
        return int(np.floor(y * rows))

    r0, rk = row_of(Y0), row_of(YK)
    ch = np.full((rows, cols), " ", dtype="<U1")
    fg = np.zeros((rows, cols, 3), np.float32)
    mat = np.zeros((rows, cols), np.float32)            # how much a glyph picks up neon light
    owner = np.zeros((rows, cols), np.int8)             # 0 sky, 1 far, 2 mid, 3 near, 4 pavement, 5 road
    emis = np.zeros((NCH, rows, cols, 3), np.float32)   # light emitters per channel (glow + reflection)

    # sky: deep blue at the top, violet city haze at the horizon
    s = np.clip(Y / Y0, 0, 1)
    bg = (np.array([3, 4, 11], np.float32) * (1 - s[..., None] ** 1.6)
          + np.array([72, 30, 84], np.float32) * s[..., None] ** 2.0)

    def put(r, c, chars, color, m=0.5, own=3):
        if 0 <= r < rows and 0 <= c < cols:
            ch[r, c] = chars
            fg[r, c] = color
            mat[r, c] = m
            owner[r, c] = own

    # ------------------------------------------------ buildings (three depths)
    rng = np.random.default_rng(11)
    span = R / 2 + 0.2
    W_PAL = [(255, 196, 120), (255, 214, 160), (235, 228, 205), (150, 205, 255), (120, 240, 225), (255, 160, 110)]
    toggles = []   # (r, c, period k, phase) for windows that go on/off
    WPA = np.array(W_PAL, np.float32)
    TEX = np.where(h1 > 0.82, ":", np.where(h1 > 0.55, ".", " "))
    TEX1 = np.where(h1 > 0.7, ".", " ")
    DOT = np.array([30, 32, 50], np.float32)

    def windows(x0, x1, top, depth, bottom):
        c0, c1 = col_of(x0) + 1, col_of(x1) - 1
        rt = max(row_of(top) + 2, 0)
        rb = row_of(bottom) - 1
        if depth == 3:
            ww, gap, fstep, lit_p, br = 2, 1, 2, 0.30, 1.0
        elif depth == 2:
            ww, gap, fstep, lit_p, br = 1, 1, 2, 0.34, 0.62
        else:
            ww, gap, fstep, lit_p, br = 1, 1, 1, 0.22, 0.38
        rngw = np.random.default_rng(int(abs(x0) * 1e4) + depth)
        for r in range(rt, rb + 1, fstep):
            if r < 0 or r >= rows:
                continue
            for c in range(c0 + 1, c1, ww + gap):
                lit = rngw.random() < lit_p
                col = WPA[rngw.integers(len(W_PAL))] * (br * rngw.uniform(0.55, 1.0))
                for k in range(ww):
                    cc = c + k
                    if cc >= c1 or cc < 0 or cc >= cols:
                        continue
                    if lit:
                        g = "#" if depth == 3 else ("=" if depth == 2 else ":")
                        if depth == 3 and rngw.random() < 0.25:
                            g = "="
                        put(r, cc, g, col, 0.0, depth)
                        emis[0, r, cc] += col * (0.13 if depth == 3 else 0.08)
                        if depth >= 2 and rngw.random() < 0.10:
                            toggles.append((r, cc, int(rngw.integers(1, 4)), rngw.random()))
                    else:
                        if depth == 3 or rngw.random() < 0.5:
                            put(r, cc, ".", DOT * br, 0.6, depth)

    def building(x0, x1, top, depth):
        haze = {1: 0.45, 2: 0.2, 3: 0.0}[depth]
        base = np.array([16, 16, 30], np.float32) * (1 - haze) + np.array([44, 26, 62], np.float32) * haze
        m = (X >= x0) & (X < x1) & (Y >= top) & (Y < Y0 + (0.002 if depth == 3 else 0))
        if not m.any():
            return
        tex = TEX1 if depth == 1 else TEX
        ch[m] = tex[m]
        fg[m] = base * (0.8 + 0.4 * h2[m, None])
        mat[m] = 0.55 if depth == 3 else 0.35
        owner[m] = depth
        bg[m] = bg[m] * (0.25 + haze) + np.array([5, 5, 11]) * (1 - haze)
        # outline: roof and edges
        cL, cR, rt = col_of(x0), col_of(x1) - 1, row_of(top)
        edge = np.array([46, 44, 70], np.float32) * (1 - haze * 0.5)
        for r in range(max(rt, 0), min(r0 + 1, rows)):
            put(r, cL, "|", edge, 0.9, depth)
            put(r, cR, "|", edge, 0.9, depth)
        if 0 <= rt < rows:
            for c in range(max(cL, 0), min(cR + 1, cols)):
                put(rt, c, "_" if depth > 1 else "-", edge * 1.1, 0.9, depth)
        windows(x0, x1, top, depth, Y0 - (0.075 if depth == 3 else 0.02))
        return cL, cR, rt

    # far and mid skyline, procedural across any width
    roofs = []
    for depth, wr, tr in ((1, (0.05, 0.13), (0.06, 0.40)), (2, (0.09, 0.22), (0.10, 0.38))):
        x = -span - rng.uniform(0, 0.1)
        while x < span:
            w = rng.uniform(*wr)
            top = rng.uniform(*tr)
            if depth == 1 and abs(x) < 0.35:
                top = min(top, 0.22)
            res = building(x, x + w, top, depth)
            if res and depth >= 1 and rng.random() < 0.45:
                roofs.append((res, depth))
            x += w + (rng.uniform(0.0, 0.04) if depth == 1 else rng.uniform(0.01, 0.08))

    # near street front: a hand-built centre, procedural beyond
    near = [(-0.82, -0.47, -0.08), (-0.44, -0.135, 0.30), (-0.055, 0.215, 0.13),
            (0.245, 0.52, 0.24), (0.55, 0.90, -0.06)]
    x = 0.94
    while x < span:
        w = rng.uniform(0.2, 0.36)
        near.append((x, x + w, rng.uniform(-0.1, 0.28)))
        x += w + rng.uniform(0.02, 0.07)
    x = -0.85
    while x > -span:
        w = rng.uniform(0.2, 0.36)
        near.append((x - w, x, rng.uniform(-0.1, 0.28)))
        x -= w + rng.uniform(0.02, 0.07)
    nb = []
    for (a, b, top) in near:
        res = building(a, b, top, 3)
        if res:
            nb.append((a, b, top) + res)

    # rooftop red aviation lights + antennas on some taller roofs
    beacons = []
    for (cL, cR, rt), depth in roofs:
        c = (cL + cR) // 2
        hgt = 2 if depth == 2 else 1
        for k in range(1, hgt + 1):
            put(rt - k, c, "|", np.array([40, 38, 58]) * (0.8 if depth == 2 else 0.6), 0.6, depth)
        if 0 <= rt - hgt - 1 < rows and 0 <= c < cols:
            beacons.append((rt - hgt - 1, c, rng.random()))
    for (a, b, top, cL, cR, rt) in nb:
        if top > 0.02 and rng.random() < 0.6:
            c = cL + 2 + int(rng.integers(max(1, cR - cL - 4)))
            put(rt - 1, c, "#", (40, 40, 56), 0.6, 3)   # water tank
            put(rt - 1, c + 1, "#", (40, 40, 56), 0.6, 3)
            put(rt - 2, c, "_", (46, 44, 62), 0.6, 3)
            put(rt - 2, c + 1, "_", (46, 44, 62), 0.6, 3)

    # ------------------------------------------------ neon signs
    sign_ch = np.full((rows, cols), "", dtype="<U1")
    sign_col = np.zeros((rows, cols, 3), np.float32)
    sign_chan = np.full((rows, cols), -1, np.int16)
    sign_phase = np.full((rows, cols), -1.0, np.float32)   # >= 0: chase light

    def clear(ra, rb, ca, cb):
        """Blank the facade behind a sign (rows ra..rb, cols ca..cb inclusive)."""
        ra, rb, ca, cb = max(ra, 0), min(rb, rows - 1), max(ca, 0), min(cb, cols - 1)
        if ra <= rb and ca <= cb:
            ch[ra:rb + 1, ca:cb + 1] = " "

    def neon(r, c, g, color, chan, phase=-1.0, e=1.0):
        if 0 <= r < rows and 0 <= c < cols and g != " ":
            sign_ch[r, c] = g
            sign_col[r, c] = color
            sign_chan[r, c] = chan
            sign_phase[r, c] = phase
            emis[chan, r, c] += np.array(color, np.float32) * e

    def fit_c0(c0, w, ml, mr, fit):
        """Keep a sign whole on screen: hero signs (fit) slide inwards, others are dropped if cut."""
        if c0 - ml >= 0 and c0 + w - 1 + mr <= cols - 1:
            return c0
        mid = c0 + w // 2
        if not fit or w + ml + mr > cols or not (0 <= mid < cols):   # only signs centred on screen slide in
            return None
        return int(np.clip(c0, ml, cols - 1 - mr - (w - 1)))

    def text_big(word, xc, yc, color, chan, frame=None, fit=False):
        lines = ["", "", ""]
        for i, L in enumerate(word):
            for k in range(3):
                lines[k] += FONT[L][k] + (" " if i < len(word) - 1 else "")
        w = len(lines[0])
        mg = 2 if frame else 0
        c0 = fit_c0(col_of(xc) - w // 2, w, mg + 1, mg + 1, fit) if rows >= 40 else None
        if c0 is None:                      # small terminal or no room across: a one-row sign
            text_box(word, xc, yc, color, chan, frame[0] if frame else None, fit=fit)
            return
        rt = row_of(yc) - 1
        clear(rt - 1, rt + 3, c0 - (2 if frame else 0), c0 + w + (1 if frame else -1))
        for k in range(3):
            for j, g in enumerate(lines[k]):
                neon(rt + k, c0 + j, g, color, chan)
        if frame:
            fc, fch = frame
            for j in range(-2, w + 2):
                neon(rt - 1, c0 + j, "_" if -1 <= j <= w else " ", fc, fch, e=0.6)
                neon(rt + 3, c0 + j, "-" if -1 <= j <= w else " ", fc, fch, e=0.6)
            for k in range(0, 3):
                neon(rt + k, c0 - 2, "|", fc, fch, e=0.6)
                neon(rt + k, c0 + w + 1, "|", fc, fch, e=0.6)
            neon(rt + 3, c0 - 2, "'", fc, fch, e=0.6)
            neon(rt + 3, c0 + w + 1, "'", fc, fch, e=0.6)
            neon(rt - 1, c0 - 2, ".", fc, fch, e=0.6)
            neon(rt - 1, c0 + w + 1, ".", fc, fch, e=0.6)
        return c0, rt, w

    def text_box(word, xc, yc, color, chan, fcol=None, fit=False):
        c0 = fit_c0(col_of(xc) - len(word) // 2, len(word), 1, 1, fit)
        if c0 is None:
            return
        r = row_of(yc)
        clear(r - 1, r + 1, c0 - 1, c0 + len(word))
        fcol = fcol or color
        for j, g in enumerate(word):
            neon(r, c0 + j, g, color, chan)
        for j in range(-1, len(word) + 1):
            neon(r - 1, c0 + j, "_", fcol, chan, e=0.5)
            neon(r + 1, c0 + j, "-", fcol, chan, e=0.5)
        neon(r, c0 - 1, "[", fcol, chan, e=0.5)
        neon(r, c0 + len(word), "]", fcol, chan, e=0.5)

    def text_vert(word, xc, ytop, color, chan, fcol=None):
        c = col_of(xc)
        r = row_of(ytop)
        fcol = fcol or color
        clear(r - 1, r + len(word), c - 1, c + 1)
        neon(r - 1, c - 1, ".", fcol, chan, e=0.4)
        neon(r - 1, c, "-", fcol, chan, e=0.4)
        neon(r - 1, c + 1, ".", fcol, chan, e=0.4)
        for i, g in enumerate(word):
            neon(r + i, c, g, color, chan)
            neon(r + i, c - 1, "|", fcol, chan, e=0.4)
            neon(r + i, c + 1, "|", fcol, chan, e=0.4)
        neon(r + len(word), c - 1, "'", fcol, chan, e=0.4)
        neon(r + len(word), c, "-", fcol, chan, e=0.4)
        neon(r + len(word), c + 1, "'", fcol, chan, e=0.4)
        return r, r + len(word)

    def ring(xc, yc, rad, color, chan):
        d = np.hypot(X - xc, Y - yc)
        m = np.abs(d - rad) < 0.55 * rh
        ch[d < rad] = " "
        ang = np.arctan2(Y - yc, X - xc)          # normal direction
        tang = (ang + np.pi / 2) % np.pi           # tangent 0..pi
        k = np.round(tang / (np.pi / 4)).astype(int) % 4
        gl = np.array(["-", "\\", "|", "/"])[k]
        for r, c in zip(*np.nonzero(m)):
            neon(r, c, gl[r, c], color, chan)

    def chevrons(xc, yc, n, color, chan):
        c0 = col_of(xc) - n
        r = row_of(yc)
        for i in range(n):
            ph = i / n
            neon(r - 1, c0 + 2 * i, "\\", color, 0, phase=ph, e=0.5)
            neon(r, c0 + 2 * i + 1, ">", color, 0, phase=ph, e=0.5)
            neon(r + 1, c0 + 2 * i, "/", color, 0, phase=ph, e=0.5)

    def stripes(xc, ytop, ybot, color, chan):
        c = col_of(xc)
        for r in range(row_of(ytop), row_of(ybot) + 1):
            neon(r, c, "|", color, chan)
            neon(r, c + 2, "|", NEON["pink"], 3)

    def shopfront(x0, x1, color, curtain=None):
        """Lit ground-floor window: warm interior glow, optional noren curtain."""
        rt, rb = row_of(Y0 - 0.065), r0 - 1
        cL, cR = col_of(x0) + 2, col_of(x1) - 3
        for r in range(rt, rb + 1):
            for c in range(cL, cR + 1):
                v = 0.55 + 0.45 * h2[r, c] if 0 <= r < rows and 0 <= c < cols else 0
                g = "|" if (c - cL) % 7 == 3 else (":" if h1[r % rows, c % cols] > 0.45 else ".")
                if r == rt:
                    g = "_"
                put(r, c, g, np.array(color) * v, 0.0, 3)
                if 0 <= r < rows and 0 <= c < cols:
                    emis[0, r, c] += np.array(color, np.float32) * 0.35
                    bg[r, c] += np.array(color) * 0.035
        if curtain and rt + 1 < rows:
            for c in range(cL, cR + 1):
                g = "|" if c % 3 else "'"
                put(rt + 1, c, g, curtain, 0.0, 3)

    # hero signs on the hand-built centre
    text_vert("HOTEL", -0.495, 0.14, NEON["pink"], 1, NEON["violet"])
    text_vert("BAR", -0.79, 0.30, NEON["cyan"], 3)
    text_big("RAMEN", -0.29, 0.47, NEON["orange"], 2, frame=(NEON["red"], 0), fit=True)
    shopfront(-0.44, -0.135, (255, 176, 96), curtain=(220, 50, 46))
    ring(0.105, 0.30, 0.068, NEON["cyan"], 1)
    text_big("BAR", 0.105, 0.30, NEON["pink"], 3, fit=True)
    text_box("OPEN", 0.15, 0.51, NEON["green"], 1, NEON["blue"], fit=True)
    shopfront(-0.055, 0.215, (150, 210, 255))
    chevrons(0.40, 0.42, 4, NEON["amber"], 0)
    text_box("24H", 0.31, 0.32, NEON["red"], 0, fit=True)
    stripes(0.48, 0.33, 0.52, NEON["blue"], 1)
    shopfront(0.245, 0.52, (255, 210, 150))
    text_vert("KARAOKE" if rows >= 40 else "KTV", 0.585, 0.12, NEON["violet"], 3, NEON["blue"])
    text_box("INN", 0.665, 0.43, NEON["amber"], 1, NEON["orange"], fit=True)
    shopfront(0.55, 0.90, (240, 190, 140), curtain=None)

    # procedural signs on the outer buildings
    words = ["OPEN", "BAR", "HOTEL", "SUSHI", "CAFE", "24H", "TAXI", "LIQUOR", "INN", "NOODLE"]
    pal = list(NEON.values())
    for (a, b, top, cL, cR, rt) in nb:
        if abs((a + b) / 2) < 0.92:
            continue
        rs = np.random.default_rng(int(abs(a) * 1000) + 5)
        wd = words[rs.integers(len(words))]
        colr = pal[rs.integers(len(pal))]
        kind = rs.integers(3)
        if kind == 0:
            text_vert(wd[:6], a + 0.04, max(top + 0.08, 0.08), colr, int(rs.integers(NCH)))
        elif kind == 1:
            ring((a + b) / 2, 0.33, 0.06, colr, int(rs.integers(NCH)))
        else:
            if (b - a) > 0.3 and all(L in FONT for L in wd):
                text_big(wd[:5], (a + b) / 2, 0.45, colr, int(rs.integers(NCH)))
            else:
                text_box(wd, (a + b) / 2, 0.45, colr, 1)
        shopfront(a, b, W_PAL[rs.integers(len(W_PAL))])

    # ------------------------------------------------ pavement and road
    pav = (Y >= Y0) & (Y < YK)
    road = Y >= YK
    owner[pav] = 4
    owner[road] = 5
    ch[pav] = np.where(h1[pav] > 0.75, "_", np.where(h1[pav] > 0.45, ".", " "))
    fg[pav] = np.array([30, 30, 42]) * (0.7 + 0.5 * h2[pav, None])
    mat[pav] = 0.45
    bg[pav] = (10, 9, 16)
    # kerb
    kb = ri == rk
    ch[kb] = "="
    fg[kb] = (52, 52, 66)
    mat[kb] = 0.9
    owner[kb] = 4
    # road: faint wet asphalt, lane dashes
    depth = smooth(YK, 1.0, Y)          # 0 far .. 1 near the viewer
    rtex = np.where(h1 > 0.88, ".", np.where(h1 > 0.84, ",", np.where(h2 > 0.96, "-", " ")))
    ch[road] = rtex[road]
    fg[road] = (np.array([22, 24, 34], np.float32) * (0.7 + 0.6 * h2[..., None]))[road]
    mat[road] = 0.35
    bg[road] = (np.array([7, 7, 13], np.float32)[None, None] * (1 - 0.4 * depth[..., None]))[road]
    lane_r = row_of(YK + (1 - YK) * 0.42)
    lane = (ri == lane_r) & (((ci + cols // 2) % 14) < 7)
    ch[lane] = "-"
    fg[lane] = (70, 68, 62)
    mat[lane] = 0.7

    # puddles: flattened ellipses on the road where reflections stay sharp and drops ring
    prng = np.random.default_rng(3)
    puddle = np.zeros((rows, cols), np.float32)
    for i in range(int(6 + 3 * R)):
        px = prng.uniform(-R / 2, R / 2)
        py = prng.uniform(YK + 0.05, 0.98)
        pw = prng.uniform(0.08, 0.22) * (0.6 + (py - YK) * 1.6)
        ph_ = pw * 0.18
        d = ((X - px) / pw) ** 2 + ((Y - py) / ph_) ** 2
        puddle = np.maximum(puddle, smooth(1.0, 0.55, d))
    puddle *= road

    # ------------------------------------------------ street lamp
    LX = -0.118 if R > 0.7 else -0.07
    cp = col_of(LX)
    r_top = row_of(0.245)
    r_base = rk - 1
    pole = np.array([62, 60, 72], np.float32)
    for r in range(r_top + 1, r_base + 1):
        put(r, cp, "|", pole, 0.9, 6)
        put(r, cp + 1, "|" if r > r_base - 2 else " ", pole * 0.8, 0.9, 6)
    put(r_base, cp - 1, "/", pole, 0.9, 6)
    put(r_base, cp + 2, "\\", pole, 0.9, 6)
    put(r_top, cp, ".", pole, 0.9, 6)
    arm_len = max(4, int(round(0.05 / cw)))
    for k in range(1, arm_len):
        put(r_top, cp + k, "-", pole, 0.9, 6)
    hc = cp + arm_len                 # lamp head column
    put(r_top, hc, ".", pole, 0.9, 6)
    metal, glass, core = (215, 180, 140), (255, 214, 150), (255, 250, 232)
    if rows >= 40:
        for k, g in enumerate("_/===\\_"):
            put(r_top + 1, hc - 3 + k, g, metal, 0.9, 6)
        for k, g in enumerate("\\@@@/"):
            put(r_top + 2, hc - 2 + k, g, core if g == "@" else glass, 0.0, 6)
    else:
        for k, g in enumerate("/=\\"):
            put(r_top + 1, hc - 1 + k, g, metal, 0.9, 6)
        put(r_top + 2, hc, "@", core, 0.0, 6)
    bx = (hc + 0.5 - cols / 2) * cw
    by = (r_top + 2.5) / rows
    lamp_col = np.array([255, 196, 120], np.float32)
    dl = np.hypot(X - bx, (Y - by) * 1.0)
    halo = 1.0 * np.exp(-(dl / 0.04) ** 2) + 0.55 * np.exp(-(dl / 0.12) ** 2) + 0.22 * np.exp(-(dl / 0.30) ** 2)
    # light cone below the lamp (spreads to the ground)
    below = np.clip(Y - by, 0, None)
    cone_w = 0.03 + below * 0.55
    cone = np.exp(-((X - bx) / cone_w) ** 2) * (Y > by) * np.exp(-below / 0.6) * 0.8
    pool = np.exp(-((X - bx) / 0.16) ** 2 - ((Y - (YK + 0.01)) / 0.03) ** 2) * 0.6
    lamp_light = (halo + cone)[..., None] * lamp_col
    soft = 0.24 * np.exp(-(dl / 0.07) ** 2) + 0.20 * np.exp(-(dl / 0.15) ** 2) + 0.09 * np.exp(-(dl / 0.32) ** 2)
    bg += (soft + 0.10 * cone)[..., None] * lamp_col * np.array([1.0, 0.85, 0.75])
    fg += (pool * mat * 1.5)[..., None] * lamp_col * (owner[..., None] >= 4)
    fg += ((halo * 0.7 + cone * 0.3) * mat)[..., None] * lamp_col
    # glyph dust inside the halo, where nothing else is drawn
    dust = (halo > 0.10) & (ch == " ") & (owner <= 2)
    ch[dust] = np.where(h1[dust] > 0.66, ":", ".")
    fg[dust] = lamp_col * np.clip(halo[dust, None] * 0.9, 0, 0.6)

    # ------------------------------------------------ glows and reflections per channel
    glow = np.zeros((NCH, rows, cols, 3), np.float32)
    wide = np.zeros((NCH, rows, cols, 3), np.float32)
    refl = np.zeros((NCH, rows - r0, cols, 3), np.float32)
    s_near = max(1.0, 0.022 / cw)
    s_far = max(2.0, 0.075 / cw)
    srcrow = np.arange(r0, rows)
    # mirror about the pavement line, slightly compressed (reflection points nearer the viewer)
    src = np.round(r0 - 1 - (srcrow - r0) / 0.85).astype(int)
    ok_src = src >= 0
    src = np.clip(src, 0, rows - 1)
    def blur_stack(a, rx, ry):
        """blur() over the whole (NCH, rows, cols, 3) stack at once."""
        for _ in range(3):
            a = box(a, max(0, round(rx / 1.7)), 2)
            a = box(a, max(0, round(ry / 1.7)), 1)
        return a

    glow = blur_stack(emis, s_near, s_near / 2) * 2.2
    wide = blur_stack(emis, s_far, s_far / 2) * 4.0
    # reflection: mirror the emitters (+ some of the glow), smear toward the viewer
    out = (emis * 0.9 + glow * 0.5)[:, src] * ok_src[None, :, None, None]
    for i in range(1, out.shape[1]):
        out[:, i] = np.maximum(out[:, i], out[:, i - 1] * 0.92)
    refl = out.astype(np.float32)
    # the lamp's own long reflection: a warm column under the bulb on the wet road
    yy = Y[r0:]
    colw = 0.010 + (yy - YK) * 0.07
    lamp_ref = np.exp(-((X[r0:] - bx) / colw) ** 2) * (yy >= YK) * (0.35 + 0.65 * smooth(1.0, YK, yy))
    refl[0] += (lamp_ref * 1.3)[..., None] * lamp_col
    refl[0] += (pool[r0:] * 0.5)[..., None] * lamp_col

    # rooftop beacons
    beac = np.array(beacons, dtype=np.float32).reshape(-1, 3)

    # toggling windows
    tog = np.array(toggles, dtype=np.float32).reshape(-1, 4)

    # ------------------------------------------------ rain drops (three depths)
    layers = []
    drng = np.random.default_rng(21)
    xmin, xmax = -4, cols + 4 + int(0.5 * rows)
    # (count per cell, wraps per loop, speed rows/s per row, length rows, brightness, lands between)
    for name, dens, n, v, ln, br, land in (("far", 0.030, 8, 0.85, 1.4, 0.36, (Y0 - 0.02, YK + 0.06)),
                                           ("mid", 0.016, 12, 1.45, 2.8, 0.62, (YK + 0.02, 0.86)),
                                           ("near", 0.0100, 20, 2.3, 5.5, 1.0, (0.80, 1.02))):
        N = int(dens * cols * rows) + 10
        layers.append(dict(
            name=name, N=N, n=n, v=v * rows, ln=max(1.0, ln * rows / 56), br=br,
            phi=drng.random(N).astype(np.float32),
            xs=drng.uniform(xmin, xmax, (N, n)).astype(np.float32),
            yg=(drng.uniform(*land, (N, n)) * rows).astype(np.float32),
            post=0.35 if name != "far" else 0.15,
        ))

    # ------------------------------------------------ fine rain lines (shown only where lit)
    frng = np.random.default_rng(31)
    J = np.floor(ci - RAIN_SLOPE * ri).astype(int)
    NJ = J.max() + 1
    Lj = frng.integers(8, 17, NJ).astype(np.float32) * max(1.0, rows / 56)
    vj = 1.25 * rows
    kj = np.maximum(1, np.round(vj * LOOP / Lj))
    Vj = (kj * Lj / LOOP).astype(np.float32)
    fine = dict(L=Lj[J], V=Vj[J], A=frng.random(NJ).astype(np.float32)[J],
                F=frng.uniform(0.18, 0.32, NJ).astype(np.float32)[J],
                g=np.where(np.floor(ci - RAIN_SLOPE * (ri + 1)) != J, "/", "|"))

    # ------------------------------------------------ car sprite (faces right)
    CAR = ["          ___________          ",
           "       _ /  ::: | ::: \\_        ",
           "  ____/_\\_____________|___\\___  ",
           " |*   .-.               .-.   o] ",
           " '---( O )-------------( O )--'  "]
    wmax = max(len(l) for l in CAR)
    CAR = [l.ljust(wmax) for l in CAR]
    spr = np.array([list(l) for l in CAR])
    role = np.zeros(spr.shape, np.int8)
    for r in range(spr.shape[0]):
        nz = np.nonzero(spr[r] != " ")[0]
        if len(nz):
            role[r, nz[0]:nz[-1] + 1] = 2
    role[(spr != " ") & (role > 0)] = 1
    role[spr == ":"] = 3
    role[(spr == "O")] = 4
    role[spr == "o"] = 5
    role[spr == "*"] = 6
    spr = np.where((role == 2) & (spr == " "), ".", spr)
    car_head = tuple(int(v[0]) for v in np.nonzero(spr == "o"))
    car_tail = tuple(int(v[0]) for v in np.nonzero(spr == "*"))

    crng = np.random.default_rng(5)
    colr = crng.random(cols).astype(np.float32) ** 1.5
    colp = crng.random(cols).astype(np.float32)
    colch = np.array(list("|||||!:'"))[crng.integers(0, 8, cols)]
    # ripple pattern for the reflections: per road row, short dashes with gaps (broken, horizontal)
    nr = max(rows - r0, 0)
    rip_on = np.zeros((nr, cols), bool)
    rip_end = np.zeros((nr, cols), bool)
    for r in range(nr):
        c = int(crng.integers(0, 4))
        dense = 0.55 + 0.35 * crng.random()
        while c < cols:
            ln = int(crng.integers(2, 8))
            if crng.random() < dense:
                rip_on[r, c:c + ln] = True
                rip_end[r, c] = rip_end[r, min(c + ln - 1, cols - 1)] = True
            c += ln + int(crng.integers(1, 4))
    rip_k = crng.integers(1, 5, nr).astype(np.float32)
    rip_ph = (crng.random(nr) * TAU).astype(np.float32)
    rip_amp = (0.6 + 1.6 * crng.random(nr)).astype(np.float32)
    vig = np.clip(1 - 0.22 * (X / (R / 2)) ** 2 - 0.18 * ((Y - 0.45) / 0.55) ** 2, 0.55, 1).astype(np.float32)
    return dict(rip_on=rip_on, rip_end=rip_end, rip_k=rip_k, rip_ph=rip_ph, rip_amp=rip_amp, vig=vig, colch=colch, colr=colr, colp=colp, R=R, cw=cw, rh=rh, X=X, Y=Y, ci=ci, ri=ri, h1=h1, h2=h2, ch=ch, fg=fg, bg=bg, mat=mat,
                owner=owner, sign_ch=sign_ch, sign_col=sign_col, sign_chan=sign_chan,
                sign_phase=sign_phase, has_sign=sign_chan >= 0, glow=glow, wide=wide, refl=refl,
                r0=r0, rk=rk, puddle=puddle, lamp_light=lamp_light, beac=beac, tog=tog,
                layers=layers, fine=fine, car=(spr, role), car_head=car_head, car_tail=car_tail, bx=bx, by=by, depth=depth, sky=(owner == 0) & (ch == " "))


# ---------------------------------------------------------------- per frame
REF_RAMP = np.array(list(" .:;;||||!!"))


WALKER = ([" .-^^-. ", "/______\\", "   o|   ", "  /#\\   ", "  / \\   "],
          [" .-^^-. ", "/______\\", "   o|   ", "  /#\\   ", "   |\\   "])
MIRROR = str.maketrans("/\\()<>", "\\/)(><")


def scene(cols, rows, t):
    key = (cols, rows)
    if key not in _cache:
        _cache.clear()
        _cache[key] = build(cols, rows)
    S = _cache[key]
    t = float(t) % LOOP
    ph = TAU * t / LOOP
    X, Y, ci, ri = S["X"], S["Y"], S["ci"], S["ri"]
    R, cw = S["R"], S["cw"]
    r0 = S["r0"]

    I = chan_levels(t)
    G = np.tensordot(I, S["glow"], axes=1)           # neon bloom (rows, cols, 3)
    Wd = np.tensordot(I, S["wide"], axes=1)
    chars = S["ch"].copy()
    fg = S["fg"] + (G * 0.55 + Wd * 0.35) * S["mat"][..., None]
    bg = S["bg"] + G * 0.04 + Wd * 0.15

    # ---- drifting low cloud texture in the sky (lit violet from below)
    sky = S["sky"]
    if sky.any():
        xs, ys = X[sky], Y[sky]
        n = (np.sin(xs * 9.0 + ys * 4 - ph) + np.sin(xs * 17.0 - ys * 9 + 2 * ph + 1.3) * 0.6
             + np.sin(xs * 31.0 + ys * 21 - 3 * ph) * 0.35)
        n = n / 1.95 * 0.5 + 0.5
        lvl = n * (0.35 + 0.65 * np.clip(ys / Y0, 0, 1)) + (S["h1"][sky] - 0.5) * 0.25
        cg = np.where(lvl > 0.68, "~", np.where(lvl > 0.56, "-", np.where(lvl > 0.47, ".", " ")))
        chars[sky] = cg
        fg[sky] = np.array([52, 40, 84]) * (0.6 + lvl[:, None]) + G[sky] * 0.4 + Wd[sky] * 0.4

    # ---- windows switching on and off
    tg = S["tog"]
    if len(tg):
        r, c = tg[:, 0].astype(int), tg[:, 1].astype(int)
        v = np.clip(0.5 + 2.5 * np.sin(ph * tg[:, 2] + tg[:, 3] * TAU), 0.06, 1.0)
        fg[r, c] *= v[:, None]
        chars[r, c] = np.where(v < 0.3, "-", chars[r, c])

    # ---- rooftop beacons (slow red blink)
    bc = S["beac"]
    if len(bc):
        r, c = bc[:, 0].astype(int), bc[:, 1].astype(int)
        v = np.clip(np.sin(ph * 10 + bc[:, 2] * TAU) * 3 - 1.6, 0, 1)
        chars[r, c] = np.where(v > 0.05, "*", ".")
        fg[r, c] = np.array([255, 50, 40]) * (0.25 + 0.75 * v[:, None])
        for dr, dc, k in ((0, -1, 0.3), (0, 1, 0.3), (-1, 0, 0.2), (1, 0, 0.2)):
            rr, cc = np.clip(r + dr, 0, rows - 1), np.clip(c + dc, 0, cols - 1)
            bg[rr, cc] += np.array([90, 12, 10]) * (k * v[:, None])

    # ---- neon tubes
    hs = S["has_sign"]
    chan = S["sign_chan"][hs]
    lv = I[chan]
    phs = S["sign_phase"][hs]
    chase = phs >= 0
    if chase.any():   # amber arrows light up one after another, 8 sweeps per loop
        a = (t / LOOP * 8 - phs[chase]) % 1.0
        lv[chase] = 0.3 + 0.7 * np.exp(-a * 3.0)
    scol = S["sign_col"][hs]
    core = scol + (255 - scol) * 0.22
    lit = core * (0.3 + 0.7 * lv)[:, None]
    unlit = np.array([34, 28, 38], np.float32) + scol * 0.06
    fg[hs] = np.where((lv > 0.12)[:, None], lit, unlit)
    chars[hs] = S["sign_ch"][hs]

    # ---- wet street: reflections shimmer sideways and break into ripple bands
    Rf = np.tensordot(I, S["refl"], axes=1)          # (rows - r0, cols, 3)
    yy = Y[r0:]
    xs = X[r0:]
    dep = np.clip((yy - Y0) / (1 - Y0), 0, 1)
    pud = S["puddle"][r0:]
    amp = (0.6 + dep * 3.2) * (1 - 0.6 * pud)        # columns
    off = amp * (np.sin(yy * 180 + 2 * ph * 3 + xs * 6) * 0.6 + np.sin(yy * 97 - ph * 5 + xs * 13) * 0.4)
    src = np.clip(ci[r0:] + off, 0, cols - 1)
    i0 = np.floor(src).astype(int)
    fr = (src - i0)[..., None]
    i1 = np.minimum(i0 + 1, cols - 1)
    rr = np.arange(rows - r0)[:, None]
    Rs = Rf[rr, i0] * (1 - fr) + Rf[rr, i1] * fr
    band = 0.72 + 0.28 * np.sin(yy * 120 + np.sin(xs * 9 + ph) * 2.0 - ph * 6)
    cm = np.clip(0.4 + 0.75 * S['colr'] * (0.6 + 0.4 * np.sin(ph * 2 + S['colp'] * TAU)), 0, 1)
    band = band * (cm[None, :] * (1 - 0.5 * pud) + 0.5 * pud)
    strength = 2.0 * (0.55 + 0.45 * pud) * band * (0.7 + 0.3 * dep)
    strength *= (S["owner"][r0:] >= 4)
    Rs *= strength[..., None]
    lum = Rs.max(-1) / 255.0
    use = lum > 0.11
    sub = (slice(r0, rows),)
    cs = chars[sub]
    fs = fg[sub]
    bs = bg[sub]
    lvl = np.clip(lum * 1.2, 0, 0.999)
    # the light breaks into short horizontal ripples that slide a little sideways, row by row
    shift = np.round(S["rip_amp"] * np.sin(ph * S["rip_k"] + S["rip_ph"])).astype(int)
    cidx = (np.arange(cols)[None, :] + shift[:, None]) % cols
    rr_ = np.arange(rows - r0)[:, None]
    on = S["rip_on"][rr_, cidx]
    end = S["rip_end"][rr_, cidx]
    rch = np.where(lvl > 0.5, np.where(end, "-", "="), np.where(lvl > 0.26, np.where(end, "-", "~"),
                   np.where(lvl > 0.15, "-", ".")))
    keep = S["owner"][r0:] == 6                       # the lamp post stays in front
    use &= ~keep
    dash = use & on
    cs[dash] = rch[dash]
    fs[dash] = np.maximum(fs[dash], np.clip(Rs[dash] * 1.7 + 18, 0, 255))
    gap = use & ~on                                   # between the ripples only a faint tint on the wet road
    fs[gap] = np.maximum(fs[gap], np.clip(Rs[gap] * 0.42, 0, 255))
    bs += Rs * (0.11 + 0.09 * pud[..., None])

    # ---- two people with umbrellas walk along the pavement (one each way, wrap off-screen)
    if rows >= 36:
        feet = (S["r0"] + S["rk"]) // 2
        for k, (dirn, off, ucol) in enumerate(((-1, 0.0, (210, 40, 70)), (1, 0.47, (60, 170, 200)))):
            f = (t / LOOP + off) % 1.0
            cx = int(round((cols + 12) - f * (cols + 24))) if dirn < 0 else int(round(-12 + f * (cols + 24)))
            step = int(np.floor(t * 40 / LOOP * 2 + k)) % 2
            spr = WALKER[step] if dirn < 0 else [l[::-1].translate(MIRROR) for l in WALKER[step]]
            h = len(spr)
            for i, line in enumerate(spr):
                r = feet - h + 1 + i
                for j, g in enumerate(line):
                    c = cx - len(line) // 2 + j
                    if g == " " or not (0 <= r < rows and 0 <= c < cols):
                        continue
                    if i < 2:
                        colr = np.array(ucol, np.float32) * (1.0 if i == 0 else 0.75) + G[r, c] * 0.5
                    elif g == "o":
                        colr = np.array([120, 104, 100], np.float32) + G[r, c] * 0.6
                    else:
                        colr = np.array([46, 46, 62], np.float32) + G[r, c] * 0.9 + Wd[r, c] * 0.5
                    chars[r, c] = g
                    fg[r, c] = np.clip(colr, 0, 255)

    # ---- the car (drives left to right once per loop)
    beam = None
    solid = np.zeros((rows, cols), bool)
    T0, DUR = 8.2, 5.6
    u = (t - T0) / DUR
    if 0.0 <= u <= 1.0:
        spr, role = S["car"]
        h, w = spr.shape
        front = -2 + u * (cols + w + int(0.35 * cols))          # column of the car's nose
        c0 = int(np.floor(front)) - w + 1
        rb = int(np.floor(0.925 * rows))
        r0c = rb - h + 1
        rr, cc = np.nonzero(role > 0)
        R_, C_ = rr + r0c, cc + c0
        ok = (R_ >= 0) & (R_ < rows) & (C_ >= 0) & (C_ < cols)
        rr, cc, R_, C_ = rr[ok], cc[ok], R_[ok], C_[ok]
        rl = role[rr, cc]
        g = spr[rr, cc]
        Gc, Wc = G[R_, C_], Wd[R_, C_]
        col = np.zeros((len(rr), 3), np.float32)
        col[rl == 1] = (np.array([118, 122, 142]) + Gc * 1.3 + Wc * 0.8)[rl == 1]          # outline
        col[rl == 2] = (np.array([30, 30, 40]) + Gc * 0.7 + Wc * 0.6)[rl == 2]          # panels
        col[rl == 3] = (np.array([60, 110, 130]) + Gc * 1.0 + Wc * 0.7)[rl == 3]          # glass
        col[rl == 4] = (70, 70, 82)                                                     # tyres
        col[rl == 5] = (255, 250, 230)                                                  # headlight
        col[rl == 6] = (255, 45, 55)                                                    # tail light
        chars[R_, C_] = g
        solid[R_, C_] = True
        fg[R_, C_] = np.clip(col, 0, 255)
        bg[R_, C_] = (5, 5, 9)
        Sx = lambda c: (c + 0.5 - cols / 2) * cw
        hr, hc = S["car_head"]
        tr, tc = S["car_tail"]
        hx, hy = Sx(c0 + hc), (r0c + hr + 0.5) / rows
        tx, ty = Sx(c0 + tc), (r0c + tr + 0.5) / rows
        yb = (rb + 1) / rows
        hl = np.array([255, 250, 228], np.float32)
        tl = np.array([255, 40, 50], np.float32)
        Xc, Yr = X[0][None, :], Y[:, 0][:, None]           # x per column, y per row (broadcast)
        hcol = int(np.clip(np.searchsorted(X[0], hx), 0, cols))
        beam = np.zeros((rows, cols), np.float32)
        # beam: a cone ahead of the car, slightly dipped (only right of the lamp), plus a flare on the lamp
        dx = Xc[:, hcol:] - hx
        if dx.size:
            axis = hy + 0.05 * dx
            wdt = 0.014 + 0.30 * dx
            beam[:, hcol:] = np.exp(-((Yr - axis) / wdt) ** 2) * np.exp(-dx / 0.9) * 0.9
        rr0, rr1 = max(int((hy - 0.08) * rows), 0), min(int((hy + 0.08) * rows) + 2, rows)
        cc0, cc1 = max(hcol - int(0.1 / cw), 0), min(hcol + int(0.1 / cw) + 2, cols)
        if rr1 > rr0 and cc1 > cc0:
            dh = np.hypot(Xc[:, cc0:cc1] - hx, (Yr[rr0:rr1] - hy) * 1.4)
            beam[rr0:rr1, cc0:cc1] += np.exp(-(dh / 0.025) ** 2) * 1.2
        bg += (beam * 0.07)[..., None] * hl
        tcol = int(np.searchsorted(X[0], tx))
        tr0, tr1 = max(int((ty - 0.08) * rows), 0), min(int((ty + 0.08) * rows) + 2, rows)
        tc0, tc1 = max(tcol - int(0.1 / cw), 0), min(tcol + int(0.1 / cw) + 2, cols)
        if tr1 > tr0 and tc1 > tc0:
            dt_ = np.hypot(Xc[:, tc0:tc1] - tx, (Yr[tr0:tr1] - ty) * 1.4)
            bg[tr0:tr1, tc0:tc1] += (np.exp(-(dt_ / 0.025) ** 2) * 0.35)[..., None] * tl
        # wet road: light pool ahead + long glare streaks under head and tail lights (rows below the car)
        rb1 = int(np.searchsorted(Y[:, 0], yb, side="right"))
        if rb1 < rows:
            sl = slice(rb1, rows)
            road = S["owner"][sl] == 5
            below = Yr[sl] - yb
            glare_h = np.exp(-((Xc - hx) / (0.006 + 0.05 * below)) ** 2) * (1 - 0.5 * below / 0.1)
            glare_t = np.exp(-((Xc - tx) / (0.005 + 0.035 * below)) ** 2)
            ahead = np.zeros(road.shape, np.float32)
            if dx.size:
                ahead[:, hcol:] = np.exp(-(below / 0.035) ** 2) * np.exp(-dx / 0.45)
            fgs, bgs, chs = fg[sl], bg[sl], chars[sl]
            fgs += (ahead * road * (chs != " "))[..., None] * (hl * 0.5)
            gl = (glare_h * 1.2)[..., None] * hl + (glare_t * 0.9)[..., None] * tl
            gm = road & (gl.max(-1) > 40)
            gm[np.clip(R_ - rb1, 0, None)[R_ >= rb1], C_[R_ >= rb1]] = False
            chs[gm] = np.where(gl[gm].max(-1) > 150, "|", ":")
            fgs[gm] = np.maximum(fgs[gm], np.clip(gl[gm], 0, 255))
            bgs += (gl * 0.06 + (ahead * 0.03)[..., None] * hl) * road[..., None]

    # ---- rain: three depths, slanted streaks, lit by every light they pass
    light = S["lamp_light"] + G * 0.9 + Wd * 0.9
    if beam is not None:
        light = light + beam[..., None] * np.array([255, 250, 228])
    # fine rain that only shows where light catches it (lamp cone, headlights, close to neon)
    FR = S["fine"]
    fl = S["lamp_light"] + G * 0.5
    if beam is not None:
        fl = fl + beam[..., None] * np.array([255, 250, 228]) * 1.8
    fl_l = fl.max(-1)
    u = ((ri - FR["V"] * t) / FR["L"] + FR["A"]) % 1.0
    vis = (u < FR["F"]) & (fl_l > 40) & ~solid & ~S["has_sign"]
    if vis.any():
        k = np.clip((fl_l[vis] - 45) / 160, 0, 1)[:, None]
        colr = (np.array([120, 130, 150]) * 0.4 + fl[vis] * 0.75) * k * (1 - 0.5 * u[vis] / FR["F"][vis])[:, None]
        better = colr.max(-1) > fg[vis].max(-1) * 0.9
        rr_, cc_ = np.nonzero(vis)
        rr_, cc_ = rr_[better], cc_[better]
        chars[rr_, cc_] = FR["g"][rr_, cc_]
        fg[rr_, cc_] = np.clip(colr[better], 0, 255)

    for Lr in S["layers"]:
        n, v, ln, br = Lr["n"], Lr["v"], Lr["ln"], Lr["br"]
        P = LOOP / n
        cyc_f = t / P + Lr["phi"]
        cyc = np.floor(cyc_f).astype(int) % n
        s = cyc_f - np.floor(cyc_f)
        idx = np.arange(Lr["N"])
        x_g = Lr["xs"][idx, cyc]
        y_g = Lr["yg"][idx, cyc]
        tau = s * P - (P - Lr["post"])                    # seconds since landing (<0 still falling)
        y_head = y_g + v * np.minimum(tau, 0)
        falling = tau < 0
        base = np.array([140, 155, 190], np.float32) * br
        K = int(np.ceil(ln)) + 1
        for k in range(K):
            yk = y_head - k
            fade = np.full(Lr["N"], np.clip(ln - k, 0, 1) * (1.0 - 0.35 * k / K), np.float32)
            xk = x_g + RAIN_SLOPE * (yk - y_g)
            r = np.floor(yk).astype(int)
            c = np.floor(xk).astype(int)
            ok = falling & (r >= 0) & (r < rows) & (c >= 0) & (c < cols) & (fade > 0.05)
            if not ok.any():
                continue
            r, c, fd = r[ok], c[ok], fade[ok]
            if Lr["name"] == "far":
                g = np.where(k == 0, "'", ":") if K > 1 else "'"
                g = np.full(len(r), "'" if k == 0 else "|")
            else:
                step = np.floor(xk[ok] - RAIN_SLOPE) != c
                g = np.where(step, "/", "|")
            col = (base + light[r, c] * (0.55 * br + 0.15)) * fd[:, None]
            cur = fg[r, c].max(-1)
            win = (col.max(-1) > cur * 0.8) & (cur < 190)
            r, c = r[win], c[win]
            chars[r, c] = g[win]
            fg[r, c] = np.clip(col[win], 0, 255)
        if Lr["name"] == "far":
            continue
        # splash crown, then a ripple ring in puddles
        land = (tau >= 0)
        if not land.any():
            continue
        tl_, xl, yl = tau[land], x_g[land], y_g[land]
        r = np.floor(yl).astype(int)
        c = np.floor(xl).astype(int)
        ok = (r >= 1) & (r < rows) & (c >= 1) & (c < cols - 1)
        ok[ok] &= ~solid[r[ok], c[ok]]
        tl_, r, c, xl = tl_[ok], r[ok], c[ok], xl[ok]
        lit = np.clip(light[r, c] * 0.6 + np.array([90, 100, 120]) * br, 0, 255)
        a = tl_ < 0.06
        chars[r[a], c[a]] = "o"
        fg[r[a], c[a]] = lit[a]
        b = (tl_ >= 0.06) & (tl_ < 0.16) & (r > 0)
        for dc, g in ((-1, "."), (1, "."), (0, "'")):
            rr_ = r[b] - (1 if g == "'" else 0)
            chars[rr_, c[b] + dc] = g
            fg[rr_, c[b] + dc] = lit[b] * 0.85
        if Lr["name"] == "near" or True:
            pd = S["puddle"][r, c] > 0.3
            rg = pd & (tl_ >= 0.04)
            if rg.any():
                age = (tl_[rg] - 0.04) / (Lr["post"] - 0.04)
                rad = 0.6 + age * (5.0 if Lr["name"] == "near" else 3.0) * cols / 160
                fade = (1 - age) ** 1.5
                rr0, cc0, lt = r[rg], xl[rg], lit[rg]
                for ang in np.linspace(0, TAU, 14, endpoint=False):
                    px = np.floor(cc0 + np.cos(ang) * rad).astype(int)
                    py = np.floor(rr0 + 0.5 + np.sin(ang) * rad * 0.22).astype(int)
                    okp = (px >= 0) & (px < cols) & (py >= 0) & (py < rows)
                    okp[okp] &= ~solid[py[okp], px[okp]]
                    g = "-" if abs(np.sin(ang)) > 0.7 else ("(" if np.cos(ang) < 0 else ")")
                    px, py = px[okp], py[okp]
                    colr = np.clip(lt[okp] * (0.5 + 0.6 * fade[okp, None]) + fg[py, px] * 0.6, 0, 255)
                    keepc = colr.max(-1) > fg[py, px].max(-1)
                    chars[py[keepc], px[keepc]] = g
                    fg[py[keepc], px[keepc]] = colr[keepc]

    # ---- grade: soft vignette, slight lift so dim glyphs read
    fg = np.clip(fg * S["vig"][..., None], 0, 255)
    bg = bg * S["vig"][..., None]
    v = np.maximum(fg.max(axis=2, keepdims=True), 1.0) / 255.0
    fg = np.clip(fg * (v ** 0.82 / v), 0, 255)
    bg = np.clip(bg, 0, 255)
    return chars, fg, bg


if __name__ == "__main__":
    engine.main(scene, "Rainy night in a neon city")

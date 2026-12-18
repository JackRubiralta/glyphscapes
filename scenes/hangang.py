#!/usr/bin/env python3
"""Winter sunset on the Han river: snowy park, glowing lamp, cat, arch bridge and metro.

Inspired by a @leo.code.art reel. Run: glyphscapes hangang

The picture is painted as pixel art (supersampled, then averaged per cell) into the
cell backgrounds; each cell then carries a glyph in a lighter tint of its own colour,
picked by what the cell is (water, snow, wood, sky ...), so it reads as a solid picture
with character texture on top.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 20.0                       # seconds; every motion repeats exactly
TAU = 2 * np.pi
SY, SX = 2, 2                     # supersampling per cell (rows, cols)
BG_K = 0.86                       # cell background = picture * BG_K
_cache = {}

SUN = (0.655, 0.188, 0.036)       # art units: x, y, radius
LAMP_X = 0.742
CAT = (0.605, 0.700)
HORIZ = 0.400                     # river top (under the bridge deck)
BANK = 0.588                      # near bank (snow starts)
DECK = 0.352                      # top of the bridge deck / train floor

# material ids (glyph families)
(M_SKY, M_SUN, M_CLOUD, M_CITY, M_WIN, M_ROOF, M_TOWER, M_ARCH, M_HANG, M_DECK, M_GIRD,
 M_PIER, M_WATER, M_LIP, M_BUSH, M_SNOW, M_SHADE, M_PRINT, M_WOOD, M_BSNOW, M_LEG,
 M_POST, M_RAIL, M_RSNOW, M_TREE, M_TSNOW, M_TWIG, M_GRASS, M_SPIRE, M_LAMP) = range(30)


# the cat: square-pixel art drawn with half blocks (two pixels per cell, top and bottom), sitting and
# facing us - ears with pink insides, dark eyes, cream muzzle and chest, tabby stripes, tail curled
# round on the snow. "." = transparent.
CAT_PAL = {"O": (210, 124, 56), "L": (238, 164, 92), "D": (146, 72, 34), "C": (242, 230, 210),
           "K": (34, 26, 22), "P": (232, 150, 146), "N": (196, 104, 100), "T": (196, 112, 50)}
CAT_PIX = {
    "big": [".O.....O.",
            ".OO...OO.",
            ".OPOOOPO.",
            "OOLODOLOO",
            "OOKOOOKOO",
            "OCCCNCCCO",
            ".OCCCCCO.",
            "..OCCCO..",
            ".DOCCCOD.",
            ".ODCCCDO.",
            "ODOCCCODO",
            "OOCC.CCOO"],
    "small": [".O...O.",
              ".OPOPO.",
              "OOOOOOO",
              "OKOOOKO",
              "OCCNCCO",
              ".OCCCO.",
              ".DOCOD.",
              "OOCCCOO"],
    "tiny": ["O...O",
             "OKOKO",
             "OCNCO",
             ".DCD.",
             "OOCOO",
             "O...."],
}
# tail pixels per pose (row from the sprite bottom, col from its left edge): lies on the snow, tip flicks
CAT_TAIL = {"big": [[(0, -1), (0, -2), (0, -3), (-1, -4), (-1, -5)],
                    [(0, -1), (0, -2), (0, -3), (-1, -4), (-2, -4)],
                    [(0, -1), (0, -2), (-1, -3), (-2, -3), (-3, -2)]],
            "small": [[(0, -1), (0, -2), (-1, -3)], [(0, -1), (0, -2), (-1, -3), (-2, -3)],
                      [(0, -1), (-1, -2), (-2, -2)]],
            "tiny": [[(0, -1)], [(0, -1), (-1, -1)], [(0, -1), (-1, -2)]]}


def cat_cells(kind, r0, c0, pose):
    """Cell list [(r, c, bg or None, fg, glyph)] for the sprite with its top-left cell at (r0, c0)."""
    pix = [list(line) for line in CAT_PIX[kind]]
    H, W = len(pix), len(pix[0])
    px = {}
    for y in range(H):
        for x in range(W):
            if pix[y][x] != ".":
                px[(y, x)] = CAT_PAL[pix[y][x]]
    tail = CAT_TAIL[kind][pose]
    for i, (dy, dx) in enumerate(tail):
        px[(H - 1 + dy, dx)] = CAT_PAL["D"] if i == len(tail) - 1 else CAT_PAL["T"]
    off = H % 2                                         # bottom of the sprite sits on a cell's bottom edge
    out = {}
    for (y, x), col in px.items():
        yy = y + off
        out.setdefault((yy // 2, x), [None, None])[yy % 2] = col
    cells = []
    for (cy, cx), (top, bot) in out.items():
        r, c = r0 + cy, c0 + cx
        if top is not None and bot is not None:
            cells.append((r, c, bot, top, "\u2580"))
        elif top is not None:
            cells.append((r, c, None, top, "\u2580"))
        else:
            cells.append((r, c, None, bot, "\u2584"))
    return cells


# ---------------------------------------------------------------- helpers
def lerp(a, b, k):
    k = np.asarray(k, np.float32)
    if k.ndim == 2:
        k = k[..., None]
    return np.asarray(a, np.float32) + (np.asarray(b, np.float32) - np.asarray(a, np.float32)) * k


def gradient(y, stops):
    ys = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32)
    return np.stack([np.interp(y, ys, cs[:, i]) for i in range(3)], -1).astype(np.float32)


def seg_dist(X, Y, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    L = dx * dx + dy * dy + 1e-12
    h = np.clip(((X - x0) * dx + (Y - y0) * dy) / L, 0, 1)
    return np.hypot(X - x0 - dx * h, Y - y0 - dy * h)


def hsh(a, b, seed=0.0):
    return engine.hash2(np.asarray(a, np.float32), np.asarray(b, np.float32), seed)


class Canvas:
    """Supersampled picture + per-cell material map."""

    def __init__(self, cols, rows):
        R = cols / (2.0 * rows)
        if R >= 1:
            z, off = 1.0, 0.0
        else:                                   # portrait: fit the width, extend sky + snow
            z = max(R, 0.78)
            off = (1 - z) * 0.42
        self.cols, self.rows, self.R, self.z, self.off = cols, rows, R, z, off
        H, W = rows * SY, cols * SX
        u = (np.arange(W, dtype=np.float32) + 0.5) / W
        v = (np.arange(H, dtype=np.float32) + 0.5) / H
        self.AX = np.repeat((0.5 + (u - 0.5) * R / z)[None, :], H, 0)
        self.AY = np.repeat(((v - off) / z)[:, None], W, 1)
        uc = (np.arange(cols, dtype=np.float32) + 0.5) / cols
        vc = (np.arange(rows, dtype=np.float32) + 0.5) / rows
        self.ax = np.repeat((0.5 + (uc - 0.5) * R / z)[None, :], rows, 0)
        self.ay = np.repeat(((vc - off) / z)[:, None], cols, 1)
        self.px = 1.0 / (rows * z)              # one cell height in art units
        self.pw = self.px / 2                   # one cell width
        self.axL = 0.5 - R / z / 2
        self.axR = 0.5 + R / z / 2
        self.img = np.zeros((H, W, 3), np.float32)
        self.mat = np.full((rows, cols), M_SKY, np.int16)
        self.glyph = np.full((rows, cols), "", "<U1")   # forced glyphs

    def row(self, y):
        return int(np.floor((y * self.z + self.off) * self.rows))

    def col(self, x):
        return int(np.floor((x - self.axL) / (self.axR - self.axL) * self.cols))

    def cellpaint(self, r, c, col, mat=None, glyph=None, alpha=1.0):
        """Paint whole cells (pixel-snapped detail)."""
        r, c = np.broadcast_arrays(np.atleast_1d(r), np.atleast_1d(c))
        ok = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
        r, c = r[ok], c[ok]
        if not len(r):
            return
        im = self.img.reshape(self.rows, SY, self.cols, SX, 3)
        cur = im[r, :, c, :]
        im[r, :, c, :] = cur + (np.asarray(col, np.float32) - cur) * alpha
        if mat is not None:
            self.mat[r, c] = mat
        if glyph is not None:
            self.glyph[r, c] = glyph

    def cells(self, m):
        h, w = m.shape[:2]
        return m.reshape(h // SY, SY, w // SX, SX).sum(3).sum(1) * (1.0 / (SY * SX))

    def sub(self, x0, x1, y0, y1):
        """Pixel slices (aligned to whole cells) covering the art-unit box, or None if off screen."""
        H, W = self.img.shape[:2]
        c0 = (x0 - self.axL) / (self.axR - self.axL) * W
        c1 = (x1 - self.axL) / (self.axR - self.axL) * W
        r0 = (y0 * self.z + self.off) * H
        r1 = (y1 * self.z + self.off) * H
        c0 = int(max(0, np.floor(c0 / SX) * SX)); c1 = int(min(W, np.ceil(c1 / SX) * SX))
        r0 = int(max(0, np.floor(r0 / SY) * SY)); r1 = int(min(H, np.ceil(r1 / SY) * SY))
        if c1 <= c0 or r1 <= r0:
            return None
        return slice(r0, r1), slice(c0, c1)

    def paint(self, mask, col, mat=None, alpha=1.0, thr=0.5, glyph=None, sl=None):
        """Blend `col` into the picture where mask (0..1 or bool) is set; cells covered >= thr get mat/glyph.
        `sl` = pixel slices from sub() when the mask covers only that box. Full-size bool masks are
        cropped to their bounding box automatically (the picture is big; most masks are small)."""
        full = sl is None
        if full and mask.dtype == bool and np.ndim(alpha) == 0:
            rr = np.flatnonzero(mask.any(1))
            if not len(rr):
                return np.zeros((self.rows, self.cols), bool) if (mat is not None or glyph is not None) else None
            cc = np.flatnonzero(mask.any(0))
            sl = (slice(rr[0] // SY * SY, (rr[-1] // SY + 1) * SY), slice(cc[0] // SX * SX, (cc[-1] // SX + 1) * SX))
            mask = mask[sl]
        if sl is None:
            sl = (slice(None), slice(None))
        elif np.ndim(alpha) == 2 and alpha.shape == self.img.shape[:2]:
            alpha = alpha[sl]
        m = mask.astype(np.float32) * alpha if mask.dtype == bool else np.clip(mask, 0, 1) * alpha
        col = np.asarray(col, np.float32)
        img = self.img[sl]
        img += (col - img) * m[..., None]
        if mat is not None or glyph is not None:
            csl = (slice((sl[0].start or 0) // SY, None if sl[0].stop is None else sl[0].stop // SY),
                   slice((sl[1].start or 0) // SX, None if sl[1].stop is None else sl[1].stop // SX))
            c = self.cells(m) >= thr * (alpha if np.ndim(alpha) == 0 else 1)
            if mat is not None:
                self.mat[csl][c] = mat
            if glyph is not None:
                self.glyph[csl][c] = glyph if isinstance(glyph, str) else glyph[csl][c]
            out = np.zeros((self.rows, self.cols), bool)
            out[csl] = c
            return out

    def stroke(self, x0, y0, x1, y1, w, col, mat=None, alpha=1.0, thr=0.5, glyph=None):
        """A straight brush stroke (capsule of half-width w), computed only inside its box."""
        sl = self.sub(min(x0, x1) - w, max(x0, x1) + w, min(y0, y1) - w, max(y0, y1) + w)
        if sl is None:
            return
        m = seg_dist(self.AX[sl], self.AY[sl], x0, y0, x1, y1) < w
        self.paint(m, col, mat, alpha, thr, glyph, sl=sl)


# ---------------------------------------------------------------- static picture
def build(cols, rows):
    cv = Canvas(cols, rows)
    AX, AY, px, pw = cv.AX, cv.AY, cv.px, cv.pw
    lw = 0.55 * px                                     # thinnest horizontal line that shows
    vw = 0.55 * pw                                     # thinnest vertical line that shows
    sx, sy, sr = SUN

    # ---- sky
    sky = gradient(AY, [(-0.8, (20, 44, 66)), (0.0, (40, 80, 106)), (0.07, (58, 102, 126)),
                        (0.14, (112, 140, 154)), (0.20, (176, 170, 170)), (0.25, (214, 184, 170)),
                        (0.33, (230, 194, 172))])
    d_sun = np.hypot(AX - sx, (AY - sy) * 1.25)
    warm = 0.85 * np.exp(-(d_sun / 0.12) ** 2) + 0.40 * np.exp(-(d_sun / 0.33) ** 2)
    warm *= np.clip((0.40 - AY) / 0.35, 0, 1) ** 0.5 + 0.0
    sky = lerp(sky, (252, 222, 186), np.clip(warm, 0, 0.95))
    cv.img[:] = sky
    # cloud streaks (thin pixel-art lines near the sun)
    for y, x0, x1, c, a in ((0.112, 0.56, 0.63, (240, 214, 190), 0.55), (0.150, 0.74, 0.93, (236, 206, 186), 0.5),
                            (0.226, 0.58, 0.93, (244, 212, 186), 0.5), (0.138, 0.83, 0.97, (205, 196, 196), 0.45),
                            (0.262, 0.47, 0.71, (246, 218, 192), 0.4), (0.098, 0.35, 0.46, (150, 168, 178), 0.5),
                            (0.072, 0.60, 0.70, (126, 150, 166), 0.45), (0.205, 0.18, 0.31, (196, 182, 184), 0.4),
                            (0.170, -0.30, -0.08, (150, 160, 170), 0.35), (0.120, 1.05, 1.30, (150, 160, 170), 0.35),
                            (0.240, 1.10, 1.40, (230, 200, 182), 0.35), (0.215, -0.40, -0.15, (214, 190, 180), 0.35)):
        m = (np.abs(AY - y) < max(0.0045, 0.34 * px)) & (AX > x0) & (AX < x1)
        cv.paint(m, c, M_CLOUD, a, thr=0.3)
    # sun disc with a soft rim
    cv.paint(d_sun < sr + 0.010, (252, 230, 196), M_SUN, 0.8)
    cv.paint(d_sun < sr, (255, 246, 222), M_SUN)

    # ---- far hill with the tower, city blocks in the haze
    hill_top = 0.232 - 0.026 * np.exp(-((AX - 0.36) / 0.10) ** 2) + 0.012 * np.sin(AX * 40) * 0.3
    hill = (AY > hill_top) & (AX > 0.14) & (AX < 0.62)
    hk = np.clip(np.abs(AX - 0.38) / 0.24, 0, 1)
    cv.paint(hill & (AY < hill_top + 0.008 + 0.02 * hk), (132, 118, 138), M_CITY, 0.85)
    cv.paint(hill & (AY >= hill_top + 0.008 + 0.02 * hk), (150, 130, 146), M_CITY, 0.85)
    for bx, bt, bw in ((0.27, 0.205, 0.006), (0.295, 0.212, 0.006), (0.40, 0.208, 0.006), (0.445, 0.200, 0.005),
                       (0.36, 0.214, 0.03)):
        cv.paint((np.abs(AX - bx) < max(bw, vw)) & (AY > bt) & (AY < 0.25), (118, 108, 130), M_CITY, 0.9, thr=0.34)
    TX = 0.333
    spire = (np.abs(AX - TX) < max(0.0035, vw)) & (AY > 0.040) & (AY < 0.112)
    cv.paint(spire, (92, 96, 118), M_SPIRE, thr=0.34, glyph="|")
    cv.paint((np.abs(AX - TX) < max(0.0035, vw)) & (np.abs(AY - 0.043) < 0.004), (230, 140, 110), M_SPIRE, thr=0.3)
    pod = (np.abs(AX - TX) < 0.025) & (AY > 0.112) & (AY < 0.143)
    cv.paint(pod, (90, 96, 120), M_TOWER)
    cv.paint(pod & (AY < 0.121), (226, 226, 232), M_TOWER, thr=0.34)
    cv.paint(pod & (np.abs(AY - 0.130) < 0.003), (238, 200, 150), None)
    shaft = (np.abs(AX - TX) < max(0.0055, vw)) & (AY >= 0.143) & (AY < 0.222)
    cv.paint(shaft, (204, 170, 160), M_SPIRE, thr=0.34, glyph="|")
    cv.paint(shaft & (AX > TX), (156, 128, 132), None)
    # skyline: blocks across the whole width, hazier near the sun
    AX1 = AX[:1]                                        # one row: per-column quantities broadcast down
    bi = np.floor(AX1 / 0.026)
    hgt = 0.020 + 0.052 * hsh(bi, 3.0, 3.0) ** 2
    hgt += 0.035 * np.clip((AX1 - 0.70) / 0.15, 0, 1) * hsh(bi, 5.0, 1.0)          # taller blocks right
    hgt += 0.030 * np.exp(-((AX1 - 0.09) / 0.07) ** 2) * hsh(bi, 7.0, 2.0)          # and left
    btop = 0.300 - hgt
    bld = (AY > btop) & (AY < DECK + 0.01)
    shade = hsh(bi, 1.0, 4.0)
    bcol = lerp(np.array([156, 128, 146], np.float32), np.array([226, 188, 170], np.float32),
                (0.25 + 0.5 * shade)[..., None] * np.ones((1, 1, 3), np.float32))
    haze = np.clip(0.30 + 0.55 * np.exp(-((AX1 - sx) / 0.28) ** 2) + 0.4 * np.clip((AY[:, :1] - 0.27) / 0.08, 0, 1), 0, 0.85)
    bcol = lerp(bcol, (232, 196, 176), haze[..., None])
    cv.img[:] = np.where(bld[..., None], bcol, cv.img)
    cv.mat[cv.cells(bld) > 0.5] = M_CITY
    roof = bld & (AY < btop + max(0.006, 0.4 * px))
    cv.paint(roof, (232, 228, 236), M_ROOF, 0.6, thr=0.3)
    wy = np.floor((AY - btop) / 0.014)
    wx = np.floor(AX / 0.009)
    win = bld & (AY > btop + 0.01) & (hsh(wx, wy, 6.0) > 0.80) & (np.mod(wy, 2) == 0)
    cv.paint(win, (255, 214, 150), M_WIN, 0.55, thr=0.3)

    # ---- bridge: arch spans, hangers, deck, piers (repeats over any width)
    span, foot0 = 0.375, 0.072
    rd = cv.row(DECK)
    dk = ((rd + 0.0) / rows - cv.off) / cv.z            # deck top snapped to a cell edge
    sxa = np.mod(AX - foot0, span)                     # 0..span inside an arch
    ss = (sxa - span / 2) / (span / 2)                 # -1..1
    arch_y = dk - 0.060 * (1 - ss ** 2)
    hk = np.abs(ss) < 0.97
    cw_ = max(0.014, 1.15 * px)
    arch = (np.abs(AY - arch_y) < cw_ / 2) & hk
    # hangers + a light chord behind them
    hx = np.mod(AX - foot0, 0.025) < max(0.0035, vw)
    hangers = hx & (AY > arch_y) & (AY < dk) & (np.abs(ss) < 0.92)
    chord = (np.abs(AY - (dk - 0.018)) < max(0.0025, 0.3 * px)) & (AY > arch_y)
    cv.paint(chord, (56, 98, 128), M_HANG, 0.7, thr=0.3, glyph="-")
    cv.paint(hangers, (30, 66, 96), M_HANG, thr=0.3, glyph="|")
    deck = (AY >= dk) & (AY < dk + 0.020)
    gird = (AY >= dk + 0.020) & (AY < HORIZ)
    cv.paint(deck, (60, 112, 142), M_DECK)
    cv.paint(deck & (AY < dk + 0.005), (150, 200, 214), M_DECK, thr=0.3)
    lights = deck & (np.mod(AX, 0.05) < 0.006) & (AY > dk + 0.010)
    cv.paint(lights, (255, 210, 140), None, 0.7)
    cv.paint(gird, (20, 34, 54), M_GIRD)
    cv.paint(gird & (AY < dk + 0.026), (40, 70, 98), M_GIRD, thr=0.3)
    cv.paint(arch, (22, 82, 126), M_ARCH, thr=0.34)
    cv.paint(arch & (AY < arch_y - cw_ * 0.15), (96, 184, 216), None, 0.9)
    # pier under every arch foot
    pf = np.mod(AX - foot0 + 0.02, span) - 0.02
    piers = (np.abs(pf) < 0.020) & (AY >= HORIZ) & (AY < 0.448)
    cv.paint(piers, (38, 54, 76), M_PIER)
    cv.paint(piers & (pf > 0.004), (128, 104, 100), M_PIER, 0.8)
    cv.paint(piers & (AY > 0.440), (26, 40, 60), M_PIER)

    # ---- river
    river = (AY >= HORIZ) & (AY < BANK + 0.01) & ~piers
    rk = np.clip((AY - HORIZ) / (BANK - HORIZ), 0, 1)
    wcol = gradient(rk, [(0.0, (128, 142, 158)), (0.18, (104, 126, 150)), (1.0, (76, 102, 136))])
    # horizontal brush streaks (static texture; motion is added per frame)
    lane = np.floor((AY[:, :1] - HORIZ) / 0.0095)
    seg = np.floor(AX / (0.03 + 0.04 * hsh(lane, 2.0, 9.0)) + hsh(lane, 1.0, 8.0) * 7)
    st = hsh(seg, lane, 5.0)
    wcol = lerp(wcol, (138, 156, 176), (np.clip(st - 0.6, 0, 1) * 1.2)[..., None])
    wcol = lerp(wcol, (54, 78, 108), (np.clip(0.25 - st, 0, 1) * 2.0)[..., None])
    # warm reflection of the sky near the far edge + the bridge shadow
    wcol = lerp(wcol, (186, 168, 166), (np.exp(-((AY - HORIZ) / 0.02) ** 2) * 0.5)[..., None])
    pshadow = (np.abs(pf) < 0.022) & (AY < 0.47)
    wcol = lerp(wcol, (52, 72, 96), (pshadow * 0.55 * np.clip((0.47 - AY) / 0.07, 0, 1))[..., None])
    # sun column: broken gold streaks widening towards us
    widen = 0.045 + (AY - HORIZ) * 0.45
    col_k = np.exp(-((AX - sx) / widen) ** 2)
    streak = np.clip(st * 1.4 - 0.25, 0, 1)
    wcol = lerp(wcol, (246, 206, 156), (col_k * (0.25 + 0.75 * streak) * (1 - rk * 0.45))[..., None])
    cv.img[:] = np.where(river[..., None], wcol, cv.img)
    cv.mat[cv.cells(river) > 0.5] = M_WATER

    # ---- near bank: snow lip, bushes and reeds
    bank_y = BANK + 0.006 * np.sin(AX * 23) + 0.004 * np.sin(AX * 61 + 1)
    ground = AY >= bank_y
    snow = gradient(AY, [(0.58, (200, 214, 232)), (0.70, (178, 196, 222)), (0.95, (150, 172, 208)),
                         (1.6, (118, 142, 184))])
    cv.img[:] = np.where(ground[..., None], snow, cv.img)
    cv.mat[cv.cells(ground) > 0.5] = M_SNOW
    lip = ground & (AY < bank_y + max(0.012, 0.8 * px))
    cv.paint(lip, (236, 242, 248), M_LIP, 0.85, thr=0.4)
    rng = np.random.default_rng(3)
    bushes = [(0.12, 0.05, 0.035), (0.885, 0.035, 0.05), (0.975, 0.03, 0.11), (0.06, 0.02, 0.025)]
    for i in range(12):                                 # more bushes out to the sides on wide screens
        for x in (-0.22 - 0.43 * i, 1.22 + 0.43 * i):
            if cv.axL - 0.1 < x < cv.axR + 0.1:
                bushes.append((x, 0.03 + 0.015 * (i % 2), 0.04 + 0.03 * ((i + 1) % 2)))
    for bx, bwid, bh in bushes:
        for j in range(int(9 + bwid * 300)):
            x0 = bx + rng.uniform(-bwid, bwid)
            h = bh * rng.uniform(0.4, 1.0) * (1 - 0.5 * abs(x0 - bx) / bwid)
            x1 = x0 + rng.uniform(-0.02, 0.02)
            cv.stroke(x0, BANK + 0.006, x1, BANK + 0.006 - h, max(0.0025, vw * 0.8), (40, 54, 74), M_BUSH, thr=0.3,
                      glyph="/" if x1 > x0 + 0.004 else ("\\" if x1 < x0 - 0.004 else "|"))
        tsl = cv.sub(bx - bwid, bx + bwid, BANK - bh, BANK)
        if tsl is not None:
            sAX, sAY = AX[tsl], AY[tsl]
            tip = (np.hypot((sAX - bx) / bwid, (sAY - BANK + bh * 0.35) / (bh * 0.4)) < 0.7) \
                & (hsh(np.floor(sAX / pw), np.floor(sAY / px), 4.0) > 0.55)
            cv.paint(tip, (220, 230, 240), M_TSNOW, 0.5, thr=0.3, sl=tsl)

    # ---- snow field: long diagonal drifts, a lighter path, shading towards the front
    g = ground & ~lip
    dr = np.sin((AX * 6.0 - AY * 7.5) * TAU / 2.2) * 0.5 + 0.5
    cv.paint(g & (AY > 0.62), (118, 146, 192), M_SHADE, np.clip((dr - 0.5) * 2.4, 0, 1) * 0.7, thr=0.3)
    cv.paint(g & (AY > 0.62), (226, 236, 248), M_SNOW, np.clip((0.4 - dr) * 2.4, 0, 1) * 0.6, thr=2)
    tr_lane = np.floor((AX + AY * 0.55) / 0.045)
    for _ in range(1):
        trk = g & (AY > 0.70) & (np.abs(np.mod(AX + AY * 0.55, 0.045) - 0.0225) < max(0.003, vw * 0.7)) \
            & (hsh(tr_lane, 3.0, 2.0) > 0.55)
        cv.paint(trk, (118, 146, 188), M_SHADE, 0.45, thr=0.3)
    # the trodden path from the cat towards the viewer
    pth_x = CAT[0] - 0.04 - (AY - 0.73) * 0.55
    pth = g & (AY > 0.72) & (np.abs(AX - pth_x) < 0.05 + (AY - 0.72) * 0.35)
    cv.paint(pth, (208, 220, 238), M_SNOW, 0.35)
    # darker blue snow at the lower left (shadow of the tree) and bottom edge
    cv.paint(g, (100, 126, 170), M_SHADE, np.clip((0.26 - (AX - cv.axL)) / 0.26, 0, 1) * np.clip((AY - 0.70) / 0.2, 0, 1) * 0.6, thr=2)
    cv.paint(g, (92, 116, 160), None, np.clip((AY - 0.92) / 0.2, 0, 1) * 0.45)
    # warm light pool around the lamp
    pool = np.exp(-(((AX - (LAMP_X - 0.09)) / 0.16) ** 2 + ((AY - 0.700) / 0.05) ** 2)) \
        + 0.8 * np.exp(-(((AX - CAT[0]) / 0.07) ** 2 + ((AY - CAT[1] - 0.005) / 0.035) ** 2))
    cv.paint(g, (252, 222, 176), None, np.clip(pool * 1.05, 0, 0.94))
    # footprints from the cat towards the viewer (single cells, staggered)
    for i in range(14):
        fy = CAT[1] + 0.04 + i * 0.026
        fx = CAT[0] - 0.03 - i * 0.019 + (0.006 if i % 2 else -0.006)
        cv.cellpaint(cv.row(fy), cv.col(fx), (104, 130, 174), M_PRINT, ".", 0.8)

    # ---- bench: two back slats + the seat, each with snow on top, held by an iron frame at both ends
    BX0, BX1 = 0.145, 0.365
    c0, c1 = cv.col(BX0), cv.col(BX1)
    rb = cv.row(0.636)
    step = max(1, int(round(0.030 / px)))
    slat_rows = [rb, rb + step, rb + 2 * step + 1]
    spans = [(c0, c1), (c0, c1), (c0 - 1, c1 + 1)]
    for rr, (e0, e1) in zip(slat_rows, spans):                       # snow first, so a slat always wins
        cv.cellpaint(rr - 1, np.arange(e0, e1 + 1), (226, 234, 244), M_BSNOW, "_", 0.9)
    for j, (rr, (e0, e1)) in enumerate(zip(slat_rows, spans)):
        cc = np.arange(e0, e1 + 1)
        cv.cellpaint(rr, cc, (124, 40, 44) if j < 2 else (140, 50, 50), M_WOOD, "=")
        cv.cellpaint(rr, cc[(cc - e0) % 4 == 2], (160, 70, 64), None, None, 0.5)     # plank joints catch light
    rs = slat_rows[-1]
    iron = (30, 30, 44)
    for cf in (c0 + 1, c1 - 1):                                          # end frames: rb .. seat, every row
        for r in range(rb, rs + 1):
            if r in slat_rows:
                cv.cellpaint(r, cf, (70, 30, 36), M_WOOD, "#")          # the bolt through the slat
            else:
                cv.cellpaint(r, cf, iron, M_LEG, "|")
        cv.cellpaint(rs + 1, cf, iron, M_LEG, "|")                       # rear leg
    for cf in (c0 - 1, c1 + 1):                                          # front legs under the seat ends
        for k in (1, 2):
            cv.cellpaint(rs + k, cf, iron, M_LEG, "|")
    bsh = (np.hypot((AX - 0.255) / 0.15, (AY - (rs + 2.8 - cv.off * rows) / (rows * cv.z)) / max(0.012, px * 0.7)) < 1)
    cv.paint(bsh & g, (112, 136, 180), M_SHADE, 0.6, thr=0.5)

    # ---- lamp post (the lantern glass and its glow are drawn per frame)
    post = (np.abs(AX - LAMP_X) < max(0.0055, vw)) & (AY > 0.50) & (AY < 0.680)
    base = (np.abs(AX - LAMP_X) < 0.014) & (AY >= 0.668) & (AY < 0.692)
    cv.paint(post, (22, 22, 34), M_LAMP, thr=0.34, glyph="|")
    cv.paint(post & (AX > LAMP_X + 0.002), (92, 62, 52), None, 0.35)
    cv.paint(base, (20, 20, 32), M_LAMP, thr=0.34, glyph="#")
    cv.paint((np.abs(AX - LAMP_X) < 0.020) & (AY > 0.496) & (AY < 0.506), (26, 26, 40), M_LAMP, thr=0.3)
    roof = (np.abs(AX - LAMP_X) < 0.024 - (0.452 - AY).clip(0) * 0.9) & (AY > 0.437) & (AY <= 0.455)
    cv.paint(roof, (26, 26, 40), M_LAMP, thr=0.34, glyph="^")
    rsn = (np.abs(AX - LAMP_X) < 0.022 - (0.446 - AY).clip(0) * 1.4) & (AY > 0.426) & (AY <= 0.446)
    cv.paint(rsn, (236, 240, 246), M_RSNOW, thr=0.34, glyph="^")
    cv.paint((np.abs(AX - LAMP_X) < max(0.0025, vw * 0.7)) & (AY > 0.416) & (AY < 0.428), (26, 26, 40), M_LAMP, thr=0.3, glyph="'")
    lantern = (np.abs(AX - LAMP_X) < 0.017) & (AY > 0.455) & (AY < 0.496)

    # ---- railing on the right, running down towards the viewer: a smooth sloped rail with snow on it
    #      (anti-aliased in the picture, glyphs picked by where the rail crosses each cell), posts that
    #      grow taller and further apart as they come closer
    RX0, RSL = LAMP_X + 0.008, 0.44
    rail_y = lambda x: 0.745 + (x - RX0) * RSL
    low_off = lambda x: 0.055 * (1 + (x - RX0) * 1.6)
    rsl = cv.sub(RX0 - 0.01, cv.axR + 0.01, rail_y(RX0) - 0.03, 1.2)
    if rsl is not None:
        sAX, sAY = AX[rsl], AY[rsl]
        ry = rail_y(sAX)
        th = max(0.013, 0.85 * px)
        on = sAX > RX0
        cv.paint(on & (np.abs(sAY - (ry - th * 0.85)) < th * 0.40), (240, 245, 251), M_RSNOW, 1.0, thr=0.34, sl=rsl)
        cv.paint(on & (np.abs(sAY - ry) < th * 0.5), (20, 24, 40), M_RAIL, 1.0, thr=0.30, sl=rsl)
        cv.paint(on & (np.abs(sAY - (ry + low_off(sAX))) < max(0.006, 0.36 * px)), (30, 36, 56), M_RAIL, 0.85, thr=0.30, sl=rsl)
        cv.paint(on & (np.abs(sAY - (ry + low_off(sAX) + 0.004)) < 0.010), (116, 140, 184), None, 0.25, sl=rsl)
        k, x = 0, RX0 + 0.004
        while x < cv.axR + 0.05:
            x = cv.axL + (cv.col(x) + 0.5) / cols * (cv.axR - cv.axL)            # posts sit on whole cells
            plen = 0.10 * (1 + (x - RX0) * 1.5)
            pm = (np.abs(sAX - x) < max(0.0045, 0.55 * vw)) & (sAY > rail_y(x) - th * 0.3) & (sAY < rail_y(x) + plen)
            cv.paint(pm, (20, 24, 42), M_POST, thr=0.3, glyph="|", sl=rsl)
            x0_ = x
            cv.paint((np.abs(sAX - x - 0.012) < 0.016) & (np.abs(sAY - rail_y(x) - plen - 0.004) < 0.006), (112, 136, 180), None, 0.5, sl=rsl)
            k += 1
            x = x0_ + max(0.050 * (1 + 0.22 * k), 3 * pw)
    # rail glyphs by where the line sits inside each cell
    for c in range(max(0, cv.col(RX0)), cols):
        x = cv.axL + (c + 0.5) / cols * (cv.axR - cv.axL)
        for yy, mt_, kind in ((rail_y(x), M_RAIL, 0), (rail_y(x) - max(0.013, 0.85 * px) * 0.85, M_RSNOW, 1),
                              (rail_y(x) + low_off(x), M_RAIL, 0)):
            fr = (yy * cv.z + cv.off) * rows
            r = int(np.floor(fr))
            if 0 <= r < rows and cv.mat[r, c] == mt_:
                f = fr - r
                cv.glyph[r, c] = "\u00af" if f < 0.36 else ("-" if f < 0.66 else "_")

    # ---- tree on the left edge + a bough hanging in at the top right (hand-placed polylines)
    trng = np.random.default_rng(7)
    L0, R0 = cv.axL, cv.axR
    top_y = cv.ay.min() - 0.1
    segs = []                                   # x0, y0, x1, y1, half-width, snowy

    def poly(pts, ws, snowy, base=L0):
        for i in range(len(pts) - 1):
            (x0, y0), (x1, y1) = pts[i], pts[i + 1]
            segs.append((base + x0, y0, base + x1, y1, ws[min(i, len(ws) - 1)], snowy))

    poly([(0.034, 1.2 if cv.z < 1 else 0.80), (0.034, 0.56), (0.044, 0.38), (0.060, 0.25), (0.074, 0.14),
          (0.084, 0.02), (0.092, top_y)], [0.040, 0.037, 0.032, 0.026, 0.019, 0.014], 0)
    poly([(0.062, 0.235), (0.12, 0.15), (0.20, 0.090), (0.31, 0.045), (0.44, 0.012), (0.56, -0.004), (0.64, -0.03)],
         [0.026, 0.022, 0.017, 0.012, 0.008, 0.005], 1)
    for pts, w, sn in (([(0.20, 0.090), (0.25, 0.03), (0.28, -0.03)], [0.007, 0.005], 1),
                       ([(0.31, 0.045), (0.35, -0.005), (0.37, -0.04)], [0.005, 0.004], 1),
                       ([(0.085, 0.05), (0.13, -0.01), (0.15, -0.06)], [0.008, 0.006], 1),
                       ([(0.24, 0.075), (0.29, 0.12), (0.34, 0.135)], [0.004, 0.003], 0),
                       ([(0.38, 0.030), (0.42, 0.075), (0.425, 0.10)], [0.0035], 0),
                       ([(0.46, 0.010), (0.50, 0.045), (0.54, 0.050)], [0.003], 0),
                       ([(0.14, 0.13), (0.19, 0.18), (0.245, 0.19)], [0.004, 0.003], 0),
                       ([(0.06, 0.27), (0.15, 0.255), (0.22, 0.272)], [0.006, 0.004], 0),
                       ([(0.15, 0.255), (0.19, 0.225)], [0.003], 0),
                       ([(0.05, 0.34), (0.12, 0.37), (0.15, 0.36)], [0.004, 0.003], 0),
                       ([(0.07, 0.15), (0.02, 0.09), (-0.03, 0.06)], [0.008, 0.006], 1),
                       ([(0.04, 0.45), (0.09, 0.42)], [0.004], 0)):
        poly(pts, w, sn)
    for pts, w, sn in (([(0.03, 0.050), (-0.08, 0.020), (-0.19, -0.010), (-0.27, -0.04)], [0.013, 0.010, 0.007], 1),
                       ([(-0.06, 0.028), (-0.09, 0.090), (-0.08, 0.140)], [0.004, 0.003], 0),
                       ([(-0.14, 0.006), (-0.18, 0.060), (-0.21, 0.075)], [0.0035], 0),
                       ([(-0.01, 0.045), (-0.02, 0.120)], [0.004], 0),
                       ([(-0.10, 0.020), (-0.13, -0.03)], [0.004], 1)):
        poly(pts, w, sn, base=R0)

    wood = np.zeros_like(AX, bool)
    cap = np.zeros_like(AX, bool)
    lightside = np.zeros_like(AX, bool)
    twig_masks = []
    for x0, y0, x1, y1, w, snowy in segs:
        pad = w + 0.03
        bsl = cv.sub(min(x0, x1) - pad, max(x0, x1) + pad, min(y0, y1) - pad, max(y0, y1) + pad)
        if bsl is None:
            continue
        box = np.zeros(AX.shape, bool)
        box[bsl] = True
        steep = abs(x1 - x0) < abs(y1 - y0) * 0.5
        ww = max(w, vw if steep else lw * 0.8)
        bx_, by_ = AX[bsl], AY[bsl]
        seg = np.zeros(AX.shape, bool)
        seg[bsl] = seg_dist(bx_, by_, x0, y0, x1, y1) < ww
        if w < 1.2 * pw:                                # thin: a line glyph along its direction
            sc = (-(y1 - y0) / px) / ((x1 - x0) / pw + 1e-9)
            gl = "|" if abs(sc) > 2.2 else ("_" if abs(sc) < 0.35 else ("/" if sc > 0 else "\\"))
            twig_masks.append((seg, gl))
        wood |= seg
        if snowy:
            cap[bsl] |= (seg_dist(bx_, by_ + max(0.010, 0.75 * px), x0, y0, x1, y1) < ww * 0.95) & ~seg[bsl]
        if w > 0.02:
            lightside[bsl] |= seg[bsl] & (seg_dist(bx_ - ww * 0.75, by_, x0, y0, x1, y1) < ww * 0.35)
    cap &= ~wood
    # trunk base drift and dark grass tufts bottom left
    drift = (np.hypot((AX - (L0 + 0.08)) / 0.16, (AY - 0.80) / 0.035) < 1) & (AY > 0.775)
    cv.paint(drift, (214, 226, 240), M_SNOW, 0.85)
    cv.paint(wood, (34, 42, 62), M_TREE, thr=0.3)
    cv.paint(wood & (hsh(np.floor(AX / pw), np.floor(AY / px * 0.5), 2.0) > 0.78), (96, 64, 72), None, 0.6)
    cv.paint(lightside, (78, 92, 120), None, 0.5)
    for m_, gl in twig_masks:
        cv.paint(m_, (34, 42, 62), M_TWIG, thr=0.3, glyph=gl)
    cv.paint(cap, (232, 238, 246), M_TSNOW, thr=0.3)
    for gx, gy, gw, gh in ((0.02, 0.93, 0.05, 0.07), (0.085, 0.915, 0.04, 0.05), (0.12, 0.94, 0.035, 0.04)):
        for j in range(14):
            x0 = L0 + gx + trng.uniform(-gw, gw)
            h = gh * trng.uniform(0.4, 1.0) * (1 - 0.6 * abs(x0 - L0 - gx) / gw)
            x1 = x0 + trng.uniform(-0.025, 0.025)
            cv.stroke(x0, gy, x1, gy - h, max(0.0025, vw * 0.8), (36, 50, 72), M_GRASS, thr=0.3,
                      glyph="/" if x1 > x0 + 0.005 else ("\\" if x1 < x0 - 0.005 else "|"))

    # ---- grade: cool shadows, a touch of warmth everywhere near the lights
    img = cv.img
    gr = img.mean(-1, keepdims=True)
    img = np.clip(gr + (img - gr) * 1.18, 0, 255)
    bgc = img.reshape(rows, SY, cols, SX, 3).sum(3).sum(1) * (1.0 / (SY * SX))

    # ---- glyphs per material
    ri, ci = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16
    dith = bayer[ri % 4, ci % 4]
    n1 = hsh(ci.astype(np.float32), ri.astype(np.float32), 1.0)
    lum = (bgc[..., 0] * 0.3 + bgc[..., 1] * 0.55 + bgc[..., 2] * 0.15) / 255

    def ramp(chars, level):
        a = np.array(list(chars))
        return a[np.clip((level * len(chars)).astype(int), 0, len(chars) - 1)]

    mat = cv.mat
    chars = np.full((rows, cols), ".", "<U1")
    # quiet and busy patches (smooth value noise at cell resolution) so the sky and the river are not a wall of marks
    def vnoise(sx_, sy_, seed):
        gx, gy = ci / sx_, ri / sy_
        x0, y0 = np.floor(gx), np.floor(gy)
        fx, fy = gx - x0, gy - y0
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        h = lambda a, b: hsh(a, b, seed)
        return (h(x0, y0) * (1 - fx) + h(x0 + 1, y0) * fx) * (1 - fy) + (h(x0, y0 + 1) * (1 - fx) + h(x0 + 1, y0 + 1) * fx) * fy
    busy = vnoise(9.0, 3.0, 3.0) * 0.65 + vnoise(4.0, 1.5, 4.0) * 0.35
    sky_lev = np.clip(lum * 0.95 - 0.18 + (n1 - 0.5) * 0.35, 0, 0.999)
    sky_g = np.where(busy > 0.52, ramp(" .-~", sky_lev), np.where(n1 > 0.93, ".", " "))
    # river: dashes along the current - light streaks "=", "-", dark streaks "_", calm water mostly bare
    lane_c = np.floor((cv.ay - HORIZ) / 0.0095)
    seg_c = np.floor(cv.ax / (0.03 + 0.04 * hsh(lane_c, 2.0, 9.0)) + hsh(lane_c, 1.0, 8.0) * 7)
    st_c = hsh(seg_c, lane_c, 5.0)
    wat_g = np.where(st_c > 0.86, "=", np.where(st_c > 0.64, "-", np.where(st_c < 0.10, "_",
                     np.where(busy > 0.55, np.where(n1 > 0.6, "-", " "), np.where(n1 > 0.88, ".", " ")))))
    fams = {
        M_SKY: sky_g,
        M_CLOUD: np.full((rows, cols), "~"),
        M_SUN: np.full((rows, cols), "@"),
        M_CITY: ramp(" .:=", np.clip(lum - 0.15 + (n1 - 0.5) * 0.5, 0, 0.999)),
        M_WIN: np.full((rows, cols), "'"),
        M_ROOF: np.full((rows, cols), "_"),
        M_TOWER: np.full((rows, cols), "="),
        M_SPIRE: np.full((rows, cols), "|"),
        M_DECK: np.full((rows, cols), "="),
        M_GIRD: np.where(n1 > 0.5, "#", "="),
        M_PIER: np.full((rows, cols), "#"),
        M_HANG: np.full((rows, cols), "|"),
        M_WATER: wat_g,
        M_LIP: np.full((rows, cols), "_"),
        M_BUSH: np.full((rows, cols), "Y"),
        M_SNOW: np.where(busy > 0.45, ramp(" .:-", np.clip(1.15 - lum + (n1 - 0.5) * 0.7, 0, 0.999)),
                         np.where(n1 > 0.8, ".", " ")),
        M_SHADE: ramp(".:-=", np.clip(0.5 + (n1 - 0.5) * 0.9, 0, 0.999)),
        M_PRINT: np.full((rows, cols), "o"),
        M_WOOD: np.full((rows, cols), "="),
        M_BSNOW: np.full((rows, cols), "_"),
        M_LEG: np.full((rows, cols), "|"),
        M_POST: np.full((rows, cols), "|"),
        M_RAIL: np.full((rows, cols), "-"),
        M_LAMP: np.full((rows, cols), "|"),
        M_RSNOW: np.full((rows, cols), "_"),
        M_TREE: np.where(n1 > 0.8, "%", "#"),
        M_TSNOW: np.full((rows, cols), "~"),
        M_GRASS: np.full((rows, cols), "|"),
        M_TWIG: np.full((rows, cols), "-"),
    }
    for m, arr in fams.items():
        sel = mat == m
        chars[sel] = arr[sel]
    # slope-following glyphs on the arch and the railing
    cax, cay = cv.ax, cv.ay
    sxc = np.mod(cax - foot0, span)
    ssc = (sxc - span / 2) / (span / 2)
    slope = 0.060 * 2 * ssc / (span / 2) * (pw / px)          # rows per column
    ag = np.where(np.abs(slope) < 0.22, "-", np.where(slope < 0, "/", "\\"))
    chars[mat == M_ARCH] = ag[mat == M_ARCH]
    forced = cv.glyph != ""
    keep_force = forced & ~np.isin(mat, (M_ARCH,))
    chars[keep_force] = cv.glyph[keep_force]

    # ---- colours: background = picture, glyph = lighter tint of the same colour
    bg = bgc * BG_K
    lift = np.full((rows, cols), 0.30, np.float32)
    for m, v in ((M_SKY, 0.13), (M_CLOUD, 0.26), (M_SNOW, 0.22), (M_SHADE, 0.24), (M_WATER, 0.30),
                 (M_TREE, 0.55), (M_POST, 0.65), (M_RAIL, -0.62), (M_LAMP, 0.35), (M_RSNOW, 0.35), (M_GRASS, 0.55), (M_BUSH, 0.55), (M_LEG, 0.6),
                 (M_HANG, 0.45), (M_GIRD, 0.45), (M_WOOD, 0.40), (M_CITY, 0.16), (M_ARCH, 0.45), (M_TWIG, 0.5)):
        lift[mat == m] = v
    fg = bgc * (1 + lift[..., None]) + 34 * lift[..., None]

    # snowflakes: fixed seeded set, two depths
    srng = np.random.default_rng(5)
    n_fl = max(40, int(cols * rows / 70))
    flakes = dict(x=srng.random(n_fl), y=srng.random(n_fl), k=srng.integers(1, 4, n_fl),
                  near=srng.random(n_fl) > 0.72, ph=srng.random(n_fl) * TAU, wob=srng.integers(1, 3, n_fl),
                  amp=srng.uniform(0.004, 0.015, n_fl))
    flakes["k"][flakes["near"]] += 1

    # lamp halo + lantern cells
    ax_, ay_ = cv.ax, cv.ay
    halo = np.exp(-(((ax_ - LAMP_X) / 0.075) ** 2 + ((ay_ - 0.476) / 0.07) ** 2)) * 0.55 \
        + np.exp(-(((ax_ - LAMP_X) / 0.20) ** 2 + ((ay_ - 0.52) / 0.16) ** 2)) * 0.22
    lant = cv.cells(lantern) > 0.3
    lant_core = lant & (np.abs(ax_ - LAMP_X) < max(0.008, pw * 0.6))
    halo[lant] = 0

    river_c = (mat == M_WATER)
    lane_r = lane_c[river_c]
    rlane = dict(F=(25 + 40 * hsh(lane_r, 3.0, 1.0)).astype(np.float32),          # ripple spacing per lane
                 P=(hsh(lane_r, 4.0, 2.0) * TAU).astype(np.float32),
                 K=(1 + np.floor(hsh(lane_r, 5.0, 3.0) * 2.999)).astype(np.float32),  # 1..3 waves per loop
                 st=st_c[river_c].astype(np.float32))
    lampm = (mat == M_LAMP).astype(np.float32)
    halo *= 1 - 0.92 * lampm                     # the post and the lantern roof stay dark against the glow
    kind = "big" if rows >= 44 and cols >= 90 else ("small" if rows >= 26 and cols >= 50 else "tiny")
    hc = (len(CAT_PIX[kind]) + 1) // 2
    cr0 = cv.row(CAT[1]) + 1 - hc + 1
    cc0 = cv.col(CAT[0]) - len(CAT_PIX[kind][0]) // 2
    cat = [[(r, c, b_, f_, g_) for (r, c, b_, f_, g_) in cat_cells(kind, cr0, cc0, k) if 0 <= r < rows and 0 <= c < cols]
           for k in range(3)]
    cat_shadow = (cr0 + hc, slice(max(0, cc0 - 3), max(0, min(cols, cc0 + len(CAT_PIX[kind][0]) + 1))))
    return dict(rlane=rlane, cat=cat, cat_shadow=cat_shadow, cv=cv, chars=chars, fg=fg.astype(np.float32), bg=bg.astype(np.float32), flakes=flakes,
                halo=halo.astype(np.float32), lant=lant, lant_core=lant_core, river=river_c,
                rax=ax_[river_c], ray=ay_[river_c], rn=n1[river_c], rsk=np.exp(-((ax_[river_c] - sx) / (0.045 + (ay_[river_c] - HORIZ) * 0.45)) ** 2),
                rd=rd, foot0=foot0, span=span)


# ---------------------------------------------------------------- per frame
def scene(cols, rows, t):
    key = (cols, rows)
    if key not in _cache:
        _cache.clear()
        _cache[key] = build(cols, rows)
    S = _cache[key]
    cv = S["cv"]
    ax, ay, px, pw = cv.ax, cv.ay, cv.px, cv.pw
    chars = S["chars"].copy()
    fg = S["fg"].copy()
    bg = S["bg"].copy()
    t = t % LOOP
    ph = TAU * t / LOOP

    # river: slow drifting ripples; the sun column glitters gently
    rv = S["river"]
    rx, ry, rn = S["rax"], S["ray"], S["rn"]
    RL = S["rlane"]
    w1 = np.sin(rx * RL["F"] + RL["P"] - RL["K"] * ph)
    w2 = np.sin(rx * RL["F"] * 0.37 + RL["P"] * 2.0 + ph)
    hi = np.clip(w1 * (0.55 + 0.45 * w2) - 0.45, 0, 1) / 0.55 * np.clip(RL["st"] * 1.6 - 0.25, 0, 1)
    glit = S["rsk"] * np.clip(np.sin(rx * 140 + rn * 6.0 - ph * 4) * 0.5 + 0.5, 0, 1) ** 2
    f = fg[rv]; b = bg[rv]
    f += (np.array([214, 226, 236]) - f) * (hi * 0.55)[:, None]
    f += (np.array([255, 236, 190]) - f) * np.clip(glit, 0, 1)[:, None]
    b += (np.array([226, 190, 150]) - b) * (np.clip(glit, 0, 1) * 0.35)[:, None]
    fg[rv] = f; bg[rv] = b
    cr = chars[rv]
    cr = np.where(hi > 0.45, "~", cr)
    cr = np.where(glit > 0.55, "=", cr)
    chars[rv] = cr

    # metro crossing the bridge left to right, out from behind the tree; gone well before the loop ends
    width = cv.axR - cv.axL
    length, dep = 0.42, 1.5
    speed = max(0.14, (width + length + 0.1) / 15.5)
    head = cv.axL - 0.04 + (t - dep) * speed
    if dep < t and head - length < cv.axR + 0.02:
        rd = S["rd"]
        two = rows >= 36
        trows = (rd - 2, rd - 1) if two else (rd - 1,)
        cc = np.arange(cols)
        xc = cv.axL + (cc + 0.5) / cols * width
        fx = head - xc
        on = (fx > 0) & (fx < length)
        if on.any():
            car = np.mod(fx, 0.14) < pw * 1.05
            for k, r in enumerate(trows):
                if r < 0:
                    continue
                top = (k == 0) and two
                sel = on.copy()
                if top:
                    win = sel & (np.mod(fx, 0.024) < 0.013) & ~car
                    bg[r, sel] = (226, 232, 230); fg[r, sel] = (255, 255, 255); chars[r, sel] = "="
                    bg[r, win] = (255, 200, 100); fg[r, win] = (255, 246, 200); chars[r, win] = "#"
                else:
                    bg[r, sel] = (30, 140, 156); fg[r, sel] = (130, 226, 230); chars[r, sel] = "="
                    if not two:
                        w1 = sel & (np.mod(fx, 0.024) < 0.010) & ~car
                        bg[r, w1] = (236, 196, 112); chars[r, w1] = "#"; fg[r, w1] = (255, 238, 170)
                bg[r, sel & car] = (40, 56, 72); chars[r, sel & car] = "|"; fg[r, sel & car] = (110, 130, 150)
                nose = sel & (fx < pw * 1.0)
                bg[r, nose] = (30, 40, 56); fg[r, nose] = (240, 240, 210); chars[r, nose] = ")"
            # the arch, hangers and the tree stay in front of the train
            for r in trows:
                if r < 0:
                    continue
                m0 = cv.mat[r]
                fa = on & (m0 == M_ARCH)
                chars[r, fa] = S["chars"][r, fa]; fg[r, fa] = S["fg"][r, fa]
                bg[r, fa] = bg[r, fa] * 0.6 + S["bg"][r, fa] * 0.4
                fh = on & (m0 == M_HANG)
                chars[r, fh] = "|"; fg[r, fh] = (36, 70, 96)
                bg[r, fh] = bg[r, fh] * 0.8 + S["bg"][r, fh] * 0.2
                tr_ = on & np.isin(m0, (M_TREE, M_TSNOW, M_TWIG))
                chars[r, tr_] = S["chars"][r, tr_]; fg[r, tr_] = S["fg"][r, tr_]; bg[r, tr_] = S["bg"][r, tr_]

    # lantern with a gentle flicker, glow in the background colours (bloom)
    fl = 0.93 + 0.04 * np.sin(ph * 7) + 0.03 * np.sin(ph * 11 + 1)
    h = (S["halo"] * fl)[..., None]
    warm = np.array([255, 196, 120], np.float32)
    bg += (warm - bg) * h * 0.85
    fg += (np.array([255, 226, 170], np.float32) - fg) * h * 0.7
    L = S["lant"]
    bg[L] = np.array([246, 182, 84]) * fl; fg[L] = np.array([255, 236, 170]); chars[L] = "#"
    C = S["lant_core"]
    bg[C] = np.array([255, 226, 150]) * fl; fg[C] = (255, 252, 236); chars[C] = "@"

    # the cat: sitting in the lamplight, ears up, tail curled on the snow, the tip flicking
    pose = int(np.floor((np.sin(ph * 5) * 0.5 + 0.5) * 2.999))        # 0 down, 1 mid, 2 up
    sh_r, sh_c = S["cat_shadow"]
    if 0 <= sh_r < rows:                                               # soft shadow on the snow
        bg[sh_r, sh_c] *= 0.90; fg[sh_r, sh_c] *= 0.92
    for (r, c, b_, f_, g_) in S["cat"][pose]:
        if b_ is not None:
            bg[r, c] = b_
        fg[r, c] = f_; chars[r, c] = g_

    # snowfall: far flakes small and slow, near flakes bigger; wind sways them together
    F = S["flakes"]
    wind = 0.03 * np.sin(ph) + 0.01 * np.sin(2 * ph + 1)
    fy = (F["y"] + F["k"] * t / LOOP) % 1.0
    fx = (F["x"] + F["amp"] * np.sin(ph * F["wob"] + F["ph"]) + wind * np.where(F["near"], 1.6, 0.8)) % 1.0
    r_i = np.clip((fy * rows).astype(int), 0, rows - 1)
    c_i = np.clip((fx * cols).astype(int), 0, cols - 1)
    near = F["near"]
    fg[r_i, c_i] = np.where(near[:, None], (255, 255, 255), (232, 238, 248))
    chars[r_i, c_i] = np.where(near, "*", np.where(F["ph"] > 3.2, "+", "."))
    bg[r_i[near], c_i[near]] = bg[r_i[near], c_i[near]] * 0.6 + np.array([220, 228, 240]) * 0.4

    return chars, np.clip(fg, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "Winter sunset on the Han river: snowy park, lamp, cat, arch bridge and metro")

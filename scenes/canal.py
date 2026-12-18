#!/usr/bin/env python3
"""Night at a curved canal-side mall: glittering garden tiers and a dancing fountain.

A night picture made of characters: deep maroon walls with fine quiet texture,
sweeping curved balcony tiers whose gardens glitter with warm fairy lights,
cream-lit window floors with golden escalators, a dark blue tower under a
starry sky, a pink drum and a magenta rim-lit wall, an abstract lit sign, the
dark canal with a golden lane curving through it, and a musical fountain of
thin parabolic jets with white-hot crowns, falling spray, coloured mist and
long glittering reflections. Loops every 18 s.

Inspired by a @leo.code.art reel. Run: glyphscapes canal
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 18.0
TAU = 2 * np.pi
# fountain colours around the loop (phase 0..1), smooth and periodic
STOPS = [(0.00, (178, 86, 255)), (0.14, (96, 120, 255)), (0.28, (60, 215, 255)),
         (0.42, (70, 170, 255)), (0.54, (170, 90, 255)), (0.64, (255, 92, 205)),
         (0.76, (255, 176, 226)), (0.88, (255, 105, 190)), (1.00, (178, 86, 255))]
_cache = {}

(SKY, WALL, WIN, GARDEN, FASCIA, HANG, ESC, PILLAR, TOWER, PINK, MAG, BACK, SIGN,
 PROM, LAMP, SHOP, TREE, WATER, GOLD, STRIPE, PLAZA, MWIN) = range(22)

# garden balcony tiers: top v, thickness, u start, u end, droop at the end, droop span
TIERS = [
    (0.165, 0.078, 0.225, 0.580, 0.050, 0.30),
    (0.308, 0.056, -0.02, 0.590, 0.062, 0.32),
    (0.446, 0.056, -0.02, 0.590, 0.068, 0.32),
    (0.584, 0.064, -0.02, 0.578, 0.085, 0.30),
    (0.722, 0.052, -0.02, 0.280, 0.030, 0.14),
]
MID_TIERS = [(0.318, 0.042, 0.585, 0.866, 0.022, 0.16),
             (0.386, 0.026, 0.585, 0.862, 0.016, 0.16),
             (0.456, 0.042, 0.585, 0.858, 0.026, 0.16),
             (0.522, 0.028, 0.585, 0.852, 0.030, 0.18)]
FLOORS = [(0.239, 0.312), (0.364, 0.450), (0.502, 0.586), (0.648, 0.722)]   # left building
MID_FLOORS = [(0.296, 0.318), (0.360, 0.386), (0.412, 0.456), (0.498, 0.522), (0.552, 0.600)]


def smooth(a, b, x):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def osc(t, k, ph):
    return 0.5 + 0.5 * np.sin(TAU * k * t / LOOP + ph)


def fountain_colour(t):
    p = (t / LOOP) % 1.0
    for (p0, c0), (p1, c1) in zip(STOPS, STOPS[1:]):
        if p0 <= p <= p1:
            k = (p - p0) / (p1 - p0)
            k = k * k * (3 - 2 * k)
            return np.array(c0, np.float32) * (1 - k) + np.array(c1, np.float32) * k
    return np.array(STOPS[0][1], np.float32)


# ------------------------------------------------------------------ geometry
def tier_curves(u, t0, th, ue, droop, span):
    s = np.clip((u - (ue - span)) / span, 0, 1)
    top = t0 + droop * s * s
    thk = th * (1 - 0.3 * s)
    return top, top + thk


def tier_mask(u, v, A, tier):
    t0, th, us, ue, droop, span = tier
    top, bot = tier_curves(u, t0, th, ue, droop, span)
    thk = bot - top
    q = np.clip(np.abs(v - (top + bot) / 2) / (thk / 2 + 1e-6), 0, 1)
    end = ue - (thk * 0.8 / A) * (1 - np.sqrt(1 - q * q))      # round end cap
    inside = (v >= top) & (v < bot) & (u >= us) & (u < end)
    return inside, top, bot


def bank(v):
    """left bank of the canal (u) at height v."""
    k = np.clip((v - 0.655) / 0.345, 0, 1)
    return 0.556 - 0.37 * k ** 1.15


def jet_base(u):
    return 0.742 + 0.105 * np.clip((u - 0.6) / 0.4, 0, 1)


def water_top(u):
    return 0.655 + (jet_base(u) - 0.010 - 0.655) * smooth(0.55, 0.64, u)


def gold_lane(v):
    k = np.clip((v - 0.655) / 0.345, 0, 1)
    return 0.558 + 0.048 * np.sin(np.pi * 1.25 * k) - 0.03 * k, 0.004 + 0.024 * k


# ------------------------------------------------------------------ the picture
def paint(u, v, A, h):
    """base (dark cell colour), light (emissive colour) and kind for every sample."""
    X = u * A                                   # square units across (repeating detail)
    base = np.zeros(u.shape + (3,), np.float32)
    light = np.zeros(u.shape + (3,), np.float32)
    kind = np.zeros(u.shape, np.int8)

    def put(m, col, k=None, lit=None):
        base[m] = col
        if k is not None:
            kind[m] = k
        if lit is None:
            light[m] = 0
        else:
            lit = np.asarray(lit, np.float32)
            light[m] = np.broadcast_to(lit, u.shape + (3,))[m] if lit.ndim == 3 else lit

    # sky: near-black at the top, deep blue towards the horizon
    sk = np.clip(v / 0.34, 0, 1)[..., None]
    base[:] = np.array([2, 3, 11], np.float32) * (1 - sk) + np.array([9, 14, 40], np.float32) * sk

    # dark blue conical tower behind
    xr = 0.418 + 0.078 * np.clip(v / 0.19, 0, 1)
    tower = (u < xr) & (u > 0.2) & (v < 0.33)
    sh = np.clip((u - 0.24) / np.maximum(xr - 0.24, 1e-3), 0, 1)[..., None]
    base[tower] = (np.array([10, 16, 44]) + np.array([16, 24, 56]) * sh ** 2)[tower]
    kind[tower] = TOWER
    put(tower & (u > xr - 0.012), (36, 56, 120), TOWER, (30, 50, 110))

    # navy block behind the sign + the sign itself (abstract, no lettering)
    back = (u > 0.552) & (u < 0.742) & (v > 0.205) & (v < 0.33)
    put(back, (12, 18, 46), BACK)
    sign = (u > 0.612) & (u < 0.735) & (v > 0.183) & (v < 0.285)
    put(sign, (5, 5, 9), SIGN)

    # curved pink drum on the right
    cx, cw = 0.80, 0.075
    q = np.clip((u - cx) / cw, -1, 1)
    curve = 0.022 * q * q
    ptop = 0.135 + curve
    drum = (u > cx - cw) & (u < cx + cw) & (v > ptop) & (v < 0.85)
    shade = np.clip(np.cos(q * 1.35 + 0.25), 0, 1)
    pcol = np.stack([30 + 50 * shade, 10 + 18 * shade, 22 + 20 * shade], -1)
    base[drum] = pcol[drum]
    kind[drum] = PINK
    fl = np.mod((v - ptop) / 0.046, 1.0)
    slab = drum & (fl < 0.26)
    base[slab] = (pcol * 1.4 + np.array([10, 3, 5]))[slab]
    glass = drum & (fl > 0.4) & (fl < 0.9) & (h > 0.72)
    light[glass] = (np.stack([150 + 60 * shade, 80 + 40 * shade, 90 + 30 * shade], -1) * 0.5)[glass]
    put(drum & (v < ptop + 0.010), (40, 56, 110), PINK, (70, 100, 180))

    # flat magenta wall, rim-lit at the far right
    wtop = 0.028 + 0.09 * np.clip((1.0 - u) / 0.125, 0, 1)
    mag = (u >= cx + cw) & (v > wtop) & (v < 0.86)
    rim = np.clip((u - 0.875) / 0.125, 0, 1)[..., None]
    mcol = np.array([58, 14, 48], np.float32) * (1 - rim) + np.array([92, 22, 96], np.float32) * rim
    base[mag] = mcol[mag]
    kind[mag] = MAG
    mx = np.mod(X - 0.875 * A, 0.052)
    mv = np.mod((v - wtop) / 0.105, 1.0)
    mwin = mag & (mx > 0.016) & (mx < 0.034) & (mv > 0.12) & (mv < 0.92)
    put(mwin, (14, 4, 20), MWIN)
    lit_w = mwin & (h > 0.86)
    light[lit_w] = (170, 70, 150)
    put(mag & (v < wtop + 0.008), (150, 50, 150), MAG, (255, 120, 235))
    edge = mag & (u > 0.985)
    light[edge] = (230, 90, 220)

    # middle building behind the canal
    mid = (u > 0.555) & (u < cx - cw + 0.002) & (v > 0.29) & (v < 0.62)
    put(mid, (40, 9, 20), WALL)
    bay = np.mod(X, 0.058)
    for f0, f1 in MID_FLOORS:
        w = mid & (v > f0 + 0.004) & (v < f1 - 0.003) & (bay > 0.008)
        hb = np.mod(np.floor(X / 0.058) * 0.618 + f0 * 5.1, 1.0)[..., None]
        hue = np.where(hb < 0.5, np.array([255, 200, 130], np.float32), np.array([255, 226, 182], np.float32))
        put(w, (52, 28, 20), WIN, hue * (0.7 + 0.3 * np.mod(hb * 3.7, 1.0)))
    walk = (u > 0.5) & (u < 0.75) & (v > 0.60) & (v < 0.66)
    put(walk, (60, 24, 34), WALL)
    put(walk & (v < 0.606), (120, 70, 60), WALL, (255, 190, 120))

    # the big curved building on the left
    left = ((u < 0.25) & (v < 1.0)) | ((v > 0.16) & (u < 0.585))
    put(left, (40, 8, 19), WALL)
    roof = (u < 0.252) & (v < 0.24)
    stripe = roof & ((v < 0.072) | (v > 0.158))
    sp = np.mod(v / 0.019, 1.0)
    put(stripe, (52, 12, 22), STRIPE)
    put(stripe & (sp < 0.5), (128, 22, 40), STRIPE)
    rwin = roof & (v > 0.082) & (v < 0.150) & (np.mod(X, 0.072) > 0.007)
    put(rwin, (52, 28, 20), WIN, (255, 204, 140))
    for f0, f1 in FLOORS:
        f = left & (v > f0) & (v < f1)
        fh = f1 - f0
        panes = f & (v > f0 + 0.2 * fh) & (v < f1 - 0.08 * fh) & (np.mod(X, 0.075) > 0.008)
        bayi = np.floor(X / 0.075)
        hb = np.mod(bayi * 0.618 + f0 * 7.3, 1.0)[..., None]
        hue = np.where(hb < 0.45, np.array([255, 196, 120], np.float32),
                       np.where(hb < 0.8, np.array([255, 226, 178], np.float32),
                                np.array([252, 172, 158], np.float32)))
        put(panes, (52, 28, 20), WIN, hue * (0.66 + 0.34 * np.mod(hb * 3.7, 1.0)))
        put(f & (v < f0 + 0.2 * fh), (22, 6, 12), WALL)                # shadow under the tier
        # escalator: a golden diagonal through the floor
        k = (v - f0) / fh
        ex = 0.418 - 0.105 * k
        esc = f & (np.abs(u - ex) < 0.028) & (u > 0.27)
        put(esc, (62, 38, 14), ESC, (120, 80, 26))
    pil = left & (np.abs(u - 0.207) * A < 0.012) & (v > 0.165) & (v < 0.76)
    put(pil, (92, 18, 30), PILLAR)
    lan = pil & (np.mod(v / 0.036, 1.0) < 0.3)
    put(lan, (130, 40, 46), PILLAR, (255, 170, 150))

    # garden balcony tiers
    for tier in MID_TIERS + TIERS:
        inside, top, bot = tier_mask(u, v, A, tier)
        gard = inside & (v < top + 0.70 * (bot - top))
        put(gard, (36, 30, 8), GARDEN, (150, 108, 26))
        put(inside & ~gard, (92, 22, 32), FASCIA, (40, 12, 10))
        hang = (v >= bot) & (v < bot + 0.018) & (u > tier[2]) & (u < tier[3] - 0.03) & (h < 0.4) & left
        put(hang, (20, 22, 8), HANG, (50, 40, 14))

    # everything behind the fountain sinks into shadow, so the jets stand out
    shade_f = 1 - 0.55 * smooth(0.50, 0.62, v)[..., None] * smooth(0.57, 0.66, u)[..., None]
    base *= shade_f
    light *= shade_f
    # the plaza behind the fountain
    plaza = (u > 0.585) & (v > 0.62) & (v < 0.9) & (u < cx - cw)
    put(plaza, (30, 12, 28), PLAZA)

    # promenade along the canal with lamps, shops and a lit tree
    bk = bank(v)
    kk = np.clip((v - 0.655) / 0.345, 0, 1)
    pw_ = 0.15 - 0.03 * kk                                 # promenade width
    prom = (v > 0.648) & (u <= bk) & (u > bk - pw_)
    put(prom, (46, 18, 21), PROM)
    lane = np.mod((bk - u) / pw_ * 5.0, 1.0)
    put(prom & (lane < 0.16), (60, 26, 26), PROM)
    put(prom & (np.abs(u - (bk - 0.45 * pw_)) * A < 0.004), (80, 34, 30), PROM, (120, 70, 40))
    shops = (v > 0.785) & (u <= bk - pw_)
    put(shops, (22, 7, 13), SHOP)
    sw = shops & (np.mod(X, 0.085) > 0.022) & (v > 0.81) & (v < 0.93)
    put(sw, (40, 22, 15), SHOP, np.array([240, 170, 100], np.float32) * (0.5 + 0.5 * h[..., None]))
    tx, ty = 0.205, 0.875
    tree = (v > ty - 0.095) & (v < ty + 0.03) & (np.abs(u - tx) * A < (v - (ty - 0.095)) * 0.38)
    put(tree, (10, 26, 16), TREE, (30, 50, 20))

    # canal water and the golden lane through it
    water = (v > water_top(u)) & (u > bk)
    wk = np.clip((v - 0.655) / 0.345, 0, 1)[..., None]
    wcol = np.array([3, 8, 20], np.float32) * (1 - wk) + np.array([6, 16, 38], np.float32) * wk
    base[water] = wcol[water]
    light[water] = 0
    kind[water] = WATER
    gx, gw = gold_lane(v)
    gd = np.abs(u - gx) * A / np.maximum(gw * A, 1e-4)
    gold = water & (gd < 1.0)
    gcol = np.array([120, 84, 22], np.float32) * (1.15 - 0.35 * gd)[..., None]
    base[gold] = gcol[gold]
    light[gold] = (np.array([255, 196, 80], np.float32) * (0.5 * (1 - gd))[..., None])[gold]
    kind[gold] = GOLD
    return base, light, kind


# ------------------------------------------------------------------ outlines
def trace(points, cols, rows):
    """Rasterise a polyline (u, v arrays, densely sampled) into cells with glyphs that
    follow its direction: shallow parts pick an overline/dash/underscore by height in
    the cell, so gentle curves step smoothly instead of in a staircase."""
    x = points[0] * cols
    y = points[1] * rows
    dx = np.gradient(x)
    dy = np.gradient(y)
    c = np.floor(x).astype(int)
    r = np.floor(y).astype(int)
    ok = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
    ang = np.degrees(np.arctan2(2 * np.abs(dy), np.abs(dx) + 1e-9))
    fr = y - r
    g = np.where(fr < 0.34, "‾", np.where(fr < 0.68, "─", "_"))
    g = np.where(ang > 56, np.where(dx * dy > 0, "\\", "/"), g)
    g = np.where(ang > 72, "│", g)
    dist = np.abs(x - c - 0.5) + np.abs(y - r - 0.5) * 0.3
    o = np.argsort(-dist[ok])
    return r[ok][o], c[ok][o], g[ok][o]


def outline_tier(tier, A, cols, rows, n):
    t0, th, us, ue, droop, span = tier
    uu = np.linspace(max(us, 0.0), ue, n)
    top, bot = tier_curves(uu, t0, th, ue, droop, span)
    thk = bot - top
    ang = np.linspace(-np.pi / 2, np.pi / 2, max(n // 6, 8))
    mid = (top[-1] + bot[-1]) / 2
    cu = ue - (thk[-1] * 0.8 / A) * (1 - np.cos(ang))
    cv = mid + thk[-1] / 2 * np.sin(ang)
    top_line = (np.concatenate([uu[:-1], cu]), np.concatenate([top[:-1], cv]))
    bot_line = (uu[:-2], bot[:-2] - 0.3 / rows)
    return trace(top_line, cols, rows), trace(bot_line, cols, rows)


# ------------------------------------------------------------------ static layers
def blur(img, rx, ry, passes=2):
    out = img
    for _ in range(passes):
        for ax, rad in ((1, rx), (0, ry)):
            if rad < 1:
                continue
            c = np.cumsum(np.pad(out, [(rad + 1, rad) if a == ax else (0, 0) for a in range(out.ndim)],
                                 mode="edge"), axis=ax)
            hi = np.take(c, np.arange(2 * rad + 1, c.shape[ax]), axis=ax)
            lo = np.take(c, np.arange(0, c.shape[ax] - 2 * rad - 1), axis=ax)
            out = (hi - lo) / (2 * rad + 1)
    return out


def build(cols, rows):
    A = cols / (2.0 * rows)
    ci, ri = np.meshgrid(np.arange(cols), np.arange(rows))
    g1 = engine.hash2(ci + 0.5, ri + 0.25, 1.0)
    g2 = engine.hash2(ci + 0.5, ri + 0.25, 2.0)
    g3 = engine.hash2(ci + 0.5, ri + 0.25, 3.0)
    # 3 samples down every cell (rows are the coarse direction) for soft edges;
    # the middle one sits on the cell centre and gives the kind of cell
    sy = 3
    U = ((np.arange(cols) + 0.5) / cols).astype(np.float32)
    Vv = ((np.arange(rows * sy) + 0.5) / (rows * sy)).astype(np.float32)
    u2, v2 = np.meshgrid(U, Vv)
    b2, l2, k2 = paint(u2, v2, A, np.repeat(g2, sy, 0))
    base = b2.reshape(rows, sy, cols, 3).mean(1)
    lightc = l2.reshape(rows, sy, cols, 3).mean(1)
    kind = k2.reshape(rows, sy, cols)[:, 1].copy()
    uc, vc = np.meshgrid(U, ((np.arange(rows) + 0.5) / rows).astype(np.float32))

    chars = np.full((rows, cols), " ", dtype="<U1")
    fg = np.zeros((rows, cols, 3), np.float32)
    X = uc * A

    def K(*ks):
        m = np.zeros(kind.shape, bool)
        for k in ks:
            m |= kind == k
        return m

    # quiet walls: a fine, sparse stipple just above the wall colour
    wallish = K(WALL, PLAZA, PROM, SHOP, BACK, TOWER, MAG, PINK, STRIPE, PILLAR, FASCIA, MWIN)
    st = np.where(g1 < 0.22, ".", np.where(g1 < 0.30, "·", np.where(g1 < 0.34, ":", " ")))
    chars[wallish] = st[wallish]
    fg[wallish] = base[wallish] * 2.1 + 8
    tw = K(TOWER) & (np.mod(ci, 3) == 0)
    chars[tw] = np.where(g2[tw] > 0.4, "│", "╎")
    fg[tw] = base[tw] * 1.9 + 6
    m = K(STRIPE)
    chars[m] = "─"
    fg[m] = base[m] * 1.7 + 10
    slabc = K(PINK) & (base.sum(-1) > 95)
    chars[slabc] = "─"
    fg[slabc] = base[slabc] * 1.6 + 12
    m = K(PINK) & (lightc.sum(-1) > 30)
    chars[m] = "▪"
    fg[m] = lightc[m] * 1.2 + 20
    m = K(MWIN)
    chars[m] = np.where(g2[m] > 0.5, "│", " ")
    fg[m] = base[m] * 3 + lightc[m] * 0.6
    lit_m = K(MWIN) & (lightc.sum(-1) > 60)
    chars[lit_m] = "▒"
    fg[lit_m] = lightc[lit_m]
    m = K(PILLAR) & (lightc.sum(-1) > 60)
    chars[m] = "═"
    fg[m] = (255, 196, 178)

    # lit windows: glowing frosted glass, thin mullions
    m = K(WIN)
    ln = lightc[m]
    lv = ln.max(-1) / 255.0
    chars[m] = np.where(lv > 0.93, "▓", np.where(lv > 0.7, "▒", "░"))
    fg[m] = ln * (0.72 + 0.28 * g3[m][:, None])
    mull = m & (np.mod(X, 0.075 / 3) < 0.004)
    chars[mull] = "│"
    fg[mull] = base[mull] * 0.5

    # escalators: golden steps sliding along the diagonal (animated)
    esc = K(ESC)
    chars[esc] = np.where(ri[esc] % 2 == 0, "=", "-")
    fg[esc] = np.where((ri[esc] % 2 == 0)[:, None], (246, 186, 88), (150, 100, 44))

    # gardens: dark foliage; fairy lights chosen here, twinkle per frame
    gard = K(GARDEN, HANG, TREE)
    fol = np.array(list(",;'`\".,%;"))
    chars[gard] = fol[(g2[gard] * len(fol)).astype(int) % len(fol)]
    chars[gard & (g3 < 0.25)] = " "
    fg[gard] = (132, 118, 40)
    fg[K(TREE)] = (40, 90, 50)
    lights = (K(GARDEN) & (g1 < 0.62)) | (K(HANG) & (g1 < 0.18)) | (K(TREE) & (g1 < 0.4))

    # lamps along the promenade
    lamps = np.zeros(kind.shape, bool)
    n_l = max(3, int(rows * 0.3))
    for i in range(n_l):
        lv = 0.672 + i * (0.33 / n_l)
        lu = bank(np.float32(lv)) - 0.014
        c, r = int(lu * cols), int(lv * rows)
        if 0 <= c < cols and 0 <= r < rows:
            lamps[r, c] = True
        if i % 2 == 0:                                      # inner row of lamp posts
            kq = min(max((lv - 0.655) / 0.345, 0.0), 1.0)
            c2 = int((bank(np.float32(lv)) - 0.9 * (0.15 - 0.03 * kq)) * cols)
            if 0 <= c2 < cols and 0 <= r < rows and kind[r, c2] == PROM:
                lamps[r, c2] = True
    chars[lamps] = "•"
    lr, lc_ = np.nonzero(lamps)
    RL = max(2, rows // 13)
    kk_ = np.arange(1, RL + 1)
    rfr = (lr[:, None] + kk_[None, :]).ravel()
    rfc = np.repeat(lc_, RL) + np.tile((kk_ // 3) % 2, len(lr))
    rfk = np.tile(kk_, len(lr)) / RL
    okr = (rfr < rows) & (rfc < cols)
    rfr, rfc, rfk = rfr[okr], rfc[okr], rfk[okr]
    okw = kind[rfr, rfc] == WATER
    refl = (rfr[okw], rfc[okw], rfk[okw])
    fg[lamps] = (255, 220, 150)
    lightc[lamps] = (620, 470, 260)
    kind[lamps] = LAMP

    # shops and gold lane glyphs
    m = K(SHOP) & (lightc.sum(-1) > 60)
    chars[m] = np.where(g3[m] < 0.6, ":", "·")
    fg[m] = lightc[m]
    gold = K(GOLD)
    chars[gold] = np.where(g3[gold] < 0.5, "=", "≈")
    fg[gold] = np.clip(lightc[gold] * 1.6 + (90, 60, 10), 0, 255)

    # sky: faint distant dust, twinkling stars
    sky = K(SKY)
    dust = sky & (g2 > 0.94)
    chars[dust] = "."
    fg[dust] = (34, 40, 80)
    stars = sky & (g1 > 0.958)
    big = stars & (g3 > 0.82)
    chars[stars] = np.where(g3[stars] > 0.5, "+", "·")
    chars[big] = "✶"

    # the sign: a dark panel framed in cream with an abstract lit emblem
    sg = K(SIGN)
    if sg.sum() >= 6:
        rs, cs = np.nonzero(sg)
        r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()
        fg[sg] = (240, 226, 190)
        if r1 - r0 >= 2 and c1 - c0 >= 3:
            chars[r0, c0], chars[r0, c1], chars[r1, c0], chars[r1, c1] = "┌", "┐", "└", "┘"
            chars[r0, c0 + 1:c1] = "─"
            chars[r1, c0 + 1:c1] = "─"
            chars[r0 + 1:r1, c0] = "│"
            chars[r0 + 1:r1, c1] = "│"
            inner_r = np.arange(r0 + 1, r1)
            cm = (c0 + c1) // 2
            chars[r0 + 1:r1, c0 + 1:c1] = np.where(g3[r0 + 1:r1, c0 + 1:c1] > 0.55, "·", " ")
            fg[r0 + 1:r1, c0 + 1:c1] = (120, 112, 92)
            rm = inner_r[len(inner_r) // 2 - (1 if len(inner_r) >= 3 else 0)]
            chars[rm, c0 + 2:c1 - 1] = "━"
            chars[rm, cm] = "◆"
            fg[rm, c0 + 1:c1] = (246, 236, 206)
            if cm - 2 > c0 + 1:
                chars[rm, cm - 1] = chars[rm, cm + 1] = " "
            if len(inner_r) >= 3:
                gr = inner_r[-1]
                chars[gr, c0 + 2:c1 - 1] = "▔"
                fg[gr, c0 + 2:c1 - 1] = (240, 176, 70)
                for rr in inner_r[:len(inner_r) // 2 - 1]:
                    chars[rr, cm - 1:cm + 2] = "╱", "╳", "╲"
                    fg[rr, cm - 1:cm + 2] = (226, 214, 180)
            lightc[r0:r1 + 1, c0:c1 + 1] += np.array([120, 110, 80], np.float32)
        else:
            chars[sg] = "▪"

    # curved outlines of the balcony tiers (lit balustrade on top, light strip below)
    n = max(cols * 3, 60)
    rim_r, rim_c, rim_g, und_r, und_c, und_g = [], [], [], [], [], []
    for tier in MID_TIERS + TIERS:
        (a, b, c), (d, e, f) = outline_tier(tier, A, cols, rows, n)
        rim_r.append(a); rim_c.append(b); rim_g.append(c)
        und_r.append(d); und_c.append(e); und_g.append(f)
    ur, uc_, ug = np.concatenate(und_r), np.concatenate(und_c), np.concatenate(und_g)
    keep = np.isin(kind[ur, uc_], (FASCIA,))
    chars[ur[keep], uc_[keep]] = ug[keep]
    fg[ur[keep], uc_[keep]] = (255, 190, 120)
    lightc[ur[keep], uc_[keep]] += (90, 50, 20)
    rr_, rc_, rg_ = np.concatenate(rim_r), np.concatenate(rim_c), np.concatenate(rim_g)
    chars[rr_, rc_] = rg_
    fg[rr_, rc_] = (226, 196, 120)
    rim = np.zeros(kind.shape, bool)
    rim[rr_, rc_] = True
    if rows >= 36:
        lights &= ~rim
    # escalator rails
    for f0, f1 in FLOORS:
        for off in (-0.026, 0.026):
            vv = np.linspace(f0 + 0.002, f1 - 0.002, rows * 2)
            k = (vv - f0) / (f1 - f0)
            r_, c_, g_ = trace((0.418 - 0.105 * k + off, vv), cols, rows)
            ok = np.isin(kind[r_, c_], (ESC, WALL, WIN)) & (c_ >= 0)
            chars[r_[ok], c_[ok]] = g_[ok]
            fg[r_[ok], c_[ok]] = (236, 190, 110)
    # the canal bank: a warm lit edge
    vv = np.linspace(0.655, 1.0, rows * 4)
    r_, c_, g_ = trace((bank(vv) + 0.002, vv), cols, rows)
    ok = kind[r_, c_] != LAMP
    chars[r_[ok], c_[ok]] = g_[ok]
    fg[r_[ok], c_[ok]] = (210, 150, 96)

    # bloom: lights spill a soft warm haze into the cells around them
    glow = blur(lightc, max(1, cols // 60), max(1, rows // 40), passes=2)
    wide = blur(lightc, max(2, cols // 22), max(1, rows // 16), passes=2)
    bg = base + glow * 0.16 + wide * 0.07
    bg[K(WIN)] = base[K(WIN)] + lightc[K(WIN)] * 0.06 + glow[K(WIN)] * 0.06
    bg[gold] = bg[gold] + lightc[gold] * 0.25
    fg = np.maximum(fg, bg * 1.25)            # glyphs never darker than their cell
    fg[sky & ~stars & ~dust] = 0

    # fountain fields (static): mist behind the jets, glow over the pool, jets
    jsp = max(2.2 / cols, 0.027 / A)
    jx = np.arange(0.618, 0.995, jsp)
    jb = jet_base(jx)
    pos = (jx - 0.6) / 0.4
    jh = 0.21 + 0.15 * pos                         # nearer jets (right) are taller
    fu, fv = uc, vc
    mist = np.exp(-(((fu - 0.80) / 0.24) ** 2) - ((fv - 0.70) / 0.13) ** 2).astype(np.float32)
    mist *= (fu > 0.56) * ~K(SKY)
    pool = np.exp(-(((fu - 0.82) / 0.22) ** 2) - ((fv - jet_base(fu) - 0.05) / 0.09) ** 2).astype(np.float32)
    pool *= K(WATER, GOLD)
    water = K(WATER)
    return dict(A=A, chars=chars, fg=fg.astype(np.float32), bg=bg.astype(np.float32),
                kind=kind, u=uc, v=vc, g1=g1, g2=g2, g3=g3,
                stars=stars, sk=(3 + (g2 * 7).astype(int))[stars], sph=(g3 * TAU)[stars],
                sbase=np.where(big, 1.0, np.where(g3 > 0.5, 0.75, 0.55))[stars],
                lights=lights, lk=(4 + (g3 * 14).astype(int))[lights], lph=(g2 * TAU)[lights],
                lchar=np.where(g2[lights] < 0.3, "·", np.where(g2[lights] < 0.8, "•", "+")),
                lbg=bg[lights].copy(),
                esc=esc, escv=vc[esc], escu=uc[esc], escfg=fg[esc].copy(),
                water=water, wph=(g1 * TAU)[water], wk=(2 + (g3 * 4).astype(int))[water],
                wsel=(g2[water] < 0.18 + 0.45 * pool[water]), gold=gold, gph=(g2 * TAU)[gold],
                mist=mist, pool=pool, refl=refl, jx=jx, jb=jb, jh=jh, pos=pos, lamps=lamps)


# ------------------------------------------------------------------ per frame
def fountain_heights(t, pos, j):
    """0..1 height of every jet: travelling waves both ways, alternating pairs and
    a central crown, blended by slow periodic weights so the row never goes flat."""
    ph = TAU * t / LOOP
    arch = 1 - 0.30 * (2 * pos - 1) ** 2
    wave = (0.5 + 0.5 * np.sin(ph * 3 - pos * TAU * 1.3)) ** 1.6
    back = (0.5 + 0.5 * np.sin(ph * 2 + pos * TAU * 0.9 + 1.0)) ** 1.6
    alt = 0.5 + 0.5 * np.cos(ph * 4) * np.cos(j * np.pi)
    crown = np.exp(-((pos - 0.5) / (0.18 + 0.12 * osc(t, 1, 0.4))) ** 2)
    m1 = osc(t, 1, 0.0)
    m2 = osc(t, 2, 1.1)
    shape = m1 * (0.65 * wave + 0.35 * alt) + (1 - m1) * (0.55 * back + 0.45 * crown)
    return np.clip(0.18 + 0.82 * shape * (0.7 + 0.3 * m2), 0.12, 1.0) * arch


def scene(cols, rows, t):
    if cols < 8 or rows < 4:
        return engine.blank(max(cols, 1), max(rows, 1))
    t = t % LOOP
    key = (cols, rows)
    if key not in _cache:
        _cache.clear()
        _cache[key] = build(cols, rows)
    S = _cache[key]
    chars = S["chars"].copy()
    fg = S["fg"].copy()
    bg = S["bg"].copy()
    u, v, g1, g2, g3, A = S["u"], S["v"], S["g1"], S["g2"], S["g3"], S["A"]
    col = fountain_colour(t)
    white = np.array([255, 252, 246], np.float32)

    # stars twinkle softly; a shooting star crosses once per loop
    st = S["stars"]
    tw = osc(t, S["sk"], S["sph"])
    fg[st] = np.array([190, 200, 255]) * S["sbase"][:, None] * (0.45 + 0.75 * tw[:, None])
    ss = (t - 5.0) / 1.2
    if 0 < ss < 1:
        hx, hy = 0.70 - 0.20 * ss, 0.03 + 0.07 * ss
        along = (u - hx) * A
        trail = (S["kind"] == SKY) & (along > -0.004) & (along < 0.10) & \
                (np.abs((v - hy) + (u - hx) * 0.35) < 0.5 / rows)
        k = (np.clip(1 - along / 0.10, 0, 1) * np.sin(np.pi * ss))[trail]
        chars[trail] = np.where(k > 0.75, "*", np.where(k > 0.35, "-", "·"))
        fg[trail] = np.array([235, 240, 255]) * (0.2 + 0.8 * k[:, None])

    # fairy lights in the gardens twinkle
    L = S["lights"]
    lt = osc(t, S["lk"], S["lph"]) ** 2
    warm = np.array([255, 200, 92], np.float32)
    fgL = warm * (0.62 + 0.38 * lt[:, None]) + (white - warm) * (lt ** 2)[:, None] * 0.7
    fg[L] = fgL
    chars[L] = np.where(lt > 0.8, "*", np.where(lt > 0.5, "+", S["lchar"]))
    bg[L] = S["lbg"] + np.array([22, 16, 4], np.float32) * lt[:, None]

    # escalators: a slow sheen travels down each flight
    E = S["esc"]
    sh_e = osc(t, 2, -S["escu"] * 40.0 + S["escv"] * 20.0)
    fg[E] = S["escfg"] * (0.78 + 0.32 * sh_e[:, None])

    # ---- fountain
    jx, jb, jh, pos = S["jx"], S["jb"], S["jh"], S["pos"]
    nj = len(jx)
    j = np.arange(nj)
    lev = fountain_heights(t, pos, j)
    hgt = jh * lev
    fan = 1.3 * (osc(t, 1, 2.0) - 0.35)                     # jets lean out, then in
    lean = (pos - 0.5) * fan * hgt / A + 0.004 * np.sin(TAU * 3 * t / LOOP + j)
    level = float(np.mean(lev))
    # mist behind and the coloured pool glow
    bg = bg + col * (S["mist"] * (0.06 + 0.14 * level))[..., None]
    P = S["pool"][..., None]
    pa = P * (0.55 + 0.35 * level)
    bg = bg * (1 - pa) + col * pa * (0.30 + 0.18 * level)
    fg = fg + (col - fg) * np.clip(P * 0.35, 0, 0.4)
    # a glowing veil around every jet (soft column of light in the cell backgrounds)
    c0 = max(int((jx[0] - 0.03) * cols), 0)
    r0 = max(int((jb - hgt).min() * rows) - 1, 0)
    r1 = min(int(jb.max() * rows) + 1, rows)
    if r1 > r0 and c0 < cols:
        yv = (np.arange(r0, r1) + 0.5) / rows
        fr = np.clip((jb[:, None] - yv[None, :]) / np.maximum(hgt[:, None], 1e-3), 0, 1.2)
        inside = (fr > 0) & (fr < 1.0)
        sj = 1 - np.sqrt(np.clip(1 - fr, 0, 1))
        cxj = (jx[:, None] + lean[:, None] * sj) * cols                        # nj x R
        xs = np.arange(c0, cols) + 0.5
        d = xs[None, None, :] - cxj[:, :, None]
        prof = (0.35 + 0.65 * (1 - fr)) * inside
        veil = (np.exp(-(d / 1.15) ** 2) * prof[:, :, None]).max(0)
        bg[r0:r1, c0:] += col * (veil * 0.38)[..., None]
    # jet bodies: parabolic arcs, rasterised with direction-following glyphs
    ns = max(int(rows * 2.6), 40)
    s = np.linspace(0.0, 1.32, ns)[None, :]
    ju = jx[:, None] + lean[:, None] * s
    jv = jb[:, None] - hgt[:, None] * (1 - (1 - s) ** 2)
    du = np.broadcast_to(lean[:, None], ju.shape) * cols
    dv = -hgt[:, None] * 2 * (1 - s) * rows
    inten = np.where(s < 1, 0.68 + 0.32 * s ** 4, np.clip(1.4 - (s - 1) * 2.6, 0, 1))
    inten = np.broadcast_to(inten, ju.shape)
    after = s > 1.0
    drop = np.broadcast_to(after, ju.shape) & (engine.hash2(ju * 91.0, np.round(jv * rows), 7.0) > 0.55)
    cc = np.floor(ju * cols).astype(int).ravel()
    rr = np.floor(jv * rows).astype(int).ravel()
    I = inten.ravel()
    ok = (cc >= 0) & (cc < cols) & (rr >= 0) & (rr < rows) & ~drop.ravel()
    ang = np.degrees(np.arctan2(2 * np.abs(dv), np.abs(du) + 1e-6)).ravel()
    sgn = (du * dv).ravel()
    fry = (jv * rows).ravel() - np.floor(jv * rows).ravel()
    gl = np.where(fry < 0.34, "‾", np.where(fry < 0.68, "─", "_"))
    gl = np.where(ang > 56, np.where(sgn > 0, "\\", "/"), gl)
    gl = np.where(ang > 76, np.where(I > 0.8, "┃", "│"), gl)
    gl = np.where(np.broadcast_to(after, ju.shape).ravel(), np.where(I > 0.5, "'", "."), gl)
    o = np.argsort(I[ok], kind="stable")
    rr, cc, gl, I = rr[ok][o], cc[ok][o], gl[ok][o], I[ok][o]
    lc = col + (white - col) * 0.30
    jcol = lc[None, :] * (0.6 + 0.4 * I[:, None]) + (white - lc)[None, :] * (0.38 * I + 0.62 * I ** 6)[:, None]
    chars[rr, cc] = gl
    fg[rr, cc] = jcol
    for dc in (-1, 1):
        c2 = np.clip(cc + dc, 0, cols - 1)
        bg[rr, c2] = bg[rr, c2] + col * 0.07 * I[:, None]
    bg[rr, cc] = bg[rr, cc] * 0.6 + col * (0.22 + 0.18 * I[:, None])
    # crossing arcs: every third nozzle throws a dotted parabola of droplets sideways,
    # twice a loop; bright beads run along them
    env = np.clip(np.sin(TAU * 2 * t / LOOP + 0.6), 0, 1) ** 2
    ai = j[1::3]
    if env > 0.02 and len(ai):
        dirn = np.where(np.arange(len(ai)) % 2 == 0, 1.0, -1.0)
        ah = jh[ai] * 0.62 * env
        reach = dirn * (0.010 + 0.55 * ah) / max(A, 0.4)
        na = max(int(rows * 3), 60)
        sa = np.linspace(0.04, 2.0, na)[None, :]
        au = jx[ai][:, None] + reach[:, None] * sa
        av = jb[ai][:, None] - ah[:, None] * (1 - (1 - sa) ** 2)
        bead = np.mod(sa * 2.0 - 3 * t / LOOP + np.arange(len(ai))[:, None] * 0.37, 1.0)
        ia = np.broadcast_to(env * (0.35 + 0.65 * bead ** 4), au.shape)
        ac = np.floor(au * cols).astype(int).ravel()
        ar = np.floor(av * rows).astype(int).ravel()
        ia = ia.ravel()
        oka = (ac >= 0) & (ac < cols) & (ar >= 0) & (ar < rows)
        o = np.argsort(ia[oka], kind="stable")
        ac, ar, ia = ac[oka][o], ar[oka][o], ia[oka][o]
        chars[ar, ac] = np.where(ia > 0.7, "•", "·")
        fg[ar, ac] = lc * (0.55 + 0.45 * ia[:, None]) + (white - lc) * (ia ** 3)[:, None] * 0.8
        bg[ar, ac] = bg[ar, ac] + col * 0.10 * ia[:, None]
    # white-hot crowns
    cu = jx + lean
    cv = jb - hgt
    crc = np.floor(cu * cols).astype(int)
    crr = np.floor(cv * rows).astype(int)
    okc = (crc >= 0) & (crc < cols) & (crr >= 0) & (crr < rows)
    chars[crr[okc], crc[okc]] = np.where(lev[okc] > 0.55, "✶", "*")
    fg[crr[okc], crc[okc]] = white
    bg[crr[okc], crc[okc]] = col * 0.55 + 40
    # spray: droplets thrown from each crown, falling back (wrap with the loop)
    nd = 5
    dj = np.repeat(j, nd)
    di = np.tile(np.arange(nd), nj)
    seed = engine.hash2(dj + 0.5, di + 0.5, 4.0)
    kd = 3 + (seed * 3).astype(int)
    p = np.mod(kd * t / LOOP + seed * 7.0, 1.0)
    side = (engine.hash2(dj + 0.5, di + 0.5, 5.0) - 0.5) * 2
    hj = hgt[dj]
    du_ = cu[dj] + side * 0.03 * p * (0.4 + hj * 4) / max(A, 0.3)
    dv_ = cv[dj] + hj * (-0.25 * p + 1.4 * p * p)
    a = (1 - p) * np.clip(p * 8, 0, 1) * (lev[dj] > 0.35)
    dcc = np.floor(du_ * cols).astype(int)
    drr = np.floor(dv_ * rows).astype(int)
    okd = (dcc >= 0) & (dcc < cols) & (drr >= 0) & (drr < rows) & (a > 0.15)
    dcc, drr, a = dcc[okd], drr[okd], a[okd]
    chars[drr, dcc] = np.where(a > 0.6, "'", np.where(a > 0.35, "·", "."))
    fg[drr, dcc] = lc * 0.6 + white * 0.4 * a[:, None]
    # splash + underwater light at every nozzle
    br = np.floor(jb * rows).astype(int)
    bc = np.floor(jx * cols).astype(int)
    okb = (br >= 0) & (br < rows) & (bc >= 0) & (bc < cols)
    br, bc, bl = br[okb], bc[okb], lev[okb]
    chars[br, bc] = np.where(bl > 0.5, "●", "•")
    fg[br, bc] = white * 0.9 + col * 0.1
    bg[br, bc] = col * 0.7 + 30
    for dc in (-1, 1):
        cc2 = np.clip(bc + dc, 0, cols - 1)
        chars[br, cc2] = np.where(bl > 0.4, "≈", "~")
        fg[br, cc2] = lc * 0.85 + 30
    # long reflections of the jets in the dark water
    Rmax = max(int(rows * 0.22), 2)
    k_ = np.arange(1, Rmax + 1)
    rr2 = br[:, None] + k_[None, :]
    wob = np.round(0.6 * np.sin(TAU * 2 * t / LOOP + k_[None, :] * 0.9 + bc[:, None] * 0.7)).astype(int)
    cc3 = bc[:, None] + wob
    ln = (hgt[okb] / 0.28 * rows * 0.30)[:, None]
    fade = np.clip(1 - k_[None, :] / np.maximum(ln, 1), 0, 1)
    brk = 0.5 + 0.5 * np.sin(TAU * 5 * t / LOOP - k_[None, :] * 1.7 + bc[:, None] * 1.3)
    a = fade * (0.4 + 0.6 * brk)
    okr = (rr2 < rows) & (cc3 >= 0) & (cc3 < cols) & (a > 0.12)
    rr2, cc3, a = rr2[okr], cc3[okr], a[okr]
    wat = np.isin(S["kind"][rr2, cc3], (WATER, GOLD))
    rr2, cc3, a = rr2[wat], cc3[wat], a[wat]
    chars[rr2, cc3] = np.where(a > 0.65, "┃", np.where(a > 0.4, "│", np.where(a > 0.25, "¦", ":")))
    fg[rr2, cc3] = lc * (0.45 + 0.6 * a[:, None]) + white * (a ** 4)[:, None] * 0.3
    bg[rr2, cc3] = bg[rr2, cc3] + col * 0.22 * a[:, None]

    # canal: sparse slow glitter, warm near the lamps, coloured near the fountain
    W = S["water"]
    wsel = S["wsel"]
    sh = osc(t, S["wk"], S["wph"] + u[W] * 30.0)
    cw_ = chars[W]
    gsel = wsel & (cw_ == S["chars"][W])               # leave jets and reflections alone
    glyph = np.where((sh > 0.96) & (g3[W] > 0.6), "+", np.where(sh > 0.8, "~", np.where(sh > 0.45, "-", np.where(sh > 0.2, "·", " "))))
    chars[W] = np.where(gsel, glyph, cw_)
    pw = S["pool"][W][:, None]
    gc = np.array([70, 125, 185], np.float32) * (1 - pw) + (col * 0.8 + 50) * pw
    gc = np.where(((sh > 0.96) & (g3[W] > 0.6))[:, None], (190, 214, 245), gc * (0.35 + 0.75 * sh[:, None]))
    fg[W] = np.where(gsel[:, None], gc, fg[W])
    # warm lamp reflections shivering on the canal
    lr, lc_, lk = S["refl"]
    a = (1 - lk) * (0.45 + 0.55 * osc(t, 5, lk * 9.0 + lc_ * 1.7))
    chars[lr, lc_] = np.where(a > 0.6, "│", np.where(a > 0.35, "¦", np.where(a > 0.15, ":", "·")))
    fg[lr, lc_] = np.array([255, 196, 110], np.float32) * (0.35 + 0.75 * a[:, None])
    bg[lr, lc_] += np.array([40, 24, 8], np.float32) * a[:, None]
    Gd = S["gold"]
    gs = osc(t, 6, S["gph"])
    fg[Gd] = S["fg"][Gd] * (0.8 + 0.3 * gs[:, None])

    return chars, np.clip(fg, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "Night at a curved canal-side mall with a musical fountain (loops every 18 s)")

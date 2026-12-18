#!/usr/bin/env python3
"""ASCII snow drifting past an old street lamp at night.

Inspired by a @leo.code.art reel. Run: glyphscapes snowlight

An iron lamp post with a curved arm holds a warm lantern; its light spills in a
soft cone, overhead wires sag across the dark, and snow drifts down in three depths,
catching the warm light as it passes the lamp. The lantern stutters twice a loop.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 20.0
TAU = 2 * np.pi
POLE_CH = np.array(list("1il!t:1i|l"))

# ---------------------------------------------------------------- snowflakes (fixed set)
_rs = np.random.RandomState(7)
_N = 2600
F_X = _rs.uniform(0, 1, _N)
F_Y = _rs.uniform(0, 1, _N)
F_Z = _rs.uniform(0, 1, _N) ** 1.35            # depth 0 far .. 1 near
F_FALL = np.where(F_Z > 0.86, 3, np.where(F_Z > 0.5, 2, 1))       # screens per loop
F_WIND = np.where(_rs.uniform(0, 1, _N) < 0.5, 0, 1) * (F_Z > 0.3)   # drift right, screens/loop
F_K = _rs.randint(1, 4, _N)                     # sway cycles per loop
F_PH = _rs.uniform(0, TAU, _N)
F_SW = _rs.uniform(0.004, 0.014, _N)
F_SHAPE = _rs.randint(0, 3, _N)
F_GL = _rs.uniform(0, 1, _N)
ORDER = np.argsort(F_Z)                          # draw far first, near last
# near flakes: small crystals drawn with neighbour cells
NEAR_SHAPES = [
    [(0, 0, "x"), (0, -1, "+"), (0, 1, "+")],
    [(0, 0, "o")],
    [(0, 0, "*")],
]

WIRES = [  # (v at u=-0.46, v at u=0, v at u=+0.46, brightness)
    (0.47, 0.585, 0.50, 0.55), (0.665, 0.675, 0.49, 0.6),
    (0.78, 0.80, 0.78, 0.45), (0.02, 0.11, 0.19, 0.25),
]


def smooth(e0, e1, x):
    k = np.clip((x - e0) / (e1 - e0), 0, 1)
    return k * k * (3 - 2 * k)


def flicker(t):
    """Lantern brightness 0..1: a steady breathing glow and two bad-contact spells
    (soft 110 ms ramps, so it stutters rather than strobes)."""
    t = t % LOOP
    p = 0.93 + 0.04 * np.sin(TAU * 5 * t / LOOP) + 0.03 * np.sin(TAU * 13 * t / LOOP + 1.0)
    # (start, end) of each 'off' interval
    offs = [(6.10, 6.32), (6.45, 6.52), (6.70, 7.90), (8.02, 8.10),
            (14.30, 14.42), (14.55, 15.35)]
    k = 0.0
    for a, b in offs:
        k = max(k, float(smooth(a - 0.11, a, t) * (1 - smooth(b, b + 0.11, t))))
    return float(p * (1 - 0.82 * k))


# ---------------------------------------------------------------- static picture per size
_cache = {}


def _static(cols, rows):
    key = (cols, rows)
    if key in _cache:
        return _cache[key]
    x, y = engine.grid(cols, rows)
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    H = y[-1, 0] + 1e-9
    S = min(1.0, H * 1.04)                  # stage height in screen units
    u = (x - 0.5) / S                       # stage coords, 0 = centre
    v = (y - (H - S) * 0.5) / S             # 0 top .. 1 bottom of the stage
    du = 1.0 / (cols * S)
    dv = engine.CELL_ASPECT / (cols * S)
    ri, ci = np.mgrid[0:rows, 0:cols]
    h1 = engine.hash2(ri * 1.0, ci * 1.0, 1.7)
    h2 = engine.hash2(ri * 1.0, ci * 1.0, 5.3)

    chars = np.full((rows, cols), " ", dtype="<U1")
    col = np.zeros((rows, cols, 3))
    lit = np.zeros((rows, cols))            # how much the lamp light reaches a solid part
    solid = np.zeros((rows, cols), bool)    # things snow (far layer) passes behind

    def put(mask, ch, c):
        nonlocal chars, col
        chars = np.where(mask, ch, chars)
        col = np.where(mask[..., None], np.asarray(c, float), col)

    lx, ly = -0.09, 0.40                    # lantern centre

    # ---------- light: halo around the lantern + cone below (cells, not per frame)
    dl = np.hypot((u - lx) * 0.95, (v - ly) * 1.1)
    below = np.clip(v - (ly + 0.03), 0, None)
    cone = (np.exp(-((u - lx) / (0.055 + 0.62 * below)) ** 2) * np.exp(-below / 0.30)
            * smooth(ly - 0.02, ly + 0.06, v))
    halo = 0.95 * np.exp(-(dl / 0.10) ** 2) + 0.35 * np.exp(-(dl / 0.24) ** 2) + 0.55 * cone
    # dotted light: the reel's lamp haze, a loose lattice of ':' '+' that thins out and
    # quietens with the light (random gaps and '.'/'·' in the dim part, so no hard checkerboard)
    lv = halo * (0.8 + 0.4 * (h2 - 0.5))
    par = (ri + ci) % 2 == 0
    dens = np.clip((lv - 0.12) / 0.5, 0, 1)
    on = np.where(par, h1 < 0.55 + 0.45 * dens, h1 < 0.4 * dens)
    dots = np.where(lv > 0.5, np.where(h2 > 0.35, "+", ":"),
                    np.where(lv > 0.25, np.where(h2 > 0.72, "+", ":"), np.where(h2 > 0.4, ":", "·")))
    dots = np.where(par | (lv > 0.45), dots, np.where(h2 > 0.5, "·", "."))
    dmask = (lv > 0.14) & on
    chars = np.where(dmask, dots, chars)
    dot_lv = np.where(dmask, np.clip(lv, 0, 1) * (0.85 + 0.15 * h1), 0.0)

    # ---------- overhead wires (behind the post)
    us = (ci[0] / max(cols - 1, 1) - 0.5) / S
    wire = np.zeros((rows, cols), bool)
    for (a, b, c, br) in WIRES:
        A = b
        B = (c - a) / 0.92
        C = (a + c - 2 * b) / (2 * 0.46 ** 2)
        uw = np.clip(us, -0.7, 0.7)
        vw = A + B * us + C * uw * uw
        rowf = (vw * S + (H - S) * 0.5) / (engine.CELL_ASPECT / cols)
        r = np.floor(rowf).astype(int)
        f = rowf - r
        ok = (r >= 0) & (r < rows)
        ch = np.where(f < 0.2, "^", np.where(f < 0.62, "-", "_"))
        # where the wire steps a row, a slanted glyph joins the two pieces
        ch = np.where(engine.hash2(ci[0] * 1.0, br, 4.0) > 0.95, "~", ch)
        g = 70 + 110 * br
        chars[r[ok], ci[0][ok]] = ch[ok]
        col[r[ok], ci[0][ok]] = np.array([g, g, g * 1.03])
        wire[r[ok], ci[0][ok]] = True
        dot_lv[r[ok], ci[0][ok]] = 0

    # ---------- a far, dim second lamp (seen on wide screens)
    fu = -0.62 + 0.02 * v
    far = (np.abs(u - fu) < 0.008 + du * 0.5) & (v > 0.36)
    far_arm = (np.abs(v - 0.355) < dv * 0.6) & (u > fu - 0.055) & (u < fu + 0.004)
    put(far, np.where(h1 > 0.5, "|", ":"), [48, 48, 52])
    put(far_arm, "-", [48, 48, 52])
    fgl = np.exp(-(np.hypot(u - (fu - 0.055), (v - 0.375) * 1.2) / 0.014) ** 2)
    put((fgl > 0.4) & ~far, "o", [150, 118, 84])
    solid |= far | far_arm

    # ---------- the lamp post (a slight lean: perspective)
    pc = 0.262 + 0.05 * v
    phw = 0.029 + 0.014 * v
    pd = u - pc
    pole = (np.abs(pd) < phw) & (v > -2.0)
    colj = np.round(pd / du).astype(int)
    pch = POLE_CH[((engine.hash2(colj * 1.0, 3.0, 6.0) * 7).astype(int) + (h1 * 3).astype(int)) % len(POLE_CH)]
    pch = np.where(np.abs(np.abs(pd) - phw) < du * 0.9, "|", pch)
    shade = 0.5 + 0.5 * np.clip(1 - (pd + phw * 0.4) / (phw * 1.4), 0, 1)
    put(pole, pch, np.array([168, 168, 166.0]) * shade[..., None])
    solid |= pole
    for bv in (0.435, 0.525, 0.775, 0.945):        # collars
        band = (np.abs(v - bv) < dv * 0.55) & (np.abs(pd) < phw + du * 2.2)
        bch = np.where(pd < -phw - du * 0.6, "[", np.where(pd > phw + du * 0.6, "]", "="))
        put(band, bch, [190, 190, 186])
        solid |= band

    # ---------- arm: a bar from the post to the left, a quarter-circle hook, then down to the lantern
    arm_v = 0.19
    rad = 0.042                                      # hook radius (stage units)
    hx, hy = lx + rad, arm_v + rad                   # centre of the hook's curve
    ath = max(0.012, dv * 0.5)                       # at least one row / column thick at any size
    hth = max(0.012, du * 0.5)
    arm = (np.abs(v - arm_v) <= ath) & (u >= hx) & (u < pc + phw + 0.03)
    ach = np.where(h1 > 0.82, "H", np.where(h1 > 0.12, "8", "="))
    ach = np.where((v < arm_v - 0.004) & (dv < 0.02), "=", ach)
    ach = np.where(u > pc + phw + 0.012, "=", ach)
    put(arm, ach, [150, 150, 152])
    hang = (np.abs(u - lx) <= hth) & (v >= hy) & (v < 0.288) & ~arm
    hch = np.where(np.abs(u - lx) < du * 0.6, "H", "|")
    put(hang, hch, [150, 150, 152])
    # the hook: a quarter ellipse in cell space from the arm's drawn rows to the hanger's
    # drawn columns, so it always joins both (one stroke per edge, glyph follows its slope)
    corner = np.zeros_like(arm)
    ar_, ac_ = np.nonzero(arm)
    hr_, hc_ = np.nonzero(hang)
    if len(ar_) and len(hr_):
        r_top, r_bot, c0 = ar_.min(), ar_.max(), ac_.min()
        h_l, h_r, r_h = hc_.min(), hc_.max(), hr_.min()
        if r_bot > r_top:                              # thick arm: a stroke on each edge
            strokes = [(r_top, h_l), (r_bot, h_r)]
        else:                                          # one row: one heavy stroke to the hanger's middle
            strokes = [(r_top, (h_l + h_r) // 2)]
        for rs, cs in strokes:
            a_, b_ = c0 - cs, r_h - rs                 # radii in cells
            if a_ < 1 or b_ < 1:
                continue
            for p_ in np.linspace(0, np.pi / 2, 4 * (a_ + b_) + 4):
                c_ = int(round(c0 - a_ * np.sin(p_)))
                r_ = int(round(r_h - b_ * np.cos(p_)))
                if not (0 <= r_ < rows and 0 <= c_ < cols) or corner[r_, c_] or (c_ == c0 and r_ == rs) \
                        or (r_ == r_h and c_ == cs):
                    continue
                sl = b_ * np.tan(p_) / a_ if p_ < np.pi / 2 - 1e-6 else 99.0
                corner[r_, c_] = True
                chars[r_, c_] = ("=" if len(strokes) == 1 else "-") if sl < 0.4 else ("/" if sl < 2.5 else "|")
                col[r_, c_] = (158, 158, 160)
    arm &= ~corner
    hang &= ~corner
    # diagonal brace from the arm to the post: two clean rails, a few cross ties
    ax0, ay0 = 0.08, arm_v + 0.012
    ax1, ay1 = 0.262 + 0.05 * 0.435 - 0.029, 0.435
    gx, gy = ax1 - ax0, ay1 - ay0
    gL = np.hypot(gx, gy)
    along = ((u - ax0) * gx + (v - ay0) * gy) / gL
    side = ((u - ax0) * gy - (v - ay0) * gx) / gL
    inside = (along > 0.01) & (along < gL) & ~pole
    rail = inside & (np.abs(np.abs(side) - 0.013) < du * 0.75)
    tie = inside & (np.abs(side) < 0.010) & (np.abs((along / 0.05) % 1.0 - 0.5) < 0.09)
    put(rail, "\\", [125, 125, 128])
    put(tie & ~rail, "x", [100, 100, 104])
    arm_all = arm | corner | hang | rail | tie
    solid |= arm_all

    # ---------- lantern (built on whole cells, so it stays symmetric at any size)
    cc = int(round((lx * S + 0.5) * (cols - 1)))
    k = ci - cc
    ak = np.abs(k)
    Wb = max(3, int(round(0.068 / du)))            # body half width in cells
    Wg = Wb - 2                                    # glass half width
    capw = np.round((0.03 + np.clip(v - 0.288, 0, None) * 1.05) / du).astype(int)
    cap = (v > 0.288) & (v < 0.326) & (ak <= np.minimum(capw, Wb - 1))
    cch = np.where(ak == np.minimum(capw, Wb - 1), np.where(k < 0, "/", "\\"), "8")
    cch = np.where((v < 0.30) & (ak <= 1), "^", cch)
    body = (v >= 0.326) & (v < 0.470) & (ak <= Wb)
    glass = (v > 0.339) & (v < 0.458) & (ak <= Wg)
    mull = glass & (k == 0)
    glass &= ~mull
    frame = body & ~glass & ~mull
    side = (v > 0.339) & (v < 0.458)
    fch = np.where(side, np.where(ak == Wb, np.where(k < 0, "[", "]"), "|"), "=")
    base = (v >= 0.470) & (v < 0.487) & (ak <= Wb - 2)
    fin = (v >= 0.487) & (v < 0.51) & (k == 0)
    put(cap, cch, [150, 150, 150])
    put(frame, fch, [150, 150, 150])
    put(base, "=", [150, 150, 150])
    put(fin, "v", [130, 130, 130])
    lamp_metal = cap | frame | base | fin
    solid |= lamp_metal | glass | mull
    # glass: warm, brightest in the middle, vertical gradient; left pane peach, right cream
    gpos = np.clip((v - 0.339) / 0.119, 0, 1)
    gk = 1.1 - 0.3 * np.abs(gpos - 0.45) - 0.32 * (ak / max(Wg, 1)) ** 2
    gch = np.where(h1 > 0.28, "8", np.where(h1 > 0.1, "0", "@"))
    gch = np.where(ak == Wg, "%", gch)
    chars = np.where(glass, gch, chars)
    chars = np.where(mull, "|", chars)
    col = np.where(mull[..., None], np.array([92, 78, 64.0]), col)
    left_pane = k < 0

    # metal parts near the lantern catch its light
    lit = np.where(arm_all | lamp_metal | pole, np.exp(-(dl / 0.16) ** 2) + 0.4 * cone, 0.0)

    st = dict(dcut=0.03 + 0.09 * h2, gcut=0.22 + 0.3 * h2, chars=chars, col=col, lit=lit, solid=solid, glass=glass, gk=gk, left_pane=left_pane,
              dot_lv=dot_lv, dmask=dmask & ~solid & ~wire, halo=halo, cone=cone, dl=dl,
              u=u, v=v)
    if len(_cache) > 8:
        _cache.clear()
    _cache[key] = st
    return st


WARM = np.array([255, 226, 186.0])
CREAM = np.array([255, 248, 232.0])
PEACH = np.array([255, 214, 168.0])
DARK_GLASS = np.array([40, 33, 28.0])
IVORY = np.array([252, 243, 222.0])          # lit right pane (cell background)
IVORY_INK = np.array([150, 136, 116.0])      # the pattern drawn on it

# distant snow: a fine, dim, slow layer far behind everything (fills the dark)
_rd = np.random.RandomState(11)
_ND = 9000
D_X = _rd.uniform(0, 1, _ND)
D_Y = _rd.uniform(0, 1, _ND)
D_K = _rd.randint(1, 3, _ND)                 # sway cycles per loop
D_PH = _rd.uniform(0, TAU, _ND)
D_B = _rd.uniform(0.35, 1.0, _ND)


def scene(cols, rows, t):
    t = t % LOOP
    st = _static(cols, rows)
    pulse = flicker(t)
    chars = st["chars"].copy()
    col = st["col"].copy()

    # light haze (dotted) and metal glints follow the lantern's brightness
    dm = st["dmask"]
    dv = st["dot_lv"] * pulse
    dcol = (46 + 250 * dv)[..., None] * np.array([1.0, 0.95, 0.86])
    col = np.where(dm[..., None], dcol, col)
    chars = np.where(dm & (dv < st["dcut"]), " ", chars)       # staggered: dots go out one by one
    col = col + (st["lit"] * pulse * 90)[..., None] * np.array([1.0, 0.86, 0.66])

    # lantern glass: ivory light. Right pane = a bright ivory cell with the pattern
    # drawn darker on it; left pane = cream/peach glyphs on a warm amber glow.
    g = st["glass"]
    gk = np.clip(st["gk"], 0, 1)
    gl = np.clip(gk * pulse * 1.06, 0, 1)[..., None]
    lp = st["left_pane"][..., None]
    gcol = np.where(lp, DARK_GLASS + (PEACH - DARK_GLASS) * gl, DARK_GLASS + (IVORY_INK - DARK_GLASS) * gl)
    col = np.where(g[..., None], gcol, col)
    chars = np.where(g & (pulse < st["gcut"]), np.where(st["gk"] > 0.8, "o", "."), chars)

    # background: warm bloom around the lantern + the light cone
    halo, cone, dl = st["halo"], st["cone"], st["dl"]
    glow = (0.6 * np.exp(-(dl / 0.075) ** 2) + 0.32 * np.exp(-(dl / 0.19) ** 2)
            + 0.10 * np.exp(-(dl / 0.45) ** 2) + 0.26 * cone) * pulse ** 1.5
    bg = glow[..., None] * np.array([96, 70, 44.0])
    pk = (gk ** 0.5 * pulse ** 2)[..., None]
    pane = pk * np.where(lp, [150, 104, 62.0], IVORY)
    bg = np.where(g[..., None], pane, bg)

    # ---------------- distant snow (only in empty cells; brighter and warmer in the light)
    nd = int(min(_ND, cols * rows * 0.10))
    ph = t / LOOP
    Y = (D_Y[:nd] + ph) % 1.0
    X = (D_X[:nd] + 0.006 * np.sin(TAU * D_K[:nd] * ph + D_PH[:nd])) % 1.0
    yr = Y * rows
    r_ = np.minimum(yr.astype(int), rows - 1)
    c_ = np.minimum((X * cols).astype(int), cols - 1)
    sub = yr - np.floor(yr)
    free = (chars[r_, c_] == " ")
    r_, c_, sub, b = r_[free], c_[free], sub[free], D_B[:nd][free]
    lk = np.clip(halo[r_, c_] * pulse, 0, 1)
    chars[r_, c_] = np.where(sub < 0.34, "'", np.where(sub < 0.67, "·", "."))
    bb = (38 + 50 * b + 150 * lk)[:, None]
    col[r_, c_] = bb * (np.array([0.86, 0.9, 1.0]) * (1 - lk[:, None]) + np.array([1.0, 0.88, 0.7]) * lk[:, None])

    # ---------------- snow
    n = int(min(_N, cols * rows * 0.06))
    idx = ORDER[ORDER < n]
    ph = t / LOOP
    z = F_Z[idx]
    Y = (F_Y[idx] + F_FALL[idx] * ph) % 1.0
    X = (F_X[idx] + F_WIND[idx] * ph + F_SW[idx] * np.sin(TAU * F_K[idx] * ph + F_PH[idx])) % 1.0
    yr = Y * rows
    fr = np.minimum(yr.astype(int), rows - 1)
    fc = np.minimum((X * cols).astype(int), cols - 1)
    sub = yr - np.floor(yr)
    lightk = halo[fr, fc]
    far = z < 0.5
    mid = (z >= 0.5) & (z <= 0.86)
    near = z > 0.86
    # far flakes: one dot that slides smoothly through the cell ( ' -> · -> . )
    ch_far = np.where(sub < 0.34, "'", np.where(sub < 0.67, "·", "."))
    ch_mid = np.where(F_SHAPE[idx] == 0, "*", np.where(F_SHAPE[idx] == 1, "+", "x"))
    flake_ch = np.where(far, ch_far, ch_mid)
    br = np.where(far, 120 + 110 * z, np.where(mid, 175 + 60 * z, 255.0))
    br = br * (0.9 + 0.1 * np.sin(TAU * ph + F_PH[idx]))
    br = br + 120 * lightk * pulse
    wm = np.clip(lightk * 1.4 * pulse, 0, 1)
    fcol = (np.array([0.92, 0.95, 1.0])[None, :] * (1 - wm[:, None]) + (WARM / 255.0)[None, :] * wm[:, None]) * br[:, None]
    solid = st["solid"]
    # far ones pass behind the post and the lamp; nothing covers the lit glass
    keep = ~(far & solid[fr, fc]) & ~g[fr, fc]
    keep_single = keep & ~near
    chars[fr[keep_single], fc[keep_single]] = flake_ch[keep_single]
    col[fr[keep_single], fc[keep_single]] = fcol[keep_single]
    # near flakes: small crystals with a faint halo
    ni = np.nonzero(near & keep)[0]
    for k in ni:
        r0, c0 = fr[k], fc[k]
        for dr, dc, ch in NEAR_SHAPES[F_SHAPE[idx[k]]]:
            r, c = r0 + dr, (c0 + dc) % cols
            if 0 <= r < rows and not g[r, c]:
                chars[r, c] = ch
                col[r, c] = fcol[k] * (1.0 if dr == 0 and dc == 0 else 0.72)
    return chars, np.clip(col, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "ASCII snow drifting past an old street lamp")

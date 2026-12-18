#!/usr/bin/env python3
"""Northern lights rippling over snowy mountains, mirrored in a still lake, cabin glowing.

Original scene. Run: glyphscapes aurora

Green, teal and violet aurora curtains fold and ripple across a starry sky; their
vertical rays run as streaks of glyphs. Dark snow-capped mountains catch the green
light, a little cabin on the far shore glows warm with chimney smoke, and the still
lake below mirrors all of it with a gentle shimmer. One shooting star per loop.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 22.0
TAU = 2 * np.pi
AUR_GLYPHS = np.array(list(".,:;i|lI"))
_cache = {}


def smooth(e0, e1, x):
    k = np.clip((x - e0) / (e1 - e0), 0, 1)
    return k * k * (3 - 2 * k)


def tri(u):
    """Triangle wave 0..1 (sharp peaks for mountain ridges)."""
    return 1 - 2 * np.abs(np.mod(u, 1.0) - 0.5)


def gradient(y, stops):
    ys = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32)
    return np.stack([np.interp(y, ys, cs[:, i]) for i in range(3)], -1).astype(np.float32)


# aurora colour by height above the curtain's lower edge (0 = edge, 1 = top)
AUR_STOPS = [(0.0, (170, 255, 190)), (0.08, (60, 255, 140)), (0.30, (20, 215, 160)),
             (0.52, (50, 120, 235)), (0.72, (150, 70, 255)), (0.90, (205, 70, 240)), (1.1, (245, 80, 200))]
AUR_YS = np.array([s[0] for s in AUR_STOPS], np.float32)
AUR_CS = [np.array([s[1][i] for s in AUR_STOPS], np.float32) / 255 for i in range(3)]
# curtains: base height, fold terms (amp, freq, k, phase), height, strength, hue shift (towards violet)
CURTAINS = [
    dict(base=0.42, tilt=-0.07, folds=((0.060, 2.9, 1, 0.3), (0.024, 7.1, -2, 1.1), (0.010, 15.0, 3, 2.0)), h=0.30, s=1.00, hue=0.00,
         rays=((43.0, 3, 0.0), (17.0, -2, 1.0), (89.0, 5, 2.0)), pulse=(2.1, -2)),
    dict(base=0.29, tilt=0.06, folds=((0.050, 2.2, -1, 2.0), (0.020, 9.3, 2, 0.4), (0.008, 19.0, -3, 1.3)), h=0.27, s=0.62, hue=0.18,
         rays=((37.0, -3, 0.5), (23.0, 2, 2.2), (71.0, -4, 1.4)), pulse=(1.6, 1)),
    dict(base=0.51, folds=((0.030, 1.7, 1, 4.0), (0.015, 5.3, -1, 2.6)), h=0.12, s=0.30, hue=0.02,
         rays=((29.0, 2, 1.7), (61.0, -3, 0.2)), pulse=(1.2, 1)),
]


def build(cols, rows):
    R = cols / (2.0 * rows)
    X = ((np.arange(cols, dtype=np.float32) + 0.5) / cols - 0.5) * R
    V = (np.arange(rows, dtype=np.float32) + 0.5) / rows
    XX, VV = np.meshgrid(X, V)
    ci, ri = np.meshgrid(np.arange(cols), np.arange(rows))
    n1 = engine.hash2(ci.astype(np.float32), ri.astype(np.float32), 1.0)
    n2 = engine.hash2(ci.astype(np.float32), ri.astype(np.float32), 2.0)
    pw, ph_ = R / cols, 1.0 / rows                 # cell width / height in height units

    WL = 0.665 if R >= 1 else 0.64                 # waterline
    SHORE = 0.90 if R >= 1 else 0.88               # near shore
    rw = int(np.clip(np.searchsorted(V, WL), 1, rows - 1))       # first lake row (same rule as the lake mask)
    rs = int(np.searchsorted(V, SHORE))

    # ---- sky (background, very dark) with a faint milky way band
    sky_bg = gradient(VV, [(0.0, (2, 4, 12)), (0.35, (4, 9, 22)), (0.62, (9, 20, 34)), (0.7, (10, 22, 36))])
    band = np.exp(-((VV - (0.12 + 0.25 * (XX / max(R, 1) + 0.5))) / 0.07) ** 2)
    sky_bg += np.array([10, 10, 22], np.float32) * band[..., None] * 0.6

    # ---- stars
    srng = np.random.default_rng(3)
    dens = 0.030 + 0.05 * band
    st = (n1 < dens) & (VV < WL)
    sr, sc = np.nonzero(st)
    sb = 0.35 + 0.65 * srng.random(len(sr)) ** 2
    stars = dict(r=sr, c=sc, b=sb, k=srng.integers(1, 4, len(sr)), p=srng.random(len(sr)) * TAU,
                 g=np.where(sb > 0.85, "*", np.where(sb > 0.6, "+", np.where(srng.random(len(sr)) > 0.5, ".", "'"))))

    # ---- mountains: far snowy range (smooth snow shading, streaks down the slopes), nearer dark range
    hf = (0.150 * tri(XX * 1.45 + 0.33) ** 1.8 + 0.062 * tri(XX * 3.7 + 0.71) ** 1.3 + 0.018 * tri(XX * 8.3 + 0.2)
          + 0.006 * tri(XX * 19 + 0.5))
    far = WL - 0.014 - hf
    near = WL - (0.040 * tri(XX * 2.6 + 0.05) ** 1.3 + 0.018 * tri(XX * 6.9 + 0.4) + 0.006 * tri(XX * 17 + 0.9)) + 0.003
    m_far = (VV > far) & (VV < WL)
    m_near = (VV > near) & (VV < WL)
    below = np.clip(VV - far, 0, None)                     # depth below the ridge
    xs = XX[0]
    dfar = np.gradient(far[0]) / np.gradient(xs)             # >0: ridge going down to the right
    sgn = np.repeat(np.sign(dfar)[None, :], rows, 0)
    lit = sgn > 0                                            # slopes facing left catch the light
    q = np.sin(XX * 64 - below * 46 * sgn) * 0.5 + 0.5      # streaks running down the slopes
    q2 = np.sin(XX * 21 + 1.3) * 0.5 + 0.5
    snowy = np.exp(-below / (0.018 + 0.075 * q * (0.5 + 0.5 * q2) * (hf / 0.15 + 0.3)))
    snowy = snowy * np.where(lit, 1.0, 0.55) * (m_far & ~m_near)
    rock = np.where(lit[..., None], np.array([22, 30, 50], np.float32), np.array([15, 21, 37], np.float32))
    sn_c = np.where(lit[..., None], np.array([168, 184, 210], np.float32), np.array([92, 108, 138], np.float32))
    # soften the cell-sized snow patches: blend each cell with its neighbours along the slope
    sm = snowy.copy()
    sm[:, 1:-1] = 0.5 * snowy[:, 1:-1] + 0.25 * (snowy[:, :-2] + snowy[:, 2:])
    sm[1:-1] = 0.6 * sm[1:-1] + 0.2 * (sm[:-2] + sm[2:])
    sm = sm * (m_far & ~m_near)
    snowy = 0.55 * snowy + 0.45 * sm
    mt_col = rock + (sn_c - rock) * np.clip(snowy * 1.1, 0, 1)[..., None]
    mt_col[~m_far] = 0
    mt_col[m_near] = (8, 12, 22)
    mt_bg = rock * 0.62 + (sn_c - rock) * np.clip(sm * 0.30, 0, 0.26)[..., None]
    mt_bg[~m_far] = 0
    mt_bg[m_near] = (4, 7, 13)
    snow = snowy > 0.2
    mt_ch = np.full((rows, cols), " ", "<U1")
    lv = np.clip(snowy * 1.05 + (n1 - 0.5) * 0.30, 0, 0.999)
    SNOW_G = np.array(list("  .',:;=+"))
    mt_ch[m_far] = SNOW_G[(lv[m_far] * len(SNOW_G)).astype(int)]
    mt_ch[m_near] = np.where(n1[m_near] > 0.88, ".", " ")
    # ridge lines: slope glyphs
    for prof, msk, colr in ((far, m_far & ~m_near, (150, 166, 194)), (near, m_near, (38, 50, 72))):
        top = msk & ~np.roll(msk, 1, axis=0)
        top[0] = False
        slope = np.repeat((np.gradient(prof[0]) / ph_)[None, :], rows, 0)   # rows per column
        g = np.where(np.abs(slope) < 0.35, "_", np.where(slope < 0, "/", "\\"))
        g = np.where(np.abs(slope) > 2.5, "|", g)
        mt_ch[top] = g[top]
        mt_col[top] = colr
        mt_bg[top] = np.asarray(colr, np.float32) * 0.24
    mtn = m_far | m_near
    # tiny pines along the far shore
    pine_far = np.zeros_like(mtn)
    for k in range(int(R * 40) + 4):
        px_ = -R / 2 + (k + 0.5) / (int(R * 40) + 4) * R + (engine.hash2(np.float32(k), np.float32(2), 5.0) - 0.5) * 0.02
        hgt = 0.018 + 0.03 * engine.hash2(np.float32(k), np.float32(1), 6.0)
        top = WL - hgt
        wdt = (VV - top) / hgt * hgt * 0.35
        pine_far |= (np.abs(XX - px_) < np.maximum(wdt, 0.6 * pw)) & (VV > top) & (VV < WL)
    pine_far &= ~m_near | True
    mt_col[pine_far] = (6, 10, 18)
    mt_bg[pine_far] = (3, 5, 10)
    mt_ch[pine_far] = "^"
    mtn |= pine_far

    # ---- the cabin on the far shore
    cabX = float(np.clip(-0.18 * min(R, 1.6), -R / 2 + 0.12, 0))
    cw_, chh = 0.095, 0.036
    base = WL
    wall = (np.abs(XX - cabX) < cw_ / 2) & (VV > base - chh) & (VV <= base)
    roof_h = 0.034
    roof = (np.abs(XX - cabX) < cw_ / 2 + 0.012 - (VV - (base - chh - roof_h)) * 0 - ((base - chh) - VV) * 1.6) \
        & (VV > base - chh - roof_h) & (VV <= base - chh)
    roof_snow = roof & (VV < base - chh - roof_h * 0.25)
    chimney = (np.abs(XX - (cabX + 0.022)) < max(0.0045, 0.55 * pw)) & (VV > base - chh - roof_h - 0.012) & (VV <= base - chh - 0.006)
    win = (np.abs(XX - (cabX - 0.012)) < max(0.008, 0.9 * pw)) & (np.abs(VV - (base - chh * 0.5)) < max(0.006, 0.45 * ph_))
    door = (np.abs(XX - (cabX + 0.02)) < max(0.005, 0.6 * pw)) & (VV > base - chh * 0.75) & (VV <= base)
    cab = wall | roof | chimney
    mt_col[wall] = (52, 30, 22); mt_ch[wall] = "="
    mt_col[roof] = (30, 22, 24); mt_ch[roof] = "/"
    mt_ch[roof & (XX > cabX)] = "\\"
    mt_col[roof_snow] = (176, 190, 212); mt_ch[roof_snow] = "^"
    mt_col[chimney] = (40, 30, 30); mt_ch[chimney] = "|"
    mt_col[door] = (30, 18, 14); mt_ch[door] = "|"
    for m_ in (wall, roof, roof_snow, chimney, door):
        mt_bg[m_] = mt_col[m_] * 0.55
    mtn |= cab
    win_c = win & wall
    if not win_c.any():
        r_ = min(rows - 1, int((base - chh * 0.5) * rows)); c_ = int((cabX - 0.012 + R / 2) / R * cols)
        win_c[r_, c_] = True
    win_r, win_cc = np.nonzero(win_c)
    glow = np.exp(-(((XX - (cabX - 0.012)) / 0.05) ** 2 + ((VV - (base - chh * 0.5)) / 0.03) ** 2))
    chim_x, chim_y = cabX + 0.022, base - chh - roof_h - 0.012

    # ---- near shore: snow bank + framing pines
    bank = SHORE + 0.022 * np.sin(XX * 5.3 + 1) + 0.010 * np.sin(XX * 13.7) - 0.012 * np.exp(-(XX / 0.25) ** 2)
    shore = VV > bank
    sh_col = gradient(VV, [(0.85, (30, 40, 62)), (0.95, (20, 27, 46)), (1.4, (10, 14, 26))])
    sh_col = sh_col * (0.90 + 0.16 * (np.sin(XX * 13 - VV * 30) * 0.5 + 0.5) + 0.06 * (n2 - 0.5))[..., None]
    sh_ch = np.where(n1 > 0.6, ".", np.where(n1 > 0.35, "-", np.where(n1 > 0.15, ":", " ")))
    lip = shore & ~np.roll(shore, 1, axis=0)
    sh_ch = np.where(lip, "_", sh_ch)

    sh_col[lip] = (46, 58, 82)
    pine = np.zeros_like(shore)
    pine_edge_l = np.zeros_like(shore)
    pine_edge_r = np.zeros_like(shore)
    pine_snow = np.zeros_like(shore)
    ps_ = min(1.0, R) ** 0.8                        # narrower screens get smaller pines
    pines = [(-R / 2 + 0.02 * ps_, 0.30 * ps_, 1.0), (-R / 2 + 0.08 * ps_, 0.22 * ps_, 0.95),
             (-R / 2 + 0.13 * ps_, 0.14 * ps_, 0.9), (R / 2 - 0.03 * ps_, 0.34 * ps_, 1.0),
             (R / 2 - 0.10 * ps_, 0.20 * ps_, 0.95), (R / 2 - 0.15 * ps_, 0.12 * ps_, 0.9)]
    for px_, hgt, bfrac in pines:
        bottom = 1.02
        top = SHORE + 0.02 - hgt
        rel = np.clip((VV - top) / (bottom - top), 0, 1)
        tier = np.mod(rel * 6, 1.0)
        wdt = (0.03 * ps_ + rel * hgt * 0.35) * (0.6 + 0.4 * tier)
        inside = (np.abs(XX - px_) < wdt) & (VV > top) & (VV < bottom)
        pine |= inside
        edge = inside & (np.abs(XX - px_) > wdt - 1.2 * pw)
        pine_edge_l |= edge & (XX < px_)
        pine_edge_r |= edge & (XX >= px_)
        pine_snow |= edge & (tier < 0.22)
    shore_all = shore | pine

    # ---- lake reflection mapping (mirror about the waterline, a little compressed)
    lake_rows = np.arange(rw, rows)
    mir = np.clip(np.round(rw - 1 - (lake_rows - rw) * 2.2).astype(int), 0, rw - 1)   # stretched mirror
    lake = (VV >= WL) & ~shore_all
    # broken horizontal streaks on the water: each row is cut into dashes of its own length
    nl = rows - rw
    lrf = lake_rows.astype(np.float32)
    seg_len = 3 + np.floor(engine.hash2(lrf, np.float32(4), 7.0) * 9)              # 3..11 cells
    seg_off = np.floor(engine.hash2(lrf, np.float32(5), 8.0) * 40)
    seg = np.floor((np.arange(cols)[None, :] + seg_off[:, None]) / seg_len[:, None])
    sv = engine.hash2(seg, lrf[:, None], 9.0)
    streak = np.where(sv < 0.22, 0.35, 0.75 + 0.5 * sv).astype(np.float32)       # some dashes go dark
    streak_ph = (engine.hash2(seg, lrf[:, None], 11.0) * TAU).astype(np.float32)
    # displacement that varies along each row as well as down the lake (no ruler-straight bands)
    cx_ = np.arange(cols, dtype=np.float32)[None, :]
    wob_a = (np.sin(cx_ * 0.043 + lrf[:, None] * 1.7) * 0.6 + np.sin(cx_ * 0.11 - lrf[:, None] * 0.6) * 0.4)
    wob_g = np.clip((lrf[:, None] - rw) / 6 + 0.3, 0, 1.5)

    # ---- meteor path (once per loop)
    return dict(R=R, X=X, V=V, XX=XX, VV=VV, n1=n1, n2=n2, pw=pw, ph=ph_, WL=WL, rw=rw, rs=rs,
                sky_bg=sky_bg, stars=stars, mtn=mtn, mt_col=mt_col, mt_bg=mt_bg, mt_ch=mt_ch, snow=snow,
                streak=streak, streak_ph=streak_ph, wob_a=wob_a.astype(np.float32), wob_g=wob_g.astype(np.float32),
                win_r=win_r, win_c=win_cc, glow=glow, chim=(chim_x, chim_y), cabX=cabX,
                shore=shore, sh_col=sh_col, sh_ch=sh_ch, pine=pine, pine_l=pine_edge_l, pine_r=pine_edge_r,
                pine_snow=pine_snow, shore_all=shore_all, mir=mir, lake=lake, band=band)


def aurora_light(S, t):
    """Light of all curtains for the sky rows: (rw, cols, 3) colour 0..1 and intensity."""
    rw = S["rw"]
    X = S["X"][None, :]
    V = S["V"][:rw, None]
    ph = TAU * t / LOOP
    tot = np.zeros((rw, len(S["X"]), 3), np.float32)
    for C in CURTAINS:
        ye = C["base"] + C.get("tilt", 0.0) * X + sum(a * np.sin(f * X + k * ph + p) for a, f, k, p in C["folds"])
        d = (ye - V) / C["h"]
        dd = np.clip(d, 0, None)
        fade = 1 - smooth(0.80, 1.18, d)
        rsum = 0.0
        for f, k, p in C["rays"]:
            rsum = rsum + (np.sin(f * X + k * ph + p) * 0.5 + 0.5)
        r = np.clip(rsum / len(C["rays"]), 0, 1)
        edge = np.exp(-(dd / 0.06) ** 2) * (0.55 + 0.45 * r)
        tall = np.exp(-1.9 * dd) * r ** 2.2 * 1.15
        above = (0.85 * edge + tall + 0.12 * np.exp(-3 * dd)) * fade
        below = np.exp(-((np.clip(-d, 0, None) * C["h"]) / 0.012) ** 2) * (0.55 + 0.45 * r)
        inten = np.where(d >= 0, above, below)
        rays = 1.0
        pf, pk = C["pulse"]
        pulse = 0.70 + 0.30 * np.sin(pf * X + pk * ph)
        I = inten * rays * pulse * C["s"]
        dc = np.clip(d + C["hue"], 0, 1.1)
        col = np.stack([np.interp(dc, AUR_YS, AUR_CS[i]) for i in range(3)], -1)
        vio = 1 + 1.3 * smooth(0.45, 0.85, dc) * r       # the violet tops of the rays carry less luminance: lift them
        tot += col * (I * vio)[..., None]
    return 1 - np.exp(-tot * 2.1)


def scene(cols, rows, t):
    if cols < 6 or rows < 6:                            # too small to draw: a dark sky
        chars, fg = engine.blank(max(cols, 0), max(rows, 0))
        return chars, fg, np.zeros_like(fg)
    key = (cols, rows)
    if key not in _cache:
        _cache.clear()
        _cache[key] = build(cols, rows)
    S = _cache[key]
    t = t % LOOP
    ph = TAU * t / LOOP
    rw, R = S["rw"], S["R"]
    n1 = S["n1"]

    chars = np.full((rows, cols), " ", "<U1")
    fg = np.zeros((rows, cols, 3), np.float32)
    bg = S["sky_bg"].copy()

    # ---- sky: aurora
    A = aurora_light(S, t) * 255                      # (rw, cols, 3)
    lum = (A[..., 0] * 0.3 + A[..., 1] * 0.55 + A[..., 2] * 0.15) / 255
    lev = np.clip(lum * 1.25 + (n1[:rw] - 0.5) * 0.10, 0, 0.999)
    ach = AUR_GLYPHS[(lev * len(AUR_GLYPHS)).astype(int)]
    show = lev > 0.16
    chars[:rw][show] = ach[show]
    fg[:rw] = np.clip(A * 1.3 + 16 + (255 - A) * np.clip(lum - 0.6, 0, 1)[..., None] * 0.6, 0, 255)
    bg[:rw] += A * 0.42                               # soft bloom behind the curtains

    # ---- stars twinkle, fading behind bright aurora
    st = S["stars"]
    tw = 0.65 + 0.35 * np.sin(st["k"] * ph + st["p"])
    ok = st["r"] < rw
    rr, cc = st["r"][ok], st["c"][ok]
    vis = st["b"][ok] * tw[ok] * np.clip(1 - lum[rr, cc] * 2.2, 0, 1)
    draw = vis > 0.12
    rr, cc, vis = rr[draw], cc[draw], vis[draw]
    chars[rr, cc] = st["g"][ok][draw]
    fg[rr, cc] = np.array([235, 238, 255], np.float32) * vis[:, None] + 20

    # ---- shooting star, once per loop (gone at the seam): a continuous streak with a fading tail
    m0, m1 = 12.0, 12.9
    if m0 < t < m1:
        k = (t - m0) / (m1 - m0)
        ang = 0.42
        dx, dy = np.cos(ang), np.sin(ang)
        hx, hy = (0.05 + 0.40 * k) * R - 0.25 * R, 0.07 + 0.40 * k * np.tan(ang) * R * 0.5
        fade = np.sin(np.pi * k) ** 0.7
        tail = 0.10 + 0.10 * k
        best = {}
        for j in range(160):
            u = j / 159
            x, y = hx - dx * tail * u, hy - dy * tail * u
            c = int((x / R + 0.5) * cols)
            r = int(y * rows)
            if 0 <= r < rw and 0 <= c < cols:
                b = fade * (1 - u) ** 1.6
                if b > best.get((r, c), (0, 0))[0]:
                    best[(r, c)] = (b, u)
        for (r, c), (b, u) in best.items():
            if b > 0.04:
                chars[r, c] = "*" if u < 0.02 else ("=" if u < 0.25 else "-")
                fg[r, c] = np.array([255, 250, 232]) * min(1, b * 1.3) + fg[r, c] * (1 - min(1, b * 1.3))
                bg[r, c] += np.array([34, 36, 48]) * b

    # ---- mountains + far-shore pines + cabin (static), rim-lit by the aurora above
    mt = S["mtn"][:rw]
    glow_col = A[max(0, int(rw * 0.55)):rw].mean(axis=0)        # light falling on the peaks, per column
    mcol = S["mt_col"][:rw].copy()
    snow = S["snow"][:rw]
    mcol[snow] += glow_col[None, :, :].repeat(rw, 0)[snow] * 0.55
    rim = mt & ~np.roll(mt, 1, axis=0)
    mcol[rim] += glow_col[None, :, :].repeat(rw, 0)[rim] * 0.45
    chars[:rw][mt] = S["mt_ch"][:rw][mt]
    fg[:rw][mt] = mcol[mt] * 1.25 + 8
    mbg = S["mt_bg"][:rw].copy()
    mbg[snow] += glow_col[None, :, :].repeat(rw, 0)[snow] * 0.22
    bg[:rw][mt] = mbg[mt]

    # cabin window: warm, breathing glow (+ bloom)
    fl = 0.92 + 0.05 * np.sin(3 * ph) + 0.03 * np.sin(7 * ph + 1)
    gl = (S["glow"] * fl)[..., None]
    warm = np.array([255, 170, 80], np.float32)
    bg += warm * gl * 0.25
    fg[S["mtn"]] += (warm * gl * 0.4)[S["mtn"]]
    chars[S["win_r"], S["win_c"]] = "#"
    fg[S["win_r"], S["win_c"]] = np.array([255, 226, 150]) * fl
    bg[S["win_r"], S["win_c"]] = np.array([210, 130, 50]) * fl

    # chimney smoke: puffs rise and drift, fading out
    cx, cy = S["chim"]
    for i in range(7):
        a = (i / 7 + t / LOOP * 3) % 1.0                 # age 0..1, 3 cycles per loop
        sx = cx + a * 0.06 + 0.008 * np.sin(ph * 2 + i)
        sy = cy - a * 0.11
        b = np.sin(np.pi * a) ** 1.5 * 0.6
        r = int(sy * rows)
        c = int((sx / R + 0.5) * cols)
        if 0 <= r < rw and 0 <= c < cols and b > 0.08:
            chars[r, c] = "~" if a > 0.4 else "("
            fg[r, c] = np.array([140, 150, 170]) * b + fg[r, c] * (1 - b) * 0.5

    # ---- lake: mirrored sky, peaks and cabin, shimmering in broken streaks
    mir = S["mir"]
    lr = np.arange(rw, rows)
    shift = (1.1 * np.sin(lr * 0.9 + 2 * ph) + 0.6 * np.sin(lr * 0.37 - 3 * ph))[:, None] * S["wob_g"] \
        + 1.4 * S["wob_a"] * S["wob_g"] * np.sin(ph + lr * 0.21)[:, None]
    i0 = np.floor(shift).astype(int)
    fc = (shift - i0)[..., None]
    cidx = np.arange(cols)
    src0 = (cidx[None, :] + i0) % cols
    src1 = (src0 + 1) % cols
    mr = mir[:, None]
    fgu, bgu, chu = fg[:rw], bg[:rw], chars[:rw]
    mf = fgu[mr, src0] * (1 - fc) + fgu[mr, src1] * fc
    mb = bgu[mr, src0] * (1 - fc) + bgu[mr, src1] * fc
    ma = A[mr, src0] * (1 - fc) + A[mr, src1] * fc
    mch = chu[mr, src0]
    depth = np.clip((lr - rw) / max(1, rows - rw), 0, 1)[:, None, None]
    # streak brightness breathes slowly, each dash on its own phase
    stk = S["streak"] * (0.82 + 0.18 * np.sin(2 * ph + S["streak_ph"]))
    tint = np.array([0.86, 0.92, 1.0], np.float32)
    lake_fg = (mf * 0.55 + ma * 0.75) * tint * (0.95 - 0.30 * depth) * stk[..., None]
    lake_bg = (mb * 0.70 + ma * 0.30) * tint * (1 - 0.32 * depth) + np.array([4, 9, 18], np.float32)
    mlum = (lake_fg[..., 0] * 0.3 + lake_fg[..., 1] * 0.55 + lake_fg[..., 2] * 0.15) / 255
    lev = np.clip(mlum * 2.2 + (S["n1"][rw:] - 0.5) * 0.12, 0, 0.999)
    LG = np.array(list(" .-~~==≈"))
    lch = LG[(lev * len(LG)).astype(int)]
    lch = np.where((lch == " ") & (S["n1"][rw:] > 0.80), "-", lch)
    lch = np.where(mch == "#", "#", lch)                    # the window's warm streak stays bright
    lake = S["lake"][rw:]
    chars[rw:][lake] = lch[lake]
    fg[rw:][lake] = np.maximum(lake_fg[lake], 14)
    bg[rw:][lake] = lake_bg[lake]
    # thin bright waterline
    wl = S["lake"][rw]
    chars[rw, wl] = "_"
    fg[rw, wl] = np.clip(fg[rw, wl] + 40, 0, 255)

    # ---- near shore: snow bank lit faintly green, pines framing the view
    sky_glow = A[: max(1, int(rw * 0.7))].mean(axis=(0)) * 0.35          # per column
    sh = S["shore"] & ~S["pine"]
    col = S["sh_col"] + sky_glow[None, :, :] * 0.6
    chars[sh] = S["sh_ch"][sh]
    fg[sh] = col[sh] * 1.5 + 6
    bg[sh] = col[sh] * 0.6
    P = S["pine"]
    chars[P] = "^"
    fg[P] = (18, 30, 36)
    bg[P] = (3, 5, 9)
    chars[S["pine_l"]] = "/"; chars[S["pine_r"]] = "\\"
    fg[S["pine_l"] | S["pine_r"]] = (34, 50, 58)
    ps = S["pine_snow"]
    chars[ps] = "."; fg[ps] = col[ps] * 1.6 + 40

    return chars, np.clip(fg, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "Northern lights over snowy mountains, mirrored in a still lake")

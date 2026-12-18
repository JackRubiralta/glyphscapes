#!/usr/bin/env python3
"""ASCII surf seen from above: teal water, breaking foam, golden sand.

Inspired by a @leo.code.art reel. Run: glyphscapes waves

Top-down beach on a diagonal: textured dark teal sea in the upper left, golden
dotted sand in the lower right. Two waves per loop break into a thick white bore,
rush up the sand, leave a lace of foam that dissolves, and wash back.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 16.0                     # two waves, 8 s apart
TAU = 2 * np.pi
NX, NY = 0.78, 0.62             # shore normal (water -> sand), screen units
RAMP = np.array(list(" .:i+*ox%08@"))
SANDCH = np.array(list(".:'.,:."))
SPARK = np.array(list("o*+o.x"))

# ---------------------------------------------------------------- tileable noise
P = 256


def _tile(seed, peak, width=0.9):
    rs = np.random.RandomState(seed)
    f = np.fft.fftfreq(P)[:, None] ** 2 + np.fft.fftfreq(P)[None, :] ** 2
    f = np.sqrt(f) * P
    amp = np.exp(-(np.log((f + 1e-6) / peak) / width) ** 2)
    spec = amp * np.exp(1j * rs.uniform(0, TAU, (P, P)))
    n = np.real(np.fft.ifft2(spec))
    n = (n - n.mean()) / (n.std() * 2.6) + 0.5
    return np.clip(n, 0, 1).astype(np.float32)


N_LACE = _tile(3, 6.0)          # foam cells
N_FINE = _tile(5, 22.0)         # fine ripples
N_WARP = _tile(7, 3.0, 0.7)     # big shapes of the fronts
N_DEEP = _tile(9, 6.0)          # deep-water streaks
N_FLAT = np.concatenate([N_LACE.ravel(), N_FINE.ravel(), N_WARP.ravel(), N_DEEP.ravel()])
OFF = {"lace": 0, "fine": P * P, "warp": 2 * P * P, "deep": 3 * P * P}


def samp(name, u, v):
    """Bilinear sample of a tileable texture at texel coords (u, v)."""
    i0 = np.floor(u)
    j0 = np.floor(v)
    fu = (u - i0).astype(np.float32)
    fv = (v - j0).astype(np.float32)
    i0 = i0.astype(np.int32) & (P - 1)
    j0 = j0.astype(np.int32) & (P - 1)
    i1 = (i0 + 1) & (P - 1)
    j1 = (j0 + 1) & (P - 1)
    o = OFF[name]
    a = N_FLAT[o + i0 * P + j0]
    b = N_FLAT[o + i1 * P + j0]
    c = N_FLAT[o + i0 * P + j1]
    d = N_FLAT[o + i1 * P + j1]
    top = a + (b - a) * fu
    bot = c + (d - c) * fu
    return top + (bot - top) * fv


def blur(a, rx, ry):
    """Box blur (twice -> soft tent) with edge clamping, via cumulative sums."""
    for _ in range(2):
        p = np.pad(a, ((0, 0), (rx + 1, rx)), mode="edge")
        c = np.cumsum(p, axis=1)
        a = (c[:, 2 * rx + 1:] - c[:, :-2 * rx - 1]) / (2 * rx + 1)
        p = np.pad(a, ((ry + 1, ry), (0, 0)), mode="edge")
        c = np.cumsum(p, axis=0)
        a = (c[2 * ry + 1:] - c[:-2 * ry - 1]) / (2 * ry + 1)
    return a


def smooth(e0, e1, x):
    k = np.clip((x - e0) / (e1 - e0), 0, 1)
    return k * k * (3 - 2 * k)


# ---------------------------------------------------------------- one wave's life
# age a in seconds since it appeared far out; it breaks at BREAK, runs up until TOP,
# then the sheet slides back while the foam lace dissolves; gone by END.
BREAK, TOP, END = 3.2, 8.2, 15.4
WAVES = [  # start time, run-up reach, lace texture offset, warp offset
    (0.0, 0.70, (0.0, 0.0), (0.0, 0.0)),
    (8.0, 0.58, (97.0, 151.0), (131.0, 61.0)),
]
S_BREAK = -0.42


def wave_state(a, reach):
    """front position, furthest reach so far, core foam, lace, swell crest, whitecaps"""
    if a < BREAK:
        u = a / BREAK
        b = -1.55 + (S_BREAK + 1.55) * u
        m = b
    elif a < TOP:
        u = (a - BREAK) / (TOP - BREAK)
        b = S_BREAK + reach * (1 - (1 - u) ** 2.2)
        m = b
    else:
        u = min((a - TOP) / (END - TOP), 1.0)
        m = S_BREAK + reach
        b = m - (m + 0.78) * (u * u * (3 - 2 * u))    # slides all the way back under the sea
    core = float(smooth(BREAK - 0.5, BREAK + 0.25, a) * (1 - smooth(BREAK + 1.6, TOP + 0.4, a)))
    lace = float(smooth(BREAK - 0.2, BREAK + 1.0, a) * (1 - smooth(TOP - 0.5, END, a)))
    swell = float(smooth(0.0, 1.6, a) * (1 - smooth(BREAK - 0.3, BREAK + 0.3, a)))
    caps = float(smooth(BREAK - 2.0, BREAK - 0.1, a) * (1 - smooth(BREAK - 0.1, BREAK + 0.4, a)))
    return b, m, core, lace, swell, caps


# ---------------------------------------------------------------- static layers
_cache = {}


def _static(cols, rows):
    key = (cols, rows)
    if key in _cache:
        return _cache[key]
    x, y = engine.grid(cols, rows)
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    H = float(y[-1, 0]) if rows > 1 else 0.01
    cx, cy = 0.5, H * 0.5
    half = 0.5 * (abs(NX) * 1.0 + abs(NY) * H)     # half extent along the normal
    s = ((x - cx) * NX + (y - cy) * NY) / half       # -1 .. 1 across the beach
    p = ((x - cx) * (-NY) + (y - cy) * NX) / half    # along the shore
    # the picture scales with the screen; one texel per ~ 1/90 of the half extent
    K = 92.0
    su, pv = s * K, p * K
    ri, ci = np.mgrid[0:rows, 0:cols]
    h1 = engine.hash2(ri * 1.0, ci * 1.0, 0.3).astype(np.float32)
    h2 = engine.hash2(ri * 1.0, ci * 1.0, 1.9).astype(np.float32)
    h3 = engine.hash2(ri * 1.0, ci * 1.0, 4.1).astype(np.float32)
    # static warp of the still-water line
    w0 = (samp("warp", pv * 0.5 + 40, su * 0.25 + 17) - 0.5) * 0.30
    # per-wave warps (shape of each wave's front)
    warps = [(samp("warp", pv * 0.55 + wo[0], su * 0.3 + wo[1]) - 0.5) * 0.42
             + (samp("lace", pv * 0.9 + wo[1], su * 0.6 + wo[0]) - 0.5) * 0.26
             + (samp("fine", pv * 0.8 + wo[0], su * 0.4 + wo[1]) - 0.5) * 0.10
             for (_, _, _, wo) in WAVES]
    # sand: dense dotted grid, brighter near the water, darker far up the beach
    sand_glow = np.exp(-np.clip(s - 0.05, 0, None) * 0.75) * (0.55 + 0.45 * smooth(-1.6, 0.2, -np.abs(p) * 0.9))
    # not a flat carpet: drier and darker patches, wind ripples parallel to the shore, damp darker band
    patch = samp("warp", pv * 0.9 + 211, su * 0.9 + 59)
    rip_ = 0.5 + 0.5 * np.sin(su * 1.9 + (samp("fine", pv * 0.3, su * 0.3) - 0.5) * 9.0)
    sand_var = (0.55 + 0.75 * (patch - 0.5) * 1.6) * (0.78 + 0.32 * rip_)
    sand_var = np.clip(sand_var, 0.42, 1.25).astype(np.float32)
    sand_glow = sand_glow * sand_var
    spark = h1 > 0.9
    sand_ch = np.where(spark, SPARK[(h2 * len(SPARK)).astype(int) % len(SPARK)],
                       SANDCH[(h2 * len(SANDCH)).astype(int) % len(SANDCH)])
    sand_ch = np.where(h3 < 0.07 + 0.30 * np.clip(0.75 - sand_var, 0, 1), " ", sand_ch)
    sand_ch = np.where((~spark) & (rip_ > 0.82) & (h2 > 0.55), "-", sand_ch)
    sand_lv = np.where(spark, 0.85 + 0.15 * h3, 0.42 + 0.3 * h3)
    sand_tone = np.where(spark[..., None], np.array([255, 205, 120], np.float32), np.array([205, 150, 78], np.float32))
    sand_tone = sand_tone * (0.9 + 0.2 * h2[..., None] - 0.1)
    sand_k = (h2 * 3).astype(int) + 1                 # sparkle twinkle rate (per loop)
    sand_ph = h3 * TAU
    st = dict(s=s, p=p, su=su, pv=pv, h1=h1, h2=h2, h3=h3, w0=w0, warps=warps,
              sand_glow=sand_glow.astype(np.float32), spark=spark, sand_ch=sand_ch,
              sand_lv=sand_lv.astype(np.float32), sand_tone=sand_tone.astype(np.float32),
              sand_k=sand_k, sand_ph=sand_ph.astype(np.float32),
              shallow=smooth(-1.1, -0.2, s).astype(np.float32))
    st["sand_lvg"] = (st["sand_lv"] * st["sand_glow"]).astype(np.float32)
    st["sand_col"] = (st["sand_tone"] * (0.2 + 1.35 * st["sand_lvg"][..., None] * np.where(spark, 0.65, 1.0)[..., None])).astype(np.float32)
    st["spark_idx"] = np.nonzero(spark)
    st["sg2"] = (st["sand_glow"] ** 2).astype(np.float32)
    if len(_cache) > 8:
        _cache.clear()
    _cache[key] = st
    return st


# ---------------------------------------------------------------- the frame
DEEP0 = np.array([6, 34, 42], np.float32)
DEEP1 = np.array([40, 150, 145], np.float32)
FOAM = np.array([228, 246, 242], np.float32)
EDGE = np.array([90, 205, 190], np.float32)
BGM = np.array([[15, 9, 3], [1, 4, 6], [2, 8, 9], [6, 26, 27], [6, 20, 20], [26, 70, 68], [30, 34, 32]], np.float32)


def scene(cols, rows, t):
    t = t % LOOP
    st = _static(cols, rows)
    s, p, su, pv = st["s"], st["p"], st["su"], st["pv"]
    h1, h2, h3 = st["h1"], st["h2"], st["h3"]
    ph = TAU * t / LOOP

    # ---- deep water: streaky moving texture (two layers cross-faded so it loops)
    tau_a = t % 8.0
    tau_b = (t + 4.0) % 8.0
    wa = np.sin(np.pi * tau_a / 8.0) ** 2
    wb = 1.0 - wa
    va, vb = 3.2, 3.2                               # texels per second, shoreward
    da = samp("deep", su * 0.95 - va * tau_a, pv * 0.24 + 0.8 * tau_a)
    db = samp("deep", su * 0.95 - vb * tau_b + 71, pv * 0.24 + 0.8 * tau_b + 33)
    deep = (da * wa + db * wb - 0.5) / np.sqrt(wa * wa + wb * wb) + 0.5
    fa = samp("fine", su * 1.3 - 3.5 * tau_a, pv * 1.1)
    fb = samp("fine", su * 1.3 - 3.5 * tau_b + 50, pv * 1.1 + 90)
    fine = (fa * wa + fb * wb - 0.5) / np.sqrt(wa * wa + wb * wb) + 0.5
    ridge = np.exp(-((deep - 0.5) / 0.06) ** 2)          # thin moving streaks, long along the shore
    # long swells rolling in (2 per loop + 5 per loop, both periodic)
    roll = 0.5 + 0.5 * np.sin(s * 9.0 - 2 * ph * 2 + p * 0.8) * 0.6 + 0.2 * np.sin(s * 17 - 5 * ph)
    shallow = st["shallow"]
    wlev = (0.06 + 0.42 * ridge * (0.45 + 0.75 * fine) + 0.08 * fine ** 3 + 0.05 * roll) * (0.5 + 0.75 * shallow)
    # old foam drifting on the open water: sparse teal patches that carry the texture out
    ra = samp("lace", su * 0.8 - va * tau_a + 13, pv * 0.35 + 0.6 * tau_a)
    rb = samp("lace", su * 0.8 - vb * tau_b + 160, pv * 0.35 + 0.6 * tau_b + 77)
    rem = (ra * wa + rb * wb - 0.5) / np.sqrt(wa * wa + wb * wb) + 0.5
    rem = np.exp(-((rem - 0.5) / 0.05) ** 2) * smooth(0.35, 0.8, fine)
    wlev = np.maximum(wlev, rem * (0.30 + 0.22 * shallow))

    foam = np.zeros_like(s)
    glow = np.zeros_like(s)
    wsoft = smooth(0.02, -0.02, s + st["w0"] + 0.30)
    wbg = smooth(0.07, -0.07, s + st["w0"] + 0.30)
    wet = np.zeros_like(s)
    depth = np.clip(-0.30 - s - st["w0"], 0, None)
    for (t0, reach, lo, _), wj in zip(WAVES, st["warps"]):
        a = (t - t0) % LOOP
        if a > END:
            continue
        b, m, core, lace, swell, caps = wave_state(a, reach)
        sj = s + wj
        d = m - sj                                   # distance behind the furthest front
        db_ = b - sj                                 # behind the current water edge
        if b > -1.2:
            wsoft = np.maximum(wsoft, smooth(-0.015, 0.015, db_))
            wbg = np.maximum(wbg, smooth(-0.07, 0.07, db_))
            depth = np.maximum(depth, db_)
        # incoming swell crest + whitecaps before it breaks
        if swell > 0:
            cr = np.exp(-((db_ - 0.03) / 0.07) ** 2) * swell
            wlev = wlev + cr * (0.22 + 0.25 * fine)
            glow += cr * 0.35
            if caps > 0:
                cap = samp("lace", su - 6 * a + lo[0], pv + lo[1]) * np.exp(-((db_ - 0.02) / 0.05) ** 2)
                foam = np.maximum(foam, np.clip((cap - 0.55) * 4, 0, 1) * caps)
        # foam texture moves with the bore (half speed: it spreads out behind it)
        lu = (sj - 0.55 * m) * 92.0 + lo[0] + 2.5 * a
        lv = pv * 0.5 + lo[1] + 1.2 * a
        lc = samp("lace", lu, lv)
        fn = samp("fine", lu * 1.6, lv * 1.6)
        lr = 1 - np.abs(2 * lc - 1)                  # ridges -> cell walls of foam
        lr2 = 1 - np.abs(2 * fn - 1)                 # a finer net of bubbles inside them
        lrm = 0.55 * lr + 0.45 * lr2
        behind = d > -0.004
        if core > 0:
            band = np.exp(-(np.clip(d, 0, None) / (0.11 + 0.08 * fn)) ** 2) * behind
            lip = np.exp(-((d + 0.01) / 0.025) ** 2)  # the leading edge
            inner = smooth(0.02, 0.12, d)               # solid at the lip, holes further back
            cf = np.clip(band * 1.45 - inner * band * (1 - lrm) * 1.35 - smooth(0.0, 0.06, d) * band * (1 - lr2) * 0.55
                         - inner * 0.25 * (1 - fn), 0, 1) * core
            foam = np.maximum(foam, cf)
            foam = np.maximum(foam, lip * core * 0.8 * (0.6 + 0.4 * fn))
            glow += (band * 1.2 + lip) * core
        if lace > 0:
            width = 0.06 + 0.42 * smooth(BREAK, TOP + 1.0, a)
            env = smooth(-0.01, 0.02, d) * np.exp(-(np.clip(d, 0, None) / width) ** 1.6)
            # lace left on the uncovered sand fades faster
            env = env * np.where(db_ > 0, 1.0, 0.55)
            thr = 1.0 - 0.80 * env * lace
            lf = np.clip((lrm + 0.18 * fn - thr) * 3.2, 0, 1) * (0.55 + 0.45 * lace)
            lf = lf * (1 - smooth(END - 2.4, END - 0.1, a))   # the last lace melts away before the wave is dropped
            foam = np.maximum(foam, lf)
            # aerated teal water between the foam cells
            wlev = np.maximum(wlev, env * lace * (0.12 + 0.3 * lrm * fn) * (db_ > -0.01))
            glow += env * lace * 0.15
        # wet sand behind the backwash
        if a > TOP - 1:
            wet = np.maximum(wet, (d > 0) * (1 - smooth(TOP, END - 0.2, a)))

    water = wsoft > 0.5
    foam = np.clip(foam, 0, 1)
    glow = np.clip(glow, 0, 1.6)
    rows_, cols_ = s.shape

    # ---------------- sand everywhere first (static colours + twinkling sparkles), water over it
    chars = st["sand_ch"].copy()
    fg = st["sand_col"].copy()
    sp_r, sp_c = st["spark_idx"]
    tws = 0.65 + 0.35 * np.sin(st["sand_k"][sp_r, sp_c] * ph + st["sand_ph"][sp_r, sp_c])
    fg[sp_r, sp_c] = st["sand_tone"][sp_r, sp_c] * (0.2 + 1.35 * st["sand_lvg"][sp_r, sp_c] * tws)[:, None]
    if wet.max() > 0.003:                           # damp sand behind the backwash: darker, a little teal
        w = wet[..., None]
        fg = fg * (1 - 0.36 * w) + np.array([8, 18, 18], np.float32) * w

    # ---------------- water cells (only where the water is)
    r_, c_ = np.nonzero(water)
    wl, fo, fi = wlev[r_, c_], foam[r_, c_], fine[r_, c_]
    h1w, h2w, h3w = h1[r_, c_], h2[r_, c_], h3[r_, c_]
    lev_w = np.clip(np.maximum(wl, fo * (0.80 + 0.2 * fi) + 0.04 * h2w), 0, 1)
    sheet = (s + st["w0"])[r_, c_] > -0.32
    lev_w = np.where(sheet & (fo < 0.1), np.maximum(lev_w, 0.10 + 0.14 * h3w), lev_w)
    tone = DEEP0 + (DEEP1 - DEEP0) * np.clip(wl / 0.55, 0, 1)[:, None]
    fk = smooth(0.15, 0.85, fo)[:, None]
    edge = np.clip(fo * 2.2, 0, 1)[:, None] * (1 - fk)
    col_w = tone * (1 - edge) + EDGE * edge
    col_w = (col_w * (1 - fk) + FOAM * fk) * (0.55 + 0.6 * lev_w[:, None])
    ci_w = np.clip((lev_w * (len(RAMP) - 1) + (h1w - 0.5) * 0.9).round().astype(int), 1, len(RAMP) - 1)
    # sand seen through the thin sheet
    vis = np.clip(1 - depth[r_, c_] / 0.28, 0, 1)
    sand_ch_w = st["sand_ch"][r_, c_]
    see = sheet & (fo < 0.15) & (wl < 0.3) & (sand_ch_w != " ") & (h1w < 0.15 + 0.85 * vis)
    seen = fg[r_, c_] * (0.35 + 0.45 * vis[:, None]) + np.array([25, 85, 85], np.float32) * (0.25 + 0.4 * (1 - vis[:, None]))
    chars[r_, c_] = np.where(see, sand_ch_w, RAMP[ci_w])
    fg[r_, c_] = np.where(see[:, None], seen, col_w)

    # ---------------- background: depth gradient, foam halo, warm sand, bloom around the bright foam.
    # Every term is (scalar field) x (colour), so the whole background is one small matrix product.
    k = wbg
    rx = max(1, cols // 60)
    bloom = blur(smooth(0.35, 1.0, foam).astype(np.float32), 2 * rx, rx)
    F = np.stack([st["sg2"] * (1 - 0.5 * wet) * (1 - k), k, st["shallow"] * k,
                  np.clip(glow * 0.45, 0, 1) ** 1.5 * k, np.clip(glow * 0.3, 0, 1) * (1 - k),
                  bloom * 0.55, bloom * bloom * 0.35]).reshape(7, -1).astype(np.float32)
    bg = (F.T @ BGM).reshape(rows_, cols_, 3)
    return chars, np.clip(fg, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "ASCII surf breaking on a golden beach")

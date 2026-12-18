#!/usr/bin/env python3
"""ASCII Christmas tree: a snowy pine grows and lights up with garlands, baubles and a star.

The pine rises tier by tier with fresh snow riding on its crown, then warm
garland strands wind across it, red/gold/silver baubles pop in and shine,
fairy lights twinkle and a golden star with a soft halo crowns it, all in
falling snow. Before the loop restarts the lights go out top to bottom and the
pine sinks back under its snow, so the loop has no cut.

Inspired by a @leo.code.art reel. Run: glyphscapes christmas
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 20.0
TAU = 2 * np.pi
NTIER = 6
HMAX = 1.32                      # growth-front value that covers the whole tree
T_G0, T_G1 = 0.35, 4.6           # tree grows
T_GARL = 5.0                     # garlands, bottom strand first
T_BAUB0, T_BAUB1 = 7.4, 10.0
T_TW0, T_TW1 = 8.8, 11.0         # fairy lights
T_STAR = 11.0
T_OFF0, T_OFF1 = 17.0, 18.2      # lights go out, top to bottom
T_R0, T_R1 = 17.6, 19.94         # the pine sinks back under the snow
SNOW_BAND = 0.075                # growth-front band drawn as fresh snow

DARK_CH = np.array(list("v~x+v-"))
MID_CH = np.array(list("xvVX&%Vx"))
BRIGHT_CH = np.array(list("WVX%&W#V"))
SNOW_CH = np.array(list("#@&8#@"))
GARL_CH = np.array(list("~-~=~-"))
FLAKE_CH = np.array(list(".'*+*"))


def smooth(a, b, x):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def boxblur(a, rx, ry, n=3):
    """Repeated box blur with clamped edges (cumulative sums); a = (rows, cols[, ch])."""
    for _ in range(n):
        for ax, r in ((1, rx), (0, ry)):
            if r <= 0:
                continue
            m = a.shape[ax]
            pad = [(0, 0)] * a.ndim
            pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax)
            a = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + m), axis=ax) - np.take(c, np.arange(m), axis=ax)) / (2 * r + 1)
    return a


def lerp3(x, ks, cs):
    cs = np.asarray(cs, np.float32)
    return np.stack([np.interp(x, ks, cs[:, j]) for j in range(3)], -1)


_cache = {}


def layout(cols, rows):
    key = (cols, rows)
    if key in _cache:
        return _cache[key]
    x, y = engine.grid(cols, rows)
    x = x.astype(np.float32); y = y.astype(np.float32)
    Hp = rows * engine.CELL_ASPECT / cols
    L = min(1.0, Hp * 0.98)
    bot = Hp - 0.01 * L - 0.12 * max(0.0, Hp - L)
    u = x - 0.5
    rowsz = engine.CELL_ASPECT / cols
    cc = np.arange(cols)[None, :].repeat(rows, 0).astype(np.float32)
    rr = np.arange(rows)[:, None].repeat(cols, 1).astype(np.float32)
    h1 = engine.hash2(cc, rr, 1.0); h2 = engine.hash2(cc, rr, 2.0)
    h3 = engine.hash2(cc, rr, 3.0); h4 = engine.hash2(cc, rr, 4.0)
    lay = dict(x=x, y=y, u=u, Hp=Hp, L=L, cc=cc, rr=rr, h1=h1, h2=h2, h3=h3, h4=h4)

    tip = bot - 0.80 * L
    base = bot - 0.135 * L
    s = (y - tip) / (base - tip)                           # 0 tip .. 1 base
    Wmax = 0.355 * L
    lay.update(tip=tip, base=base, s=s, Wmax=Wmax)

    # ---------------- the pine: stacked tiers, each a rounded skirt of boughs that hangs over the next
    tier = np.full((rows, cols), -1, np.int16)
    tq = np.zeros((rows, cols), np.float32)
    tf = np.zeros((rows, cols), np.float32)
    for k in range(NTIER):
        a0 = k / NTIER - (0.0 if k == 0 else 0.02)
        e = (k + 1) / NTIER
        We = Wmax * (0.30 + 0.70 * e ** 0.85)
        q = (s - a0) / (e - a0)
        if k == 0:
            hw = We * np.clip(q, 0, 1.3) ** 0.85
        else:
            hw = We * (0.50 + 0.50 * np.clip(q, 0, 1.3) ** 0.65)     # convex: a rounded, full tier
        f = np.clip(np.abs(u) / We, 0, 1.2)
        # bottom of the skirt: tips droop, rounded bough ends hang in scallops
        nb = 2 + k
        bump = np.abs(np.sin(f * np.pi * nb * 0.5 + 0.6 * k)) ** 0.6
        qbot = 1.0 + 0.30 * f ** 3 * (1.0 if k < NTIER - 1 else 0.5) - 0.10 * (1 - bump) * (f > 0.15)
        # the very tips round off
        hw = np.minimum(hw, We * np.sqrt(np.clip(1 - ((q - 1.0) / (0.30 * f ** 3 + 0.12)) ** 2, 0, 1)) * (q > 1) + hw * (q <= 1))
        m = (q >= 0) & (q <= qbot) & (np.abs(u) <= hw) & (tier < 0)
        tier[m] = k
        tq[m] = np.clip(q[m] / 1.05, 0, 1)
        tf[m] = np.clip(np.abs(u[m]) / (hw[m] + 1e-6), 0, 1)
    tree = tier >= 0
    # shading: deep shadow under each overhanging skirt, bright bough ends, cone lit from the left
    side = np.clip(-u / Wmax, -1, 1)
    b = 0.12 + 0.78 * tq ** 1.5 + 0.14 * side + 0.10 * (1 - tf) * tq + 0.20 * (h2 - 0.5)
    b = np.clip(b, 0, 1)
    rim = tree & ~np.roll(tree, -1, 0)                       # bottom edge of a skirt
    b = np.where(rim, np.minimum(1, b + 0.12), b)
    gch = np.where(b < 0.38, DARK_CH[(h3 * 6).astype(int) % 6],
                   np.where(b < 0.7, MID_CH[(h3 * 8).astype(int) % 8], BRIGHT_CH[(h3 * 8).astype(int) % 8]))
    green = lerp3(b, [0, 0.35, 0.7, 1.0], [[14, 66, 36], [34, 142, 70], [70, 200, 96], [160, 240, 150]])
    gbg = lerp3(b, [0, 0.5, 1.0], [[3, 16, 9], [8, 36, 18], [16, 56, 28]])

    # snow blanket: lies on the upper surface of every tier (its sloping top edge), thickest out on
    # the bough tips and on the crown; one row deep, two in places
    above = np.roll(tree, 1, 0); above[0] = False
    ul = np.roll(above, 1, 1); ur = np.roll(above, -1, 1)
    edge = tree & (~above | (~ul & (u < 0)) | (~ur & (u > 0)))
    load = np.clip(0.15 + 1.0 * tq ** 2.5 * tf ** 0.5, 0, 1)
    load = np.where(tier == 0, np.maximum(load, 1 - np.clip(s * 5, 0, 1)), load)
    snow = edge & (load > 0.52 + 0.22 * h4)
    snow |= tree & np.roll(snow, 1, 0) & (load > 0.7) & (h1 < 0.6)
    sn_b = np.clip(0.45 + 0.5 * load + 0.15 * side, 0, 1)

    # growth key: a dome, so the growth front is rounded like a mound of snow
    gk = (1 - np.clip(s, 0, 1)) + 0.32 * (u / Wmax) ** 2 + 0.03 * (h4 - 0.5)
    lay.update(tree=tree, b=b, gch=gch, green=green, gbg=gbg, snow=snow, sn_b=sn_b, gk=gk, side=side)

    # ---------------- trunk
    tw = 0.042 * L
    gtop = bot - 0.045 * L - 0.02 * L * np.exp(-(u / (0.45 * L)) ** 2) + 0.003 * L * np.sin(x * 23 + 1.0)
    trunk = (np.abs(u) < tw) & (y >= base - 0.04 * L) & (y < gtop + 0.6 * rowsz) & ~tree
    tch = np.where((cc.astype(int) % 3 == 0), "|", "H")
    tl = 0.6 + 0.4 * np.clip(-u / tw, -1, 1) * 0.5 + 0.15 * (h2 - 0.5)
    lay.update(trunk=trunk, tch=tch, tcol=np.array([196, 112, 48], np.float32) * tl[..., None])

    # ---------------- sky, far snow field and the ground
    yh = bot - 0.40 * L                                      # horizon
    sky = lerp3(np.clip(y / max(yh, 1e-3), 0, 1), [0, 1], [[2, 4, 12], [9, 15, 30]])
    fieldv = np.clip((y - yh) / max(bot - yh, 1e-3), 0, 1)
    sky = np.where((y > yh)[..., None], lerp3(fieldv, [0, 1], [[10, 16, 30], [20, 27, 44]]), sky)
    far = (y > yh) & (rr.astype(int) % 2 == 0) & (h4 < 0.55 + 0.35 * fieldv)
    farch = np.where(h1 > 0.45, "-", np.where(h1 > 0.2, ".", "_"))
    farcol = np.array([70, 92, 118], np.float32) * (0.35 + 0.6 * fieldv)[..., None] * (0.7 + 0.3 * h2)[..., None]
    ground = (y >= gtop) & ~trunk
    gs = np.clip((y - gtop) / (0.05 * L), 0, 1)
    gch_ = np.where(y < gtop + 1.2 * rowsz, np.where(h1 > 0.5, "~", "_"), np.array(list(".:'.~ "))[(h2 * 6).astype(int)])
    gcol = np.array([200, 212, 232], np.float32) * (0.75 - 0.3 * gs + 0.15 * h3)[..., None]
    gbg2 = lerp3(gs, [0, 1], [[30, 36, 52], [18, 23, 36]])
    sky = np.where(ground[..., None], gbg2, sky)
    pool = np.exp(-(u / (0.28 * L)) ** 2) * np.exp(-np.clip(y - gtop, 0, None) / (0.04 * L))
    lay["gpool"] = (pool * ground).astype(np.float32)
    lay.update(sky=sky, far=far & ~ground, farch=farch, farcol=farcol, ground=ground, gch_=gch_, gcol=gcol)

    # ---------------- garlands: helical strands seen from the front
    rng = np.random.default_rng(7)
    garl = np.full((rows, cols), -1, np.int16)
    gpos = np.zeros((rows, cols), np.float32)
    nstr = 4 if (base - tip) / rowsz > 26 else 3
    for k in range(nstr):
        s0 = 0.30 + 0.57 * k / (nstr - 1)
        ph = np.linspace(-1, 1, cols * 3)
        sk = s0 - 0.07 * ph + 0.045 * (1 - ph ** 2)          # rises to the right, sags in the middle
        Wk = Wmax * (0.18 + 0.82 * np.clip(sk, 0, 1))
        uu = Wk * 0.97 * np.sin(ph * np.pi / 2)
        yy = tip + sk * (base - tip)
        cs = np.round((uu + 0.5) * (cols - 1)).astype(int)
        rs = np.round(yy / rowsz).astype(int)
        ok = (rs >= 0) & (rs < rows) & (cs >= 0) & (cs < cols)
        cs, rs, p = cs[ok], rs[ok], ((ph + 1) / 2)[ok]
        ok = tree[rs, cs]
        garl[rs[ok], cs[ok]] = k
        gpos[rs[ok], cs[ok]] = p[ok]
    gk_ = np.where(garl >= 0, garl, 0)
    gappear = T_GARL + 0.62 * (nstr - 1 - gk_) + 1.1 * gpos
    bulb = (garl >= 0) & ((cc.astype(int) + gk_) % 3 == 0)
    lay.update(garl=garl, gpos=gpos, gappear=gappear, bulb=bulb)

    # ---------------- baubles: glossy spheres hung in front of the boughs (they may cover a garland)
    BCOL = np.array([[236, 38, 46], [246, 186, 64], [196, 214, 246], [226, 48, 112], [70, 150, 236]], np.float32)
    ncell = int(tree.sum())
    nbaub = int(np.clip(ncell / 85, 7, 17))
    cw_ = 1.0 / cols
    bx, by, br, bc, bt = [], [], [], [], []
    tries = 0
    while len(bx) < nbaub and tries < 8000:
        tries += 1
        sv = rng.uniform(0.14, 0.96)
        uv = rng.uniform(-1, 1) * Wmax * (0.18 + 0.82 * sv) * 0.80
        yv = tip + sv * (base - tip)
        yv = (np.floor(yv / rowsz) + 0.5) * rowsz           # between two rows: a round ball at least 2 rows tall
        r = L * rng.uniform(0.020, 0.027)
        rx = max(r, 1.3 * cw_); ry = max(r, 0.95 * rowsz)
        # keep apart in cells as well as in picture units, so small grids still get plenty
        gap = max(0.075 * L, 2.6 * rx)
        if any(((uv - a2) / gap) ** 2 + ((yv - b2) / max(gap, 2.2 * ry)) ** 2 < 1 for a2, b2 in zip(bx, by)):
            continue
        cr = int(np.clip(round(yv / rowsz), 0, rows - 1)); ccn = int(np.clip(round((uv + 0.5) * (cols - 1)), 0, cols - 1))
        if not tree[max(cr - 1, 0):cr + 2, max(ccn - 1, 0):ccn + 2].all():
            continue
        bx.append(uv); by.append(yv); br.append((rx, ry))
        bc.append(rng.choice(5, p=[0.58, 0.16, 0.14, 0.06, 0.06]))
        bt.append(T_BAUB0 + (T_BAUB1 - T_BAUB0) * (0.8 * (1 - sv) + 0.2 * rng.uniform()))
    bid = np.full((rows, cols), -1, np.int16)
    bd = np.full((rows, cols), 9.0, np.float32)
    blam = np.zeros((rows, cols), np.float32)              # sphere shading, light from the upper left
    bspec = np.zeros((rows, cols), np.float32)             # specular highlight
    for i, (a2, b2, (rx, ry)) in enumerate(zip(bx, by, br)):
        du = (u - a2) / rx; dv = (y - b2) / ry
        d = np.sqrt(du ** 2 + dv ** 2)
        m = (d < 1.0) & (d < bd)
        if not m.any():
            cr = int(np.clip(round(b2 / rowsz), 0, rows - 1)); ccn = int(np.clip(round((a2 + 0.5) * (cols - 1)), 0, cols - 1))
            m = np.zeros_like(m); m[cr, ccn] = True
        bid[m] = i; bd[m] = d[m]
        nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
        lam = np.clip((-0.55 * du - 0.55 * dv + 0.63 * nz), 0, 1)
        blam[m] = lam[m]
        # the highlight: the cell nearest the upper-left glint point, always at least one cell
        sp = np.exp(-(((du + 0.42) / 0.55) ** 2 + ((dv + 0.42) / 0.55) ** 2))
        idx = np.argmax(np.where(m, sp, -1))
        sp = np.where(m, sp, 0)
        sp.flat[idx] = 1.0
        bspec[m] = np.maximum(bspec[m], sp[m])
    lay.update(bid=bid, bd=bd, blam=blam, bspec=bspec,
               bcol=BCOL[np.array(bc, int)] if bc else np.zeros((0, 3), np.float32),
               bt=np.array(bt, np.float32), bph=rng.uniform(0, 1, len(bx)).astype(np.float32),
               bsv=np.array([(b2 - tip) / (base - tip) for b2 in by], np.float32))

    # ---------------- light colours: near-white centres, each bulb with its own coloured halo
    HUE = np.array([[255, 186, 90], [255, 70, 60], [90, 150, 255], [255, 214, 120],
                    [80, 220, 120], [255, 110, 200], [255, 200, 150]], np.float32)
    hue = HUE[np.minimum((h1 * 1000).astype(int) % 7, 6)]
    lay["hue"] = hue
    lay["core"] = 0.78 * np.array([255, 250, 238], np.float32) + 0.22 * hue

    # ---------------- fairy lights scattered over the boughs, spaced out in cells (enough on small grids)
    free = tree & ~snow & (garl < 0) & (bid < 0) & (s > 0.08)
    fr_, fc_ = np.nonzero(free)
    order = np.argsort(h4[fr_, fc_])
    nfl = int(np.clip(ncell / 26, 8, 90))
    fl = np.zeros((rows, cols), bool)
    taken = np.zeros((rows, cols), bool)
    for j in order:
        r0, c0 = fr_[j], fc_[j]
        if taken[r0, c0]:
            continue
        fl[r0, c0] = True
        taken[max(r0 - 1, 0):r0 + 2, max(c0 - 3, 0):c0 + 4] = True
        if fl.sum() >= nfl:
            break
    lay.update(fl=fl, flt=T_TW0 + (T_TW1 - T_TW0) * (1 - np.clip(s, 0, 1)) * 0.7 + 0.3 * h2,
               flk=(1 + (h3 * 3).astype(int)).astype(np.float32))

    # ---------------- star: a regular five-pointed star, anti-aliased by supersampling each cell
    sR = 0.085 * L
    ri = 0.42 * sR
    sy = tip - 0.045 * L
    P = np.array([sR, 0.0]); Q = np.array([ri * np.cos(np.pi / 5), ri * np.sin(np.pi / 5)])
    E = Q - P

    def inside(du, dv):
        th = np.arctan2(du, -dv)
        a = np.abs(((th + np.pi / 5) % (TAU / 5)) - np.pi / 5)
        d0, d1 = np.cos(a), np.sin(a)
        rho = (P[0] * E[1] - P[1] * E[0]) / (d0 * E[1] - d1 * E[0])
        return np.hypot(du, dv) <= rho

    cov = np.zeros((rows, cols), np.float32)
    ss = 4
    for i in range(ss):
        for j in range(ss):
            cov += inside(u + (i + 0.5 - ss / 2) / ss / cols, y - sy + (j + 0.5 - ss / 2) / ss * rowsz)
    cov /= ss * ss
    rad = np.hypot(u, y - sy) / sR
    star = cov > 0.12
    if not star.any():
        star = rad == rad.min()
        cov = np.where(star, 1.0, cov)
    lay.update(star=star, scov=cov, srad=rad, sR=sR, sy=sy, sth=np.arctan2(u, -(y - sy)))

    # ---------------- snowflakes (behind and in front of the tree)
    n = max(60, cols * rows // 30)
    lay["fx"] = rng.uniform(0, 1, n).astype(np.float32)
    lay["fy"] = rng.uniform(0, 1, n).astype(np.float32)
    lay["fd"] = rng.uniform(0, 1, n).astype(np.float32)
    lay["fn"] = np.where(lay["fd"] > 0.6, rng.integers(2, 4, n), rng.integers(1, 3, n))
    lay["fw"] = rng.integers(1, 4, n)
    _cache[key] = lay
    return lay


def scene(cols, rows, t):
    t = t % LOOP
    lay = layout(cols, rows)
    L, Hp = lay["L"], lay["Hp"]
    h1, h2, h3 = lay["h1"], lay["h2"], lay["h3"]
    s = lay["s"]
    chars = np.full((rows, cols), " ", dtype="<U1")
    rgb = np.zeros((rows, cols, 3), np.float32)
    bg = lay["sky"].copy()
    ph = TAU * t / LOOP

    # far snow field + ground
    far = lay["far"]
    chars[far] = lay["farch"][far]
    rgb[far] = lay["farcol"][far]
    g = lay["ground"]
    chars[g] = lay["gch_"][g]
    rgb[g] = lay["gcol"][g]

    # falling snow, far layer (behind the tree)
    Hw = Hp + 0.1
    fy = (lay["fy"] * Hw + lay["fn"] * Hw * t / LOOP) % Hw - 0.05
    fx = (lay["fx"] + 0.010 * np.sin(TAU * lay["fw"] * t / LOOP + lay["fd"] * 9)) % 1.0
    fc = np.clip((fx * cols).astype(int), 0, cols - 1)
    fr = (fy * cols / engine.CELL_ASPECT).astype(int)
    vis = (fr >= 0) & (fr < rows)
    back = vis & (lay["fd"] < 0.8)
    fd = lay["fd"]
    chars[fr[back], fc[back]] = FLAKE_CH[(fd[back] * 4).astype(int)]
    rgb[fr[back], fc[back]] = (np.array([190, 205, 230]) * (0.35 + 0.6 * fd[back])[:, None])

    # trunk (always there: the loop starts and ends with it)
    tr = lay["trunk"]
    chars[tr] = lay["tch"][tr]
    rgb[tr] = lay["tcol"][tr]
    bg[tr] = lay["tcol"][tr] * 0.10

    # ---------------- growth front: rises, holds, sinks back
    if t < T_R0:
        hfront = HMAX * (1 - (1 - smooth(T_G0, T_G1, t) ** 1.0) ** 1.6) if t < T_G1 else HMAX
    else:
        lin = np.clip((t - T_R0) / (T_R1 - T_R0), 0, 1)
        hfront = HMAX * (1 - (0.55 * lin + 0.45 * smooth(T_R0, T_R1, t)))   # near-even sink speed
    gk = lay["gk"]
    tree = lay["tree"] & (gk < hfront)
    fresh = tree & (gk > hfront - SNOW_BAND) & (hfront < HMAX - 0.01)

    # foliage
    chars[tree] = lay["gch"][tree]
    rgb[tree] = lay["green"][tree]
    bg[tree] = lay["gbg"][tree]
    # snow blanket on the ledges + fresh snow on the growth front
    sn = (lay["snow"] & tree) | fresh
    sb = np.where(fresh, 1.0, lay["sn_b"])
    chars[sn] = SNOW_CH[(h3[sn] * 6).astype(int) % 6]
    sbn = sb[sn][:, None]
    rgb[sn] = np.array([168, 188, 220], np.float32) + np.array([82, 64, 35], np.float32) * sbn
    bg[sn] = np.array([6, 16, 18], np.float32) + np.array([10, 8, 22], np.float32) * sbn

    foliage = tree & ~sn
    light = np.zeros((rows, cols), np.float32)
    lcol = np.zeros((rows, cols, 3), np.float32)
    # lights go out from the top down before the tree sinks
    off = smooth(T_OFF0, T_OFF1, t + 0.9 * (1 - np.clip(s, 0, 1)) - 0.45)

    # ---------------- garlands: drawn in along each strand, then a slow chase of light
    gm = foliage & (lay["garl"] >= 0) & (t >= lay["gappear"])
    if gm.any():
        gr, gc = np.nonzero(gm)
        ga = t - lay["gappear"][gr, gc]
        fresh_g = smooth(0.45, 0.0, ga)
        on = (1 - off[gr, gc]) * smooth(0.0, 0.25, ga)
        isb = lay["bulb"][gr, gc]
        wr_, wc_, won, wfr = gr[~isb], gc[~isb], on[~isb], fresh_g[~isb]
        chars[wr_, wc_] = GARL_CH[wc_ % len(GARL_CH)]
        wcol = np.array([226, 160, 62], np.float32)
        rgb[wr_, wc_] = wcol * (0.55 + 0.45 * won)[:, None] + 120 * wfr[:, None]
        br_, bc_ = gr[isb], gc[isb]
        chase = 0.5 + 0.5 * np.sin(ph * 12 - lay["gpos"][br_, bc_] * TAU * 3 + lay["garl"][br_, bc_] * 1.7)
        pw = np.maximum(on[isb] * (0.45 + 0.55 * chase), fresh_g[isb])
        chars[br_, bc_] = np.where(pw > 0.72, "@", np.where(pw > 0.4, "o", "."))
        hb, cb = lay["hue"][br_, bc_], lay["core"][br_, bc_]
        rgb[br_, bc_] = cb * (0.30 + 0.75 * pw)[:, None] + hb * (0.25 * (1 - pw))[:, None]
        light[br_, bc_] += 1.3 * pw
        lcol[br_, bc_] += hb * (1.3 * pw)[:, None]
        light[wr_, wc_] += 0.12 * won
        lcol[wr_, wc_] += wcol * (0.12 * won)[:, None]
        foliage &= ~gm

    # ---------------- baubles: pop in, then a slow glint travels over each sphere
    bid = lay["bid"]
    bm = tree & (bid >= 0)
    if bm.any() and len(lay["bt"]):
        i = bid[bm]
        ba = t - lay["bt"][i]
        d = lay["bd"][bm]
        bout = 1 - smooth(T_OFF0, T_OFF1, t + 0.9 * (1 - lay["bsv"][i]) - 0.45)
        pop = np.clip(ba / 0.3, 0, 1) * (1 + 0.3 * np.sin(np.clip(ba, 0, 0.5) * 2 * np.pi) * (ba < 0.5))
        on = (ba >= 0) & (d <= pop * bout + 1e-3) & (bout > 0.02)
        col = lay["bcol"][i]
        lam = lay["blam"][bm]
        spec = lay["bspec"][bm]
        sheen = 0.82 + 0.18 * np.sin(ph * 4 + lay["bph"][i] * TAU)
        vis_ = np.clip(bout, 0, 1)
        body = col * (0.66 + 0.5 * lam)[:, None]
        hot = np.clip(spec * sheen * 1.25, 0, 1)
        c = (body * (1 - hot[:, None]) + np.array([255, 252, 246]) * hot[:, None]) * (0.4 + 0.6 * vis_)[:, None]
        ch = np.where(spec >= 0.999, np.where(sheen > 0.96, "*", "@"),
                      np.where(d > 0.78, "o", np.where(lam > 0.5, "@", "0")))
        rr_, cc_ = np.nonzero(bm)
        sel = (rr_[on], cc_[on])
        chars[sel] = ch[on]
        rgb[sel] = c[on]
        bg[sel] = (bg[sel] * 0.6 + (col * (0.05 + 0.07 * lam)[:, None] + 26 * hot[:, None])[on])
        foliage[sel] = False
        sn[sel] = False
        glow = (0.05 + 0.75 * hot)[on] * vis_[on]
        light[sel] += glow
        lcol[sel] += (col[on] * 0.7 + 70) * glow[:, None]

    # ---------------- fairy lights: near-white points, each with its own coloured halo, soft twinkle
    fl = foliage & lay["fl"] & (t >= lay["flt"])
    if fl.any():
        fa = smooth(0.0, 0.4, t - lay["flt"]) * (1 - off)
        tw = (0.6 + 0.4 * np.sin(ph * lay["flk"] * 5 + h2 * TAU * 3)) * fa
        chars[fl] = np.where(tw[fl] > 0.62, "*", np.where(tw[fl] > 0.3, "+", "."))
        hue, core = lay["hue"], lay["core"]
        rgb[fl] = (core * (0.30 + 0.75 * tw[..., None]) + hue * 0.2 * (1 - tw[..., None]))[fl]
        light[fl] += 1.0 * tw[fl]
        lcol[fl] += hue[fl] * 1.0 * tw[fl, None]
        foliage &= ~fl

    # ---------------- star with a halo
    sa = t - T_STAR
    sout = 1 - smooth(T_OFF0 - 0.3, T_OFF0 + 0.5, t)
    if sa > 0 and sout > 0.01:
        grow = np.clip(sa / 0.6, 0, 1) * (1 + 0.18 * np.sin(np.clip(sa, 0, 0.9) * 2 * np.pi / 0.9) * (sa < 0.9))
        grow *= sout
        srad = lay["srad"]
        st = lay["star"] & (srad <= 1.05 * grow + 1e-3)
        glow = 0.85 + 0.15 * np.sin(ph * 6)
        cov = lay["scov"]
        core = srad < 0.3
        chars[st] = np.where(core[st], "@", np.where(cov[st] > 0.7, "#", np.where(cov[st] > 0.35, "*", ".")))
        lv = (0.55 + 0.45 * np.clip(cov / 0.7, 0, 1)) * (0.88 + 0.15 * glow)
        scol = np.array([255, 212, 70], np.float32) * lv[..., None] + np.where(core, 60, 0)[..., None]
        rgb[st] = scol[st]
        bg[st] = (np.array([96, 64, 12], np.float32) * (cov * glow * grow)[..., None])[st]
        # a soft round halo and four slow, faint rays (background light only)
        ray = np.abs(np.cos(lay["sth"] * 2.5 + ph)) ** 40 * np.exp(-srad / 2.5)
        halo = (np.exp(-(srad / 1.6) ** 2) * 0.55 + 0.18 * ray) * grow * glow
        bg += np.array([70, 50, 14], np.float32) * halo[..., None]
        sp = (chars == " ") & (halo > 0.18) & (h3 > 0.93)
        chars[sp] = "."
        rgb[sp] = (np.array([255, 220, 140]) * np.clip(halo, 0, 1)[..., None])[sp]

    # ---------------- bloom: the lights glow onto the boughs and into the night
    if light.any():
        rx = max(1, cols // 50)
        ry = max(1, rx // 2)
        w2 = 6.0 * (2 * rx + 1) * (2 * ry + 1) / 21.0                 # same total light at every size
        w1 = 3.0 * min(1.0, cols / 120.0)
        # only inside the lit area's bounding box plus the blur's reach (the rest stays dark)
        lr_, lc_ = np.nonzero(light)
        pr, pc = 2 * ry + 3, 2 * rx + 3
        win = (slice(max(lr_.min() - pr, 0), lr_.max() + pr + 1), slice(max(lc_.min() - pc, 0), lc_.max() + pc + 1))
        lw, cw_ = light[win], lcol[win]
        g1 = boxblur(lw, 1, 1, 2)                            # tight core glow
        g2 = boxblur(lw, rx, ry, 2)                          # wide soft glow
        gl = g1 * w1 + g2 * w2 * min(1.0, cols / 120.0)
        gcol = (boxblur(cw_, 1, 1, 2) * w1 + boxblur(cw_, rx, ry, 2) * w2 * min(1.0, cols / 120.0)) / (gl[..., None] + 1e-6)
        k = 1 - np.exp(-gl)
        warm = gcol * 0.78 + np.array([255, 170, 70], np.float32) * 0.22
        bg[win] += warm * (k * 0.30)[..., None]
        tint = (foliage | sn)[win]
        rw = rgb[win]
        rw[tint] = (rw * (1 - 0.22 * k[..., None]) + warm * 0.34 * k[..., None])[tint]

    # warm light from the tree pooled on the snow around its foot
    lv = smooth(T_GARL, T_GARL + 3.0, t) * (1 - smooth(T_OFF0, T_OFF1 + 0.3, t)) * (0.9 + 0.1 * np.sin(ph * 6))
    if lv > 0.01:
        gp = lay["gpool"] * lv
        bg += np.array([46, 30, 10], np.float32) * gp[..., None]
        gg = lay["ground"]
        rgb[gg] = (rgb + np.array([70, 36, -10], np.float32) * gp[..., None])[gg]

    # falling snow, near layer (in front)
    front = vis & (fd >= 0.8)
    chars[fr[front], fc[front]] = np.where(fd[front] > 0.9, "*", "+")
    rgb[fr[front], fc[front]] = np.array([235, 242, 255]) * (0.75 + 0.25 * fd[front])[:, None]

    return chars, np.clip(rgb, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "ASCII Christmas tree growing in the snow (loops every 20 s)")

#!/usr/bin/env python3
"""ASCII cherry blossom: a sakura blooms under the stars, then a gust carries it away.

A sapling stump forks and bursts into cumulus clusters of blossom (each cluster
shaded like a lit sphere, dark crevices between), petals drift down, stars
twinkle; near the end of the loop a breeze peels the blossom off as a petal
storm while the bare tree fades and a new sapling is left, so the loop restarts
without a cut.

Inspired by a @leo.code.art reel. Run: glyphscapes sakura
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 20.0
TAU = 2 * np.pi
GROUND = 0.95                      # stage V of the ground line
FORK = (0.02, 0.60)                # where the trunk splits (full-size tree)
T_GROW = 7.0                       # growth 0 -> 1 over [0, T_GROW]
T_STORM0, T_STORM1 = 15.9, 18.75   # canopy cells peel off between these
FLY_T = 1.15                       # a peeled petal flies this long (ends before LOOP)
T_FADE0, T_FADE1 = 17.4, 19.5      # bare old tree fades, sapling remains
PETAL = np.array(list("vvo,'`.x"))
BGK = np.array([0.0, 0.35, 0.7, 1.0])
BGP = np.array([[26, 10, 16], [66, 30, 44], [110, 66, 84], [168, 128, 144]], float)


def bgpink(b):
    """Cell background under the blossom glyphs: deep rose in the crevices, pale pink in the highlights."""
    return np.stack([np.interp(b, BGK, BGP[:, j]) for j in range(3)], -1)


SPIN = np.array(list("v`'.,"))

# ---------------------------------------------------------------- the tree (full size, stage units)
_rs = np.random.RandomState(11)


def _blobs():
    """Cluster spheres filling a wide dome (U across, V down)."""
    cx, cy, A, B = 0.0, 0.39, 0.45, 0.275
    pts = []
    tries = 0
    while len(pts) < 150 and tries < 30000:
        tries += 1
        a = _rs.uniform(0, TAU)
        r = np.sqrt(_rs.uniform(0, 1))
        ex, ey = np.cos(a) * r, np.sin(a) * r
        if ey > 0:
            ey *= 0.82                                   # flatter underside
        rho = np.hypot(ex, ey)
        rad = _rs.uniform(0.045, 0.09) * (1.2 - 0.4 * rho)
        U, V = cx + ex * A, cy + ey * B
        if any((U - p[0]) ** 2 + (V - p[1]) ** 2 < (0.68 * (rad + p[2])) ** 2 for p in pts):
            continue
        z = 0.22 * np.sqrt(max(0.0, 1 - rho * rho)) + _rs.uniform(0, 0.04)
        pts.append((U, V, rad, z, rho))
    for j in range(12):                                   # clusters hanging below the dome
        U = (j / 11 - 0.5) * 0.74 + _rs.uniform(-0.03, 0.03)
        V = cy + B * (0.78 + 0.22 * (1 - abs(U) / 0.4)) * _rs.uniform(0.9, 1.08)
        pts.append((U, V, _rs.uniform(0.045, 0.065), _rs.uniform(0.05, 0.12), 0.95))
    return np.array(pts)


BL = _blobs()
BU, BV, BR, BZ, BRHO = BL.T
BP1 = _rs.uniform(0, TAU, len(BU))
BP2 = _rs.uniform(0, TAU, len(BU))
BTH = np.clip(0.12 + 0.62 * BRHO + _rs.uniform(-0.08, 0.08, len(BU)), 0.05, 0.85)   # growth threshold
# branches (full size): start, end, thickness at start
BRANCH = [((0.02, 0.60), (-0.26, 0.42), 0.020), ((0.02, 0.60), (0.24, 0.40), 0.020),
          ((-0.26, 0.42), (-0.40, 0.36), 0.010), ((0.24, 0.40), (0.39, 0.33), 0.010),
          ((0.01, 0.58), (0.03, 0.22), 0.016), ((-0.12, 0.50), (-0.16, 0.24), 0.010),
          ((0.13, 0.49), (0.17, 0.22), 0.010), ((-0.20, 0.46), (-0.35, 0.53), 0.008),
          ((0.19, 0.45), (0.33, 0.52), 0.008)]

# twigs that reach up into the crown (seen through the gaps between clusters)
BRANCH += [((-0.26, 0.42), (-0.30, 0.20), 0.007), ((0.24, 0.40), (0.30, 0.19), 0.007),
           ((-0.12, 0.50), (-0.05, 0.30), 0.006), ((0.13, 0.49), (0.08, 0.31), 0.006),
           ((-0.35, 0.53), (-0.42, 0.45), 0.005), ((0.33, 0.52), (0.41, 0.44), 0.005),
           ((0.03, 0.22), (-0.06, 0.14), 0.005), ((0.03, 0.22), (0.12, 0.15), 0.005),
           ((-0.16, 0.24), (-0.22, 0.15), 0.005), ((0.17, 0.22), (0.24, 0.16), 0.005)]


def _holes():
    """Dark gaps in the crown (full-size units): some scattered, many over the branches so the
    limbs show through, more towards the rim and the underside, none tiny."""
    hs = []
    tries = 0
    while len(hs) < 26 and tries < 20000:
        tries += 1
        if len(hs) < 13:
            k = _rs.randint(len(BRANCH))
            (ax, ay), (bx, by), _ = BRANCH[k]
            p = _rs.uniform(0.35, 1.0)
            U, V = ax + p * (bx - ax) + _rs.uniform(-0.01, 0.01), ay + p * (by - ay) + _rs.uniform(-0.01, 0.01)
        else:
            a = _rs.uniform(0, TAU)
            r = np.sqrt(_rs.uniform(0.15, 1))
            U, V = np.cos(a) * r * 0.43, 0.39 + np.sin(a) * r * 0.25
        rho = np.hypot(U / 0.45, (V - 0.39) / 0.275)
        if rho > 0.93 or V < 0.13:
            continue
        rx = _rs.uniform(0.020, 0.036) * (0.8 + 0.4 * rho)
        ry = rx * _rs.uniform(0.6, 1.0)
        if any(((U - h[0]) / (rx + h[2])) ** 2 + ((V - h[1]) / (ry + h[3])) ** 2 < 1.3 for h in hs):
            continue
        hs.append((U, V, rx, ry))
    return np.array(hs)


HOLES = _holes()

# ambient petals: lifetimes divide the loop so every petal wraps seamlessly
_NP = 1300
P_N = _rs.choice([3, 4, 5], _NP)
P_LIFE = LOOP / P_N
P_PH = _rs.uniform(0, 1, _NP)
P_U = _rs.uniform(-1, 1, _NP) * 0.44
P_V = _rs.uniform(0.40, 0.62, _NP)
P_FALL = _rs.uniform(0.055, 0.10, _NP)
P_DRIFT = _rs.uniform(0.0, 0.045, _NP)
P_WOB = _rs.uniform(0.006, 0.02, _NP)
P_WK = _rs.randint(1, 4, _NP)
P_GATE = _rs.uniform(0, 1, _NP)
P_SH = _rs.uniform(0.5, 1.0, _NP)
P_SPIN = _rs.uniform(0.6, 1.6, _NP)
P_FRONT = _rs.uniform(0, 1, _NP) < 0.25
P_KEEP = _rs.uniform(0, 1, _NP)               # thinned out on small terminals


def smooth(e0, e1, x):
    k = np.clip((x - e0) / (e1 - e0), 0, 1)
    return k * k * (3 - 2 * k)


def boxblur(a, rx, ry):
    """Box blur with edge clamping (cumulative sums), a = (rows, cols[, ch])."""
    for ax, r in ((1, rx), (0, ry)):
        if r <= 0:
            continue
        n = a.shape[ax]
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax)
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax)
        lo = np.take(c, np.arange(0, n), axis=ax)
        a = (hi - lo) / (2 * r + 1)
    return a


def growth(t):
    """0 (sapling) .. 1 (full tree) over the first T_GROW seconds."""
    g = np.clip(t / T_GROW, 0, 1)
    return 1 - (1 - g) ** 2.2


def scale_of(g):
    return 0.33 + 0.67 * g ** 0.85


# ---------------------------------------------------------------- per-size layout
_cache = {}


def layout(cols, rows):
    key = (cols, rows)
    if key in _cache:
        return _cache[key]
    x, y = engine.grid(cols, rows)
    x = x.astype(np.float64); y = y.astype(np.float64)
    H = rows * engine.CELL_ASPECT / cols
    yg = (rows - 2.5) * engine.CELL_ASPECT / cols      # the ground line sits 2 rows above the bottom
    S = max(1e-3, min(1.0, yg / 0.93))
    y0 = yg - GROUND * S                             # stage top
    U = (x - 0.5) / S
    V = (y - y0) / S
    cy = engine.CELL_ASPECT / cols
    ci = np.arange(cols)[None, :].repeat(rows, 0) * 1.0
    ri = np.arange(rows)[:, None].repeat(cols, 1) * 1.0
    lay = dict(U=U, V=V, S=S, y0=y0, cy=cy, ci=ci, ri=ri, H=H,
               pkeep=P_KEEP < min(1.0, (cols * rows / 8960.0) ** 0.85 + 0.15))
    lay["h1"] = engine.hash2(ri, ci, 1.3)
    lay["h2"] = engine.hash2(ri, ci, 4.7)
    lay["h3"] = engine.hash2(ri, ci, 9.1)

    # stars: dim dots, brighter twinklers, rare cross sparkles
    hs = engine.hash2(ri, ci, 3.1)
    hp = engine.hash2(ri, ci, 8.7)
    lay["st_dim"] = hs > 0.80
    lay["st_mid"] = hs > 0.955
    lay["st_big"] = (hs > 0.993) & (ri > 0) & (ri < rows - 1) & (ci > 0) & (ci < cols - 1)
    lay["st_k"] = np.floor(hp * 3) + 1
    lay["st_ph"] = hp * TAU * 7
    lay["st_ch"] = np.where(hp > 0.55, ".", np.where(hp > 0.25, "'", "`"))
    lay["st_tint"] = np.stack([1.0 - 0.08 * (hs - 0.8) * 5 * (hp > 0.7),
                               0.97 * np.ones_like(hs), 1.0 + 0.0 * hs], -1)
    sr, sc_ = np.nonzero(lay["st_dim"])
    lay["st_list"] = (sr, sc_, lay["st_k"][sr, sc_], lay["st_ph"][sr, sc_], lay["st_mid"][sr, sc_], lay["st_ch"][sr, sc_])
    br_, bc_ = np.nonzero(lay["st_big"])
    lay["st_bigl"] = (br_, bc_, lay["st_k"][br_, bc_], lay["st_ph"][br_, bc_])

    # ground: faint earth band with fallen petals near the tree
    gd = (ri >= rows - 2) | (V >= GROUND + 0.012)
    lay["gd"] = gd
    lay["sky"] = np.array([5, 3, 9]) * np.clip(1 - V * 0.6, 0.3, 1)[..., None]

    # full-size canopy, cached for the hold and the storm
    lay["full"] = canopy(lay, 1.0)
    f = lay["full"]
    m = f["mask"]
    rr, cc = np.nonzero(m)
    # order in which the gust takes the cells: windward (left) side first, outer cells first
    Uc, Vc = U[m], V[m]
    rho = np.hypot(Uc / 0.45, (Vc - 0.385) / 0.255)
    order = np.clip((Uc + 0.5) / 1.0, 0, 1) * 0.65 + (1 - np.clip(rho, 0, 1)) * 0.15 + lay["h1"][m] * 0.2
    order = np.argsort(np.argsort(order)) / max(len(order) - 1, 1)   # by rank: an even peel rate
    lay["sto"] = dict(r=rr, c=cc, td=T_STORM0 + (T_STORM1 - T_STORM0) * order,
                      fly=lay["h2"][m] < 0.2, ch=PETAL[(lay["h3"][m] * len(PETAL)).astype(int) % len(PETAL)],
                      col=f["col"][m], vx=0.10 + 0.10 * lay["h3"][m], vy=-0.05 + 0.08 * lay["h1"][m],
                      ph=lay["h2"][m] * TAU)
    _cache[key] = lay
    return lay


def canopy(lay, g):
    """Blossom clusters at growth g: mask, chars, colour (glyph) and a glow source."""
    U, V, S = lay["U"], lay["V"], lay["S"]
    rows, cols = U.shape
    sc = scale_of(g)
    # cell -> full-size tree coordinates (the tree scales about its base)
    Uf = U / sc
    Vf = GROUND - (GROUND - V) / sc
    hmax = np.full(U.shape, -1.0)
    nx = np.zeros(U.shape); ny = np.zeros(U.shape); nz = np.zeros(U.shape)
    zb = np.zeros(U.shape)
    app = smooth(BTH, BTH + 0.38, g)
    cw = (cols - 1) * S * sc                       # cells per full-size unit across
    rh = S * sc / lay["cy"]                         # rows per full-size unit down
    for i in np.nonzero(app > 0.06)[0]:
        r = BR[i] * app[i] ** 0.7
        c0 = int(np.floor(((BU[i] - r) * sc * S + 0.5) * (cols - 1)))
        c1 = int(np.ceil(((BU[i] + r) * sc * S + 0.5) * (cols - 1))) + 1
        vs0 = GROUND - (GROUND - (BV[i] - r)) * sc
        vs1 = GROUND - (GROUND - (BV[i] + r)) * sc
        r0 = int(np.floor((lay["y0"] + vs0 * S) / lay["cy"]))
        r1 = int(np.ceil((lay["y0"] + vs1 * S) / lay["cy"])) + 1
        c0, c1, r0, r1 = max(c0, 0), min(c1, cols), max(r0, 0), min(r1, rows)
        if c1 <= c0 or r1 <= r0:
            continue
        dx = (Uf[r0:r1, c0:c1] - BU[i]) / r
        dy = (Vf[r0:r1, c0:c1] - BV[i]) / r
        ang = np.arctan2(dy, dx)
        lob = 1 + 0.17 * np.sin(3 * ang + BP1[i]) + 0.09 * np.sin(5 * ang + BP2[i])
        d2 = (dx * dx + dy * dy) / (lob * lob) + 0.22 * (lay["h1"][r0:r1, c0:c1] - 0.5)
        inside = d2 < 1.0
        if not inside.any():
            continue
        h = np.sqrt(np.clip(1 - d2, 0, 1))
        hz = BZ[i] + r * h
        hm = hmax[r0:r1, c0:c1]
        win = inside & (hz > hm)
        hm[win] = hz[win]
        nx[r0:r1, c0:c1][win] = dx[win]
        ny[r0:r1, c0:c1][win] = dy[win]
        nz[r0:r1, c0:c1][win] = h[win]
        zb[r0:r1, c0:c1][win] = BZ[i]
    mask = hmax > -0.5
    # gaps between the clusters: dark holes with ragged edges, opening as the crown fills out
    if g > 0.25:
        hole = np.zeros(U.shape, bool)
        open_ = smooth(0.25, 0.8, g)
        jag = 0.45 * (lay["h1"] - 0.5) + 0.25 * (lay["h3"] - 0.5)
        cpu = (cols - 1) * S * sc                       # cells per full-size unit across
        nh = int(np.clip(0.9 * cpu / 5.5, 6, len(HOLES)))  # fewer, never pinhole, gaps on small grids
        for (hu, hv, hrx, hry) in HOLES[:nh]:
            k_ = max(1.0, 1.7 / max(hrx * cpu, 1e-6))       # at least ~3.4 cells across
            rx_, ry_ = hrx * open_ * k_, hry * open_ * k_
            c0 = max(int(np.floor(((hu - rx_ * 1.4) * sc * S + 0.5) * (cols - 1))), 0)
            c1 = min(int(np.ceil(((hu + rx_ * 1.4) * sc * S + 0.5) * (cols - 1))) + 1, cols)
            r0 = max(int(np.floor((lay["y0"] + (GROUND - (GROUND - (hv - ry_ * 1.4)) * sc) * S) / lay["cy"])), 0)
            r1 = min(int(np.ceil((lay["y0"] + (GROUND - (GROUND - (hv + ry_ * 1.4)) * sc) * S) / lay["cy"])) + 1, rows)
            if c1 <= c0 or r1 <= r0:
                continue
            d = ((Uf[r0:r1, c0:c1] - hu) / rx_) ** 2 + ((Vf[r0:r1, c0:c1] - hv) / ry_) ** 2 + jag[r0:r1, c0:c1]
            hole[r0:r1, c0:c1] |= d < 1.0
        mask &= ~hole
        nz = np.where(hole, 0, nz)
    # everything below only inside the crown's bounding box
    full_shape = U.shape
    rws = np.nonzero(mask.any(1))[0]; cls = np.nonzero(mask.any(0))[0]
    if len(rws) == 0:
        return dict(mask=mask, b=np.zeros(full_shape), col=np.zeros(full_shape + (3,)),
                    ch=np.full(full_shape, " ", dtype="<U1"), sc=sc)
    bw = (slice(rws[0], rws[-1] + 1), slice(cls[0], cls[-1] + 1))
    nx, ny, nz, zb, Uf, Vf = nx[bw], ny[bw], nz[bw], zb[bw], Uf[bw], Vf[bw]
    h1b, h2b, h3b = lay["h1"][bw], lay["h2"][bw], lay["h3"][bw]
    # sphere lighting from the upper left + front, dark crevices at cluster rims
    lam = np.clip(-0.48 * nx - 0.58 * ny + 0.66 * nz, 0, 1)
    rim = 0.25 + 0.75 * smooth(0.0, 0.7, nz)
    depth = 0.72 + 0.28 * np.clip(zb / 0.24, 0, 1)
    dome = 0.10 * np.clip(-(Uf) / 0.45 - (Vf - 0.39) / 0.26, -1, 1)
    tex = 0.22 * (h1b - 0.5) + 0.12 * (h3b - 0.5)
    b = np.clip((0.38 + 0.92 * lam) * rim * depth + dome + tex, 0, 1)
    bud = 1 - smooth(0.0, 0.45, g)                  # young blossom is paler
    pal = np.array([[100, 56, 72], [184, 122, 146], [226, 168, 188], [244, 208, 220], [255, 246, 248]], float)
    kx = np.array([0.0, 0.3, 0.55, 0.78, 1.0])
    col = np.stack([np.interp(b, kx, pal[:, j]) for j in range(3)], -1)
    col = col * (1 - 0.35 * bud) + np.array([245, 230, 236]) * 0.35 * bud * (0.4 + 0.6 * b[..., None])
    # glyphs: dense texture, denser where brighter (static per cell, no flicker)
    sets = ["+=x", "x%o", "%&8", "&8#", "#@8"]
    lvl = np.clip((b * 5).astype(int), 0, 4)
    ch = np.full(nz.shape, " ", dtype="<U1")
    pick = (h2b * 3).astype(int) % 3
    for k, s in enumerate(sets):
        arr = np.array(list(s))
        sel = lvl == k
        ch[sel] = arr[pick[sel]]
    B = np.zeros(full_shape); B[bw] = b
    COL = np.zeros(full_shape + (3,)); COL[bw] = col
    CH = np.full(full_shape, " ", dtype="<U1"); CH[bw] = ch
    return dict(mask=mask, b=B, col=COL, ch=CH, sc=sc)


def _wood(lay, sc, gg):
    """Trunk + branches of a tree at scale sc / growth gg (computed inside its bounding box, cached
    for the full tree and the sapling)."""
    key = (round(float(sc), 9), round(float(gg), 9))
    wc = lay.setdefault("wood", {})
    if key in wc:
        return wc[key]
    U0, V0 = lay["U"], lay["V"]
    R, C = U0.shape
    vmin = GROUND - (GROUND - 0.10) * sc
    rr = np.nonzero((V0[:, 0] >= vmin))[0]
    cc = np.nonzero(np.abs(U0[0]) <= 0.5 * sc + 0.02)[0]
    trunk_f = np.zeros((R, C), bool); bm_f = np.zeros((R, C), bool)
    tch_f = np.full((R, C), " ", dtype="<U1"); bch_f = np.full((R, C), " ", dtype="<U1")
    col_f = np.zeros((R, C, 3))
    out = (trunk_f, tch_f, col_f, bm_f, bch_f)
    if len(rr) == 0 or len(cc) == 0:
        wc[key] = out
        return out
    win = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
    U, V, h1, h2 = U0[win], V0[win], lay["h1"][win], lay["h2"][win]
    Uf = U / sc
    Vf = GROUND - (GROUND - V) / sc
    q = np.clip((GROUND - Vf) / (GROUND - FORK[1]), 0, 1.3)     # 0 base .. 1 fork
    cen = 0.055 * np.sin(np.clip(q, 0, 1) * np.pi * 0.95) - 0.02 * q
    root = np.exp(-np.clip((GROUND - Vf) / 0.03, -30, 60))                    # flare into the roots
    hw = (0.040 + 0.024 * np.clip(1 - q, 0, 1) ** 1.5 + 0.075 * root * (0.5 + 0.5 * gg)) * (0.72 + 0.28 * gg)
    hw = hw * (1 + 0.25 * smooth(0.85, 1.05, q))                # widens again where it forks
    du = Uf - cen
    top = FORK[1] - 0.06 * gg                                    # the stump top rises into the fork
    trunk = (Vf <= GROUND + 0.012) & (Vf >= top) & (np.abs(du) < hw)
    xr = du / (hw + 1e-6)                                        # -1 .. 1 across the trunk
    lit = np.clip(0.5 - xr * 0.5, 0, 1)                          # light from the left
    # bark: vertical ridges that wander a little, dark grooves between them
    wav = 0.35 * np.sin(Vf * 40 + xr * 2) + 0.25 * np.sin(Vf * 97 + 1.3)
    ridge = 0.5 + 0.5 * np.cos((xr * 3.2 + wav) * np.pi)
    lv = (0.45 + 0.75 * lit ** 1.1) * (0.55 + 0.55 * ridge) * (1 - 0.35 * np.abs(xr) ** 4)
    groove = ridge < 0.28
    tch = np.where(groove, np.where(h1 > 0.5, "(", ")"), np.where(ridge > 0.75, "|", np.where(h2 > 0.5, "l", "!")))
    tch = np.where((root > 0.35) & (np.abs(xr) > 0.45), np.where(du < 0, "/", "\\"), tch)
    lv = np.maximum(lv, (1 - gg) * (0.55 + 0.4 * lit))           # a sapling reads clearly
    col = np.array([212, 142, 112])[None, None, :] * lv[..., None]
    # branches, grown with the tree
    bm = np.zeros(U.shape, bool)
    bd = np.zeros(U.shape)
    ucol, vrow = Uf[0], Vf[:, 0]                                  # both increasing
    reach = smooth(0.05, 0.6, gg)
    for (a, b2, th) in BRANCH if reach >= 0.02 else ():
        ax, ay = a; bx, by = b2
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        pad = th + 0.004 / sc + 0.01
        ex, ey = ax + reach * dx, ay + reach * dy
        c0 = np.searchsorted(ucol, min(ax, ex) - pad); c1 = np.searchsorted(ucol, max(ax, ex) + pad)
        r0 = np.searchsorted(vrow, min(ay, ey) - pad); r1 = np.searchsorted(vrow, max(ay, ey) + pad)
        if c1 <= c0 or r1 <= r0:
            continue
        bw = (slice(r0, r1), slice(c0, c1))
        Ub, Vb = Uf[bw], Vf[bw]
        p = np.clip(((Ub - ax) * dx + (Vb - ay) * dy) / L2, 0, 1)
        d = np.hypot(Ub - ax - p * dx, Vb - ay - p * dy)
        m = (d < th * (1 - 0.55 * p) + 0.004 / sc) & (p <= reach)
        bm[bw] |= m
        bd[bw] = np.where(m, dx / (abs(dy) + 1e-6), bd[bw])
    bm &= ~trunk
    bch = np.where(np.abs(bd) < 0.35, "|", np.where(bd < 0, "\\", "/"))
    bch = np.where(np.abs(bd) > 2.5, "_", bch)
    trunk_f[win] = trunk; tch_f[win] = tch; col_f[win] = col; bm_f[win] = bm; bch_f[win] = bch
    if len(wc) > 6:
        wc.clear()
    if gg in (0.0, 1.0):
        wc[key] = out
    return out


# ---------------------------------------------------------------- frame
def scene(cols, rows, t):
    t = t % LOOP
    lay = layout(cols, rows)
    U, V, S, cy = lay["U"], lay["V"], lay["S"], lay["cy"]
    h1, h2, h3 = lay["h1"], lay["h2"], lay["h3"]
    chars = np.full((rows, cols), " ", dtype="<U1")
    rgb = np.zeros((rows, cols, 3))
    bg = lay["sky"].copy()                          # the faintest night gradient
    ph = TAU * t / LOOP

    # ---------------- stars (computed on the star cells only)
    sr, sc_, sk, sph, smid, sch = lay["st_list"]
    tw = 0.5 + 0.5 * np.sin(ph * sk * 3 + sph)
    lvl = np.where(smid, 0.55 + 0.45 * tw, 0.18 + 0.32 * tw)
    chars[sr, sc_] = np.where(smid, np.where(tw > 0.72, "+", "*"), sch)
    rgb[sr, sc_] = (lvl * 240)[:, None] * lay["st_tint"][sr, sc_]
    br_, bc_, bk, bph = lay["st_bigl"]
    if len(br_):
        btw = 0.5 + 0.5 * np.sin(ph * bk * 3 + bph)
        on = btw > 0.55
        arm = np.clip((btw - 0.55) / 0.45, 0, 1)[on][:, None] * np.array([190, 185, 205])
        for dr, dc, c in ((0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")):
            chars[br_[on] + dr, bc_[on] + dc] = c
            rgb[br_[on] + dr, bc_[on] + dc] = arm
        chars[br_[on], bc_[on]] = "+"
        rgb[br_[on], bc_[on]] = 255

    # ---------------- state of the loop
    g = float(growth(t))
    storm = t >= T_STORM0 - 1.0
    old = 1 - smooth(T_FADE0, T_FADE1, t)           # the old bare tree after the storm
    wind = 0.5 + 0.5 * np.sin(ph * 2) * 0.6 + 0.2 * np.sin(ph * 5 + 1.0)
    gust = smooth(T_STORM0 - 1.0, T_STORM0 + 0.6, t) * (1 - smooth(T_STORM1 + 0.4, T_STORM1 + 1.6, t))

    # ---------------- ambient petals (behind the canopy)
    age = (t + P_PH * P_LIFE) % P_LIFE
    born = (t - age) % LOOP
    gb = growth(born)
    on = lay["pkeep"] & (P_GATE < smooth(0.45, 0.95, gb) * 0.95) & (born < T_STORM0 - 0.3)
    scb = scale_of(gb)
    pu = P_U * scb + P_DRIFT * age * (1 + wind) + P_WOB * np.sin(TAU * P_WK * t / LOOP * 3 + P_PH * 9) \
        + 0.02 * gust * age
    pv = GROUND - (GROUND - P_V) * scb + P_FALL * age
    a_in = smooth(0.0, 0.5, age) * (1 - smooth(P_LIFE - 0.6, P_LIFE, age))
    a_in = a_in * (1 - smooth(GROUND - 0.02, GROUND + 0.04, pv) * 0.6)
    pc = np.round((0.5 + pu * S) * (cols - 1)).astype(int)
    pr = np.round((lay["y0"] + pv * S) / cy).astype(int)
    ok = on & (a_in > 0.08) & (pc >= 0) & (pc < cols) & (pr >= 0) & (pr < rows)
    spin = (np.floor(age * P_SPIN * 1.5 + P_PH * 8).astype(int)) % len(SPIN)
    pch = np.where(P_SH > 0.8, SPIN[spin], PETAL[(P_PH * 97).astype(int) % len(PETAL)])
    pcol = np.array([250, 178, 206])[None, :] * (P_SH * a_in)[:, None]
    back = ok & ~P_FRONT
    chars[pr[back], pc[back]] = pch[back]
    rgb[pr[back], pc[back]] = pcol[back]

    # ---------------- ground: a dark earth band with a carpet of fallen petals
    gd = lay["gd"]
    carpet = (1 - smooth(T_STORM0, T_STORM1 + 0.5, t)) * smooth(2.0, 9.0, t)
    spread = np.exp(-(U / 0.42) ** 4)
    gv = np.clip((V - GROUND) / 0.06, 0, 1)
    pet = gd & (h3 < (0.22 + 0.55 * spread) * carpet)
    dirt = gd & ~pet & (h3 > 0.86)
    chars[dirt] = np.where(h1[dirt] > 0.5, ".", "_")
    rgb[dirt] = (np.array([70, 48, 46]) * (1 - 0.5 * gv)[..., None])[dirt]
    chars[pet] = np.where(h2[pet] > 0.6, ",", np.where(h2[pet] > 0.3, ".", "v"))
    rgb[pet] = (np.array([236, 172, 196]) * (0.5 + 0.45 * h1 * spread)[..., None] * (1 - 0.3 * gv)[..., None])[pet]
    bg[gd] += (np.array([14, 7, 10]) * (spread * (1 - gv * 0.7))[..., None])[gd]

    # ---------------- trunk + branches: old tree (fades after the storm) and the sapling
    def draw_wood(w, fade):
        trunk, tch, col, bm, bch = w
        chars[trunk] = tch[trunk]
        ct = col[trunk] * fade
        rgb[trunk] = ct
        bg[trunk] += ct * 0.16
        chars[bm] = bch[bm]
        rgb[bm] = np.array([150, 100, 88]) * (fade * (0.65 + 0.7 * h2[bm]))[:, None]

    def buds(gg, a):
        """Pale blossom buds on the sapling's crown (they give way to the real clusters)."""
        a = a * (1 - smooth(0.12, 0.38, gg))
        if a <= 0.02:
            return
        sc = scale_of(gg)
        Uf = U / sc
        Vf = GROUND - (GROUND - V) / sc
        top = FORK[1] - 0.06 * gg
        cen = 0.055 * np.sin(np.pi * 0.95) - 0.02
        d = np.hypot((Uf - cen) / 1.6, (Vf - top + 0.01) / 1.0)
        m = d < 0.045 + 0.02 * h1
        chars[m] = np.where(h2[m] > 0.6, "*", np.where(h2[m] > 0.3, "o", "@"))
        rgb[m] = (np.array([252, 226, 236]) * (0.7 + 0.3 * h3[..., None]) * a)[m]
        bg[m] += (np.array([34, 14, 24]) * a)

    if not storm:
        draw_wood(_wood(lay, scale_of(g), g), 1.0)
        buds(g, 1.0)
    else:
        if old > 0.03:
            draw_wood(_wood(lay, 1.0, 1.0), old)
        # the new sapling: where it is brighter than the fading old trunk it takes over
        k = float(smooth(T_FADE0, T_FADE1 - 0.6, t))
        trunk, tch, col, bm, bch = _wood(lay, scale_of(0.0), 0.0)
        cur = rgb.max(-1)
        take = trunk & ((col.max(-1) * k >= cur) | (old <= 0.03))
        chars[take] = tch[take]
        rgb[take] = (col * k)[take]
        buds(0.0, k)

    # ---------------- canopy (one drawing path for the bloom and the storm, so nothing jumps
    # when the gust begins: the storm only takes cells away, one by one)
    if not storm:
        cp = lay["full"] if g >= 0.999 else canopy(lay, g)
        m = cp["mask"]
        dimc = None
    else:
        cp, st = lay["full"], lay["sto"]
        tau = t - st["td"]
        keep = tau < 0
        m = np.zeros((rows, cols), bool)
        m[st["r"][keep], st["c"][keep]] = True
        dimc = np.zeros((rows, cols))
        dimc[st["r"], st["c"]] = 1 - smooth(-0.9, 0.0, tau)
    b = cp["b"]
    # a slow breeze ripple of light across the blossom + a few sparkles that breathe (only on crown cells)
    mr, mc = np.nonzero(m)
    Um, Vm, bm_ = U[mr, mc], V[mr, mc], b[mr, mc]
    rip = 0.07 * np.sin(ph * 3 - Um * 9 + Vm * 4) + 0.04 * np.sin(ph * 5 + Um * 15 + 1.7)
    shade = (1 + rip) if dimc is None else (1 + rip) * dimc[mr, mc]
    col = cp["col"][mr, mc] * shade[:, None]
    chars[mr, mc] = cp["ch"][mr, mc]
    rgb[mr, mc] = col
    bgp = cp.get("bgp")
    if bgp is None:
        bgp = cp["bgp"] = bgpink(b)
    bg[mr, mc] = bgp[mr, mc] * shade[:, None]
    h1m, h2m, h3m = h1[mr, mc], h2[mr, mc], h3[mr, mc]
    sp = (h3m > 0.975) & (bm_ > 0.45)
    if sp.any():
        sv = np.clip(np.sin(ph * (2 + (h1m[sp] * 3).astype(int)) + h2m[sp] * TAU), 0, 1) ** 3
        on2 = sv > 0.15
        r2, c2, sv = mr[sp][on2], mc[sp][on2], sv[on2]
        chars[r2, c2] = np.where(sv > 0.6, "*", "+")
        c0 = col[sp][on2]
        rgb[r2, c2] = c0 + (np.array([255, 250, 252]) * shade[sp][on2][:, None] - c0) * sv[:, None]
    if dimc is None and cp is lay["full"]:
        glow_src = "full"
    else:
        glow_src = np.zeros((rows, cols))
        glow_src[mr, mc] = (0.35 + 0.65 * bm_) * (1 if dimc is None else dimc[mr, mc])
    if storm:
        # blossom cells that let go fly downwind as petals and fade before the loop ends
        fly = (~keep) & st["fly"] & (tau < FLY_T)
        tt = tau[fly]
        fu = U[st["r"][fly], st["c"][fly]] + st["vx"][fly] * tt + 0.12 * tt * tt
        fv = V[st["r"][fly], st["c"][fly]] + st["vy"][fly] * tt + 0.03 * tt * tt + 0.015 * np.sin(5 * tt + st["ph"][fly])
        fa = 1 - smooth(0.45 * FLY_T, FLY_T, tt)
        fc = np.round((0.5 + fu * S) * (cols - 1)).astype(int)
        fr = np.round((lay["y0"] + fv * S) / cy).astype(int)
        okf = (fc >= 0) & (fc < cols) & (fr >= 0) & (fr < rows) & (fa > 0.05)
        chars[fr[okf], fc[okf]] = st["ch"][fly][okf]
        rgb[fr[okf], fc[okf]] = (st["col"][fly] * 1.05 * fa[:, None])[okf]

    # front petals (in front of the canopy)
    fr_ = ok & P_FRONT
    chars[pr[fr_], pc[fr_]] = pch[fr_]
    rgb[pr[fr_], pc[fr_]] = (pcol * 1.1)[fr_]

    # ---------------- bloom: a soft rose glow around the blossom
    def bloom(src):
        rx = max(2, cols // 40)
        return boxblur(boxblur(boxblur(src, rx, max(1, rx // 2)), rx, max(1, rx // 2)), rx, max(1, rx // 2))

    if isinstance(glow_src, str):
        gl = lay.get("gl_full")
        if gl is None:
            f = lay["full"]
            gl = lay["gl_full"] = bloom(f["mask"] * (0.35 + 0.65 * f["b"]))
    elif glow_src is not None and glow_src.any():
        gl = bloom(glow_src)
    else:
        gl = None
    if gl is not None:
        bg += gl[..., None] * np.array([46, 14, 28])
        lit = (chars != " ") & (gl > 0.05)
        rgb[lit] += (gl[..., None] * np.array([18, 6, 10]))[lit]

    chars[rgb.max(-1) < 7] = " "                 # glyphs too dark to see leave one by one, not in a batch
    return chars, np.clip(rgb, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "ASCII cherry blossom tree growing under the stars")

#!/usr/bin/env python3
"""Fireworks festival: one huge golden chrysanthemum over a river bridge.

A shell climbs on a sparkling fuse, breaks into a dense gold chrysanthemum with
coloured satellite peonies and white crossettes, turns to gold glitter, then
droops into a long willow of hanging streaks that drip white embers and fade.
Cable-stayed bridge, shore lights and a glittering river with the burst
reflected in it along the bottom. Soft background glow = the bloom of the burst.
Loops every 18 s (like the reel).

Inspired by a @leo.code.art reel. Run: glyphscapes fireworks
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import engine

LOOP = 18.0
TAU = 2 * np.pi
T_LAUNCH, T_BREAK = 0.35, 3.4          # shell leaves the bridge / bursts
SATS = np.array([[255, 95, 170], [70, 230, 150], [110, 150, 255], [185, 105, 255],
                 [255, 165, 60], [255, 80, 80], [80, 215, 240], [240, 230, 90],
                 [255, 120, 220]], np.float32)
DIR = np.array(list("-\\|/"))
GOLD = np.array([252, 188, 92], np.float32)
WHITE = np.array([255, 246, 228], np.float32)


def smooth(a, b, x):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def osc(t, k, ph):
    """Smooth twinkle 0..1, periodic in LOOP (k integer)."""
    return 0.5 + 0.5 * np.sin(TAU * k * t / LOOP + ph)


def box(a, rx, ry):
    """Two-pass box blur along x then y (edge clamped), approximates a gaussian."""
    for _ in range(2):
        if rx:
            p = np.pad(a, ((0, 0), (rx + 1, rx)) + ((0, 0),) * (a.ndim - 2), mode="edge")
            c = np.cumsum(p, 1)
            a = (c[:, 2 * rx + 1:] - c[:, :-2 * rx - 1]) / (2 * rx + 1)
        if ry:
            p = np.pad(a, ((ry + 1, ry), (0, 0)) + ((0, 0),) * (a.ndim - 2), mode="edge")
            c = np.cumsum(p, 0)
            a = (c[2 * ry + 1:] - c[:-2 * ry - 1]) / (2 * ry + 1)
    return a


# ------------------------------------------------------------------ layout + static layer
_cache = {}


def build(cols, rows):
    Hp = rows * 2.0 / cols                       # picture height in width units
    water_rows = max(3, int(round(rows * 0.15)))
    dr = rows - water_rows - 1                   # deck row
    deck = (dr + 0.5) * 2.0 / cols               # deck height (width units)
    R = min(0.38 * deck, 0.42)                   # burst radius
    cx = 0.5
    cy = max(0.075 * deck + R, 0.42 * deck)
    ph = float(np.clip(0.13 * deck, 0.045, 0.12))   # pylon height
    burn = deck - ph - 0.02 * deck               # sparks die just above the pylon tops

    rr, cc = np.mgrid[0:rows, 0:cols]
    h1 = engine.hash2(cc + 0.5, rr + 0.25, 1.0)
    h2 = engine.hash2(cc + 0.5, rr + 0.25, 2.0)
    h3 = engine.hash2(cc + 0.5, rr + 0.25, 3.0)
    chars = np.full((rows, cols), " ", "<U1")
    fg = np.zeros((rows, cols, 3), np.float32)
    bg = np.zeros((rows, cols, 3), np.float32)

    # sky: near-black at the top, a faint blue haze over the horizon
    v = rr / max(dr, 1)
    sky = rr < dr
    hz = np.clip(v, 0, 1) ** 2.2
    bg[sky] = (np.array([2, 3, 8]) + np.array([7, 10, 24]) * hz[..., None])[sky]

    # stars (twinkle per frame)
    st = sky & (rr < dr - max(2, ph * cols / 2 + 1)) & (h1 < 0.018)
    chars[st] = np.where(h2[st] > 0.88, "+", np.where(h2[st] > 0.45, ".", "·"))
    fg[st] = (np.array([150, 160, 195]) * (0.45 + 0.5 * h3[st, None]))

    # shore behind the bridge: a low band of town lights
    town_top = dr - max(2, int(ph * cols / 2 * 0.55))
    bh = engine.hash2(np.arange(cols) // 3 * 1.0, 7.0, 4.0)
    town = (rr >= town_top + (bh[None, :] > 0.55)) & (rr < dr)
    tl = town & (h1 < 0.55)
    chars[tl] = np.array(list(".·:'"))[(h2[tl] * 4).astype(int)]
    warm = h3 > 0.45
    fg[tl] = np.where(warm[..., None], [[[225, 185, 120]]], [[[140, 165, 215]]])[tl] * (0.45 + 0.55 * h2[tl, None])
    red = town & (rr == town_top) & (h1 > 0.93)
    chars[red] = "."
    fg[red] = (235, 70, 60)
    
    # cable-stayed bridge: pylons, fans of cables, deck with lamps
    cab = np.zeros((rows, cols), bool)
    P = float(np.clip(0.62 * deck, 0.20, 0.42))
    ptop = deck - ph
    k0 = int(np.floor(-0.5 / P)) - 1
    reds = []
    for k in range(k0, int(np.ceil(0.5 / P)) + 2):
        px = 0.5 + (k + 0.5) * P
        pc = int(px * cols)
        if pc < -cols * 0.5 or pc > cols * 1.5:
            continue
        r0 = int(ptop * cols / 2)
        ncab = 7
        for side in (-1, 1):
            for i in range(ncab):
                ay = ptop + (0.12 + 0.07 * i) * ph
                bx = px + side * (0.07 + 0.40 * (i + 1) / ncab) * P
                n = int(abs(bx - px) * cols * 3) + 4
                s = np.linspace(0, 1, n)
                xs = (px + (bx - px) * s) * cols
                ys = (ay + (deck - ay) * s) * cols / 2
                ci = np.floor(xs).astype(int)
                ri = np.floor(ys).astype(int)
                fr = ys - ri
                slope = abs((deck - ay) * cols / 2 / max(abs(bx - px) * cols, 1e-6))
                for c, r, f, sv in zip(ci, ri, fr, s):
                    if not (0 <= c < cols and 0 <= r < dr) or c == pc or cab[r, c]:
                        continue
                    if slope > 1.6:
                        ch = "|"
                    elif slope > 0.45:
                        ch = "\\" if side > 0 else "/"
                    else:
                        ch = "'" if f < 0.34 else ("-" if f < 0.67 else ".")
                    cab[r, c] = True
                    chars[r, c] = ch
                    lit = (c + r) % 5 == 0
                    fg[r, c] = (205, 220, 255) if lit else (95, 125, 190)
        for r in range(max(r0, 0), min(dr, rows)):
            if 0 <= pc < cols:
                chars[r, pc] = "|"
                fg[r, pc] = (175, 195, 240)
                cab[r, pc] = True
        if 0 <= pc < cols and 0 <= r0 - 1 < rows:
            reds.append((r0 - 1, pc))
            chars[r0 - 1, pc] = "•"
    if 0 <= dr < rows:
        lamp = np.arange(cols) % 3 == 0
        chars[dr] = np.where(lamp, "•", "=")
        fg[dr] = np.where(lamp[:, None], [[255, 228, 175]], [[120, 150, 210]])
        bg[dr] = (14, 18, 34)

    water = rr > dr
    d = (rr - dr).astype(np.float32)
    dep = d / max(water_rows, 1)                 # 0 at the bank .. 1 at the bottom
    bg[water] = (np.array([4, 7, 16]) + np.array([6, 10, 22]) * (1 - dep[..., None]))[water]
    # column streaks: reflections of the shore lights (smoothed per column)
    colc = engine.hash2(np.arange(cols) * 1.0, 3.0, 9.0)
    colc = np.convolve(colc, np.ones(3) / 3, "same")
    colwarm = engine.hash2(np.arange(cols) // 2 * 1.0, 5.0, 11.0) > 0.42
    wk = (2 + (h1 * 5).astype(int)).astype(np.float32)      # shimmer speeds (integer per loop)
    wph = (h2 * TAU).astype(np.float32)
    wchar = np.array(list("-~-=-.·'"))[(h3 * 8).astype(int)]
    wcol = np.where(colwarm[None, :, None], [[[235, 185, 105]]], [[[140, 170, 225]]]).astype(np.float32)
    wcol = np.where((h3 > 0.9)[..., None], WHITE, wcol)
    wbase = (0.35 + 0.65 * colc[None, :] ** 1.5) * (1.0 - 0.45 * dep)

    lay = dict(Hp=Hp, dr=dr, deck=deck, R=R, cx=cx, cy=cy, burn=burn, chars=chars, fg=fg, bg=bg,
               st=st, sph=(h2 * TAU)[st], sk=(3 + (h3 * 6).astype(int))[st], sb=fg[st].copy(),
               reds=reds, water=water, wk=wk[water], wph=wph[water], wchar=wchar[water],
               wcol=wcol[water], wbase=wbase[water], wdep=d[water], wc=cc[water], wr=rr[water],
               sky=sky, rr=rr, cc=cc)
    lay["shell"] = shell_spec(cols, rows, R)
    return lay


def shell_spec(cols, rows, R):
    rng = np.random.default_rng(7)
    Rc, Rr = R * cols, R * cols / 2
    n = int(np.clip(Rc * Rr * 1.15, 320, 1400))
    # stars fly out in clumps (the shell's star pellets were packed in rows), so the
    # burst reads as distinct spokes with dark pockets between them, not an even ball
    K = int(np.clip(n // 8, 30, 160))
    i = np.arange(K) + 0.5                       # clump centres spread evenly (Fibonacci sphere)
    zf = 1 - 2 * i / K
    af = i * np.pi * (3 - np.sqrt(5))
    cdir = np.stack([np.sqrt(1 - zf ** 2) * np.cos(af), np.sqrt(1 - zf ** 2) * np.sin(af), zf], -1)
    cdir += rng.normal(size=(K, 3)) * 0.07
    cdir /= np.linalg.norm(cdir, axis=1, keepdims=True)
    asg = rng.permutation(np.arange(n) % K)       # every clump the same size
    v = cdir[asg] + rng.normal(size=(n, 3)) * 0.075
    uni = rng.uniform(size=n) < 0.26
    v[uni] = rng.normal(size=(int(uni.sum()), 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    clump = np.where(uni, 0.8, (0.68 + 0.42 * rng.uniform(size=K))[asg])
    # speeds spread per star: a clump strings out along its direction into a spoke,
    # and the slow ones keep the heart of the burst filled
    sp = 1.0 - 0.72 * rng.uniform(0, 1, n) ** 1.6
    S = dict(n=n, gnorm=float(min(1.0, 1.15 * Rc * Rr / n)), d=(v[:, :2] * sp[:, None]).astype(np.float32),
             z=((0.75 + 0.25 * v[:, 2]) * clump).astype(np.float32),
             ph=rng.uniform(0, TAU, n).astype(np.float32),
             k=rng.integers(22, 46, n).astype(np.float32),        # twinkle speed (per loop)
             fall=rng.uniform(0.8, 1.2, n).astype(np.float32),
             td=np.where(rng.uniform(size=n) < 0.24, rng.uniform(11.6, 12.6, n),
                         rng.uniform(6.6, 10.5, n)).astype(np.float32),   # death time after break
             dot=rng.integers(0, 4, (n, 1)))
    T = int(np.clip(Rr * 0.75, 9, 22))
    S["lk"] = rng.uniform(0.7, 1.3, n).astype(np.float32)[:, None]       # own tail length
    # per-star (and slightly per trail point) thresholds for the look changes, so the
    # comet -> glitter -> willow changes ripple through the burst instead of popping
    S["thg"] = (rng.uniform(0.12, 0.88, n)[:, None] + 0.10 * np.linspace(0, 1, T)[None, :]).astype(np.float32)
    S["thw"] = (rng.uniform(0.12, 0.88, n)[:, None] + 0.10 * np.linspace(0, 1, T)[None, :]).astype(np.float32)
    S["T"] = T
    S["comet"] = rng.uniform(size=n) < 0.55
    S["ign"] = rng.uniform(0, 0.6, n).astype(np.float32)
    S["hang"] = rng.uniform(0.25, 0.6, n).astype(np.float32)
    S["tdot"] = rng.integers(0, 4, (n, T))
    # crossettes
    nc = n // 4
    S["ci"] = rng.choice(n, nc, replace=False)
    S["ca0"] = (1.2 + 6.0 * rng.uniform(0, 1, nc) ** 1.3).astype(np.float32)
    ang = rng.uniform(0, np.pi / 4, nc)[:, None] + np.arange(8)[None, :] * np.pi / 4
    S["cdir"] = np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)
    S["cr"] = rng.uniform(0.07, 0.14, nc).astype(np.float32)
    # satellites
    ns = len(SATS)
    a = rng.uniform(0, TAU, ns)
    rad = np.sqrt(rng.uniform(0.02, 1, ns)) * 0.5
    S["sc"] = np.stack([np.cos(a) * rad, np.sin(a) * rad], -1).astype(np.float32)
    sv = rng.normal(size=(ns, 36, 3))
    sv /= np.linalg.norm(sv, axis=2, keepdims=True)
    S["sv"] = sv[..., :2].astype(np.float32)
    S["sr"] = rng.uniform(0.11, 0.16, ns).astype(np.float32)
    S["sdel"] = rng.uniform(0.15, 0.5, ns).astype(np.float32)
    # drips (white embers falling out of the willow)
    nd = n // 2
    S["di"] = rng.choice(n, nd, replace=False)
    S["dte"] = rng.uniform(6.2, 10.8, nd).astype(np.float32)
    S["dk"] = rng.integers(30, 60, nd).astype(np.float32)
    S["dph"] = rng.uniform(0, TAU, nd).astype(np.float32)
    return S


# ------------------------------------------------------------------ particles
class Buf:
    """Splat points into cells: the brightest point per cell wins; every point also
    feeds the glow (sum of colour * value) used for the background bloom."""

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.p = []
        self.h = []

    def hot(self, x, y, v):
        """White-hot sparks: light only, feeding the tight local halo."""
        x = np.asarray(x, np.float32).ravel()
        self.h.append((x, np.broadcast_to(y, x.shape).ravel() if np.ndim(y) else np.full(x.shape, y, np.float32),
                       np.broadcast_to(np.asarray(v, np.float32), x.shape).ravel()))

    def add(self, x, y, v, ch, rgb):
        x = np.asarray(x, np.float32)
        shp = x.shape
        self.p.append((x.ravel(), np.broadcast_to(y, shp).ravel(),
                       np.broadcast_to(np.asarray(v, np.float32), shp).ravel(),
                       np.broadcast_to(ch, shp).ravel(),
                       np.broadcast_to(np.asarray(rgb, np.float32), shp + (3,)).reshape(-1, 3)))

    def render(self):
        cols, rows = self.cols, self.rows
        N = rows * cols
        val = np.zeros(N, np.float32)
        chs = np.full(N, " ", "<U1")
        col = np.zeros((N, 3), np.float32)
        glow = np.zeros((N, 3), np.float32)
        hot = np.zeros(N, np.float32)
        if self.h:
            x, y, v = (np.concatenate(z) for z in zip(*self.h))
            ci = np.floor(x * cols).astype(np.int32)
            ri = np.floor(y * cols / 2).astype(np.int32)
            ok = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows) & (v > 0.02)
            hot = np.bincount(ri[ok] * cols + ci[ok], v[ok], N).astype(np.float32)
        if self.p:
            x, y, v, c, rgb = (np.concatenate(z) for z in zip(*self.p))
            ci = np.floor(x * cols).astype(np.int32)
            ri = np.floor(y * cols / 2).astype(np.int32)
            ok = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows) & (v > 0.03)
            idx = ri[ok] * cols + ci[ok]
            v, c, rgb = v[ok], c[ok], rgb[ok]
            w = rgb * v[:, None]
            for k in range(3):
                glow[:, k] = np.bincount(idx, w[:, k], N)
            o = np.argsort(v, kind="stable")
            val[idx[o]] = v[o]
            chs[idx[o]] = c[o]
            col[idx[o]] = rgb[o]
        return (val.reshape(rows, cols), chs.reshape(rows, cols),
                col.reshape(rows, cols, 3), glow.reshape(rows, cols, 3), hot.reshape(rows, cols))


def subdot(y, cols, pick):
    """A small spark glyph that sits at the point's height inside the cell."""
    f = (y * cols / 2) % 1.0
    low = np.where(pick % 2 == 0, ".", ",")
    mid = np.where(pick < 2, "·", ":")
    return np.where(f < 0.34, "'", np.where(f < 0.67, mid, low))


def draw_launch(buf, lay, t, cols):
    u = (t - T_LAUNCH) / (T_BREAK - T_LAUNCH)
    if u <= 0 or u >= 1:
        return
    deck, cx, cy = lay["deck"], lay["cx"], lay["cy"]
    T = 18
    j = np.arange(T, dtype=np.float32)
    uj = u - j * 0.018
    e = 1 - (1 - np.clip(uj, 0, 1)) ** 2
    y = deck + (cy - deck) * e
    x = cx + 0.004 * np.sin(uj * 9.0)
    v = (1 - j / T) ** 1.3 * (uj > 0) * (0.7 + 0.3 * osc(t, 60, j * 1.7))
    v[0] = 1.0
    ch = np.where(j < 2, "|", np.where(j < 6, "!", np.where(j < 11, ":", "'")))
    heat = np.stack([255 - 20 * j / T, 236 - 110 * j / T, 200 - 170 * j / T], -1)
    buf.add(x, y, v * (1 - smooth(0.93, 1.0, u)), ch, heat)
    # little sparks shed by the fuse, falling and fading
    m = np.arange(14, dtype=np.float32)
    ue = np.floor(u * 40 - m) / 40.0                    # emission times on a fixed grid
    age = (u - ue) * (T_BREAK - T_LAUNCH)
    ee = 1 - (1 - np.clip(ue, 0, 1)) ** 2
    sx = cx + 0.004 * np.sin(ue * 9) + (engine.hash2(ue * 40, 1.0, 3.0) - 0.5) * 0.012 * age
    sy = deck + (cy - deck) * ee + 0.02 * age ** 2
    sv = (ue > 0) * np.clip(1 - age / 0.6, 0, 1) * 0.6
    buf.add(sx, sy, sv, ".", (240, 170, 80))


def draw_burst(buf, lay, t, cols):
    a = t - T_BREAK
    if a < 0 or a > 13.6:
        return 0.0
    S = lay["shell"]
    R, cx, cy, burn = lay["R"], lay["cx"], lay["cy"], lay["burn"]
    T = S["T"]
    d, z = S["d"], S["z"]
    k_exp, kf = 2.7, 0.42
    vt = 0.078 * R

    def path(aa, fall):
        E = 1 - np.exp(-k_exp * aa)
        f = vt * fall * (aa - (1 - np.exp(-kf * aa)) / kf)
        return E, f

    # each star = a head plus T trailing points along a line behind it:
    # radial comet streak -> radial glitter filling the sphere -> vertical willow strand
    gl = smooth(1.2, 3.0, a)                    # white comets -> gold glitter
    wil = smooth(5.0, 8.0, a)                   # glitter -> willow
    j = np.arange(T, dtype=np.float32)[None, :]
    fj = j / (T - 1)
    E, f = path(a, S["fall"])
    hx = cx + d[:, 0] * R * E
    hy = cy + d[:, 1] * R * E + f
    # radial tail: long comet spokes at the break, short glitter once it has opened
    lr = S["lk"] * (0.40 - 0.18 * gl) * (1 - wil) * (0.55 + 0.45 * smooth(0.0, 0.35, a))
    hang = wil * R * S["hang"][:, None] * fj                        # willow strand length
    q = 1 - np.sqrt(1 - np.clip(fj * (1 - (1 - lr) ** 2), 0, 1))    # area-even spacing inwards
    px = hx[:, None] - d[:, :1] * R * E * q
    py = hy[:, None] - d[:, 1:] * R * E * q - hang
    ang = np.arctan2(0.5 * (d[:, 1:] * (1 - wil) + wil * 3.0), d[:, :1] * (1 - wil) + 1e-6) + 0 * j
    dcode = np.round(ang / (np.pi / 4)).astype(np.int32) % 4
    dc = DIR[dcode]
    fy = (py * cols / 2) % 1.0
    dc = np.where(dcode == 0, np.where(fy < 0.3, "‾", np.where(fy < 0.72, "-", "_")), dc)
    seg = (R * E * lr * (1 - wil) + R * S["hang"][:, None] * wil) * cols / T
    seg = np.broadcast_to(seg, px.shape)

    tw = osc(t, S["k"][:, None] + (j % 3), S["ph"][:, None] + j * 2.1)      # (n, T) twinkle
    tail = (1 - 0.85 * fj) ** (1.2 - 0.6 * gl * (1 - wil) - 0.3 * wil)
    life = 1 - smooth(S["td"] - 1.4, S["td"], a)[:, None]
    ign = np.where(S["comet"], 1.0, smooth(0.9 + S["ign"], 1.6 + S["ign"], a))[:, None]
    v = tail * life * ign * z[:, None] * (0.62 + 0.38 * tw) * (1.25 - 0.15 * gl + 0.4 * gl * (1 - wil) + 0.2 * wil)
    v = v * (1 - 0.65 * gl * (1 - wil) * smooth(0.45, 0.3, tw) * (j > 0))  # glitter breaks streaks
    v = v * (1 - 0.3 * (1 - gl) * ((j % 2) == 1))                         # dashed early comets
    v = v * (py < burn) * (1 - smooth(-0.6 * R, 0, py - burn) * 0.5)
    v = v * (1 - smooth(11.0, 13.4, a))

    # each star switches look at its own moment (thresholds per star and trail point)
    isg = gl * (1 - wil) > S["thg"]
    isw = wil > S["thw"]
    head = j == 0
    glit = subdot(py, cols, S["tdot"])
    strokes = np.where(seg > 0.3 * S["lk"] + 0.25 * gl, dc, glit)
    ch = np.where(isg, np.where((tw > 0.7) & (j < 3), dc, glit), strokes)
    ch = np.where(isw, np.where((dc == "|") & (tw > 0.25), np.where(tw > 0.85, "!", "|"),
                                np.where(tw > 0.5, ":", "'")), ch)
    hg = gl > S["thg"][:, :1]
    hw = wil > S["thw"][:, :1]
    hch = np.where(~hg, np.where(z[:, None] > 0.8, "•", "·"),
                   np.where(tw[:, :1] > 0.86, "*", np.where(hw, np.where(tw[:, :1] > 0.4, "•", "*"),
                                                            np.where(z[:, None] > 0.85, "•", glit[:, :1]))))
    ch = np.where(head, hch, ch)
    # colour: white comets -> gold; willow tails go orange -> deep red towards the top
    base = np.array([255, 236, 200], np.float32) * (1 - gl) + GOLD * gl
    fr = (j / (T - 1))[..., None]
    tcol = base * (1 - fr * (0.35 * gl)) + np.array([60, -20, -60]) * fr * gl
    wcol = np.array([255, 205, 120]) * (1 - fr) ** 2 + np.array([245, 120, 45]) * 2 * fr * (1 - fr) + np.array([200, 55, 30]) * fr ** 2
    tcol = tcol * (1 - wil) + wcol * wil
    tcol = np.where(head[..., None], np.minimum(base * (1 + 0.15 * wil) + 25, 255), tcol)
    hotk = smooth(0.82, 0.95, tw[:, 0]) * v[:, 0]
    tcol = np.where(head[..., None], tcol + (WHITE - tcol) * hotk[:, None, None].clip(0, 1), tcol)
    tcol = np.broadcast_to(tcol, px.shape + (3,))
    buf.add(px, py, v, ch, tcol)
    buf.hot(px[:, 0], py[:, 0], hotk * 0.6)

    # coloured satellite peonies in the heart of the burst
    if a < 3.2:
        sa = np.clip(a - S["sdel"], 0, None)[:, None]
        Es = 1 - np.exp(-3.2 * sa)
        sv = smooth(0.0, 0.2, sa) * (1 - smooth(1.6, 2.6, sa))
        ox = cx + S["sc"][:, None, 0] * R + S["sv"][..., 0] * S["sr"][:, None] * R * Es
        oy = cy + S["sc"][:, None, 1] * R + S["sv"][..., 1] * S["sr"][:, None] * R * Es + 0.01 * R * sa ** 2
        tws = osc(t, 50, np.arange(36)[None, :] * 2.3 + np.arange(len(SATS))[:, None])
        buf.add(ox, oy, sv * (0.7 + 0.3 * tws) * 1.05, np.where(tws > 0.5, "o", "*"),
                np.broadcast_to(SATS[:, None, :], ox.shape + (3,)))

    # white crossettes: little spider bursts crackling all over the glitter
    ca = a - S["ca0"]
    live = (ca > 0) & (ca < 1.3)
    if live.any():
        ci = S["ci"][live]
        ca = ca[live]
        hx, hy = px[ci, 0], py[ci, 0]
        rr = S["cr"][live] * R * (1 - np.exp(-5 * ca))
        cv = smooth(0.0, 0.07, ca) * (1 - smooth(0.3, 1.3, ca)) * (hy < burn) * life[ci, 0] * (1 - wil * 0.6)
        dd = S["cdir"][live]
        ang = np.arctan2(dd[..., 1] * cols / 2, dd[..., 0] * cols)
        rc = DIR[np.round(ang / (np.pi / 4)).astype(np.int32) % 4]
        for fct, vv, c in ((0.35, 1.0, rc), (0.7, 0.8, rc), (1.0, 0.55, np.full(rc.shape, "·"))):
            ox = hx[:, None] + dd[..., 0] * rr[:, None] * fct
            oy = hy[:, None] + dd[..., 1] * rr[:, None] * fct
            buf.add(ox, oy, cv[:, None] * vv, c, WHITE)
        buf.add(hx, hy, cv * 1.15, "*", (255, 255, 255))
        buf.hot(hx, hy, cv * 1.4)

    # white embers dripping out of the willow
    da = a - S["dte"]
    live = (da > 0) & (da < 2.4) & (S["td"][S["di"]] > S["dte"])
    if live.any():
        di = S["di"][live]
        da = da[live]
        te = S["dte"][live]
        E0, f0 = path(te, S["fall"][di])
        ex = cx + d[di, 0] * R * E0
        ey = cy + d[di, 1] * R * E0 + f0 + 0.22 * R * da ** 1.4
        twd = osc(t, S["dk"][live], S["dph"][live])
        ev = (1 - da / 2.4) * smooth(0.0, 0.25, da) * (0.55 + 0.45 * twd) * (ey < burn + 0.01 * R)
        ev = ev * (1 - smooth(11.0, 13.4, a))
        buf.add(ex, ey, ev, np.where(twd > 0.7, "x", np.where(twd > 0.35, "+", "·")), (255, 244, 225))
    return float(smooth(0.0, 0.16, a) * np.exp(-a / 0.4))     # break flash (eased in)


# ------------------------------------------------------------------ frame
def scene(cols, rows, t):
    t = t % LOOP
    if cols < 16 or rows < 8:                    # too small to draw anything: night sky only
        chars, fg = engine.blank(cols, rows)
        return chars, fg, np.zeros((rows, cols, 3), np.float32) + np.array([2, 3, 8], np.float32)
    key = (cols, rows)
    if key not in _cache:
        _cache.clear()
        _cache[key] = build(cols, rows)
    L = _cache[key]
    chars = L["chars"].copy()
    fg = L["fg"].copy()
    bg = L["bg"].copy()
    dr = L["dr"]

    # stars twinkle gently; aircraft lights on the pylons pulse
    st = L["st"]
    fg[st] = L["sb"] * (0.35 + 0.75 * osc(t, L["sk"], L["sph"]))[:, None]
    pulse = 0.35 + 0.65 * osc(t, 9, 0.0) ** 3
    for r, c in L["reds"]:
        fg[r, c] = (255 * pulse + 40, 60 * pulse + 20, 50 * pulse + 20)

    buf = Buf(cols, rows)
    draw_launch(buf, L, t, cols)
    flash = draw_burst(buf, L, t, cols)
    val, pch, pcol, glow, hot = buf.render()
    sky = L["sky"]

    # bloom: a tight glow of the sparks (little broad haze) + bright local halos
    # around the white-hot sparks, plus the break flash
    g = box(glow, max(1, cols // 60), max(1, rows // 45))
    g2 = box(g, max(3, cols // 18), max(2, rows // 14))
    bloom = (g * 0.08 + g2 * 0.045) * L["shell"]["gnorm"]
    h = box(hot[..., None], max(1, cols // 70), max(1, rows // 60))
    bloom = bloom + h * np.array([235, 215, 180]) * (0.9 * L["shell"]["gnorm"] ** 0.5)
    if flash > 0.01:
        dx = (L["cc"] + 0.5) / cols - L["cx"]
        dy = (L["rr"] + 0.5) * 2 / cols - L["cy"]
        fl = np.exp(-(dx * dx + dy * dy) / (1.3 * L["R"]) ** 2) * flash
        bloom = bloom + fl[..., None] * np.array([70, 55, 35])
    bloom = 255 * (1 - np.exp(-bloom / 255))
    bg = np.where(sky[..., None], bg + bloom * 0.55, bg)
    # stars fade behind the glow
    fg[st] *= np.clip(1 - bloom[st].max(-1) / 60, 0.15, 1)[:, None]

    lit = (val > 0.04) & sky
    chars[lit] = pch[lit]
    vv = np.clip(val[lit], 0, 1.2)
    fg[lit] = pcol[lit] * (0.28 + 0.95 * vv ** 0.7)[:, None] + bloom[lit] * 0.4

    # river: shimmering dashes, shore-light streaks and the burst's golden reflection
    wc, wr = L["wc"], L["wr"]
    rp = osc(t, L["wk"], L["wph"] + L["wc"] * 0.35)
    wob = np.round(1.5 * np.sin(TAU * 6 * t / LOOP + L["wdep"] * 1.1)).astype(int)
    colglow = bloom[:dr].mean(0) * 2.2 + val[:dr].sum(0)[:, None] * np.array([1.0, 0.75, 0.45]) * 6
    colglow = box(colglow[None], 2, 0)[0]
    refl = colglow[np.clip(wc + wob, 0, cols - 1)] * (1.0 - 0.5 * L["wdep"][:, None] / max(rows - dr, 1))
    rk = np.clip(refl.max(-1) / 120, 0, 1)
    bw = L["wbase"] * (0.25 + 0.95 * rp ** 2) + rk * (0.4 + 0.6 * rp)
    wchar = np.where(bw < 0.22, np.where(rp > 0.6, "·", "."), L["wchar"])
    wchar = np.where((rk > 0.35) & (rp > 0.75), "=", wchar)
    wcol = L["wcol"] * (1 - rk[:, None] * 0.7) + GOLD * rk[:, None] * 0.7
    W = L["water"]
    show = bw > 0.12
    chars[W] = np.where(show, wchar, " ")
    fg[W] = wcol * np.clip(bw, 0, 1.2)[:, None] * 1.2
    bg[W] = bg[W] + refl * 0.22
    # the bridge lamps catch the flash
    if flash > 0.01:
        fg[dr] = fg[dr] * (1 + 0.5 * flash)
    return chars, np.clip(fg, 0, 255), np.clip(bg, 0, 255)


if __name__ == "__main__":
    engine.main(scene, "Fireworks festival: a golden chrysanthemum over a river bridge (loops every 18 s)")

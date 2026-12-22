"""The turtle: basalt-column shell, terraces, water, raked garden, sculpted head and flippers."""
import math
import numpy as np
from meshkit import *
from meshkit import _hash

AX, BY, PW = 37.0, 31.0, 2.3           # island half-axes and superellipse power
COURT, LOWER, GATE_Z, PAG_Z = 9.0, 3.2, 4.2, 11.0
HALL_C = (0.0, 1.0)
PAG_C = (20.5, 16.0)
GATE_C = (20.5, -17.0)
BELL_C = (-21.0, -4.5)
CRAG_C = (-18.5, 17.5)
POND = (-18.0, 6.0, 4.3, 3.4)           # x, y, rx, ry
POOL = (-12.5, -18.0, 5.6, 4.6)
STREAM = np.array([(-16.0, 3.4), (-14.6, 0), (-14.5, -5), (-14.0, -9.0), (-13.6, -11.5)], float)
OUTFLOW = np.array([(-13.5, -20), (-14.5, -24), (-13.6, -27), (-13.8, -31)], float)
ISLET = (20.5, -42.4, 3.35)
GARDEN = (21.4, 4.4, 5.4, 4.2)          # raked gravel: centre, half sizes
PATHS = [np.array(p, float) for p in ([(20.5, -5.2), (20.5, -2.4), (14.4, -2.2), (14.0, .9)], [(14.0, .9), (14.0, 9.6), (20.5, 10.2)],
                                         [(-13.4, 1), (-13.4, -2)])]
STAIR = (20.5, -5.2, 24, .20, .33)      # top x, top y, steps, rise, run


def P3(x, y, s=1.0, z=0.0):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return np.stack([x * s, y * s, np.full(x.shape, z)], -1)


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = (np.abs(x / AX) ** PW + np.abs(y / BY) ** PW) ** (1 / PW)
    return r + .035 * fbm(P3(x, y, .11, 3.0), 3, 5)


def rbox(x, y, x0, x1, y0, y1, r):
    dx = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2 + r
    dy = np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + r
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r


def dpath(x, y, pts):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.full(np.broadcast(x, y).shape, 1e9)
    for a, b in zip(pts[:-1], pts[1:]):
        e = b - a
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (e @ e), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * e[0], y - a[1] - t * e[1]))
    return d


def ell(x, y, c):
    return (np.hypot((np.asarray(x) - c[0]) / c[2], (np.asarray(y) - c[1]) / c[3]) - 1) * min(c[2], c[3])


def court_sd(x, y):
    """Signed distance (negative inside) to the main court."""
    a = rbox(x, y, -27, 13.6, -9.3, 25, 3)
    b = rbox(x, y, 10, 30, -5.2, 25, 2.5)
    return np.minimum(a, b)


def winter(x, y, z=0):
    """0..1 snow cover, the same rule the materials use (without its noise)."""
    return smooth(11, 19, np.asarray(y) - .6 * np.asarray(x))


def height(x, y, detail=True):
    """Terraced ground height. Below about -1 is open sea."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    q = P3(x, y, .16, 1.0)
    n = fbm(q, 3, 2)
    r = rho(x, y)
    d = np.maximum(court_sd(x, y) + n * .7, (r - .87) * 34)
    dr, dc = np.maximum((1.0 - r) * 33, 0), np.maximum(d, 0)
    t = dr / (dr + dc + .5)
    n2 = fbm(P3(x, y, .30, 4.0), 3, 31)
    h = .15 + 6.3 * t ** 1.15 + n * 1.0 + n2 * .9 * smooth(0, 4, dr)      # shell scutes stepping down to the sea
    h = np.where(d < 1.3 + n * 1.5, np.maximum(h, 6.6 + n * 1.2), h)
    h = np.where(d < 0, COURT, h)
    g = np.maximum(np.hypot(x - GATE_C[0], (y - GATE_C[1] + .5) * .92) - 8.6 + n * .8, (r - .945) * 34)
    h = np.where(g < 0, np.maximum(GATE_Z, np.where(h > 8.5, h, 0)), h)
    p = np.maximum(rbox(x, y, PAG_C[0] - 6.4, PAG_C[0] + 7.5, PAG_C[1] - 6.6, PAG_C[1] + 8, 2.5) + n * .5, (r - .955) * 34)
    h = np.where(p < 0, PAG_Z, h)
    # crag: a main spire and shoulders
    m = 0
    for cx, cy, top, w in ((-19.5, 18.5, 47, 9.8), (-26.0, 13.5, 26, 6.5), (-13.0, 21.5, 29, 7.0), (-25.0, 22.5, 33, 7.0),
                           (-15.8, 15.6, 27, 4.6), (-29.5, 7.0, 15.5, 4.5), (-5.5, 23.5, 17.5, 5.5)):
        rr = np.hypot(x - cx, y - cy) + n * 1.6 + n2 * .8
        m = np.maximum(m, (top - 7.5) * np.clip(1 - rr / w, 0, 1) ** 1.42)
    but = 1 + .16 * np.sin(np.arctan2(y - 18.5, x + 19.5) * 7 + n * 3)       # buttresses
    keep = smooth(.3, 2.6, np.maximum(np.abs(x) - 12.6, np.maximum(y - 12.4, -9 - y)))
    m = m * but * keep * smooth(.2, 2.2, ell(x, y, POND))
    h = np.where((r < .97) & (m > 1.0), np.maximum(h, 7.8 + m), h)
    # water bodies
    h = np.where(ell(x, y, POND) < 0, 8.2, h)
    h = np.where((dpath(x, y, STREAM) < .95) & (h > 7), 8.45, h)
    pb = ell(x, y, POOL)
    h = np.where((pb < 1.6) & (h < 7.5), np.minimum(h, 3.3 + np.maximum(pb, 0) * .5), h)
    h = np.where(pb < 0, 2.2, h)
    ob = dpath(x, y, OUTFLOW)
    h = np.where(ob < 2.3, np.minimum(h, 3.15), h)
    h = np.where(ob < 1.3, np.minimum(h, 2.35), h)
    # stair cutting
    sx, sy, sn, sr, st = STAIR
    inn = (np.abs(x - sx) < 1.9) & (y < sy) & (y > sy - sn * st - .4)
    h = np.where(inn, COURT - .55 - (sy - y) / st * sr, h)
    # islet
    q2 = np.hypot(x - ISLET[0], y - ISLET[1])
    h = np.where(q2 < ISLET[2] + 3, np.where(q2 < ISLET[2], 4.0, 4.0 - (q2 - ISLET[2]) * 1.75), np.where(r > 1.02, -3.0, h))
    return h


# ------------------------------------------------------------------ basalt columns
def basalt(R=.62, seed=1):
    """Hexagonal columns wherever the ground breaks steeply. Returns columns and snow caps."""
    rg = np.random.default_rng(seed)
    w, hh = math.sqrt(3) * R, 1.5 * R
    ny, nx = int(110 / hh), int(100 / w)
    I, J = np.meshgrid(np.arange(-nx // 2, nx // 2 + 1), np.arange(-ny // 2, ny // 2 + 1), indexing="ij")
    cx = ((I + .5 * (J % 2)) * w).ravel()
    cy = (J * hh).ravel() - 6
    ok = (rho(cx, cy) < 1.06) | (np.hypot(cx - ISLET[0], cy - ISLET[1]) < ISLET[2] + 3)
    cx, cy = cx[ok], cy[ok]
    H = height(cx, cy)
    lo = H.copy()
    for a in np.arange(8) * TAU / 8:
        for k in (1.0, 2.0):
            lo = np.minimum(lo, height(cx + math.cos(a) * w * k, cy + math.sin(a) * w * k))
    edge = (H - lo > .55) & (H > -1.2)
    edge |= (H < 7.6) & (H > -1.2) & (rho(cx, cy) < 1.06) & (np.hypot(cx - GATE_C[0], (cy - GATE_C[1]) * .95) > 8.2)
    r = rho(cx, cy)
    crag = (H > 11.6) & (np.hypot(cx - PAG_C[0], cy - PAG_C[1]) > 12)
    # never poke through stairs, buildings or water
    dry = (dpath(cx, cy, STREAM) > 1.25) & (ell(cx, cy, POND) > .25) & (ell(cx, cy, POOL) > .1) & (dpath(cx, cy, OUTFLOW) > 1.4)
    st = (np.abs(cx - STAIR[0]) < 2.4) & (cy < STAIR[1] + .5) & (cy > STAIR[1] - STAIR[2] * STAIR[4] - .8)
    sel = (edge | crag) & (dry | (H < 1.5)) & ~st
    sel &= ~((np.abs(cx) < 12.6) & (cy > -8.6) & (cy < 11.4))
    sel &= (r < .925) | (np.hypot(cx - ISLET[0], cy - ISLET[1]) < ISLET[2] + 1.7)
    sel |= np.hypot(cx - ISLET[0], cy - ISLET[1]) < ISLET[2] + 1.7
    # crag columns break off in clumps, so neighbours share ledges
    gx, gy = cx / 2.7, cy / 2.7
    q = np.stack([gx, gy, 0 * gx + .5], 1)
    i0 = np.floor(q).astype(np.int64)
    best, bx, by = np.full(len(cx), 9.0), cx.copy(), cy.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            a_, b_ = i0[:, 0] + dx, i0[:, 1] + dy
            px, py = a_ + .1 + .8 * _hash(a_, b_, 0 * a_, 5), b_ + .1 + .8 * _hash(a_, b_, 0 * a_, 6)
            dd = np.hypot(px - gx, py - gy)
            k = dd < best
            best, bx, by = np.where(k, dd, best), np.where(k, px * 2.7, bx), np.where(k, py * 2.7, by)
    Hc = height(bx, by)
    H = np.where(crag & (Hc > 10), Hc + (H - Hc) * np.interp(H, [12, 34], [.2, .62]), H)
    x, y, H, lo, r, crag = cx[sel], cy[sel], H[sel], lo[sel], r[sel], crag[sel]
    j = rg.random(len(x))
    top = H + np.where(crag, (j - .45) * np.interp(H, [10, 16, 40], [0, 1.0, 2.6]), np.where(H < 7.6, (j - .5) * .75, (j - .30) * .55))
    # keep the parapet low where people look over it
    top = np.minimum(top, np.where(np.abs(H - COURT) < .05, COURT + .32, 99))
    isl = np.hypot(x - ISLET[0], y - ISLET[1])
    top = np.where(isl < ISLET[2], 4.0 + (j - .5) * .04, np.where(isl < 9, H + (j - .5) * .5, top))
    sel2 = isl > ISLET[2] + 1.9
    outer = (r > .93) & sel2
    top = np.where(outer & (np.hypot(x - ISLET[0], y - ISLET[1]) > 9), top + (rg.random(len(x)) - .55) * 1.1, top)
    cols, snow = MB(), MB()
    a = np.arange(6) * TAU / 6 + math.pi / 6
    hexa = np.stack([np.cos(a), np.sin(a)], 1)
    for i in range(len(x)):
        z1 = top[i]
        z0 = min(lo[i] - 1.2, z1 - 1.0)
        if lo[i] < .6:
            z0 = -2.5
        k = rg.uniform(.93, .99) * R
        ox, oy = x[i], y[i]
        lean = np.array([x[i] - CRAG_C[0], y[i] - CRAG_C[1]]) * .012 if crag[i] else np.zeros(2)
        rings, z = [], z0
        jit = 1 + rg.normal(0, .035, 6)

        def ring(rad, zz, dx=0, dy=0):
            t = (zz - z0)
            p = hexa * (jit * rad)[:, None]
            return np.column_stack([p + [ox + dx + lean[0] * t, oy + dy + lean[1] * t], np.full(6, zz)])
        while z < z1 - .5:
            h = min(rg.uniform(.7, 1.9), z1 - z) if CFG["lod"] == 0 else z1 - z
            if z1 - z - h < .45:
                h = z1 - z
            dx, dy = rg.normal(0, .018, 2)
            s = rg.uniform(.965, 1.0)
            rings += [ring(k * s, z + h - .05, dx, dy), ring(k * s * .955, z + h, dx, dy)] if CFG["lod"] and rings else [ring(k * s, z, dx, dy), ring(k * s, z + h - .05, dx, dy), ring(k * s * .955, z + h, dx, dy)] if CFG["lod"] else [ring(k * s * .965, z, dx, dy), ring(k * s, z + .035, dx, dy), ring(k * s, z + h - .05, dx, dy),
                      ring(k * s * .955, z + h, dx, dy)]
            z += h
        if not rings:
            continue
        Pn = np.stack(rings, 1)
        rn = rg.random()
        for q in range(6):
            cols.grid(Pn[[q, (q + 1) % 6]], "basalt", False, rnd=rn)
        cols.fan(rings[-1], "basalt", center=rings[-1].mean(0) + [0, 0, rg.uniform(-.02, .06)])
        wv = float(winter(ox, oy))
        if z1 > 14 and ox < -3:
            wv = max(wv, .9)
        if wv > .55 and rg.random() < wv + .1:
            c = rings[-1].mean(0)
            t = rg.uniform(.16, .42) * wv
            sr = k * 1.02
            snow.lathe([(sr * .94, -.05), (sr * 1.03, .02), (sr * .99, t * .55), (sr * .72, t * .92), (0, t * 1.08)], 10, "snow",
                       T(*c) @ Rz(rg.random()), split=180, cap=False)
    return cols, snow


def rock(mb, c, r, seed=0, mat="stoned", seg=16, rings=11, squash=.75, rough=.45):
    """Weathered boulder."""
    th = np.linspace(.02, math.pi - .02, rings)
    ph = np.arange(seg) * TAU / seg
    n = np.stack([np.outer(np.cos(ph), np.sin(th)), np.outer(np.sin(ph), np.sin(th)), np.outer(np.ones(seg), np.cos(th))], -1)
    k = 1 + rough * fbm(n * 1.1 + seed * 7.7, 4, seed)[..., None]
    # flatten a few planes for a split-stone look
    rg = np.random.default_rng(seed)
    for _ in range(5):
        d = norm(rg.normal(size=3))
        k = np.minimum(k, (rg.uniform(.72, .95) / np.maximum((n @ d), .3))[..., None])
    r = np.broadcast_to(np.asarray(r, float), (3,))
    P = n * k * r * [1, 1, squash] @ Rz(seed * 1.3)[:3, :3].T + np.asarray(c, float)
    mb.grid(P, mat, True, close_u=True, flip=True)
    return mb


# ------------------------------------------------------------------ ground surface
def ground(res=.30):
    m = MB()
    xs = np.arange(-AX - 1, AX + 1, res)
    ys = np.arange(-BY - 20, BY + 1, res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = height(X, Y)
    bump = fbm(P3(X, Y, .9), 4, 9)
    fine = fbm(P3(X, Y, 3.1), 2, 4)
    dh = np.minimum(np.abs(X), 99)
    hall = np.maximum(np.abs(X) - 13.4, np.abs(Y - 1) - 11.2)
    pag = np.maximum(np.abs(X - PAG_C[0]), np.abs(Y - PAG_C[1])) - 5.6
    gate = np.maximum(np.abs(X - GATE_C[0]) - 5.8, np.abs(Y - GATE_C[1]) - 8.5)
    gard = np.maximum(np.abs(X - GARDEN[0]) - GARDEN[2], np.abs(Y - GARDEN[1]) - GARDEN[3])
    paved = np.minimum.reduce([hall, pag, gate, gard - .2] + [dpath(X, Y, p) - 1.15 for p in PATHS])
    level = np.minimum.reduce([np.abs(Z - COURT), np.abs(Z - PAG_Z), np.abs(Z - GATE_Z) + 9 * (np.hypot(X - GATE_C[0], Y - GATE_C[1]) > 9)])
    mossy = np.maximum(smooth(.0, 1.6, paved + bump * .8), smooth(.02, .3, level))
    water = np.minimum.reduce([ell(X, Y, POND), ell(X, Y, POOL), dpath(X, Y, STREAM) - 1, dpath(X, Y, OUTFLOW) - 1.3])
    soft = smooth(-.1, .8, water)
    crag = Z > 11.8
    Z = Z + mossy * soft * (np.maximum(bump, -.3) * .42 + .10 + fine * .05) - .05 * (1 - mossy)
    Z = Z - .24 * smooth(8.0, 7.0, Z) * smooth(8.2, 9.2, np.hypot(X - GATE_C[0], Y - GATE_C[1])) * soft * (np.hypot(X - ISLET[0], Y - ISLET[1]) > 6)
    from scipy.ndimage import minimum_filter
    Z = Z - .38 * smooth(.6, 1.3, Z - minimum_filter(Z, 7)) * (Z < 8.0) - .20 * smooth(.6, 1.3, Z - minimum_filter(Z, 5)) * (Z >= 8.0)
    isl = np.hypot(X - ISLET[0], Y - ISLET[1]) < 9
    rim = (rho(X, Y) > .93) | isl
    V = np.stack([X, Y, Z], -1)
    nx, ny = X.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    zf = Z.ravel()[F]
    flat = (zf.max(1) - zf.min(1)) < .55
    live = flat & ~rim.ravel()[F].any(1) & (zf.min(1) > .35) & ~(crag.ravel()[F].any(1) & (X.ravel()[F].min(1) < 5))
    mo, wt = mossy.ravel()[F].mean(1), water.ravel()[F].mean(1)
    kind = np.where(wt < .1, 2, np.where(mo > .42, 1, 0))
    Vf = V.reshape(-1, 3)
    for k, mat in enumerate(("gravel", "moss", "soil")):
        f = F[live & (kind == k)]
        if len(f):
            u, inv = np.unique(f, return_inverse=True)
            P = Vf[u]
            m.add(P, inv.reshape(-1, 4), mat, P[inv.reshape(-1, 4)][..., :2].copy(), True)
    return m


def hex_paving(m, pts, w, z, R=.36, mat="stone", seed=0):
    """Path of hexagonal flagstones along a polyline."""
    pts = np.asarray(pts, float)
    x0, y0 = pts.min(0) - w
    x1, y1 = pts.max(0) + w
    a = np.arange(6) * TAU / 6 + math.pi / 6
    rg = np.random.default_rng(seed)
    dx, dy = math.sqrt(3) * R, 1.5 * R
    for j in range(int((y1 - y0) / dy) + 1):
        for i in range(int((x1 - x0) / dx) + 1):
            x, y = x0 + (i + .5 * (j % 2)) * dx, y0 + j * dy
            if dpath(x, y, pts) < w / 2:
                p = np.stack([np.cos(a), np.sin(a)], 1) * R * .95
                m.extrude(p, .20, mat, T(x, y, z - .06 + rg.uniform(-.012, .012)), bevel=.022)


def raked_garden(m, z):
    """Raked gravel with rings around the stones."""
    cx, cy, hx, hy = GARDEN
    rocks = [(-2.6, 1.3, .95, .70, 1.5), (-1.55, .65, .55, .5, .6), (-3.3, .35, .45, .45, .45),
             (2.5, -1.6, .85, 1.05, .85), (3.3, -.95, .4, .4, .5), (1.0, 2.5, .5, .42, .75), (.3, -2.5, .38, .5, .35)]
    res = .036 if CFG["lod"] == 0 else .075
    X, Y = np.meshgrid(np.arange(-hx, hx + res, res), np.arange(-hy, hy + res, res), indexing="ij")
    d = np.full(X.shape, 9.0)
    for x, y, rx, ry, _ in rocks:
        d = np.minimum(d, (np.hypot((X - x) / rx, (Y - y) / ry) - 1) * min(rx, ry))
    per = .21
    wob = .10 * np.sin(X * .9)
    lines = np.sin((Y + wob) * TAU / per)
    rings = np.sin(d * TAU / per)
    k = smooth(1.05, 1.15, d)
    Z = (.026 * (lines * k + rings * (1 - k))) * smooth(0, .12, np.minimum(hx - np.abs(X), hy - np.abs(Y)))
    P = np.stack([X + cx, Y + cy, Z + z + .05], -1)
    m.grid(P, "gravel", True, uv=P[..., :2])
    for i, (x, y, rx, ry, h) in enumerate(rocks):
        rock(m, (cx + x, cy + y, z + h * .30), (rx * 1.05, ry * 1.05, h), 20 + i, "stoned", squash=1.0, rough=.35)
        m.lathe([(rx * 1.25, .03), (rx * .9, .13), (0, .2)], 18, "moss", T(cx + x, cy + y, z) @ S(1, ry / rx, 1), split=180, cap=False)
    # kerb of cut granite
    for sx, sy, L, ax in ((0, -1, hx, 0), (0, 1, hx, 0), (-1, 0, hy, 1), (1, 0, hy, 1)):
        n = int(2 * L / 1.1)
        for i in range(n):
            t = -L + (i + .5) * 2 * L / n
            c = (cx + (t if ax == 0 else sx * (hx + .14)), cy + (t if ax == 1 else sy * (hy + .14)), z + .04)
            s = (2 * L / n - .015, .28, .30) if ax == 0 else (.28, 2 * L / n - .015, .30)
            m.box(c, s, "stone", bevel=.025)


# ------------------------------------------------------------------ water
def waters():
    m = MB()

    def pool(c, z, k=1.12):
        a = np.arange(64) * TAU / 64
        m.fan(np.stack([c[0] + np.cos(a) * c[2] * k, c[1] + np.sin(a) * c[3] * k, 0 * a + z], 1), "water")
    pool(POND, 8.78)
    pool(POOL, 2.86)

    def strip(pts, w, z0, z1):
        pts = np.asarray(pts, float)
        t = np.linspace(0, 1, 40)
        s = np.linspace(0, 1, len(pts))
        c = np.stack([np.interp(t, s, pts[:, i]) for i in range(2)], 1)
        n = norm(np.gradient(c, axis=0))[:, ::-1] * [-1, 1]
        z = z0 + (z1 - z0) * t
        P = np.stack([np.column_stack([c + n * w, z]), np.column_stack([c - n * w, z])], 1)
        m.grid(P, "water", True, flip=True)
    strip(STREAM[:-1], 1.25, 8.775, 8.72)
    strip(OUTFLOW[:-1], 1.5, 2.85, 2.78)

    def fall(x, y0, z0, z1, w, throw, dx=0.0, n=30, lay=3):
        """Curved sheet of falling water, a few layers deep."""
        for q in range(lay):
            t = np.linspace(0, 1, n)
            u = np.linspace(-1, 1, 15)
            y = y0 - throw * (1.0 - .16 * q) * np.sqrt(t)
            z = z0 + (z1 - z0) * t ** 1.15
            ww = w * (1 - .10 * q) * (1 + .22 * t)
            U, TT = np.meshgrid(u, t, indexing="ij")
            wob = .10 * fbm(np.stack([U * 3, TT * 4 + q, 0 * U], -1), 3, q)
            P = np.stack([x + dx * t[None] + U * ww[None], y[None] + wob - .05 * U ** 2, np.broadcast_to(z, U.shape)], -1)
            m.grid(P, "fall", True, uv=np.stack([TT * (z0 - z1) * .5 + q * 3, U * w], -1))
    fall(-16.6, 12.6, 24.5, 8.8, 1.0, 1.8, -.2)
    fall(-14.0, -9.0, 8.74, 2.9, .95, 1.5, .1)
    # the outflow slides over the shell rim
    from scipy.spatial import cKDTree
    rv = np.concatenate([b.V for b in rim().b])
    rv = rv[(np.abs(rv[:, 0] + 13.7) < 4) & (rv[:, 1] < -24)]
    yy, uu = np.linspace(-26.2, -34.2, 40), np.linspace(-1, 1, 17)
    U, Y = np.meshgrid(uu, yy, indexing="ij")
    X = -13.7 + U * (1.25 + .35 * (-26.2 - Y) / 8)
    dd, ii = cKDTree(rv[:, :2]).query(np.stack([X, Y], -1), k=5)
    Zr = rv[ii, 2].max(-1)
    from scipy.ndimage import gaussian_filter
    Zr = np.maximum(gaussian_filter(Zr, 1.6) + .16 - .10 * U ** 2, .03)
    m.grid(np.stack([X, Y, Zr], -1), "fall", True, uv=np.stack([-Y * .5, U * 1.3], -1), flip=True)
    # spray and foam
    rg = np.random.default_rng(5)
    for x, y, z, r, n in ((-16.8, 10.9, 8.85, 1.0, 40), (-13.9, -10.7, 2.95, 1.1, 40), (-13.7, -34.0, .06, 1.7, 60)):
        for _ in range(n):
            q = rg.normal(0, 1, 2) * r * .55
            m.blob((x + q[0], y + q[1] * .7, z + abs(rg.normal(0, .05))), rg.uniform(.05, .20) * np.array([1, 1, .55]), "snow", 8, 5)
    return m


# ------------------------------------------------------------------ the turtle itself
def _voro(P, seed=0, jit=.42):
    """F1, F2 distances to jittered lattice points."""
    i = np.floor(P).astype(np.int64)
    f = P - i
    b1 = np.full(len(P), 9.0)
    b2 = b1.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                a, b, c = i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz
                o = np.stack([_h(a, b, c, seed), _h(a, b, c, seed + 1), _h(a, b, c, seed + 2)], 1)
                d = np.linalg.norm(np.array([dx, dy, dz]) + .5 + (o - .5) * 2 * jit - f, axis=1)
                b2 = np.where(d < b1, b1, np.minimum(b2, d))
                b1 = np.minimum(b1, d)
    return b1, b2


def _h(a, b, c, s):
    from meshkit import _hash
    return _hash(a, b, c, s)


def hide(V, N, scale, depth=.10, rough=.10):
    """Press a tortoise-scale pattern and weathering into a surface."""
    warp = np.stack([fbm(V * .5 + k * 9, 2, k) for k in range(3)], 1) * .5
    b1, b2 = _voro(V / scale + warp, 3)
    e = b2 - b1
    dome = smooth(.02, .22, e) * (.55 + .45 * (1 - np.clip(b1, 0, 1)))
    w = fbm(V * .55, 5, 8) * rough * 1.8 + fbm(V * 2.6, 4, 12) * rough * .5
    return V + N * (depth * (dome - .6) + w)[:, None]


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def head(res=.13):
    if CFG["lod"]:
        res *= 1.7
    """Head and neck from smooth-blended solids. Facing -Y, turned a little toward +X."""
    from skimage.measure import marching_cubes
    lo, hi = np.array([-9.0, -52.5, -3.2]), np.array([11.0, -24.0, 9.5])
    n = ((hi - lo) / res).astype(int)
    ax = [lo[k] + np.arange(n[k]) * res for k in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)

    def ellip(p, c, r):
        q = (p - np.array(c, np.float32)) / np.array(r, np.float32)
        k = np.sqrt((q * q).sum(-1))
        return (k - 1) * min(r) * (.6 + .4 * np.minimum(k, 1))
    d = np.full(G.shape[:3], 50.0, np.float32)
    nk = np.array([(0, -25, -1.6, 3.7), (0, -28.5, -1.1, 3.45), (.1, -31.5, -.1, 3.1), (.5, -34.5, 1.4, 2.8), (1.1, -37.4, 3.0, 2.65)])
    for a, b in zip(nk[:-1], nk[1:]):
        e = b[:3] - a[:3]
        t = np.clip(((G - a[:3]) @ e) / (e @ e), 0, 1)
        q = np.linalg.norm(G - a[:3] - t[..., None] * e, axis=-1) - (a[3] + (b[3] - a[3]) * t)
        d = smin(d, q, 1.0)
    # head space: +Y forward (snout), symmetric in X
    yaw = math.radians(16)
    C = np.array([1.9, -41.0, 4.0])
    fw = np.array([math.sin(yaw), -math.cos(yaw), 0])
    rt = np.array([math.cos(yaw), math.sin(yaw), 0])
    Q = G - C
    L = np.stack([Q @ rt, Q @ fw, Q[..., 2]], -1).astype(np.float32)
    A = L.copy()
    A[..., 0] = np.abs(A[..., 0])
    s = ellip(L, (0, -.3, .35), (2.60, 3.7, 2.55))
    s = smin(s, ellip(L, (0, 2.4, -.10), (1.90, 2.7, 1.80)), .9)
    s = smin(s, ellip(L, (0, 4.20, -.50), (1.00, 1.15, 1.25)), .7)      # beak
    s = smin(s, ellip(L, (0, 4.95, -1.30), (.46, .50, .88)), .40)       # hooked tip
    s = smin(s, ellip(L, (0, .9, -1.75), (1.90, 3.0, .95)), .5)       # jaw
    s = smin(s, ellip(A, (1.55, .9, 1.62), (.80, 1.30, .34)), .5)     # brow
    s = smin(s, ellip(A, (1.95, -.8, -.75), (.95, 1.6, 1.10)), .8)      # cheek
    s = smin(s, ellip(L, (0, -2.4, 1.35), (2.0, 2.5, 1.20)), 1.0)       # crown
    # mouth line, lifting at the corners
    y = L[..., 1]
    mz = -1.45 + .055 * (y - 3.2) ** 2 * (y < 3.2) - .50 * smooth(3.7, 5.0, y)
    slot = np.maximum(np.abs(L[..., 2] - mz) - .10, y - 4.35)
    s = np.maximum(s, -np.maximum(np.maximum(slot, -(y + .9)), -(s + .60)))
    # large eye behind heavy, drooping lids
    ec = np.array([2.02, 1.42, .55], np.float32)
    E = A - ec
    er = np.sqrt((E * E).sum(-1))
    s = smin(s, er - 1.17, .30)
    ew = np.array([.88, .47, -.06]) / np.linalg.norm([.88, .47, -.06])      # the way the eye looks, with its own right and up
    eu = np.array([-ew[1], ew[0], 0]) / np.hypot(ew[0], ew[1])
    ev = np.cross(eu, ew) * np.sign(np.cross(eu, ew)[2])
    u_, v_, w_ = E @ eu, E @ ev, E @ ew
    lid = np.hypot(u_ / .88, v_ / np.where(v_ > 0, .58, .50)) - 1
    cut = np.maximum(np.maximum(lid * .5, er - 1.6), -w_)
    s = np.maximum(s, -cut)
    # nostrils
    N0 = A - np.array([.34, 4.95, .02], np.float32)
    s = np.maximum(s, -(np.sqrt((N0 * N0 * np.array([1, .3, 1])).sum(-1)) - .16))
    d = smin(d, s, 1.3)
    V, F, Nn, _ = marching_cubes(d, 0.0, spacing=(res,) * 3)
    V = V + lo
    A, B_, C_ = (V[F[:, k]] - V.mean(0) for k in range(3))
    if np.sum(A * np.cross(B_, C_)) < 0:         # signed volume: faces must look outward
        F = F[:, ::-1]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    Nn = norm(Nn) * (1 if np.sum(norm(Nn)[F[:, 0]] * fn) > 0 else -1)
    # keep the lids and mouth cleaner than the rest of the hide
    LV = np.stack([(V - C) @ rt, (V - C) @ fw, V[:, 2] - C[2]], 1)
    AV = LV * [1, 1, 1]
    AV[:, 0] = np.abs(AV[:, 0])
    near = 1 - smooth(1.1, 1.9, np.linalg.norm(AV - ec, axis=1))
    snout = smooth(2.8, 4.4, LV[:, 1])
    k = np.clip(1 - .85 * near - .72 * snout, .12, 1)
    sc = AV.copy()
    b1, b2 = _voro(sc / 1.75 + .20 * np.stack([fbm(sc * .6 + q * 9, 2, q) for q in range(3)], 1), 5, .36)
    f1, f2 = _voro(V / .62, 9, .40)
    hd = smooth(-3.6, -1.6, LV[:, 1])                       # plates on the head, pebbled folds on the neck
    plate = smooth(.02, .15, b2 - b1) * (.70 + .30 * (1 - b1)) - .75
    peb = smooth(.02, .20, f2 - f1) - .7
    fold = np.sin(LV[:, 1] * 3.6 + .5 * np.sin(V[:, 0] * .9) + .35 * V[:, 2])
    w = fbm(V * .7, 4, 8) * .10 + fbm(V * 3.0, 3, 12) * .030
    disp = hd * .34 * plate + (1 - hd) * (.10 * peb + .13 * fold) + w
    disp = disp * (1 - .75 * smooth(-1.0, -1.9, LV[:, 2]) * smooth(-2.5, -.5, LV[:, 1]))
    V2 = V + Nn * disp[:, None]
    V = V + (V2 - V) * k[:, None]
    m = MB()
    m.add(V, F, "turtle", V[F][..., :2], True)
    t = np.linspace(0, TAU, 57)
    ring12 = np.stack([np.cos(np.arange(12) * TAU / 12), np.sin(np.arange(12) * TAU / 12)], 1)
    for sx in (-1, 1):
        w3 = lambda q: rt * sx * q[0] + fw * q[1] + np.array([0, 0, q[2]])
        c = C + w3(ec)
        out = norm(w3(ew))
        m.blob(c, .97, "eye", 40, 28)
        m.blob(c + out * .44, .60, "black", 32, 24)
        m.blob(c + norm(w3(ew * 1.0 + ev * .20 + eu * .24)) * 1.015, .06, "snow", 10, 8)
        # lids: smooth rims laid on the eyeball, the upper one heavy, and a fold above it
        for lo_, hi_, U_, up, dn, R_, r_ in ((0, TAU, .84, .50, .43, 1.04, .15), (.10 * math.pi, .90 * math.pi, 1.02, .80, .5, 1.02, .15), (1.15 * math.pi, 1.85 * math.pi, 1.0, .5, .74, 1.03, .11)):
            q = lo_ + (hi_ - lo_) * t / TAU
            uu, vv = U_ * np.cos(q), np.where(np.sin(q) > 0, up, dn) * np.sin(q)
            ww = np.sqrt(np.maximum(R_ * R_ - uu * uu - vv * vv, .02))
            P = np.stack([c + w3(eu * i + ev * j + ew * k_) for i, j, k_ in zip(uu, vv, ww)])
            rad = r_ * (.62 + .38 * np.abs(np.sin(q)) + .28 * np.clip(np.sin(q), 0, 1)) if lo_ == 0 else r_ * np.sin(np.pi * t / TAU) ** .6 + .02
            m.sweep(P, ring12, "turtle", out, True, lo_ != 0, rad[:, None])
    anchor = C + fw * -2.2 + np.array([0, 0, 2.45])
    k, o = 1.42, np.array([0, -27.0, .2])                   # scale up about the neck root
    g = lambda q: (q - o) * k + o + np.array([0, 2.0, .3])
    m.warp(g)
    return m, g(anchor)


def limb(m, pts, scale=1.2, n=70, seg=44, depth=.13):
    if CFG["lod"]:
        n, seg = int(n * .62), int(seg * .6)
    """Flipper lofted along (x, y, z, half width, half thickness) stations."""
    pts = np.asarray(pts, float)
    t = np.linspace(0, len(pts) - 1, n)
    C = spline(pts, 12, 180, closed=False)
    C = np.stack([np.interp(t * 12, np.arange(len(C)), C[:, k]) for k in range(5)], 1)
    c, w, h = C[:, :3], C[:, 3], C[:, 4]
    f = norm(np.gradient(c, axis=0))
    x = norm(np.cross(f, [0, 0, 1.0]))
    z = np.cross(x, f)
    a = np.arange(seg) * TAU / seg
    ca, sa = np.cos(a), np.sin(a)
    lead = (1 if pts[0][0] > 0 else -1)
    foil = .62 + .38 * ca * lead * (-1 if pts[1][1] < 0 else 1)          # thick leading edge, thin trailing edge
    P = c[:, None] + x[:, None] * (ca[None] * w[:, None])[..., None] \
        + z[:, None] * (np.sign(sa) * np.abs(sa) ** .8 * h[:, None] * foil)[..., None]
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = norm(np.cross(du, dv))
    N *= np.sign(np.sum(N * (P - c[:, None]), -1, keepdims=True).mean())
    V = hide(P.reshape(-1, 3), N.reshape(-1, 3), scale, depth, .10).reshape(P.shape)
    V[:, 0] = V[:, 0]
    m.grid(V, "turtle", True, close_v=True, uv=None)
    return m


def flippers():
    m = MB()
    for s in (-1, 1):
        limb(m, [(s * 29, -11, -.9, 7.5, 2.7), (s * 36, -15.5, -.35, 7.4, 2.2), (s * 43, -19.0, .0, 7.0, 1.6), (s * 50, -19.5, .1, 6.0, 1.15),
                 (s * 57, -16.0, -.05, 4.4, .85), (s * 62.5, -9.5, -.3, 2.4, .6), (s * 65, -4.5, -.6, .15, .1)], 2.1, depth=.26)
        limb(m, [(s * 25, 17, -.9, 6.6, 2.4), (s * 31, 24, -.35, 6.0, 1.7), (s * 36, 31, -.05, 4.9, 1.15), (s * 38.5, 38, -.2, 3.1, .75),
                 (s * 39, 43, -.6, .15, .1)], 1.8, depth=.2)
    limb(m, [(0, 26, -.4, 3.6, 2.2), (0, 32, .3, 2.6, 1.8), (.8, 37, .6, 1.7, 1.2), (2.2, 41, .5, .9, .7), (3.6, 44, .1, .1, .08)], 1.1)
    return m


def rim(n=26, A=None, B=None, c0=(0, 0), k=1.0, r0=.885, dr=.205, lip=3.5):
    """Marginal scutes: the ring of big overlapping plates that edges the shell."""
    m = MB()
    A, B = A or AX, B or BY
    nu, nt = (38, 34) if k == 1 else (22, 20)
    if CFG["lod"]:
        nu, nt = nu // 2, nt // 2
    rg = np.random.default_rng(8)
    ex = 2 / PW
    for i in range(n):
        tc = (i + .5) * TAU / n - math.pi / 2
        u = np.linspace(-1, 1, nu)
        th = tc + u * math.pi / n * .985
        t = np.concatenate([np.linspace(0, 1, nt), [1.0, 1.0]])
        U, TT = np.meshgrid(u, t, indexing="ij")
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        bx, by = A * np.sign(c) * np.abs(c) ** ex, B * np.sign(s) * np.abs(s) ** ex
        r = r0 + dr * TT + .020 * (1 - U ** 2) * TT + rg.uniform(-.006, .006)
        X, Y = bx * r, by * r
        w = np.hypot(np.gradient(bx[:, 0]), np.gradient(by[:, 0])).sum() * r / 2
        L = dr * np.hypot(bx, by)
        e = 1 / k * np.minimum((1 - np.abs(U)) * w, np.minimum(1 - TT, TT + .3) * L)
        front = np.exp(-(X / 8.5 / k) ** 2) * (Y < 0)
        back = np.exp(-(X / 6 / k) ** 2) * (Y > 0)
        notch = np.exp(-((X + 13.7) / 2.2) ** 2) * (Y < 0) * (k == 1)
        zi = lip + 2.3 * front + .9 * back - 1.6 * notch + rg.uniform(-.25, .25)
        Z = zi * (1 - TT ** 1.9) - .30 * TT + 2.0 * front * TT
        Z = Z + .42 * smooth(0, .55, e) + .55 * (1 - U ** 2) * smooth(0, .6, TT) * (1 - .5 * TT)
        ring = np.sin(np.minimum(e, 2.6) * TAU / .62)
        Z = Z + .055 * ring * smooth(.3, .8, e) * smooth(3.0, 2.2, e)
        p = np.stack([X, Y, Z], -1)
        Z = Z + fbm(p * .45, 5, 3) * .30 + fbm(p * 2.2, 4, 6) * .07
        Z, X, Y = Z * k, X + c0[0], Y + c0[1]
        Z[:, -2] -= .75
        Z[:, -1] -= 3.0
        P = np.stack([X, Y, Z], -1)
        P[:, 0, 2] -= 1.2
        m.grid(P, "turtle", True, flip=True)
        for q in (0, -1):                                    # cut faces between plates
            low = P[q].copy()
            low[:, 2] -= 1.1
            m.grid(np.stack([P[q], low], 0), "turtle", True, flip=q == -1)
    return m


def child():
    """The islet: a young turtle swimming beside its mother. The bridge lands on its back."""
    m = MB()
    cx, cy, r = ISLET
    m.merge(rim(14, 5.6, 5.4, (cx, cy), .42, .80, .30, 4.6))
    h, _ = head(.17)
    yaw = math.radians(20)
    h.warp(lambda V: (V - [0, -25, 0]) * .33)
    m.merge(h, T(cx + 4.4 * math.sin(yaw), cy - 4.4 * math.cos(yaw), .75) @ Rz(yaw))
    for s in (-1, 1):
        limb(m, [(cx + s * 4.0, cy - 2.6, -.2, 1.7, .7), (cx + s * 6.0, cy - 4.0, .0, 1.6, .5), (cx + s * 8.0, cy - 4.2, .05, 1.3, .35),
                 (cx + s * 9.8, cy - 3.0, -.05, .8, .22), (cx + s * 10.8, cy - 1.6, -.2, .06, .05)], .8, 36, 28, .07)
        limb(m, [(cx + s * 3.6, cy + 3.0, -.2, 1.4, .6), (cx + s * 5.2, cy + 4.6, .0, 1.2, .4), (cx + s * 6.3, cy + 6.2, -.05, .7, .22),
                 (cx + s * 6.8, cy + 7.3, -.2, .06, .05)], .8, 26, 24, .06)
    return m

"""Joinery: columns, bracket sets, wall bays, windows, doors, railings, stairs, lanterns.

Wall pieces are modelled in a side frame: X along the wall, Y outwards, Z up.
"""
import math
import numpy as np
from meshkit import *
from roof import kaerumata, wind_bell

HOOKS = []            # where hanging lanterns ended up, for the real-time light bake
SIDE = {"N": 0, "W": math.pi / 2, "S": math.pi, "E": -math.pi / 2}


def side(f, cx=0, cy=0, off=0.0, z=0.0):
    """Matrix from side frame to world; off is the wall's distance from the centre."""
    return T(cx, cy, z) @ Rz(SIDE[f]) @ T(0, off, 0)


# ------------------------------------------------------------------ columns
def column(mb, p, h, r=.24, mat="verm", base=True, bands=True, seg=20):
    p = np.asarray(p, float)
    if base:
        mb.lathe([(r * 1.75, -.10), (r * 1.75, .02), (r * 1.6, .07), (r * 1.28, .10), (r * 1.22, .16)], 20, "stone", T(*p))
    z = np.linspace(0, 1, 7)
    rr = r * (1 - .10 * z ** 2) * (1 - .10 * smooth(.93, 1, z))
    mb.lathe(np.stack([rr, .14 * base + z * (h - .14 * base)], 1), seg, mat, T(*p), split=60)
    if bands:
        for a, b in ((.16, .30), (h - .34, h - .24)):
            mb.lathe([(r * 1.03, a), (r * 1.05, a + .02), (r * 1.05, b - .02), (r * 1.03, b)], seg, "gold", T(*p), cap=False)


# ------------------------------------------------------------------ bracket sets
def block(mb, c, w, h, mat, d=None, M=None):
    """Bearing block (masu): straight upper half, tapered lower half."""
    d = d or w
    c = np.asarray(c, float)
    R = []
    for k, z in ((.70, 0), (.80, h * .22), (1.0, h * .45), (1.0, h)) if CFG["lod"] == 0 else ((.70, 0), (1.0, h * .45), (1.0, h)):
        x, y = w / 2 * k, d / 2 * k
        R.append(np.array([(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]) + c)
    P = np.stack(R, 1)
    if M is not None:
        P = P @ M[:3, :3].T + M[:3, 3]
    rn = RNG.random()
    for i in range(4):
        mb.grid(P[[i, (i + 1) % 4]], mat, False, rnd=rn)
    if CFG["lod"] == 0:
        mb.ngon(P[:, -1], mat)
    mb.ngon(P[:, 0], mat, True)


def arm(mb, a, b, w, h, mat, tip="ochre"):
    """Bracket arm (hijiki) from a to b (bottom centre line), rounded lower ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    x = d / L
    M = frame((a + b) / 2, x, (0, 0, 1), np.cross(x, (0, 0, 1)))
    r = min(h * .95, L * .22)
    t = np.linspace(0, math.pi / 2, 5 if CFG["lod"] == 0 else 3)
    R = [(L / 2 - r + r * math.sin(q), h * .62 * (1 - math.cos(q))) for q in t] + [(L / 2, h)]
    R = np.array(R)
    poly = np.vstack([R, (R * [-1, 1])[::-1]])
    mb.extrude(poly, w, mat, M, bevel=.008)
    for s in (-1, 1):
        e = np.array([s * (L / 2 + .004), h * .80, 0, 1])
        c = (M @ e)[:3]
        mb.boxes([c], (.012, w * .98, h * .38), tip, 0, np.stack([x, np.cross((0, 0, 1), x), (0, 0, 1)], 1))


STEP = .42
BH = 1.18      # height of a bracket set, column top to eave purlin seat


def bracket(steps=3, corner=False, mat="verm"):
    """Three-step bracket set (mitesaki). Origin: top of the wall plate, wall centre line."""
    mb = MB()
    block(mb, (0, 0, 0), .50, .30, mat)
    ah, aw, bh = .19, .15, .15
    dirs = [np.array([0, 1.0, 0])]
    if corner:
        dirs = [np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([1.0, 1.0, 0])]
    z = .20
    # arms along the wall
    for ax in ([np.array([1.0, 0, 0])] if not corner else [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]):
        arm(mb, -ax * .60 + [0, 0, z], ax * .60 + [0, 0, z], aw, ah, mat)
        for q in (-.50, 0, .50):
            block(mb, ax * q + [0, 0, z + ah], .23, bh, mat)
    lv = z
    for k in range(1, steps + 1):
        for d in dirs:
            st = STEP * k
            arm(mb, -d * .35 + [0, 0, lv], d * (st + .11) + [0, 0, lv], aw, ah, mat)
            block(mb, d * st + [0, 0, lv + ah], .23, bh, mat)
            # cross arm carried on the step
            if abs(d[0]) + abs(d[1]) < 1.5:
                ax = np.array([d[1], d[0], 0])
                z2 = lv + ah + bh - .02
                if k < steps:
                    L = .52 if not corner else .44
                    arm(mb, d * st - ax * L + [0, 0, z2], d * st + ax * L + [0, 0, z2], aw, ah, mat)
                    for q in (-L + .10, 0, L - .10):
                        block(mb, d * st + ax * q + [0, 0, z2 + ah], .21, bh * .9, mat)
        lv += (BH - z - .15) / steps * .92
    # tail rafter (odaruki) with painted end
    for d in dirs:
        q = 1.0 if abs(d[0]) + abs(d[1]) < 1.5 else 1.0
        a, b = -d * .15 + [0, 0, 1.12], d * (STEP * steps + .42) * q + [0, 0, .62]
        mb.beam(a, b, .13, .17, mat)
        n = norm(b - a)
        mb.beam(b, b + n * .015, .132, .172, "ochre", bevel=0)
        block(mb, d * STEP * steps + [0, 0, .86], .23, BH - .86, mat)
    return mb


_BR = {}


def get_bracket(steps, corner):
    k = (steps, corner)
    if k not in _BR:
        _BR[k] = bracket(steps, corner)
    return _BR[k]


def bracket_row(mb, wx, wy, z, xs, ys, s=1.0, steps=3, infill="white", cx=0, cy=0, mids=True):
    """Bracket sets round a rectangular wall top. xs/ys: column lines (without corners) per side."""
    std, cor = get_bracket(steps, False), get_bracket(steps, True)
    for f, W, H, cols in (("S", wx, wy, xs), ("N", wx, wy, xs), ("E", wy, wx, ys), ("W", wy, wx, ys)):
        M = side(f, cx, cy, H, z)
        cols = sorted(cols)
        mb.merge(std, np.array([M @ T(c, 0, 0) @ S(s) for c in cols]))
        w = MB()
        # through ties and plaster between them
        for y, zz in ((0, .50), (0, .84), (STEP, .84)):
            w.beam((-W - y * s, y * s, zz * s + .09 * s), (W + y * s, y * s, zz * s + .09 * s), .13 * s, .17 * s, "verm")
        w.box((0, -.03, .60 * s), (2 * W, .05, 1.15 * s), infill, bevel=0)
        w.box((0, (STEP * .5) * s, 1.03 * s), (2 * W + STEP * s, STEP * s, .02), "board", bevel=0)
        w.box((0, (STEP * 1.5) * s, 1.05 * s), (2 * W + 2 * STEP * s, STEP * s, .02), "board", bevel=0)
        w.box((0, (STEP * 2.5) * s, 1.07 * s), (2 * W + 4 * STEP * s, STEP * s, .02), "board", bevel=0)
        # purlin carrying the rafters
        p = STEP * steps * s
        xx = np.linspace(-W - p - .25, W + p + .25, 41 if CFG["lod"] == 0 else 11)
        w.sweep(np.stack([xx, 0 * xx + p, 0 * xx + BH * s], 1), [(-.085 * s, 0), (.085 * s, 0), (.085 * s, .18), (-.085 * s, .18)], "verm")
        if mids:
            full = [-W] + cols + [W]
            for a, b in zip(full[:-1], full[1:]):
                if b - a > 1.5 * s:
                    kaerumata(w, ((a + b) / 2, .03, .0), (0, 1, 0), .74 * s)
        mb.merge(w, M)
    for sx in (-1, 1):
        for sy in (-1, 1):
            mb.merge(cor, T(cx + sx * wx, cy + sy * wy, z) @ S(sx * s, sy * s, s))


# ------------------------------------------------------------------ wall bays (side frame)
def plate(mb, x0, x1, y, z, h, w, mat="verm", ext=0.0):
    mb.beam((x0 - ext, y, z + h / 2), (x1 + ext, y, z + h / 2), w, h, mat)


def studs(mb, xs, y, z, r=.045, mat="gold"):
    for x in xs:
        mb.lathe([(r, 0), (r * .9, r * .35), (r * .45, r * .7), (0, r * .8)] if CFG["lod"] == 0 else [(r, 0), (r * .6, r * .6), (0, r * .8)], 6, mat, frame((x, y, z), (1, 0, 0), (0, 0, 1), (0, 1, 0)) @ S(1, 1, 1),
                 smooth=False, split=10, cap=False)


def renji(mb, x0, x1, z0, z1, y=.05, mat="green"):
    """Slatted window with diamond bars."""
    w = x1 - x0
    mb.box(((x0 + x1) / 2, y - .06, (z0 + z1) / 2), (w, .02, z1 - z0), "shoji", bevel=0)
    for z in (z0, z1):
        mb.box(((x0 + x1) / 2, y, z), (w + .16, .13, .11), "verm")
    for x in (x0, x1):
        mb.box((x, y, (z0 + z1) / 2), (.11, .13, z1 - z0), "verm")
    n = max(3, int(w / .125))
    xs = x0 + (np.arange(n) + .5) * w / n
    R = Rz(math.pi / 4)[:3, :3]
    mb.boxes(np.stack([xs, 0 * xs + y, 0 * xs + (z0 + z1) / 2], 1), (.055, .055, z1 - z0), mat, 0, R, 2)


def lattice(mb, x0, x1, z0, z1, y=.04, cell=.16, bar=.028, mat="black", glow="shoji", frame_mat="black", fr=.07):
    """Square lattice screen over lit paper."""
    w, h = x1 - x0, z1 - z0
    mb.box(((x0 + x1) / 2, y - .03, (z0 + z1) / 2), (w, .012, h), glow, bevel=0)
    nx, nz = max(2, round(w / cell)), max(2, round(h / cell))
    xs = x0 + np.arange(1, nx) * w / nx
    zs = z0 + np.arange(1, nz) * h / nz
    mb.boxes(np.stack([xs, 0 * xs + y, 0 * xs + (z0 + z1) / 2], 1), (bar, bar, h), mat)
    mb.boxes(np.stack([0 * zs + (x0 + x1) / 2, 0 * zs + y, zs], 1), (w, bar, bar), mat)
    for z in (z0 + fr / 2, z1 - fr / 2):
        mb.box(((x0 + x1) / 2, y + .005, z), (w, .06, fr), frame_mat)
    for x in (x0 + fr / 2, x1 - fr / 2):
        mb.box((x, y + .005, (z0 + z1) / 2), (fr, .06, h), frame_mat)


def panel_door(mb, x0, x1, z0, z1, y=.05, M=None, mat="redlac", rail="black"):
    """One leaf of a panelled door (sankarado) with lattice upper panel and gilt fittings."""
    d = MB()
    w, h = x1 - x0, z1 - z0
    xm = (x0 + x1) / 2
    d.box((xm, y - .015, (z0 + z1) / 2), (w, .03, h), mat, bevel=.004)
    fr = .10
    zz = [z0 + fr / 2, z0 + h * .30, z0 + h * .42, z1 - fr / 2]
    for z in zz:
        d.box((xm, y + .02, z), (w, .06, fr), rail)
    for x in (x0 + fr / 2, x1 - fr / 2):
        d.box((x, y + .02, (z0 + z1) / 2), (fr, .065, h), rail)
    d.box((xm, y + .02, (zz[0] + zz[1]) / 2), (fr * .8, .055, zz[1] - zz[0]), rail)
    # kikko crest in the middle panel, lattice above
    lattice(d, x0 + fr, x1 - fr, zz[2] + fr / 2, zz[3] - fr / 2, y + .02, .125, .02, rail, "shoji", rail, .03)
    for x in (x0 + fr / 2, x1 - fr / 2):
        for z in zz:
            d.box((x, y + .055, z), (fr * 1.05, .012, fr * 1.6), "gold", bevel=.004)
            studs(d, [x], y + .06, z, .028)
    studs(d, [xm], y + .035, (zz[1] + zz[2]) / 2 , .05)
    mb.merge(d, M)


def katomado(mb, xc, z0, w, h, y=.05):
    """Cusped 'flame' window."""
    H = [(.50, 0), (.47, .30), (.43, .55), (.40, .66), (.33, .74), (.22, .80), (.12, .885), (0, 1.0)]
    H = np.array(H) * [w, h]
    out = spline(np.vstack([H, (H[:-1] * [-1, 1])[::-1]]), 4, 60)
    inn = out * [.80, .90] + [0, .03 * h]
    M = frame((xc, y, z0), (1, 0, 0), (0, 0, 1), (0, -1, 0))
    n = len(out)

    def P(q, dy):
        return np.stack([xc + q[:, 0], np.full(n, y + dy), z0 + q[:, 1]], 1)
    ring = np.stack([P(out, 0), P(out, .10), P(inn, .10), P(inn, 0)], 1)
    mb.grid(ring, "black", False, close_u=True, flip=False)
    e = np.stack([P(out * [1.02, 1.01], .09), P(out * [1.02, 1.01], .115), P(out * [.95, .975] + [0, .008 * h], .115),
                  P(out * [.95, .975] + [0, .008 * h], .09)], 1)
    mb.grid(e, "gold", False, close_u=True)
    mb.ngon(P(inn, .01), "shoji", True)
    for x in np.linspace(-.32, .32, 6) * w:
        zt = np.interp(-abs(x) / w, -H[:, 0] / w * .8, H[:, 1] * .9 + .03 * h)
        mb.beam((xc + x, y + .04, z0), (xc + x, y + .04, z0 + zt), .025, .03, "black", up=(0, 1, 0), bevel=0)
    for z in np.linspace(.12, .72, 5) * h:
        x = np.interp(z, H[:, 1], H[:, 0]) * .8
        mb.beam((xc - x, y + .04, z0 + z), (xc + x, y + .04, z0 + z), .03, .025, "black", bevel=0)


# ------------------------------------------------------------------ railing
def giboshi(mb, p, r=.085, mat="bronze"):
    k = r / .085
    prof = np.array([(.086, 0), (.092, .02), (.092, .10), (.086, .12), (.066, .13), (.060, .15), (.085, .18), (.098, .225),
                     (.092, .27), (.065, .315), (.030, .345), (.010, .375), (0, .39)]) * k
    mb.lathe(prof, 14, mat, T(*p), split=50)


def koran(mb, pts, h=.85, mat="verm", post_every=2.2, closed=False, cap_mat="bronze", ends=True):
    """Railing with onion-finial posts along a polyline (z included)."""
    pts = np.asarray(pts, float)
    seg = list(zip(pts[:-1], pts[1:]))
    if closed:
        seg.append((pts[-1], pts[0]))
    done = set()
    for a, b in seg:
        d = b - a
        L = np.linalg.norm(d)
        n = max(1, int(round(L / post_every)))
        t = np.arange(n + 1) / n
        P = a + d * t[:, None]
        for q in P:
            k = tuple(np.round(q, 2))
            if k in done:
                continue
            done.add(k)
            mb.lathe([(.075, 0), (.075, h)], 12, mat, T(*q))
            giboshi(mb, q + [0, 0, h], .085, cap_mat)
        for z, w, hh in ((.10, .11, .11), (h * .52, .10, .055)):
            mb.beam(a + [0, 0, z], b + [0, 0, z], w, hh, mat)
        # round handrail
        mb.cyl(a + [0, 0, h * .88], b + [0, 0, h * .88], .05, .05, 10, mat)
        m = n * 3
        for q in a + d * ((np.arange(m) + .5) / m)[:, None]:
            mb.beam(q + [0, 0, .15], q + [0, 0, h * .52], .06, .06, mat, up=(0, 1, 0), bevel=0)
            block(mb, q + [0, 0, h * .55], .10, h * .26, mat)


def stairs(mb, w, n, rise, run, mat="deck", rails=True, side_mat="verm", stone=False):
    """Flight descending along +Y from the origin (top edge). Side frame."""
    for i in range(n):
        z = -(i + 1) * rise
        y = i * run
        if stone:
            mb.box((0, y + run / 2 + .02, z - .5 + rise), (w, run + .04, 1.0), mat, bevel=.02)
        else:
            mb.box((0, y + run / 2, z + rise - .04), (w, run + .05, .08), mat, bevel=.012)
            mb.box((0, y + run - .02, z + rise / 2 - .04), (w - .1, .03, rise), mat, bevel=0)
    H, L = n * rise, n * run
    if not stone:
        for sx in (-1, 1):
            mb.beam((sx * w / 2, -.1, -.12 + rise * .3), (sx * w / 2, L + .05, -H - .05 + rise * .3), .12, .34, side_mat)
    if rails:
        for sx in (-1, 1):
            koran(mb, [(sx * (w / 2 + .02), .0, .02), (sx * (w / 2 + .02), L + .05, -H)], .85, side_mat, post_every=9)


# ------------------------------------------------------------------ lanterns
def stone_lantern(mb, p, h=2.4, lit=True, snow=False):
    """Kasuga-type lantern, hexagonal throughout."""
    s = h / 2.4
    M = T(*p) @ S(s)
    L = lambda pr, seg=6, mat="stone", sm=False, sp=10, cap=True, ph=0: mb.lathe(pr, seg, mat, M, sm, ph, cap, sp)
    L([(.46, -.2), (.46, .10), (.40, .14)])
    L([(.36, .14), (.35, .20), (.28, .26), (.20, .30)], 12, sm=True, sp=40)
    L([(.145, .28), (.135, .80), (.165, .82), (.165, .90), (.135, .92), (.145, 1.30)], 16, sm=True, sp=30)
    L([(.20, 1.28), (.36, 1.42), (.38, 1.46), (.38, 1.54), (.30, 1.55)])
    # fire box: six posts, lit core
    L([(.215, 1.55), (.215, 1.90)], mat="paper" if lit else "stoned", cap=False)
    for k in range(6):
        a = k * TAU / 6
        c = np.array([.245 * math.cos(a), .245 * math.sin(a), 1.725])
        mb.box(c, (.07, .07, .35), "stone", M=M @ np.eye(4))
        a2 = a + TAU / 12
        if k % 3 != 1:
            q = np.array([.222 * math.cos(a2), .222 * math.sin(a2), 1.725])
            for dz in (-.13, .13):
                mb.box((0, 0, 0), (.05, .22, .09), "stone", M=M @ T(*(q + [0, 0, dz])) @ Rz(a2))
    L([(.28, 1.90), (.30, 1.93), (.52, 1.96), (.55, 2.02), (.36, 2.10), (.16, 2.22), (.10, 2.26)])
    for k in range(6):
        a = k * TAU / 6
        c = np.array([math.cos(a), math.sin(a), 0])
        path = np.array([c * .34 + [0, 0, 2.11], c * .50 + [0, 0, 2.03], c * .60 + [0, 0, 2.05], c * .62 + [0, 0, 2.13], c * .56 + [0, 0, 2.17]])
        q = path @ M[:3, :3].T + M[:3, 3]
        mb.tube(q, .035 * s, 6, "stone")
    L([(.10, 2.25), (.13, 2.28), (.09, 2.32), (.115, 2.38), (.10, 2.45), (.03, 2.54), (0, 2.57)], 12, sm=True, sp=40)
    if snow:
        L([(.54, 2.03), (.50, 2.09), (.36, 2.17), (.18, 2.28), (0, 2.31)], 12, "snow", True, 80, False)


def yukimi(mb, p, s=1.0):
    """Low snow-viewing lantern on curved legs."""
    M = T(*p) @ S(s)
    for k in range(3):
        a = k * TAU / 3 + .4
        c = np.array([math.cos(a), math.sin(a), 0])
        path = np.array([c * .22 + [0, 0, .62], c * .42 + [0, 0, .55], c * .55 + [0, 0, .30], c * .58 + [0, 0, -.1]])
        mb.tube(path @ M[:3, :3].T + M[:3, 3], .085 * s, 8, "stone")
    L = lambda pr, seg=6, mat="stone", sm=False, sp=10, cap=True: mb.lathe(pr, seg, mat, M, sm, 0, cap, sp)
    L([(.34, .58), (.42, .62), (.42, .70), (.30, .72)])
    L([(.23, .72), (.23, 1.0)], mat="paper", cap=False)
    for k in range(6):
        a = k * TAU / 6
        mb.box((.25 * math.cos(a), .25 * math.sin(a), .86), (.06, .06, .30), "stone", M=M)
    L([(.32, 1.0), (.90, 1.03), (.92, 1.08), (.60, 1.20), (.22, 1.32), (.12, 1.34)])
    L([(.10, 1.33), (.12, 1.38), (.08, 1.45), (0, 1.52)], 12, sm=True, sp=40)


def hanging_lantern(mb, p, s=1.0, drop=.35):
    """Hexagonal gilt-bronze lantern on a chain; p is the hook."""
    p = np.asarray(p, float)
    HOOKS.append((p - [0, 0, drop + .45 * s], s))
    mb.cyl(p, p - [0, 0, drop], .010, .010, 5, "bronze")
    M = T(*(p - [0, 0, drop + .78 * s])) @ S(s)
    L = lambda pr, seg=6, mat="bronze", sm=False, sp=10, cap=True: mb.lathe(pr, seg, mat, M, sm, 0, cap, sp)
    L([(.0, .0), (.10, .02), (.20, .06), (.24, .10), (.24, .14)])
    L([(.175, .14), (.175, .50)], mat="paper", cap=False)
    for k in range(6):
        a = k * TAU / 6
        mb.box((.20 * math.cos(a), .20 * math.sin(a), .32), (.028, .028, .38), "gold", M=M, bevel=0)
        a2 = a + TAU / 12
        for z in (.22, .32, .42):
            mb.box((0, 0, 0), (.012, .20, .016), "gold", M=M @ T(.176 * math.cos(a2), .176 * math.sin(a2), z) @ Rz(a2), bevel=0)
    L([(.22, .50), (.34, .52), (.35, .55), (.22, .62), (.08, .70), (.05, .74), (.03, .78), (0, .80)])


def paper_lantern(mb, p, r=.9, h=2.4, mat="redpaper", ribs=18):
    """Giant ribbed paper lantern (chochin); p is the top hook."""
    p = np.asarray(p, float)
    n = ribs * 2 + 1
    t = np.linspace(0, 1, n)
    z = -t * h
    prof = r * (1 - np.abs(2 * t - 1) ** 3.2 * .42) * (1 - .018 * (np.arange(n) % 2 == 0))
    P = np.stack([prof[::-1], z[::-1]], 1)
    mb.lathe(P, 32, mat, T(*(p - [0, 0, .22])), True, split=180, cap=False)
    k = r * .60
    for zz in (0, -h):
        mb.lathe([(k * .96, -.14), (k * 1.04, -.13), (k * 1.04, .13), (k * .96, .14)], 24, "black", T(*(p + [0, 0, zz - .22])))
        for q in (-.10, .10):
            mb.lathe([(k * 1.05, q - .02), (k * 1.07, q), (k * 1.05, q + .02)], 24, "gold", T(*(p + [0, 0, zz - .22])), cap=False)
    for a in np.arange(6) * TAU / 6:
        c = p + [k * 1.05 * math.cos(a), k * 1.05 * math.sin(a), -h - .22]
        mb.lathe([(.06, 0), (.045, .02), (0, .03)], 6, "gold", look(c, (0, 0, 1), (math.cos(a), math.sin(a), 0)) , smooth=False, cap=False)
    mb.cyl(p - [0, 0, h + .36], p - [0, 0, h + .62], .02, .02, 6, "gold")
    mb.lathe([(.05, 0), (.07, -.10), (.09, -.55), (.0, -.56)][::-1], 10, "redlac", T(*(p - [0, 0, h + .60])))
    mb.cyl(p - [0, 0, .10], p + [0, 0, .35], .03, .03, 6, "black")

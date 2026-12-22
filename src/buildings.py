"""The temple buildings. Each function returns a builder with its own origin at ground level."""
import math
import numpy as np
from meshkit import *
from roof import *
from timber import *

LIGHTS = []        # (building, xyz, power, colour, radius)


def ring_cols(mb, xs, ys, z, h, r, skip=(), **kw):
    X, Y = max(xs), max(ys)
    for x in xs:
        for y in ys:
            if (abs(x) == X or abs(y) == Y) and (x, y) not in skip:
                column(mb, (x, y, z), h, r, **kw)


def ties(mb, wx, wy, zs, w=.16, h=.24, mat="verm", ext=.35, y=0.0):
    """Horizontal ties right round a rectangular wall at each height in zs."""
    for z in zs:
        for f, W, H in (("S", wx, wy), ("N", wx, wy), ("E", wy, wx), ("W", wy, wx)):
            b = MB()
            b.beam((-W - ext, y, z), (W + ext, y, z), w, h, mat)
            mb.merge(b, side(f, off=H))


def wall_plate(mb, wx, wy, z, w=.44, h=.14, mat="verm"):
    for f, W, H in (("S", wx, wy), ("N", wx, wy), ("E", wy, wx), ("W", wy, wx)):
        b = MB()
        b.beam((-W - .34, 0, z + h / 2), (W + .34, 0, z + h / 2), w, h, mat)
        for sx in (-1, 1):
            b.beam((sx * (W + .34), 0, z + h / 2), (sx * (W + .35), 0, z + h / 2), w * .96, h * .9, "ochre", bevel=0)
        mb.merge(b, side(f, off=H))


def bay(mb, f, off, x0, x1, z0, z1, kind, r=.24):
    """Fill one wall bay in the side frame of face f."""
    b = MB()
    a, c = x0 + r * .8, x1 - r * .8
    w = c - a
    m = (a + c) / 2
    if kind != "open":
        b.box((m, -.02, (z0 + z1) / 2), (w, .10, z1 - z0), "white", bevel=0)
    zt = z1 - .55
    if kind == "door":
        h = (a, m, c)
        for i in range(2):
            panel_door(b, h[i] + .02, h[i + 1] - .02, z0 + .10, zt, .06)
        b.box((m, .05, zt + .07), (w, .16, .14), "verm")
        b.box((m, .05, z0 + .05), (w, .18, .10), "verm")
        lattice(b, a, c, zt + .14, z1 - .02, .04, .14, .024, "black", "shoji", "verm", .05)
    elif kind == "open":
        for sx, x in ((-1, a), (1, c)):         # leaves folded back against the reveals
            for q, dx in ((0, .0), (1, .16)):
                L = w * .25
                M = T(x + sx * -(.05 + dx), .12, 0) @ Rz(math.radians(90 - 12 * q) * (1 if sx < 0 else 1))
                panel_door(b, .02, L, z0 + .10, zt, .02, M)
        b.box((m, .05, zt + .07), (w, .16, .14), "verm")
        lattice(b, a, c, zt + .14, z1 - .02, .04, .14, .024, "black", "shoji", "verm", .05)
    elif kind == "renji":
        renji(b, a + .22, c - .22, z0 + 1.05, zt - .12)
    elif kind == "kato":
        katomado(b, m, z0 + .85, min(1.55, w * .72), zt - z0 - .90)
        b.box((m, .02, z0 + .80), (w, .12, .12), "verm")
    elif kind == "shitomi":
        lattice(b, a + .04, c - .04, z0 + .95, zt, .05, .19, .032, "black", "shoji", "verm", .08)
        lattice(b, a + .04, c - .04, z0 + .08, z0 + .90, .05, .19, .032, "black", "redlac", "verm", .08)
    elif kind == "plain":
        b.box((m, .02, z0 + (zt - z0) * .55), (w, .10, .16), "verm")
    if kind in ("renji", "kato", "plain"):
        b.box((m, .02, z0 + .10), (w, .12, .20), "verm")
    mb.merge(b, side(f, off=off))


# =================================================================== Buddha
def buddha(p, s=1.0, mat="goldleaf"):
    """Seated figure in meditation on a lotus, with a flame-edged boat-shaped halo, facing -Y."""
    b = MB()
    B = lambda c, r, sg=20, rg=14, M=None: b.blob(c, r, mat, sg, rg, M=M)
    # ---- lotus seat
    b.lathe([(1.25, 0), (1.25, .12), (1.05, .16), (1.05, .34), (1.18, .38), (1.18, .46)], 8, "black", smooth=False, split=10)
    b.lathe([(1.20, .455), (1.22, .47), (1.20, .485)], 8, "gold", smooth=False, split=10, cap=False)
    for k, (n, r, z) in enumerate(((16, .92, .54), (16, .90, .70), (14, .78, .82))):
        for i in range(n):
            a = (i + k * .5) * TAU / n
            M = T(r * math.cos(a), r * math.sin(a), z) @ Rz(a) @ Ry(-.55 if k else .9)
            b.blob(M[:3, 3], (.07, .19, .17), mat, 9, 7, M=M)
    b.lathe([(.80, .46), (.86, .80), (.84, .92)], 24, mat)
    # ---- body: solids whose front surface the robe folds follow
    solids = [((0, .05, 1.42), (.42, .27, .50)), ((0, .03, 1.72), (.47, .25, .27))]
    for c, r in solids:
        B(c, r, 28, 20)
    for sx in (-1, 1):
        B((sx * .42, -.16, 1.06), (.46, .30, .17), 24, 14, M=Rz(-sx * .35))
        B((sx * .20, -.44, 1.02), (.36, .15, .11), 20, 12, M=Rz(sx * .3))
        B((sx * .45, .05, 1.78), (.16, .17, .22))
        B((sx * .25, .045, 1.87), (.27, .16, .095), M=Ry(sx * .34))                          # slope from neck to shoulder
        B((sx * .53, .00, 1.52), (.12, .14, .34), M=Ry(sx * -.12))
        B((sx * .34, -.24, 1.27), (.30, .11, .10), M=Rz(sx * .75))
        # sleeve folds
        for k, z in enumerate((1.74, 1.62, 1.50, 1.38)):
            a = np.linspace(-2.45, -.70, 12)
            q = np.stack([.112 * np.cos(a), .136 * np.sin(a), .05 * np.cos(a * 1.4) - .02 * k], 1) * [sx, 1, 1]
            b.tube(np.array([sx * (.535 + .012 * k), .0, z]) + q, .012 * np.sin(np.linspace(.12, math.pi - .12, 12)) + .001, 6, mat)

    def front(x, z):
        y = np.full(np.shape(x), 9.0)
        for c, r in solids:
            q = 1 - ((x - c[0]) / r[0]) ** 2 - ((z - c[2]) / r[2]) ** 2
            y = np.minimum(y, np.where(q > 0, c[1] - r[1] * np.sqrt(np.maximum(q, 0)), 9.0))
        return y
    t = np.linspace(0, 1, 26)
    for k in range(9):                                    # robe falling from the left shoulder across the chest
        x = (.27 + .012 * k) * (1 - t) + (-.36 + .006 * k) * t
        z = 1.93 * (1 - t) + (1.60 - .075 * k) * t - (.10 + .030 * k) * np.sin(math.pi * t)
        y = front(x, z)
        ok = y < 5
        b.tube(np.stack([x, y - .004, z], 1)[ok], (.022 if k == 0 else .013) * np.sin(np.clip(t[ok], .10, .92) * math.pi) ** .5, 7, mat)
    # ---- hands resting in the lap, thumbs touching
    for sx, z in ((1, 1.205), (-1, 1.245)):
        B((sx * .165, -.385, z), (.105, .085, .038), 14, 9)
        for k in range(4):
            u = np.linspace(0, 1, 7)
            b.tube(np.stack([sx * (.13 - .235 * u), -.325 - .036 * k + 0 * u, z + .014 * np.sin(math.pi * u)], 1), .0185 * np.sqrt(np.clip(1.06 - u ** 4, .05, 1)), 8, mat)
        b.tube(np.array([(sx * .15, -.40, 1.25), (sx * .10, -.43, 1.29), (sx * .05, -.445, 1.325), (sx * .004, -.45, 1.335)]), [.022, .021, .018, .013], 8, mat)
    # ---- neck with three creases
    b.lathe([(.150, 1.86), (.132, 1.91), (.124, 1.97), (.121, 2.03), (.120, 2.09), (.122, 2.16)], 20, mat, T(0, .025, 0), cap=False)
    for z in (1.98, 2.03, 2.08):
        a = np.linspace(0, TAU, 25)
        b.tube(np.stack([.126 * np.cos(a), .025 + .126 * np.sin(a), z + .010 * np.sin(a)], 1), .0055, 6, mat)
    # ---- head: an ellipsoid with the features raised on it. u is the angle from the face front, v the height angle
    hc, hr = np.array([0, -.005, 2.345]), np.array([.212, .232, .285])
    g = lambda x, w: np.exp(-(x / w) ** 2)

    def face(u, v):
        m = np.abs(u)
        d = .050 * g(u, .062 + .05 * smooth(.05, -.20, v)) * smooth(.27, -.17, v) * smooth(-.30, -.20, v)       # nose
        d = d + .013 * g(m - .115, .05) * g(v + .185, .045)                                                       # nostrils
        d = d + .013 * g(v - (.13 + .11 * np.sin(np.clip(m / .68, 0, 1) * math.pi)), .036) * smooth(.74, .50, m)  # brows
        d = d - .016 * g(m - .30, .16) * g(v - .055, .085) + .021 * g(m - .30, .125) * g(v + .015, .062)          # sockets and lids
        d = d + .015 * g(u, .115) * g(v + .345, .030) + .017 * g(u, .095) * g(v + .415, .034)                     # lips
        d = d + .014 * g(m - .46, .24) * g(v + .20, .20) + .016 * g(u, .17) * g(v + .66, .13)                     # cheeks, chin
        n = np.stack([np.sin(u) * np.cos(v), -np.cos(u) * np.cos(v), np.sin(v)], -1)
        return hc + n * hr * (1 + d[..., None] * 4.1)
    nu, nv = (72, 60) if CFG["lod"] else (150, 120)
    U = np.linspace(-1, 1, nu)
    U = math.pi * (.42 * U + .58 * U ** 3)                  # more columns where the face is
    V = np.linspace(-math.pi / 2, math.pi / 2, nv)
    uu, vv = np.meshgrid(U, V, indexing="ij")
    b.grid(face(uu, vv), mat, True)
    line = lambda u, v, r, m: b.tube(face(u, v), r * np.sin(np.linspace(.12, math.pi - .12, len(u))) ** .6, 6, m)
    w = np.linspace(-1, 1, 15)
    for sx in (-1, 1):
        line(sx * (.30 + .155 * w), -.050 + .030 * w ** 2 + .012 * w, .0055, "black")         # lowered eyes
        line(sx * (.34 + .27 * w), .235 - .060 * w ** 2 - .028 * w, .0050, "black")           # brow line
        B((sx * .222, .02, 2.36), (.026, .052, .10), 12, 10)                                 # long ears
        B((sx * .224, .005, 2.235), (.022, .034, .085), 12, 10)
    line(.165 * w, -.380 + .020 * w ** 2, .0045, "black")                                     # mouth
    b.blob(face(np.array(0.0), np.array(.33)), .015, "gold", 10, 8)
    # ---- hair in snail curls, rising to the crown
    n = 210 if CFG["lod"] else 420
    i = np.arange(n) + .5
    v = np.arcsin(1 - 2 * i / n)
    u = (i * 2.399963 + math.pi) % TAU - math.pi
    keep = v > .50 - .95 * smooth(.62, 1.15, np.abs(u))
    b.blob(hc + [0, .02, .035], hr * [1.0, 1.0, .985], "black", 28, 20, M=Rx(.16))
    r = .027 if CFG["lod"] else .0205
    for a, e in zip(u[keep], v[keep]):
        d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        b.blob(hc + [0, .004, .012] + d * hr * 1.045, r, "black", 8, 6)
    top = np.array([0, .035, 2.655])
    b.blob(top, (.112, .115, .095), "black", 18, 12)
    m = 46 if CFG["lod"] else 90
    for k in range(m // 2 + 6):
        e, a = math.asin(1 - 2 * (k + .5) / m), k * 2.399963
        b.blob(top + np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]) * [.118, .120, .10], r, "black", 8, 6)
    b.blob(top + [0, -.105, -.045], .020, "redlac", 10, 8)
    # ---- halo: ring and rays behind the head, boat-shaped back plate, flames
    c = np.array([0, .33, 2.36])
    for r0, w_ in ((.43, .030), (.50, .012), (.62, .026)):
        a = np.linspace(0, TAU, 57)
        b.tube(c + np.stack([r0 * np.cos(a), 0 * a, r0 * np.sin(a)], 1), w_, 8, mat)
    for a in np.arange(32) * TAU / 32:
        d = np.array([math.cos(a), 0, math.sin(a)])
        b.beam(c + d * .15, c + d * .60, .014, .014, mat, up=(0, 1, 0), bevel=0)
    H = np.array([(.62, .75), (.96, 1.30), (1.13, 1.90), (1.09, 2.50), (.86, 3.10), (.46, 3.60), (0, 4.02)])
    half = spline(H, 10, closed=False)
    pl = np.vstack([half, (half[:-1] * [-1, 1])[::-1]])
    at = lambda q, y: np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1)
    fr = frame((0, .46, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0))
    mid = np.array([0, 2.2])
    # the plate as rows from edge to edge, so it fills cleanly
    for y, fl in ((.435, False), (.485, True)):
        X = np.linspace(-1, 1, 9)
        b.grid(np.stack([np.stack([half[:, 0] * x, np.full(len(half), y), half[:, 1]], 1) for x in X], 0), mat, True, flip=fl)
    for k, w_ in ((1.0, .030), (.90, .012), (.66, .016)):
        q = mid + (pl - mid) * k
        b.tube(at(q, .425), w_, 8, mat)
    fl = np.array([(-.075, 0), (-.10, .07), (-.085, .15), (-.03, .22), (.05, .27), (.11, .36), (.095, .25), (.075, .17), (.085, .09), (.07, 0)])     # one tongue of flame
    fl = spline(fl, 4, 80)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))]
    for sx in (-1, 1):
        for k, a in enumerate(np.linspace(.35, arc[-1] - .10, 17)):
            q = np.array([np.interp(a, arc, half[:, 0]), np.interp(a, arc, half[:, 1])])
            e = np.array([np.interp(a + .02, arc, half[:, 0]), np.interp(a + .02, arc, half[:, 1])]) - q
            tn = e / np.linalg.norm(e)
            out = np.array([tn[1], -tn[0]])
            up = norm(out * .62 + tn * .78)                   # flames lean along the rim toward the tip
            sd = np.array([up[1], -up[0]])
            sz = .82 + .34 * (k % 2)
            M = frame((sx * q[0], .455 - .012 * (k % 2), q[1]), (-sx * sd[0], 0, -sd[1]), (sx * up[0], 0, up[1]), (0, -1, 0)) @ S(sz)
            b.extrude(fl, .035, mat, M, bevel=.008)
    b.extrude(np.array([(-.10, -.12), (.10, -.12), (.13, .08), (.05, .22), (0, .46), (-.05, .22), (-.13, .08)]), .045, mat, frame((0, .45, 3.98), (1, 0, 0), (0, 0, 1), (0, -1, 0)), bevel=.01)
    return b.tf(T(*p) @ S(s))


def flower_vase(mb, p, s=1.0):
    prof = spline(np.array([(.10, 0), (.115, .02), (.075, .07), (.10, .15), (.165, .27), (.15, .39), (.075, .47), (.07, .51), (.115, .56)]), 5, closed=False)
    mb.lathe([(0.001, .0)] + [tuple(q) for q in prof] + [(.10, .555), (.06, .50)], 22, "bronze", T(*p) @ S(s))
    for a in np.linspace(-.7, .7, 5):
        q = np.asarray(p) + np.array([0, 0, .52 * s])
        e = q + np.array([math.sin(a) * .5, -.05, .55 + .1 * math.cos(3 * a)]) * s
        mb.cyl(q, e, .012 * s, .008 * s, 5, "gold")
        d = norm(e - q)
        for k in range(5):                                  # lotus bud: petals around a core
            g_ = k * TAU / 5
            o = np.array([math.cos(g_), math.sin(g_), 0]) * .040 * s
            mb.blob(e + o + d * .02 * s, (.055 * s, .055 * s, .115 * s), "goldleaf", 9, 7)
        mb.blob(e + d * .05 * s, (.05 * s, .05 * s, .12 * s), "goldleaf", 9, 7)


# =================================================================== Main hall
HALL = dict(cx=(1.8, 4.8, 7.8), cy=(0, 2.8, 5.6), out=2.5, floor=1.3)


def hondo():
    m = MB()
    F = HALL["floor"]
    X, Y = 7.8, 5.6
    MX, MY = X + 2.5, Y + 2.5
    VX, VY = MX + 1.9, MY + 1.9
    cx = [-7.8, -4.8, -1.8, 1.8, 4.8, 7.8]
    cy = [-5.6, -2.8, 0, 2.8, 5.6]
    mx = [-MX] + cx + [MX]
    my = [-MY] + cy + [MY]
    # ---- stone podium and veranda
    m.box((0, 0, .18), (2 * VX - .9, 2 * VY - .9, .36), "stone", bevel=.04)
    m.box((0, 0, .40), (2 * MX + 1.6, 2 * MY + 1.6, .30), "stone", bevel=.03)
    n = int(2 * VX / .24)
    xs = np.linspace(-VX, VX, n + 1)[:-1] + VX / n
    dw = 2 * VX / n - .012
    for y0, y1 in ((-VY, -MY + .2), (MY - .2, VY)):
        m.boxes(np.stack([xs, 0 * xs + (y0 + y1) / 2, 0 * xs + F - .04], 1), (dw, y1 - y0, .08), "deck", .008)
    n2 = int(2 * MY / .24)
    ys = np.linspace(-MY + .2, MY - .2, n2 + 1)[:-1] + (MY - .2) / n2
    for sx in (-1, 1):
        m.boxes(np.stack([0 * ys + sx * (MX + VX - .2) / 2, ys, 0 * ys + F - .04], 1), (VX - MX + .2, 2 * (MY - .2) / n2 - .012, .08), "deck", .008)
    m.box((0, 0, F - .06), (2 * MX, 2 * MY, .10), "black", bevel=0)          # polished inner floor
    for sx in (-1, 1):
        m.beam((sx * (VX - .08), -VY, F - .2), (sx * (VX - .08), VY, F - .2), .16, .22, "verm")
        m.beam((-VX, sx * (VY - .08), F - .2), (VX, sx * (VY - .08), F - .2), .16, .22, "verm")
    for x in np.linspace(-VX + .3, VX - .3, 13):
        for y in (-VY + .3, VY - .3):
            m.lathe([(.12, .36), (.11, F - .3)], 10, "verm", T(x, y, 0))
    for y in np.linspace(-VY + .3, VY - .3, 11)[1:-1]:
        for x in (-VX + .3, VX - .3):
            m.lathe([(.12, .36), (.11, F - .3)], 10, "verm", T(x, y, 0))
    g = VX - .14
    k = VY - .14
    SW = 7.3
    koran(m, [(-SW, -k, F), (-g, -k, F), (-g, k, F), (-1.7, k, F)])
    koran(m, [(1.7, k, F), (g, k, F), (g, 1.6, F)])
    koran(m, [(g, -1.6, F), (g, -k, F), (SW, -k, F)])
    st = MB()
    stairs(st, 3.0, 6, F / 6 + .01, .34)
    m.merge(st, side("E", off=VX, z=F))
    m.merge(st, side("N", off=VY, z=F))
    # ---- lower storey (mokoshi)
    H1 = 3.7
    ring_cols(m, mx, my, F, H1, .23, base=False)
    ztop = F + H1
    ties(m, MX, MY, [ztop - .14], .15, .24)
    ties(m, MX, MY, [F + .16, F + H1 - .72], .30, .20)
    for f, W, off in (("S", mx, MY), ("N", mx, MY), ("E", my, MX), ("W", my, MX)):
        nb = len(W) - 1
        for i in range(nb):
            c = abs(i - (nb - 1) / 2)
            if f == "S":
                kind = "open" if c == 0 else "door" if c == 1 else "shitomi" if c == 2 else "kato"
            elif f == "N":
                kind = "door" if c == 0 else "renji" if c in (1, 2) else "plain"
            else:
                kind = "door" if c == .5 else "renji" if c == 1.5 else "kato"
            bay(m, f, off, W[i], W[i + 1], F + .06, ztop - .02, kind)
    # gilt studs on the penetrating ties
    for f, W, off in (("S", mx, MY), ("N", mx, MY), ("E", my, MX), ("W", my, MX)):
        b = MB()
        for z in (F + .16, F + H1 - .72):
            studs(b, W, .155, z, .075)
        m.merge(b, side(f, off=off))
    wall_plate(m, MX, MY, ztop)
    zp = ztop + .14
    s1 = .72
    ov1 = 2.3
    R1 = Roof(MX + ov1, MY + ov1, 0, ov1, s0=.36, s1=.62, lift=.55, D=ov1 + 2.5)
    R1.fit(zp + BH * s1 + .18, STEP * s1, r1=.30, r2=.17)
    br = MB()
    bracket_row(br, MX, MY, zp, cx, cy, s1, 1)
    m.merge(br.warp(R1.warp_eave))
    R1.tiles(m)
    R1.eave(m, sp=.23)
    R1.hip_ridges(m, ov1 + 2.5, .85)
    # ---- upper storey
    zs = R1.z0 + R1.h(ov1 + 2.5)
    H2 = 1.55
    zt = zs + H2
    for x in cx:
        for y in cy:
            if abs(x) == X or abs(y) == Y:
                column(m, (x, y, zs - .3), H2 + .3, .24, base=False, bands=False)
    m.box((0, 0, zs + .10), (2 * X + .55, 2 * Y + .55, .22), "tile", bevel=.03)
    ties(m, X, Y, [zs + .34, zt - .16], .30, .22)
    ties(m, X, Y, [zt - .14], .16, .26)
    for f, W, off in (("S", cx, Y), ("N", cx, Y), ("E", cy, X), ("W", cy, X)):
        b = MB()
        for i in range(len(W) - 1):
            a, c = W[i] + .22, W[i + 1] - .22
            b.box(((a + c) / 2, 0, (zs + zt) / 2), (c - a, .10, H2), "white", bevel=0)
            renji(b, a + .25, c - .25, zs + .62, zt - .44, .05)
        studs(b, W, .155, zs + .34, .07)
        studs(b, W, .155, zt - .16, .07)
        m.merge(b, side(f, off=off))
    wall_plate(m, X, Y, zt)
    zq = zt + .14
    ov = 3.5
    R = Roof(X + ov, Y + ov, 0, ov, s0=.40, s1=.98, lift=.95, kind="irimoya", gable=7.3, gin=.95)
    R.fit(zq + BH + .18, STEP * 3, r1=.34, r2=.18)
    br = MB()
    mids = [(a + b) / 2 for a, b in zip(cx[:-1], cx[1:])]
    bracket_row(br, X, Y, zq, cx[1:-1] + mids, cy[1:-1], 1.0, 3)
    m.merge(br.warp(R.warp_eave))
    R.tiles(m)
    R.eave(m)
    R.hip_ridges(m, R.A - R.G, 1.05)
    irimoya_gable(m, R)
    main_ridge(m, 7.15, R.z0 + R.h(R.B) - .10, w=.52, h=1.05, up=.32, shibi_s=1.35)
    # ---- entrance porch (kohai) under a cusped gable
    zk = R1.z0 - .02
    yf = -(R1.B + .55)
    karahafu(m, 3.7, yf, -Y - .6, zk, 1.65)
    # carved panel filling the arch
    ytym = -(R1.B + .10)
    m.beam((-3.3, ytym, zk - .06), (3.3, ytym, zk - .06), .22, .44, "verm", bevel=.03)
    for sx in (-1, 1):
        m.beam((sx * 3.3, ytym, zk - .06), (sx * 3.5, ytym, zk - .06), .24, .46, "gold", bevel=.03)
    u = np.linspace(-.86, .86, 31)
    zc = zk + 1.65 * (.5 + .5 * np.cos(np.pi * u)) ** .92 - .30
    keep = zc > zk + .16
    u, zc = u[keep], zc[keep]
    P = np.stack([np.stack([u * 3.7, 0 * u + ytym, 0 * u + zk + .1], 1), np.stack([u * 3.7, 0 * u + ytym, zc], 1)], 1)
    m.grid(P, "green", False)
    kaerumata(m, (0, ytym - .06, zk + .16), (0, -1, 0), 1.25, "verm")
    for sx in (-1, 1):                                   # gilded cloud scrolls
        for (qx, qz, rr) in ((1.35, .36, .20), (1.78, .30, .14), (1.02, .74, .15), (.60, 1.02, .12)):
            a = np.linspace(0, 7.5, 22)
            r = rr * (1 - a / 9.5)
            m.tube(np.stack([sx * (qx - r * np.cos(a)), 0 * a + ytym - .05, zk + .1 + qz * .9 + r * np.sin(a)], 1), .028, 6, "gold")
    PY = -(VY - .10)
    for sx in (-1, 1):
        x = sx * 2.75
        m.lathe([(.36, F), (.36, F + .10), (.27, F + .16)], 8, "stone", T(x, PY, 0), smooth=False, split=10)
        column(m, (x, PY, F + .06), 3.45, .21, base=False)
        zz = F + 3.50
        block(m, (x, PY, zz), .46, .26, "verm")
        arm(m, (x - .60, PY, zz + .20), (x + .60, PY, zz + .20), .15, .18, "verm")
        arm(m, (x, PY - .60, zz + .20), (x, PY + .60, zz + .20), .15, .18, "verm")
        for q in (-.5, 0, .5):
            block(m, (x + q, PY, zz + .38), .20, .14, "verm")
        # rainbow beam back to the wall
        t = np.linspace(0, 1, 9)
        P = np.stack([0 * t + x * (1 - .0 * t), PY + (-MY - PY) * t, F + 2.95 + .35 * np.sin(t * math.pi * .5) + .10 * np.sin(t * math.pi)], 1)
        m.sweep(P, [(-.10, -.15), (.10, -.15), (.10, .15), (-.10, .15)], "verm")
        # lion-nose beam ends
        e = np.array([x + sx * .22, PY, F + 2.95])
        m.blob(e + [sx * .22, 0, .02], (.24, .11, .15), "gold", 10, 7)
        m.blob(e + [sx * .42, 0, .10], (.10, .07, .08), "gold", 8, 6)
        m.tube(np.array([e + [sx * .44, 0, .05], e + [sx * .58, 0, .10], e + [sx * .62, 0, .22], e + [sx * .54, 0, .28]]), .035, 6, "gold")
    m.beam((-2.75, PY, F + 2.97), (2.75, PY, F + 2.97), .24, .40, "verm", bevel=.03)
    m.beam((-3.35, PY, F + 4.12), (3.35, PY, F + 4.12), .20, .22, "verm")
    b = MB()
    kaerumata(b, (0, PY - .02, F + 3.17), (0, -1, 0), 1.35)
    for q in (-1.5, 1.5):
        kaerumata(b, (q, PY - .02, F + 3.17), (0, -1, 0), .95)
    m.merge(b)
    # name board
    m.box((0, PY - .30, F + 4.28), (1.65, .08, .80), "black", bevel=.02)
    for (cx_, cz_, w_, h_) in ((0, .43, 1.85, .09), (0, -.43, 1.85, .09), (.88, 0, .09, .95), (-.88, 0, .09, .95)):
        m.box((cx_, PY - .33, F + 4.28 + cz_), (w_, .12, h_), "gold", bevel=.02)
    # hanging bronze lanterns under the lower eaves
    zl = R1.zbase(ov1 * .75) - .02
    for x in np.arange(-11.0, 11.1, 2.2):
        if abs(x) > 3.6:
            hanging_lantern(m, (x, -(MY + ov1 * .72), zl), .95, .30)
    for y in np.arange(-7.7, 7.8, 2.2):
        for sx in (-1, 1):
            hanging_lantern(m, (sx * (MX + ov1 * .72), y, zl), .95, .30)
    # ---- interior
    for x in (-4.8, -1.8, 1.8, 4.8):
        for y in (-2.8, 2.8):
            column(m, (x, y, F), 6.4, .26, "redlac", base=False, seg=16)
    m.box((0, 0, F + 6.3), (2 * X, 2 * Y, .1), "wood", bevel=0)
    # small walls (kokabe) closing the gap from lintel to ceiling
    for s in (-1, 1):
        for c, w, q in (((0, s * Y), 2 * X, 0), ((s * X, 0), 2 * Y, 1)):
            for z, h, t, mt in ((F + 5.36, 1.8, .10, "white"), (F + 4.46, .22, .24, "verm"), (F + 6.14, .20, .20, "black")):
                m.box((c[0], c[1], z), (t, w, h) if q else (w, t, h), mt, bevel=0)
    for x in np.arange(-7.2, 7.3, .9):
        m.box((x, 0, F + 6.2), (.10, 2 * Y, .12), "black", bevel=0)
    for y in np.arange(-5.4, 5.5, .9):
        m.box((0, y, F + 6.2), (2 * X, .10, .12), "black", bevel=0)
    m.box((0, 3.61, F + 2.6), (9.4, .10, 5.2), "black", bevel=0)
    gx, gz = np.meshgrid(np.linspace(-4.7, 4.7, 41), np.linspace(F, F + 5.2, 23), indexing="ij")
    m.grid(np.stack([gx, 0 * gx + 3.55, gz], -1), "goldleaf", False)                    # leaf screen, fine enough to hold baked light
    for x in np.linspace(-4.7, 4.7, 7):
        m.box((x, 3.5, F + 2.6), (.14, .14, 5.2), "black")
    m.box((0, 1.9, F + .35), (7.6, 2.9, .70), "black", bevel=.03)
    for z in (.08, .62):
        m.box((0, .46, F + z), (7.6, .06, .08), "gold", bevel=.01)
    m.merge(buddha((0, 1.9, F + .70), 1.12))
    for sx in (-1, 1):
        flower_vase(m, (sx * 1.9, .9, F + .70), 1.3)
        for q in (2.6, 3.3):
            m.lathe([(.16, 0), (.05, .06), (.04, .8), (.12, .84)], 10, "gold", T(sx * q, .9, F + .7))
            m.blob((sx * q, .9, F + 1.62), (.045, .045, .10), "flame", 8, 6)
        for y in (-4.4, -1.6):
            hanging_lantern(m, (sx * 3.3, y, F + 5.4), 1.5, 1.3)
    # low offertory chest
    m.box((0, -MY - .55, F + .38), (1.7, .7, .62), "wood", bevel=.02)
    for x in np.linspace(-.75, .75, 11):
        m.box((x, -MY - .55, F + .71), (.05, .62, .05), "wood", bevel=.005)
    LIGHTS.extend([("hall", (0, -1.5, F + 4.2), 900, (1, .66, .33), .6), ("hall", (-5.8, -6.8, F + 2.6), 260, (1, .62, .3), .4),
                   ("hall", (5.8, -6.8, F + 2.6), 260, (1, .62, .3), .4), ("hall", (0, -9.2, F + 3.0), 160, (1, .6, .3), .3)])
    m.meta = dict(F=F, VX=VX, VY=VY, SW=SW, top=R.z0 + R.h(R.B), R=R, R1=R1, plaque=(0, PY - .35, F + 4.28))
    return m


# =================================================================== Stage on stilts
def stage(ground, F, y0, D=8.2, W=7.3):
    """Timber stage in front of the hall. ground(x, y) gives foundation height. Local to the hall."""
    m = MB()
    y1 = y0 - D
    n = int(2 * W / .26)
    xs = np.linspace(-W, W, n + 1)[:-1] + W / n
    m.boxes(np.stack([xs, 0 * xs + (y0 + y1) / 2 - .02, 0 * xs + F - .04], 1), (2 * W / n - .012, D + .1, .08), "deck", .008)
    cols_x = np.linspace(-W + .45, W - .45, 6)
    cols_y = np.linspace(y0 - .5, y1 + .45, 5)
    for y in np.linspace(y0 - .3, y1 + .2, 12):
        m.beam((-W - .25, y, F - .18), (W + .25, y, F - .18), .15, .20, "woodold", bevel=.012)
    for x in cols_x:
        m.beam((x, y0 + .2, F - .42), (x, y1 - .35, F - .42), .26, .30, "woodold", bevel=.02)
    zz = [F - 1.5, F - 3.2, F - 4.9, F - 6.6]
    for x in cols_x:
        for y in cols_y:
            g = ground(x, y)
            if g > F - .9:
                continue
            m.lathe([(.44, g - .3), (.44, g + .15), (.34, g + .24)], 9, "stone", T(x, y, 0), smooth=False, split=10)
            m.lathe([(.25, g + .2), (.235, F - .55)], 16, "woodold", T(x, y, 0))
            block(m, (x, y, F - .78), .52, .22, "woodold")
            for z in zz:                        # wedges
                if z > g + .5:
                    for a in (0, math.pi / 2):
                        for sx in (-1, 1):
                            m.box((sx * .27, 0, z + .16), (.16, .09, .05), "woodold", M=T(x, y, 0) @ Rz(a), bevel=.005)
    # through-ties in both directions, only where they clear the ground
    for k, z in enumerate(zz):
        for x in cols_x:
            ys = [y for y in cols_y if ground(x, y) < z - .2]
            if len(ys) > 1:
                m.beam((x, max(ys) + .55, z), (x, min(ys) - .55, z), .13, .27, "woodold")
        for y in cols_y:
            xq = [x for x in cols_x if ground(x, y) < z - .2]
            if len(xq) > 1:
                m.beam((min(xq) - .55, y, z - .28), (max(xq) + .55, y, z - .28), .13, .27, "woodold")
    # fascia, small roofs over beam ends
    for sx in (-1, 1):
        m.beam((sx * (W + .02), y0, F - .10), (sx * (W + .02), y1, F - .10), .10, .28, "verm")
    m.beam((-W - .07, y1 - .02, F - .10), (W + .07, y1 - .02, F - .10), .10, .28, "verm")
    k = W - .12
    koran(m, [(-k, y0 + .14, F), (-k, y1 + .12, F), (k, y1 + .12, F), (k, y0 + .14, F)], .92)
    return m


# =================================================================== Pagoda
def pagoda():
    m = MB()
    # stone podium with stairs on four sides
    m.box((0, 0, .55), (9.4, 9.4, 1.1), "stone", bevel=.04)
    m.box((0, 0, 1.06), (9.8, 9.8, .16), "stone", bevel=.03)
    m.box((0, 0, .10), (9.9, 9.9, .22), "stone", bevel=.03)
    for f in "SENW":
        b = MB()
        for x in np.linspace(-4.3, 4.3, 7):
            b.box((x, .02, .58), (.18, .06, .85), "stone")
        st = MB()
        stairs(st, 2.0, 5, .225, .32, "stone", False, stone=True)
        for sx in (-1, 1):
            st.beam((sx * 1.15, .0, .02), (sx * 1.15, 1.75, -1.05), .30, .22, "stone")
        b.merge(st, T(0, 0, 1.13))
        m.merge(b, side(f, off=4.7))
    z = 1.14
    W = [3.0, 2.72, 2.46, 2.21, 1.97]
    OV = [2.75, 2.62, 2.50, 2.38, 2.30]
    for i in range(5):
        w, ov = W[i], OV[i]
        s = .86 - .035 * i
        b1 = w * .36
        cs = [-w, -b1, b1, w]
        hc = 3.0 if i == 0 else 1.62
        r = .20 - .012 * i
        if i:
            # balcony on small brackets, with railing
            q = w + .62
            m.box((0, 0, z + .12), (2 * q - .5, 2 * q - .5, .24), "verm", bevel=.02)
            m.box((0, 0, z + .29), (2 * q, 2 * q, .10), "deck", bevel=.012)
            for f in "SENW":
                b = MB()
                b.beam((-q, 0, z + .20), (q, 0, z + .20), .10, .10, "ochre", bevel=0)
                m.merge(b, side(f, off=q - .06))
            k = q - .07
            koran(m, [(-k, -k, z + .34), (k, -k, z + .34), (k, k, z + .34), (-k, k, z + .34)], .62, post_every=1.9, closed=True)
            z += .34
        ring_cols(m, cs, cs, z, hc, r, base=(i == 0), bands=(i == 0), seg=16)
        zt = z + hc
        ties(m, w, w, [zt - .12], .13, .20, ext=.28)
        ties(m, w, w, [z + .22, zt - .42], .24, .16, ext=.12)
        for f in "SENW":
            b = MB()
            for j in range(3):
                a, c = cs[j] + r * .8, cs[j + 1] - r * .8
                xm = (a + c) / 2
                b.box((xm, -.02, (z + zt) / 2), (c - a, .08, hc), "white", bevel=0)
                if j == 1:
                    for u, v in ((a, xm), (xm, c)):
                        panel_door(b, u + .01, v - .01, z + .30, zt - .50, .04)
                else:
                    renji(b, a + .13, c - .13, z + (.95 if i == 0 else .50), zt - .62, .04)
            studs(b, cs, .125, z + .22, .05)
            studs(b, cs, .125, zt - .42, .05)
            m.merge(b, side(f, off=w))
        wall_plate(m, w, w, zt, .36, .12)
        zq = zt + .12
        top = i == 4
        wn = W[i + 1] + .62 if not top else 0
        D = ov + w - (wn - .35) if not top else ov + w
        R = Roof(w + ov, w + ov, 0, ov, s0=.36, s1=.60 if not top else .92, lift=.68 - .03 * i, D=D, pitch=.27, course=.25, tr=.075)
        R.fit(zq + BH * s + .18, STEP * 3 * s, r1=.30, r2=.16)
        br = MB()
        bracket_row(br, w, w, zq, cs[1:3], cs[1:3], s, 3)
        m.merge(br.warp(R.warp_eave))
        R.tiles(m)
        R.eave(m, sp=.21, rw=.075)
        R.hip_ridges(m, D, .74)
        if i == 0:
            zl = R.zbase(ov * .8)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for a, b in ((1.4, w + ov * .78), (w + ov * .78, 1.4)):
                        hanging_lantern(m, (sx * a, sy * b, zl), .8, .2)
        z = R.z0 + R.h(D) - .10
    zt = z + .10
    sorin(m, zt)
    m.meta = dict(top=zt + 9.2)
    LIGHTS.extend([("pagoda", (0, -5.0, 3.6), 120, (1, .62, .3), .4), ("pagoda", (5.0, 0, 3.6), 120, (1, .62, .3), .4)])
    return m


def sorin(m, z):
    """Nine-ringed gilt-bronze finial."""
    M = T(0, 0, z)
    g = "gold"
    m.box((0, 0, z + .05), (1.25, 1.25, .62), g, bevel=.03)
    m.box((0, 0, z + .38), (1.42, 1.42, .10), g, bevel=.02)
    L = lambda p, s=20, mt=g, sp=40: m.lathe(p, s, mt, M, split=sp)
    L([(.58, .42), (.60, .52), (.52, .74), (.36, .90), (.20, .97)])
    for k in range(8):                                     # lotus petals
        a = k * TAU / 8
        Q = T(.34 * math.cos(a), .34 * math.sin(a), z + 1.12) @ Rz(a) @ Ry(.75)
        m.blob(Q[:3, 3], (.05, .15, .24), g, 8, 6, M=Q)
    L([(.12, .9), (.16, 1.06), (.30, 1.18), (.12, 1.24)])
    L([(.075, 1.0), (.07, 6.6), (.045, 8.3)], 12)
    for k in range(9):
        zz = 1.62 + k * .50
        r = .66 - .034 * k
        L([(r * .84, zz - .05), (r, zz - .055), (r + .02, zz), (r, zz + .055), (r * .84, zz + .05), (r * .84, zz - .05)], 26)
        L([(.12, zz - .10), (.14, zz), (.12, zz + .10)], 12)
        for a in np.arange(8) * TAU / 8:
            d = np.array([math.cos(a), math.sin(a), 0])
            m.beam(d * .10 + [0, 0, z + zz], d * r * .86 + [0, 0, z + zz], .035, .05, g, bevel=0)
        for a in np.arange(4) * TAU / 4 + .39:
            wind_bell(m, np.array([math.cos(a) * r, math.sin(a) * r, z + zz - .05]), .42)
    # suien: four openwork flame plates
    F = np.array([(.06, 0), (.22, .05), (.42, .02), (.58, .16), (.50, .28), (.60, .42), (.48, .55), (.52, .72), (.36, .82),
                  (.34, 1.02), (.20, 1.10), (.16, 1.32), (.06, 1.46)])
    pl = spline(F, 3, 60)
    for a in np.arange(4) * math.pi / 2:
        Q = T(0, 0, z + 6.25) @ Rz(a) @ frame((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0))
        m.extrude(pl, .035, g, Q, bevel=.006)
        for r0, h0 in ((.27, .28), (.26, .60), (.18, .92)):
            t = np.linspace(0, TAU * .8, 12)
            P = np.stack([r0 + .09 * np.cos(t), h0 + .10 * np.sin(t), 0 * t + .0], 1)
            for sgn in (-1, 1):
                P2 = P + [0, 0, sgn * .022]
                m.tube(P2 @ Q[:3, :3].T + Q[:3, 3], .014, 5, g)
    L([(.0, 7.72), (.13, 7.76), (.19, 7.90), (.13, 8.04), (.05, 8.08)])
    L([(.05, 8.25), (.15, 8.34), (.21, 8.48), (.17, 8.62), (.07, 8.76), (0, 8.90)])


# =================================================================== Gate
def gate():
    m = MB()
    m.box((0, 0, .15), (10.4, 7.0, .30), "stone", bevel=.03)
    m.box((0, 0, .38), (9.4, 6.0, .20), "stone", bevel=.03)
    z = .48
    X, Y = 3.9, 2.2
    cx, cy = [-3.9, -1.7, 1.7, 3.9], [-2.2, 0, 2.2]
    H = 4.1
    for x in cx:
        for y in cy:
            column(m, (x, y, z), H, .25, seg=20)
    zt = z + H
    ties(m, X, Y, [zt - .14], .16, .26)
    ties(m, X, Y, [zt - .75], .30, .20, ext=.15)
    m.beam((-X, 0, zt - .14), (X, 0, zt - .14), .18, .30, "verm")
    for x in cx:
        m.beam((x, -Y, zt - .14), (x, Y, zt - .14), .16, .26, "verm")
    # guardian bays: plaster back, lattice front
    for sx in (-1, 1):
        x0, x1 = sorted((sx * 1.7, sx * 3.9))
        m.box(((x0 + x1) / 2, .05, z + 1.75), (2.0, .10, 3.5), "white", bevel=0)
        for yy, xx in ((-1.1, sx * 3.9), (1.1, sx * 3.9)):
            m.box((xx, yy, z + 1.7), (.10, 2.0, 3.4), "white", bevel=0)
            m.box((xx, yy, z + 1.6), (.16, 2.0, .16), "verm")
        for f in "SN":
            b = MB()
            a, c = x0 + .24, x1 - .24
            b.box(((a + c) / 2, 0, z + .95), (c - a, .14, .14), "verm")
            b.box(((a + c) / 2, 0, z + .20), (c - a, .14, .16), "verm")
            xs = np.linspace(a, c, 11)[1:-1]
            b.boxes(np.stack([xs, 0 * xs, 0 * xs + z + 1.55], 1), (.06, .06, 2.7), "green", .008)
            b.box(((a + c) / 2, 0, z + 2.9), (c - a, .14, .14), "verm")
            m.merge(b, side(f, off=Y))
        # guardian figures, simplified, half seen through the bars
        g = MB()
        g.blob((0, 0, 1.55), (.42, .30, .55), "redlac", 12, 8)
        g.blob((0, -.05, 2.35), (.22, .22, .27), "redlac", 12, 8)
        g.blob((0, 0, 2.62), (.12, .12, .14), "black", 8, 6)
        g.cyl((-.2, 0, 1.2), (-.34, -.1, .25), .19, .11, 10, "gold")
        g.cyl((.2, 0, 1.2), (.34, -.1, .25), .19, .11, 10, "gold")
        g.cyl((-.40, 0, 1.95), (-.72, -.2, 2.55), .13, .09, 10, "redlac")
        g.cyl((.40, 0, 1.95), (.62, -.3, 1.45), .13, .09, 10, "redlac")
        g.box((0, 0, .14), (1.3, .9, .26), "stoned", bevel=.05)
        a = np.linspace(-.6, math.pi + .6, 16)
        g.tube(np.stack([.75 * np.cos(a), 0 * a + .25, 2.2 + .75 * np.sin(a)], 1), .06, 6, "gold")
        for sy in (-1, 1):
            m.merge(g, T(sx * 2.8, sy * 1.15, z) @ Rz(0 if sy < 0 else math.pi) @ S(sx, 1, 1))
    # main door leaves standing open
    for sx in (-1, 1):
        d = MB()
        panel_door(d, .0, 1.5, .15, 3.3, 0)
        m.merge(d, T(sx * 1.45, .0, z) @ Rz(math.pi / 2 - sx * .12))
    wall_plate(m, X, Y, zt)
    # balcony on three-step brackets
    zq = zt + .14
    s = .62
    br = MB()
    bracket_row(br, X, Y, zq, cx[1:3], [0], s, 3)
    m.merge(br)
    zb = zq + BH * s + .18
    qx, qy = X + 1.15, Y + 1.15
    n = 44
    m.box((0, 0, zb + .05), (2 * qx - .2, 2 * qy - .2, .12), "verm")
    xs = np.linspace(-qx, qx, n + 1)[:-1] + qx / n
    m.boxes(np.stack([xs, 0 * xs, 0 * xs + zb + .15], 1), (2 * qx / n - .01, 2 * qy, .07), "deck", .008)
    zb += .185
    kx, ky = qx - .1, qy - .1
    koran(m, [(-kx, -ky, zb), (kx, -ky, zb), (kx, ky, zb), (-kx, ky, zb)], .78, closed=True)
    # upper storey
    X2, Y2 = 3.55, 1.9
    c2, d2 = [-3.55, -1.55, 1.55, 3.55], [-1.9, 0, 1.9]
    H2 = 2.05
    ring_cols(m, c2, d2, zb, H2, .19, base=False, bands=False)
    zu = zb + H2
    ties(m, X2, Y2, [zu - .12], .14, .22)
    ties(m, X2, Y2, [zb + .16, zu - .48], .26, .17, ext=.12)
    for f, W, off in (("S", c2, Y2), ("N", c2, Y2), ("E", d2, X2), ("W", d2, X2)):
        for i in range(len(W) - 1):
            b = MB()
            a, c = W[i] + .16, W[i + 1] - .16
            b.box(((a + c) / 2, -.02, (zb + zu) / 2), (c - a, .08, H2), "white", bevel=0)
            if len(W) == 4 and i == 1:
                q = np.linspace(a, c, 5)
                for u, v in zip(q[:-1], q[1:]):
                    panel_door(b, u + .01, v - .01, zb + .24, zu - .56, .04)
            else:
                renji(b, a + .2, c - .2, zb + .60, zu - .66, .04)
            studs(b, W, .135, zb + .16, .05)
            m.merge(b, side(f, off=off))
    wall_plate(m, X2, Y2, zu, .38, .12)
    zq = zu + .12
    s, ov = .80, 2.75
    R = Roof(X2 + ov, Y2 + ov, 0, ov, s0=.40, s1=.95, lift=.75, kind="irimoya", gable=3.55, gin=.75, pitch=.28, course=.26, tr=.078)
    R.fit(zq + BH * s + .18, STEP * 3 * s, r1=.32, r2=.17)
    br = MB()
    bracket_row(br, X2, Y2, zq, c2[1:3] + [0], [0], s, 3)
    m.merge(br.warp(R.warp_eave))
    R.tiles(m)
    R.eave(m, sp=.22, rw=.078)
    R.hip_ridges(m, R.A - R.G, .85)
    irimoya_gable(m, R)
    main_ridge(m, 3.45, R.z0 + R.h(R.B) - .08, w=.42, h=.78, up=.18, shibi_s=.78)
    # giant lantern in the passage, smaller bronze ones either side
    paper_lantern(m, (0, -1.15, zt - .30), .82, 2.0)
    for sx in (-1, 1):
        hanging_lantern(m, (sx * 2.8, -2.75, zt - .10), 1.0, .3)
        hanging_lantern(m, (sx * 2.8, 2.75, zt - .10), 1.0, .3)
    m.meta = dict(top=R.z0 + R.h(R.B), plaque=(0, -Y - .42, zt + .55))
    m.box((0, -Y - .38, zt + .55), (1.5, .08, .72), "black", bevel=.02)
    for (a, c, w_, h_) in ((0, .38, 1.68, .08), (0, -.38, 1.68, .08), (.80, 0, .08, .84), (-.80, 0, .08, .84)):
        m.box((a, -Y - .41, zt + .55 + c), (w_, .11, h_), "gold", bevel=.02)
    LIGHTS.extend([("gate", (0, -.6, z + 2.6), 170, (1, .45, .22), .5), ("gate", (0, 1.4, z + 3.2), 90, (1, .6, .3), .3)])
    return m


# =================================================================== Bell tower
def bell(m, p, s=1.0):
    M = T(*p) @ S(s)
    pr = [(.62, 0), (.66, .02), (.655, .10), (.625, .13), (.60, .16), (.585, .60), (.57, .62), (.57, .72), (.585, .74), (.555, 1.15),
          (.565, 1.17), (.565, 1.22), (.55, 1.24), (.50, 1.52), (.42, 1.68), (.26, 1.78), (0, 1.80)]
    m.lathe(pr, 40, "bronze", M, split=25)
    m.lathe([(.56, 0), (.54, .5), (.45, 1.5)][::-1], 30, "bronze", M, cap=False)
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        for i in range(4):
            for j in range(4):
                b, z = a + (i - 1.5) * .20, 1.27 + j * .075 - .0
                r = .565 - .05 * (z - 1.2) / .3
                m.blob((M @ np.array([r * math.cos(b), r * math.sin(b), z, 1]))[:3], .026 * s, "bronze", 6, 4)
        c = a + math.pi / 4
        m.beam((M @ np.array([.60 * math.cos(c), .60 * math.sin(c), .16, 1]))[:3],
               (M @ np.array([.53 * math.cos(c), .53 * math.sin(c), 1.5, 1]))[:3], .10 * s, .03 * s, "bronze", up=(math.cos(c), math.sin(c), 0))
    m.lathe([(.12, 0), (.12, .02), (.07, .035), (0, .04)], 12, "gold", M @ look((0, -.60, .66), (0, 0, 1), (0, -1, 0)), cap=False)
    a = np.linspace(0, math.pi, 12)                         # dragon loop
    m.tube((np.stack([.17 * np.cos(a), 0 * a, 1.76 + .24 * np.sin(a), 0 * a + 1], 1) @ M.T)[:, :3], .055 * s, 8, "bronze")
    for sx in (-1, 1):
        m.blob((M @ np.array([sx * .21, 0, 1.84, 1]))[:3], (.10 * s, .07 * s, .08 * s), "bronze", 8, 6)


def belltower():
    m = MB()
    m.lathe([(4.1, -.6), (3.75, .9), (3.85, .92), (3.85, 1.10), (3.6, 1.12)], 4, "stone", smooth=False, split=10, phase=math.pi / 4)
    for f in "SENW":                                        # coursed stone facing
        b = MB()
        for r in range(4):
            z = -.3 + r * .32
            off = 2.88 - (z + .6) * .165
            n = 7
            for i in range(n):
                x = (i - (n - 1) / 2 + (.25 if r % 2 else -.05)) * .78
                if abs(x) < off - .3:
                    b.box((x, .01, z + .15), (.76, .14, .31), "stone", bevel=.04)
        m.merge(b, side(f, off=2.66))
    st = MB()
    stairs(st, 1.5, 6, .2, .3, "stone", False, stone=True)
    m.merge(st, side("E", off=2.62, z=1.12))
    z = 1.12
    W0, W1, H = 1.85, 1.55, 3.5
    for sx in (-1, 1):
        for sy in (-1, 1):
            a, b = np.array([sx * W0, sy * W0, z]), np.array([sx * W1, sy * W1, z + H])
            m.lathe([(.36, z - .02), (.36, z + .10), (.28, z + .18)], 10, "stone", T(sx * W0, sy * W0, 0), smooth=False, split=10)
            m.cyl(a + [0, 0, .12], b, .20, .18, 16, "wood")
    for q in (.24, .56, .90):
        w = W0 + (W1 - W0) * q
        for f in "SENW":
            if q == .24 and f == "E":
                continue
            b = MB()
            b.beam((-w - .45, 0, z + H * q), (w + .45, 0, z + H * q), .12, .24, "wood")
            for sx in (-1, 1):
                b.box((sx * (w + .27), 0, z + H * q + .15), (.16, .07, .05), "wood", bevel=.004)
            m.merge(b, side(f, off=w))
    zt = z + H
    for f in "SENW":
        b = MB()
        b.beam((-W1 - .32, 0, zt + .07), (W1 + .32, 0, zt + .07), .38, .13, "wood")
        m.merge(b, side(f, off=W1))
    zq = zt + .13
    s, ov = .62, 1.95
    WM = {"verm": "wood", "ochre": "white", "board": "deck", "green": "wood", "gold": "gold"}
    t = MB()
    R = Roof(W1 + ov + .35, W1 + ov, 0, ov, s0=.44, s1=1.0, lift=.60, kind="irimoya", gable=2.05, gin=.55, pitch=.26, course=.24, tr=.072)
    R.ov = ov
    R.fit(zq + BH * s + .18, STEP * 2 * s, r1=.34, r2=.18)
    br = MB()
    bracket_row(br, W1, W1, zq, [0], [0], s, 2, infill="deck", mids=False)
    t.merge(br.warp(R.warp_eave))
    R.eave(t, sp=.21, rw=.072)
    R.hip_ridges(t, R.A - R.G, .70)
    irimoya_gable(t, R)
    m.merge(t, mat=WM)
    R.tiles(m)
    main_ridge(m, 2.0, R.z0 + R.h(R.B) - .07, w=.36, h=.60, up=.12, shibi_s=0)
    # bell, hanger and striking beam
    m.beam((-W1, 0, zt - .15), (W1, 0, zt - .15), .26, .30, "wood")
    m.cyl((0, 0, zt - .3), (0, 0, zt - .55), .045, .045, 8, "bronze")
    bell(m, (0, 0, zt - 2.42), .98)
    zz = zt - 1.75
    m.cyl((0, -.85, zz), (0, -3.0, zz), .13, .13, 14, "deck")
    m.cyl((0, -.83, zz), (0, -.95, zz), .14, .14, 14, "bronze")
    for y in (-1.25, -2.5):
        m.cyl((0, y, zz + .1), (.12, y * .72, zt - .1), .014, .014, 5, "rope")
        m.tube([(.13 * math.cos(a), y, zz + .13 * math.sin(a)) for a in np.linspace(0, TAU, 12)], .02, 5, "rope")
    m.tube([(0, -2.9, zz - .1), (.02, -2.95, zz - .5), (-.01, -2.98, zz - 1.0)], .025, 6, "rope")
    m.meta = dict(top=R.z0 + R.h(R.B))
    LIGHTS.append(("bell", (0, 0, zt + .1), 60, (1, .62, .3), .3))
    return m


# =================================================================== Bridge
def bridge(L=13.0, W=2.6, rise=2.3):
    """Arched bridge along Y, centred on the origin, feet at z=0."""
    m = MB()
    Z = lambda y: rise * (1 - (2 * y / L) ** 2)
    n = int(L / .22)
    y = np.linspace(-L / 2, L / 2, n)
    z = Z(y)
    sl = np.gradient(z, y)
    for i in range(n):
        a = math.atan(sl[i])
        m.boxes([(0, y[i], z[i])], (W + .25, .205 / math.cos(a), .08), "deck", .01, Rx(a)[:3, :3])
    yy = np.linspace(-L / 2 - .2, L / 2 + .2, 24)
    for x in (-W / 2, 0, W / 2):
        m.sweep(np.stack([0 * yy + x, yy, Z(yy) - .06], 1), [(-.12, -.42), (.12, -.42), (.12, 0), (-.12, 0)], "verm")
    for x in (-W / 2 - .13, W / 2 + .13):
        m.sweep(np.stack([0 * yy + x, yy, Z(yy) + .02], 1), [(-.03, -.40), (.03, -.40), (.03, .02), (-.03, .02)], "black")
        m.sweep(np.stack([0 * yy + x + np.sign(x) * .035, yy, Z(yy) - .02], 1), [(-.015, -.03), (.015, -.03), (.015, .03), (-.015, .03)], "gold")
    # piers standing in the water
    for y0 in (-L * .27, 0, L * .27):
        zt = Z(y0) - .45
        for sx in (-1, 1):
            m.cyl((sx * (W / 2 + .22), y0, -5.5), (sx * (W / 2 - .05), y0, zt), .17, .15, 12, "verm")
        m.beam((-W / 2 - .55, y0, zt - .10), (W / 2 + .55, y0, zt - .10), .22, .26, "verm")
        m.beam((-W / 2 - .45, y0, zt - 1.35), (W / 2 + .45, y0, zt - 1.35), .12, .22, "verm")
    # railing follows the arch
    for sx in (-1, 1):
        x = sx * (W / 2)
        k = np.linspace(-L / 2 + .1, L / 2 - .1, 9)
        for q in k:
            m.lathe([(.085, -.35), (.085, .98)], 12, "verm", T(x, q, Z(q)))
            giboshi(m, (x, q, Z(q) + .98), .095, "gold")
        for h, w_, h_ in ((.18, .11, .12), (.52, .10, .07)):
            m.sweep(np.stack([0 * yy[1:-1] + x, yy[1:-1], Z(yy[1:-1]) + h], 1), [(-w_ / 2, 0), (w_ / 2, 0), (w_ / 2, h_), (-w_ / 2, h_)], "verm")
        m.tube(np.stack([0 * yy[1:-1] + x, yy[1:-1], Z(yy[1:-1]) + .88], 1), .058, 10, "verm")
        for q in np.linspace(-L / 2 + .5, L / 2 - .5, 25):
            m.beam((x, q, Z(q) + .28), (x, q, Z(q) + .84), .06, .06, "verm", up=(0, 1, 0), bevel=0)
    return m


# =================================================================== Small things
def incense_burner(m, p, s=1.0):
    M = T(*p) @ S(s)
    for k in range(3):
        a = k * TAU / 3 + math.pi / 6
        d = np.array([math.cos(a), math.sin(a), 0])
        q = np.array([d * .50 + [0, 0, .62], d * .66 + [0, 0, .42], d * .60 + [0, 0, .20], d * .72 + [0, 0, .02]])
        m.tube(q @ M[:3, :3].T + M[:3, 3], np.array([.10, .10, .07, .10]) * s, 8, "bronze")
    m.lathe([(.30, .46), (.62, .60), (.74, .80), (.72, 1.0), (.80, 1.06), (.80, 1.14), (.68, 1.14), (.62, 1.0), (0, .98)], 28, "bronze", M, split=35)
    m.lathe([(.755, .84), (.775, .88), (.755, .92)], 28, "gold", M, cap=False)
    for k in range(6):
        a = k * TAU / 6
        m.cyl((M @ np.array([.68 * math.cos(a), .68 * math.sin(a), 1.12, 1]))[:3], (M @ np.array([.62 * math.cos(a), .62 * math.sin(a), 1.95, 1]))[:3], .035 * s, .035 * s, 8, "bronze")
    m.lathe([(.70, 1.93), (1.12, 1.98), (1.14, 2.04), (.70, 2.22), (.32, 2.44), (.14, 2.62)], 6, "bronze", M, smooth=False, split=10)
    m.lathe([(.12, 2.60), (.15, 2.66), (.10, 2.72), (.13, 2.82), (0, 3.0)], 12, "gold", M)
    rg = np.random.default_rng(3)
    for k in range(26):
        x, y = rg.normal(0, .22, 2)
        q = (M @ np.array([x, y, .98, 1]))[:3]
        e = q + np.array([rg.normal(0, .03), rg.normal(0, .03), .34]) * s
        m.cyl(q, e, .008, .008, 4, "redlac")
        m.blob(e, .012, "flame", 4, 3)
    m.box((0, 0, -.02), (2.2, 2.2, .16), "stone", M=M, bevel=.03)


def boat(s=1.0):
    """Small covered river boat along X, waterline at z=0."""
    m = MB()
    n = 25
    t = np.linspace(-1, 1, n)
    L, B = 3.6, .82
    hw = B * (1 - np.abs(t) ** 2.6 * .82)
    keel = -.28 + .62 * np.abs(t) ** 3 + np.where(t > 0, .30 * t ** 6, 0)
    top = .38 + .40 * np.abs(t) ** 2.4 + np.where(t > 0, .42 * t ** 5, 0)
    x = t * L
    sec = []
    for k, f in ((0, 0), (.62, .0), (.92, .42), (1.0, 1.0), (.94, 1.0), (.86, .42), (.55, .10), (0, .10)):
        sec.append((k, f))
    for sy in (-1, 1):
        P = np.stack([np.stack([x, sy * hw * k, keel + (top - keel) * f], 1) for k, f in sec], 1)
        m.grid(P, "wood", False, flip=sy > 0)
        m.tube(np.stack([x, sy * hw * .97, top + .02], 1), .035, 6, "black")
    for q in np.linspace(-2.6, 2.6, 7):
        w = np.interp(q, x, hw) * .88
        m.box((q, 0, np.interp(q, x, keel) + .24), (.60, 2 * w, .04), "deck", bevel=.005)
    # arched canopy on posts, with lanterns
    for q in (-1.5, 0, 1.5):
        for sy in (-1, 1):
            m.beam((q, sy * .68, .3), (q, sy * .66, 1.55), .06, .06, "redlac", up=(0, 1, 0), bevel=.005)
    a = np.linspace(-1, 1, 11)
    yy = a * .92
    zz = 1.95 - .38 * a * a
    P = np.stack([np.stack([0 * a + q, yy, zz], 1) for q in np.linspace(-1.9, 1.9, 9)], 0)
    m.grid(P, "wood", False)
    m.grid(P - [0, 0, .05], "deck", False, flip=True)
    for q in np.linspace(-1.9, 1.9, 9):
        m.tube(np.stack([0 * a + q, yy * 1.01, zz + .02], 1), .028, 5, "black")
    for q in (-1.9, 1.9):
        for sy in (-1, 1):
            paper_lantern(m, (q, sy * .72, 1.52), .13, .34, "paper", 7)
    return m.tf(S(s))

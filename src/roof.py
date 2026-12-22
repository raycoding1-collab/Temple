"""Japanese tiled roofs from one parametric surface.

A roof covers the plan rectangle |x| <= A, |y| <= B. On each face, ``d`` is the horizontal
distance in from the eave and ``s`` runs along the eave. Height is a concave slope h(d)
plus a lift field that turns up the corners. Rafters, boards, tiles and ridges all use the
same lift, so they stay in contact.
"""
import math
import numpy as np
from meshkit import *

FACES = "SENW"


class Roof:
    def __init__(self, A, B, z0, ov, s0=0.40, s1=0.95, lift=0.8, D=None, kind="hip", gable=None,
                 gin=0.9, pitch=0.30, course=0.28, tr=0.085, seg=7, lod=0):
        self.A, self.B, self.z0, self.ov, self.L = A, B, z0, ov, lift
        self.D = D if D is not None else min(A, B)      # how far in the surface runs
        self.a, self.b = s0, (s1 - s0) / (2 * min(A, B))
        self.kind, self.G, self.gin = kind, gable, gin  # irimoya: verge at |x| = G, wall at G - gin
        self.pitch, self.course, self.tr, self.seg = pitch, course, tr, seg
        self.span = min(A, B) * 0.92
        self.lod = lod or CFG["lod"]
        if self.lod:
            self.seg, self.course = 4, course * 5

    # ---------------------------------------------------------------- surface
    def h(self, d):
        return self.a * d + self.b * d * d

    def dh(self, d):
        return self.a + 2 * self.b * d

    def lift(self, x, y, Dw=None, q=2.0):
        Dw = min(self.A, self.B) if Dw is None else Dw
        ex, ey = self.A - np.abs(x), self.B - np.abs(y)
        d, e = np.minimum(ex, ey), np.abs(ex - ey)
        return self.L * np.clip(1 - d / Dw, 0, 1) ** q * np.clip(1 - e / self.span, 0, 1) ** 2.6

    def half(self, f):
        return self.A if f in "SN" else self.B

    def xy(self, f, s, d):
        A, B = self.A, self.B
        s, d = np.broadcast_arrays(np.asarray(s, float), np.asarray(d, float))
        if f == "S":
            return s, -(B - d)
        if f == "N":
            return -s, B - d
        if f == "E":
            return A - d, s
        return -(A - d), -s

    def P(self, f, s, d, dn=0.0):
        """World point on face f, offset dn along the slope normal."""
        s, d, dn = np.broadcast_arrays(np.asarray(s, float), np.asarray(d, float), np.asarray(dn, float))
        x, y = self.xy(f, s, d)
        z = self.z0 + self.h(np.maximum(d, 0)) + np.minimum(d, 0) * self.a + self.lift(x, y)
        k = self.dh(np.maximum(d, 0))
        n = np.sqrt(1 + k * k)
        x, y = self.xy(f, s, d - k * dn / n)
        return np.stack([x, y, z + dn / n], -1)

    def dmax(self, f, s):
        """How far up-slope a tile row at s runs."""
        s = np.abs(s)
        hip = self.half(f) - s
        if self.kind == "irimoya":
            if f in "SN":
                return np.where(s <= self.G, self.B, hip)
            return np.minimum(hip, self.A - self.G + self.gin)
        return np.minimum(hip, self.D)

    # ---------------------------------------------------------------- tiles
    def tiles(self, mb, faces=FACES, mat="tile", crest=True):
        p, c, r = self.pitch, self.course, self.tr
        a = np.linspace(0, math.pi, self.seg)
        cover = np.stack([-np.cos(a) * r, np.sin(a) * r * 1.05 + 0.02], 1)
        w = p / 2 - r * 0.8
        u = np.linspace(-1, 1, 4 if self.seg > 4 else 3)
        pan = np.stack([u * w, -0.035 * (1 - u * u) + 0.012], 1)
        for f in faces:
            H = self.half(f)
            n = int((H - 0.12) / p)
            rows = np.arange(-n, n + 1) * p
            self._strip(mb, f, rows, cover, c, 0.022, mat, 0.0)
            self._strip(mb, f, rows[:-1] + p / 2, pan, c * 0.8, 0.018, mat, 0.03)
            if crest:
                self._eave_ends(mb, f, rows, mat)

    def _strip(self, mb, f, rows, prof, c, step, mat, d0):
        dm = self.dmax(f, rows)
        k = int(self.D / c) + 2 if self.kind != "irimoya" else int(max(self.B, self.A) / c) + 2
        Rr, K = np.meshgrid(rows, np.arange(k), indexing="ij")
        Dm = np.broadcast_to(dm[:, None], Rr.shape)
        da = d0 + K * c
        ok = da < Dm - 0.04
        s, da, dm = Rr[ok], da[ok], Dm[ok]
        db = np.minimum(da + c, dm)
        m = len(prof)
        sg = np.where(f in "SENW", 1, 1)
        ss = s[:, None] + prof[None, :, 0] * sg
        zz = prof[None, :, 1]
        lay = [self.P(f, ss, da[:, None], zz - 0.012), self.P(f, ss, da[:, None], zz + step),
               self.P(f, ss, da[:, None], zz + step), self.P(f, ss, db[:, None], zz)]
        V = np.stack(lay, 1)                          # cells, 4, m, 3
        nc = len(s)
        base = np.arange(nc)[:, None] * 4 * m
        j = np.arange(m - 1)

        def q(l0, l1):
            F = np.stack([l0 * m + j, l0 * m + j + 1, l1 * m + j + 1, l1 * m + j], 1)
            return (base[:, None] + F[None]).reshape(-1, 4)
        rnd = RNG.random(nc)
        rr = np.repeat(rnd, m - 1)
        vv = V.reshape(-1, 3)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
        uvq = np.stack([np.stack([L[j], 0 * L[j]], 1), np.stack([L[j + 1], 0 * L[j]], 1),
                        np.stack([L[j + 1], 0 * L[j] + c], 1), np.stack([L[j], 0 * L[j] + c], 1)], 1)
        uv = (uvq[None] + RNG.random((nc, 1, 1, 2)) * 9).reshape(-1, 4, 2)
        if self.lod:                                     # courses come from a texture, so V must run on
            uv = np.stack([ss, np.broadcast_to(da[:, None], ss.shape)], -1), np.stack([ss, np.broadcast_to(db[:, None], ss.shape)], -1)
            uv = np.stack([uv[0][:, :-1], uv[0][:, 1:], uv[1][:, 1:], uv[1][:, :-1]], 2).reshape(-1, 4, 2)
        mb.add(vv, q(2, 3), mat, uv, True, rr)
        if self.lod == 0:
            mb.add(vv, q(0, 1), mat, uv, False, rr)

    def _eave_ends(self, mb, f, rows, mat):
        r = self.tr
        out = np.array(self.xy(f, 0, -1.0)) - np.array(self.xy(f, 0, 0.0))
        out = np.array([out[0], out[1], -0.12])
        disc = MB()
        s = 14 if self.lod == 0 else 8
        disc.lathe([(r * 1.12, -0.09), (r * 1.12, 0.02), (r * 0.98, 0.028), (r * 0.86, 0.012), (0, 0.012)], s, mat,
                   smooth=False, split=20)
        if self.lod == 0:
            a = np.arange(6) * TAU / 6
            for ra, rb, zt in ((r * .68, r * .5, .026),):
                o = np.stack([np.cos(a), np.sin(a)], 1)
                ring = np.stack([np.column_stack([o * ra, a * 0 + .012]), np.column_stack([o * ra, a * 0 + zt]),
                                 np.column_stack([o * rb, a * 0 + zt]), np.column_stack([o * rb, a * 0 + .012])], 1)
                disc.grid(ring, mat, False, close_u=True)
            disc.lathe([(r * .26, .012), (r * .2, .03), (0, .034)], 6, mat, smooth=False)
        # lathe axis is local Z -> outward
        M = look((0, 0, 0), out)[:3, :3] @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        if np.linalg.det(M) < 0:
            M = M @ np.diag([-1, 1, 1])
        pts = self.P(f, rows, 0.0, 0.03)
        Ms = np.tile(np.eye(4), (len(rows), 1, 1))
        Ms[:, :3, :3] = M
        Ms[:, :3, 3] = pts
        mb.merge(disc, Ms)
        # drip tiles between the discs
        mid = rows[:-1] + self.pitch / 2
        w = self.pitch / 2 - r * 0.55
        u = np.linspace(-1, 1, 5 if self.lod == 0 else 3)
        ss = mid[:, None] + u[None] * w
        sag = -0.045 * (1 - u * u)
        top = self.P(f, ss, -0.015, 0.02 + sag[None])
        bot = top.copy()
        bot[..., 2] -= 0.085 + 0.02 * (1 - u * u)
        back = self.P(f, ss, 0.06, 0.02 + sag[None])
        for i in range(len(mid)):
            mb.grid(np.stack([bot[i], top[i], back[i]], 1), mat, False)

    # ---------------------------------------------------------------- eave timber
    def set_eave(self, r1=0.36, r2=0.20, o1=0.60):
        """Slopes of the two rafter tiers; returns nothing, fixes heights from z0 downwards."""
        self.r1, self.r2 = r1, r2
        self.oe = self.ov - 0.10                       # tip of the flying rafter, measured out from the wall
        self.o1 = self.ov * o1
        self.rh = 0.12
        self.zf_tip = self.z0 - 0.30                   # underside of flying rafter at its tip

    def fit(self, purlin_top, o_p, **kw):
        """Raise the whole roof so its base rafters rest on a purlin o_p outside the wall."""
        self.set_eave(**kw)
        self.z0 += purlin_top - self.zbase(o_p)
        self.set_eave(**kw)
        return self

    def warp_eave(self, V):
        V = V.copy()
        V[:, 2] += self.eave_lift(V[:, 0], V[:, 1])
        return V

    def zfly(self, o):
        return self.zf_tip + self.r2 * (self.oe - o)

    def zbase(self, o):
        return self.zfly(self.o1) - 0.17 + self.r1 * (self.o1 - o)

    def eave_lift(self, x, y):
        return self.lift(x, y, Dw=self.ov * 1.12, q=1.5)

    def eave(self, mb, faces=FACES, sp=0.24, rw=0.085, mat="verm", tip="ochre", board="board", bells=True):
        ov, rh = self.ov, self.rh
        e = MB()
        for f in faces:
            H = self.half(f)
            n = int((H - 0.25) / sp)
            s = np.arange(-n, n + 1) * sp + 0.0
            hipd = H - np.abs(s)                       # row starts where it meets the corner rafter
            # ground rafters
            di = np.minimum(ov + 0.25, hipd - 0.06)
            do = ov - self.o1 - 0.10
            ok = di > do + 0.12
            self._rafters(e, f, s[ok], di[ok], np.full(ok.sum(), do), self.zbase, rw * 1.1, rh, mat, tip)
            # flying rafters
            di = np.minimum(ov - self.o1 + 0.30, hipd - 0.06)
            do = ov - self.oe
            ok = di > do + 0.05
            self._rafters(e, f, s[ok], di[ok], np.full(ok.sum(), do), self.zfly, rw, rh * 0.92, mat, tip)
            # boards above rafters
            ns = 48 if self.lod == 0 else 13
            for zf, d0, d1, off in ((self.zbase, ov - self.o1 - 0.02, ov + 0.3, rh + 0.004),
                                    (self.zfly, 0.02, ov - self.o1 + 0.28, rh * 0.92 + 0.004)):
                t = np.linspace(-1, 1, ns)
                P = np.zeros((ns, 2, 3))
                for k, d in enumerate((d0, d1)):
                    x, y = self.xy(f, t * (H - d), d)
                    P[:, k] = np.stack([x, y, np.full(ns, zf(ov - d) + off)], -1)
                e.grid(P, board, False, flip=True)
            # kioi (between tiers) and kayaoi (at the edge)
            t = np.linspace(-1, 1, ns)
            for d, w, hh, z, m in ((ov - self.o1, .13, .13, self.zfly(self.o1) - .14, mat),
                                   (0.10, .15, .13, self.zfly(ov - .1) + rh * .92, mat),
                                   (0.06, .17, .075, self.zfly(ov - .06) + rh * .92 + .13, "white")):
                x, y = self.xy(f, t * (H - d), d)
                pth = np.stack([x, y, np.full(ns, z)], -1)
                e.sweep(pth, [(-w / 2, 0), (w / 2, 0), (w / 2, hh), (-w / 2, hh)], m)
        # corner rafters
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._corner(e, sx, sy, mat, bells, faces)
        e.warp(self.warp_eave)
        mb.merge(e)

    def _rafters(self, mb, f, s, di, do, zf, w, h, mat, tip):
        def pt(d, dz=0):
            x, y = self.xy(f, s, d)
            return np.stack([x, y, zf(self.ov - d) + dz], -1)
        a, b = pt(di, h / 2), pt(do, h / 2)
        mb.beams(a, b, w, h, mat)
        d = norm(b - a)
        if CFG["lod"] and len(a):
            x = norm(np.cross(d, [0, 0, 1.0])) * w * .52
            z = np.cross(x, d) / (w * .52) * h * .52
            e = b + d * .012
            V = np.stack([e - x - z, e + x - z, e + x + z, e - x + z], 1)
            n = len(V)
            mb.add(V.reshape(-1, 3), np.arange(n * 4).reshape(n, 4)[:, ::-1] if np.dot(np.cross(V[0, 1] - V[0, 0], V[0, 2] - V[0, 0]), d[0]) < 0
                   else np.arange(n * 4).reshape(n, 4), tip)
            return
        mb.beams(b, b + d * 0.012, w * 1.02, h * 1.02, tip)

    def _corner(self, mb, sx, sy, mat, bells, faces):
        A, B, ov = self.A, self.B, self.ov

        def at(d, z):
            return np.array([sx * (A - d), sy * (B - d), z])
        # two stacked corner beams
        n = 8
        for d0, d1, zf, w, h, dz in ((ov + 0.3, ov - self.o1 - 0.12, self.zbase, .20, .26, -.10),
                                     (ov - self.o1 + 0.5, 0.02, self.zfly, .19, .25, -.08)):
            d = np.linspace(d0, d1, n)
            P = np.array([at(k, zf(ov - k) + dz) for k in d])
            mb.sweep(P, [(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)], mat)
            dirn = norm(np.array([sx, sy, 0.0]))
            e = P[-1] + np.array([0, 0, h / 2])
            mb.beam(e - dirn * .10, e + dirn * .015, w + .02, h + .02, "gold", bevel=.008)
        if bells:
            e = at(0.14, self.zfly(ov - .14) - 0.10)
            wind_bell(mb, e)

    # ---------------------------------------------------------------- ridges
    def hip_path(self, sx, sy, d0, d1, n=14, dn=0.0):
        d = np.linspace(d0, d1, n)
        x, y = sx * (self.A - d), sy * (self.B - d)
        z = self.z0 + self.h(d) + self.lift(x, y) + dn
        return np.stack([x, y, z], -1)

    def hip_ridges(self, mb, dtop, k=1.0, mat="tile", split=0.30):
        for sx in (-1, 1):
            for sy in (-1, 1):
                dm = max(1.0, dtop * split)
                p = self.hip_path(sx, sy, dtop, dm, 12, 0.02)
                ridge_run(mb, p, .30 * k, .34 * k, mat)
                oni(mb, p[-1], norm((p[-1] - p[-2]) * [1, 1, 0]), .62 * k, mat)
                p = self.hip_path(sx, sy, dm + 0.05, 0.20, 9, 0.02)
                ridge_run(mb, p, .24 * k, .19 * k, mat)
                oni(mb, p[-1], norm((p[-1] - p[-2]) * [1, 1, 0]), .44 * k, mat)


# -------------------------------------------------------------------- roof furniture
def noshi_profile(w, h, layers):
    """Stacked ridge tiles: right side outline mirrored, CCW."""
    if CFG["lod"]:
        layers = 1
    lh = h / layers
    R = [(w / 2, 0)]
    for i in range(layers):
        k = w / 2 * (1 - 0.06 * i)
        R += [(k, i * lh), (k, i * lh + lh * .72), (k - .018, i * lh + lh * .74), (k - .018, (i + 1) * lh)]
    r = w * .30
    a = np.linspace(-0.2, math.pi / 2, 5 if CFG["lod"] == 0 else 3)
    R += [(r * math.cos(t), h + r * .25 + r * math.sin(t)) for t in a]
    R = np.array(R)
    L = R[::-1][1:] * [-1, 1]
    return np.vstack([R, L])


def ridge_run(mb, path, w, h, mat="tile", layers=None):
    layers = layers or max(2, int(round(h / .075)))
    mb.sweep(path, noshi_profile(w, h, layers), mat)
    # joints of the round cap tiles
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    n = int(L[-1] / .32)
    if n < 1:
        return
    r = w * .30
    a = np.linspace(-0.1, math.pi + 0.1, 7)
    if CFG["lod"]:
        return
    for t in (np.arange(n) + .5) * L[-1] / n:
        q = np.array([np.interp(t + o, L, path[:, i]) for o in (-.035, .035) for i in range(3)]).reshape(2, 3)
        q[:, 2] += h + r * .25
        mb.sweep(q, np.stack([np.cos(a) * r * 1.14, np.sin(a) * r * 1.14], 1), mat, cap=True)


def oni(mb, p, out, s, mat="tile"):
    """Onigawara: ridge-end tile with horned mask, plus the upturned round tile above it."""
    out = norm(np.array([out[0], out[1], 0.0]))
    M = look(p + out * .05, out) @ np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]) @ S(-1, 1, 1)
    h = [(0, -.30), (.34, -.34), (.56, -.30), (.62, -.12), (.50, -.04), (.56, .10), (.46, .16), (.44, .34),
         (.40, .52), (.46, .74), (.34, .66), (.22, .60), (.10, .66), (0, .70)]
    h = np.array(h)
    poly = spline(np.vstack([h, (h[1:-1] * [-1, 1])[::-1]]) * s, 3, 70)
    mb.extrude(poly, .16 * s, mat, M, bevel=.012 * s)
    mb.extrude(poly * .88 + [0, .02 * s], .22 * s, mat, M, bevel=.012 * s)

    def loc(x, y, z):
        return (M @ np.array([x * s, y * s, z * s, 1]))[:3]
    R = M[:3, :3]
    for sx in (-1, 1) if CFG["lod"] == 0 else ():
        mb.blob(loc(.17 * sx, .26, .10), (.085 * s,) * 3, mat, 8, 6)
        mb.blob(loc(.17 * sx, .38, .09), (.16 * s, .05 * s, .08 * s), mat, 8, 5, M=R)
        mb.blob(loc(.27 * sx, .02, .08), (.12 * s, .10 * s, .07 * s), mat, 8, 5, M=R)
        mb.cyl(loc(.15 * sx, -.10, .12), loc(.13 * sx, .04, .15), .035 * s, .008 * s, 6, mat)
    if CFG["lod"] == 0:
        mb.blob(loc(0, .14, .11), (.10 * s, .11 * s, .10 * s), mat, 8, 6, M=R)
    if CFG["lod"] == 0:
        mb.blob(loc(0, -.10, .08), (.22 * s, .05 * s, .07 * s), mat, 8, 5, M=R)
    # toribusuma
    t = np.linspace(0, 1, 6)
    b = p + np.array([0, 0, .62 * s])
    path = b + out * (t * .62 * s)[:, None] - out * .12 * s + np.array([0, 0, 1]) * ((t ** 2) * .20 * s)[:, None]
    mb.tube(path, .085 * s + .02, 10, mat)
    d = norm(path[-1] - path[-2])
    mb.cyl(path[-1] - d * .01, path[-1] + d * .03, (.10 * s + .022), (.10 * s + .022), 12, mat)


def wind_bell(mb, p, s=1.0):
    p = np.asarray(p, float)
    M = T(*p)
    mb.cyl(p, p - [0, 0, .10 * s], .008, .008, 5, "bronze")
    mb.lathe([(0.0, -.10 * s), (.035 * s, -.105 * s), (.055 * s, -.13 * s), (.062 * s, -.22 * s), (.078 * s, -.27 * s),
              (.068 * s, -.27 * s), (.05 * s, -.21 * s)], 10, "gold", M, cap=False)
    mb.cyl(p - [0, 0, .2 * s], p - [0, 0, .36 * s], .004, .004, 4, "bronze")
    mb.box(p - [0, 0, .42 * s], (.09 * s, .006, .12 * s), "gold", bevel=0)


def shibi(mb, p, side, s, mat="gold"):
    """Gilded ridge finial with a fin of scales. side = +1/-1: which end of the ridge."""
    n = 16
    t = np.linspace(0, 1, n)
    # spine leans out, then curls inwards at the tip
    cx = .10 + .26 * np.sin(t * math.pi * .8) - .95 * t ** 3.2
    cz = 1.45 * t + .10 * t ** 3
    w = .50 * (1 - t ** 2.2) ** .8 * (1 - .12 * np.sin(t * math.pi)) + .05
    th = .22 * (1 - t) ** .5 + .035
    m = 12
    a = np.arange(m) * TAU / m
    ex = 0.75
    sq = lambda v: np.sign(v) * np.abs(v) ** ex
    P = np.zeros((n, m, 3))
    P[..., 0] = side * (cx[:, None] + sq(np.cos(a))[None] * w[:, None])
    P[..., 1] = sq(np.sin(a))[None] * th[:, None]
    P[..., 2] = cz[:, None]
    mb.grid(P * s + p, mat, True, close_v=True, flip=side > 0)
    # fins along the outer edge
    for k in range(9):
        q = .06 + k * .095
        i = np.interp(q, t, np.arange(n))
        x = np.interp(i, np.arange(n), cx + w * .86)
        z = np.interp(i, np.arange(n), cz)
        L = .30 * (1 - q * .55)
        ang = .25 + q * 1.5
        d = np.array([side * math.cos(ang), 0, math.sin(ang)])
        c = p + np.array([side * x, 0, z]) * s
        mb.beam(c - d * .05 * s, c + d * L * s, .10 * s * (1.2 - q), .085 * s, mat, up=(0, 1, 0), bevel=.02 * s)
    # collar bands and cheek spiral
    for z, k in ((.05, 1.12), (.20, 1.05)):
        i = np.interp(z, cz, np.arange(n))
        x = np.interp(i, np.arange(n), cx)
        ww, tt = np.interp(i, np.arange(n), w) * k, np.interp(i, np.arange(n), th) * k
        ring = np.stack([side * (x + sq(np.cos(a)) * ww), sq(np.sin(a)) * tt, a * 0 + z], 1) * s + p
        mb.grid(np.stack([ring, ring + [0, 0, .06 * s]], 1), mat, False, close_u=True, flip=side < 0)
    for sy in (-1, 1):
        mb.blob(p + np.array([side * .22, sy * .20, .52]) * s, (.13 * s, .05 * s, .13 * s), mat, 10, 6)


def main_ridge(mb, L, z, w=.46, h=.95, up=.28, mat="tile", hexband=True, shibi_s=0.0):
    """Great ridge along X at height z, ends curving up."""
    n = 25
    x = np.linspace(-L, L, n)
    zz = z + up * np.abs(x / L) ** 3
    P = np.stack([x, 0 * x, zz], 1)
    lo, band = h * .34, h * .30
    mb.sweep(P, noshi_profile(w, lo, 3)[:], mat)
    q = P + [0, 0, lo]
    k = w * .36
    mb.sweep(q, [(-k, 0), (k, 0), (k, band), (-k, band)], "tile")
    ridge_run(mb, P + [0, 0, lo + band], w * .86, h - lo - band, mat, 3)
    if hexband:
        r = band * .40
        m = int(2 * L / (r * 2.15))
        for xx in np.linspace(-L + r * 1.6, L - r * 1.6, m):
            c = np.array([xx, 0, np.interp(xx, x, zz) + lo + band / 2])
            for sy in (-1, 1):
                Mx = frame(c + [0, sy * k, 0], (-sy, 0, 0), (0, 0, 1), (0, sy, 0))
                mb.lathe([(r, 0), (r, .03), (r * .72, .03), (r * .66, .008), (r * .3, .008), (r * .22, .035), (0, .04)],
                         6, mat, Mx, smooth=False, split=10, cap=False)
    for sx in (-1, 1):
        e = np.array([sx * L, 0, zz[-1] + .10])
        oni(mb, e, (sx, 0, 0), h * 1.05, mat)
        if shibi_s:
            shibi(mb, np.array([sx * (L - .62 * shibi_s), 0, zz[-1] + h * .92]), sx, shibi_s)


def karahafu(mb, W, y0, y1, z, H=1.6, lod=0, pitch=.30, tr=.085):
    """Cusped gable roof: undulating section in XZ, running from y0 (front) back to y1."""
    def Z(u):
        return H * (0.5 + 0.5 * np.cos(np.pi * np.clip(u, -1, 1))) ** 0.92 + .16 * H * np.abs(u) ** 7
    N = 81
    u = np.linspace(-1, 1, N)
    C = np.stack([u * W, z + Z(u)], 1)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])

    def sec(l, dn=0.0):
        """Point on the curve at arc length l, offset dn along its normal."""
        e = .01
        x, zz = np.interp(l, L, C[:, 0]), np.interp(l, L, C[:, 1])
        tx = np.interp(l + e, L, C[:, 0]) - np.interp(l - e, L, C[:, 0])
        tz = np.interp(l + e, L, C[:, 1]) - np.interp(l - e, L, C[:, 1])
        n = np.sqrt(tx * tx + tz * tz) + 1e-9
        return x - tz / n * dn, zz + tx / n * dn
    half = L[-1] / 2
    a = np.linspace(0, math.pi, 7)
    cov = np.stack([-np.cos(a) * tr, np.sin(a) * tr + .02], 1)
    w = pitch / 2 - tr * .8
    pu = np.linspace(-1, 1, 4)
    pan = np.stack([pu * w, -.035 * (1 - pu ** 2) + .012], 1)
    rows = np.arange(y0 + .32, y1, pitch)
    for side in (-1, 1):
        for prof, rr, c, st in ((cov, rows, .28, .02), (pan, rows[:-1] + pitch / 2, .23, .016)):
            k = np.arange(int(half / c) + 1)
            la = k * c
            lb = np.minimum(la + c, half)
            for yy in rr:
                s0 = half + side * (half - la)
                s1 = half + side * (half - lb)
                V = []
                for ll, dz in ((s0, st), (s1, 0)):
                    X, Zz = sec(ll[:, None], prof[None, :, 1] + dz)
                    V.append(np.stack([X, np.broadcast_to(yy + prof[:, 0], X.shape), Zz], -1))
                for i in range(len(k)):
                    mb.grid(np.stack([V[0][i], V[1][i]], 0), "tile", True, flip=side > 0)
            if prof is cov:
                for yy in rr:
                    X, Zz = sec(np.array(half + side * half), .03)
                    mb.cyl((X - side * .04, yy, Zz), (X + side * .03, yy, Zz), tr * 1.1, tr * 1.1, 12, "tile")
    # soffit, boards and rafters following the curve
    for dn, m, fl in ((-.10, "board", True),):
        X, Zz = sec(L, dn)
        P = np.stack([np.stack([X, 0 * X + y0 + .1, Zz], 1), np.stack([X, 0 * X + y1, Zz], 1)], 1)
        mb.grid(P, m, True, flip=False)
    X, Zz = sec(L, -.02)
    for yy in np.arange(y0 + .45, y1, .30):
        X2, Z2 = sec(L[3:-3:2], -.10)
        X3, Z3 = sec(L[3:-3:2], -.20)
        rib = np.stack([np.stack([X2, 0 * X2 + yy - .045, Z2], 1), np.stack([X3, 0 * X3 + yy - .045, Z3], 1),
                        np.stack([X3, 0 * X3 + yy + .045, Z3], 1), np.stack([X2, 0 * X2 + yy + .045, Z2], 1)], 1)
        mb.grid(rib, "verm", False, close_v=True)
    # barge board: thick, moulded, gold edged
    for d0, d1, ya, yb, m in ((.00, -.46, 0, .12, "black"), (.02, -.09, -.035, .13, "gold"), (-.39, -.47, -.03, .10, "gold")):
        T0 = np.stack(sec(L, d0), 1)
        T1 = np.stack(sec(L, d1 * (1.0)), 1)
        rib = np.zeros((N, 4, 3))
        for j, (q, yy) in enumerate(((T0, ya), (T1, ya), (T1, yb), (T0, yb))):
            rib[:, j] = np.stack([q[:, 0], np.full(N, y0 + yy), q[:, 1]], 1)
        mb.grid(rib, m, False, close_v=True)
        mb.ngon(rib[0], m, True)
        mb.ngon(rib[-1], m)
    # verge tile roll along the front edge
    X, Zz = sec(L, .07)
    mb.tube(np.stack([X, 0 * X + y0 + .10, Zz], 1), .10, 10, "tile")
    X, Zz = sec(L, .03)
    mb.tube(np.stack([X, 0 * X + y0 - .03, Zz], 1), .055, 8, "tile")
    # hexagon crests on the barge board
    for l in np.linspace(.07, .93, 9) * L[-1]:
        X, Zz = sec(np.array(l), -.24)
        mb.lathe([(.12, 0), (.12, .03), (.085, .03), (.08, .012), (.045, .012), (.03, .04), (0, .045)], 6, "gold",
                 frame((X, y0 - .002, Zz), (1, 0, 0), (0, 0, 1), (0, -1, 0)), smooth=False, split=10, cap=False)
    # ridge on top and pendant under the crown
    top = z + Z(0)
    n = 10
    P = np.stack([np.zeros(n), np.linspace(y1, y0 + .25, n), np.full(n, top + .05)], 1)
    ridge_run(mb, P, .34, .42)
    oni(mb, np.array([0, y0 + .22, top + .30]), (0, -1, 0), .95)
    gegyo(mb, np.array([0, y0 - .03, top - .42]), (0, -1, 0), 1.0)
    return sec, L


def gegyo(mb, p, out, s, mat="gold"):
    """Carved gable pendant: a boss with paired cloud scrolls and a pointed tail."""
    out = norm(np.asarray(out, float))
    z = np.array([0, 0, 1.0])
    M = frame(p, np.cross(z, out), z, out)
    R = np.array([(0, .12), (.16, .10), (.24, .0), (.38, .04), (.52, -.04), (.60, -.18), (.52, -.27), (.42, -.24),
                  (.40, -.16), (.33, -.20), (.34, -.36), (.24, -.44), (.15, -.40), (.12, -.52), (.05, -.68), (0, -.80)])
    poly = spline(np.vstack([R, (R[1:-1] * [-1, 1])[::-1]]) * s, 4, 80)
    mb.extrude(poly, .07 * s, mat, M, bevel=.010 * s)
    for sx in (-1, 1):
        a = np.linspace(0, 4.2, 14)
        r = .115 * (1 - a / 6.5)
        q = np.stack([sx * (.36 - r * np.cos(a)), -.12 + r * np.sin(a), 0 * a + .04], 1) * s
        mb.tube(q @ M[:3, :3].T + M[:3, 3], .016 * s, 5, mat)
    mb.lathe([(.13 * s, .03), (.13 * s, .075 * s), (.09 * s, .085 * s), (.08 * s, .06 * s), (.04 * s, .06 * s), (0, .11 * s)], 6,
             "bronze", M @ T(0, -.10 * s, 0), smooth=False, split=10)


def irimoya_gable(mb, R, wall="white", mat="verm"):
    """Everything in the triangular gable ends of a hip-and-gable roof, and its ridges."""
    G, B, A = R.G, R.B, R.A
    Gw = G - R.gin
    dg = A - G
    zb = R.z0 + R.h(dg + R.gin) - .10
    yb = B - dg
    n = 25
    t = np.linspace(-1, 1, n)
    y = t * yb
    for sx in (-1, 1):
        def top(yy, dz):
            return R.z0 + R.h(B - np.abs(yy)) + dz
        zt = np.maximum(top(y, -.42), zb)
        P = np.stack([np.stack([np.full(n, sx * Gw), y, np.full(n, zb)], 1), np.stack([np.full(n, sx * Gw), y, zt], 1)], 1)
        mb.grid(P, wall, False, flip=sx < 0)
        o = sx * (Gw + .05)
        # lattice (kitsune-goshi)
        for yy in np.arange(-yb + .35, yb - .3, .17):
            z1 = top(yy, -.45)
            if z1 > zb + .1:
                mb.beam((o, yy, zb), (o, yy, z1), .05, .05, "green", up=(1, 0, 0), bevel=0)
        for zz in np.arange(zb + .25, R.z0 + R.h(B) - .6, .34):
            d = np.interp(zz + .45, R.z0 + R.h(np.linspace(0, B, 60)), np.linspace(0, B, 60))
            ye = B - d
            mb.beam((o + sx * .02, -ye, zz), (o + sx * .02, ye, zz), .05, .05, "green", bevel=0)
        # tie beams and strut
        zz = zb + .30
        for fr, hh in ((.0, .30), (.42, .26)):
            z1 = zb + fr * (R.z0 + R.h(B) - zb)
            d = np.interp(z1 + .5, R.z0 + R.h(np.linspace(0, B, 60)), np.linspace(0, B, 60))
            ye = B - d - .1
            mb.beam((o + sx * .10, -ye, z1 + hh / 2), (o + sx * .10, ye, z1 + hh / 2), .22, hh, mat)
            for q in ((-.45, 0, .45) if fr == 0 else (0,)):
                kaerumata(mb, (o + sx * .10, q * ye, z1 + hh), (sx, 0, 0), .55 if fr == 0 else .7)
        # barge boards, one per slope, following the roof curve
        xo = sx * (G - .06)
        for sy in (-1, 1):
            yy = np.linspace(0, yb + .15, 14) * sy
            pth = np.stack([np.full(14, xo), yy, R.z0 + R.h(B - np.abs(yy)) - .48], 1)
            for w, h0, h1, m, dx in ((.10, .0, .44, "verm", 0), (.13, .37, .45, "gold", .01), (.13, -.02, .04, "gold", .01)):
                q = pth + [sx * dx, 0, 0]
                mb.sweep(q, [(-w / 2, h0), (w / 2, h0), (w / 2, h1), (-w / 2, h1)], m)
            # gilt plates
            for k in (0.05, .5, .97):
                j = k * 13
                c = np.array([np.interp(j, np.arange(14), pth[:, i]) for i in range(3)])
                e = np.array([np.interp(min(j + .4, 13), np.arange(14), pth[:, i]) for i in range(3)])
                s = np.array([np.interp(max(j - .4, 0), np.arange(14), pth[:, i]) for i in range(3)])
                mb.beam(s + [0, 0, .22], e + [0, 0, .22], .125, .36, "gold", bevel=.01)
            # soffit under the verge
            q = np.stack([np.stack([np.full(14, sx * v), yy, R.z0 + R.h(B - np.abs(yy)) - .10], 1) for v in (Gw - .1, G)], 1)
            mb.grid(q, "board", False, flip=(sx * sy > 0))
            for v in np.linspace(.12, .85, 3):
                p2 = pth.copy()
                p2[:, 0] = sx * (Gw + R.gin * v)
                p2[:, 2] += .26
                mb.sweep(p2, [(-.05, 0), (.05, 0), (.05, .11), (-.05, .11)], mat)
            # verge roll and descending ridge
            v = np.stack([np.full(14, sx * (G + .01)), yy, R.z0 + R.h(B - np.abs(yy)) + .05], 1)
            mb.tube(v, .10, 9, "tile")
            yk = np.linspace(.25, B * .60, 12) * sy
            kd = np.stack([np.full(12, sx * (G - .62)), yk, R.z0 + R.h(B - np.abs(yk)) + .02], 1)
            ridge_run(mb, kd, .30, .34)
            oni(mb, kd[-1], (0, sy, 0), .66)
        mb.box((xo, 0, R.z0 + R.h(B) - .30), (.12, .7, .55), "verm")
        gegyo(mb, np.array([xo + sx * .07, 0, R.z0 + R.h(B) - .55]), (sx, 0, 0), 1.25)


def kaerumata(mb, p, out, s, mat="verm", core="gold"):
    """Frog-leg strut with a gilded carving in its opening."""
    out = norm(np.asarray(out, float))
    z = np.array([0, 0, 1.0])
    M = frame(np.asarray(p, float), np.cross(z, out), z, out)
    t = np.linspace(0, 1, 10)
    ox = .10 + .62 * t ** 1.7
    oz = .56 - .50 * t ** 1.15 + .06 * np.sin(t * math.pi)
    R = np.stack([ox, oz], 1)
    R = np.vstack([[[.0, .62], [.16, .62]], R, [[.78, 0]], [[.52, 0]]])
    inn = np.stack([.50 * (1 - t) ** .6, .06 + .34 * t ** .8], 1)
    R = np.vstack([R, inn[1:-1], [[0, .40]]])
    poly = np.vstack([R, (R[1:-1] * [-1, 1])[::-1]]) * s
    mb.extrude(poly, .12 * s, mat, M, bevel=.012 * s)
    mb.lathe([(.17 * s, 0), (.17 * s, .04 * s), (.12 * s, .05 * s), (.11 * s, .02 * s), (.05 * s, .02 * s), (0, .07 * s)], 6, core,
             M @ T(0, .19 * s, -.01), smooth=False, split=10)

"""Plants. Wood goes into a mesh builder; leaves, blossoms and needles are recorded as
points (position, direction, scale) per prototype and instanced later."""
import math
import numpy as np
from meshkit import *

PTS = {}                       # prototype name -> list of (P, D, scale)


def scatter(name, P, D, s):
    P = np.atleast_2d(np.asarray(P, float))
    if len(P):
        PTS.setdefault(name, []).append((P, np.broadcast_to(np.asarray(D, float), P.shape).copy(), np.broadcast_to(np.asarray(s, float), (len(P),)).copy()))


# ------------------------------------------------------------------ prototypes
def _leafpoly(m, pts, mat, M):
    pts = np.asarray(pts, float)
    m.add(pts @ M[:3, :3].T + M[:3, 3], np.arange(len(pts))[None], mat, pts[None, :, :2])


def maple_leaf(m, M, mat, s=1.0):
    """Seven-lobed leaf from slim kites."""
    for a, L, w in ((0, 1.0, .15), (.62, .92, .14), (-.62, .92, .14), (1.25, .72, .12), (-1.25, .72, .12), (1.95, .42, .09), (-1.95, .42, .09)):
        d = np.array([math.sin(a), math.cos(a)])
        n = np.array([d[1], -d[0]])
        q = [(0, 0), d * .42 * L + n * w, d * L, d * .42 * L - n * w]
        z = [0, .02, -.10 * L, .02]
        _leafpoly(m, [(x * s, y * s, k * s) for (x, y), k in zip(q, z)], mat, M)


def protos(lod=0):
    """Local Z = growth direction."""
    rg = np.random.default_rng(11)
    out = {}
    # cherry blossom cluster
    for nm, mat in (("sakura", "sakura"), ("sakura2", "sakura2")):
        m = MB()
        for k in range(6 if lod == 0 else 2):
            d = norm(rg.normal(size=3) + [0, 0, .5])
            c = d * rg.uniform(.05, .13)
            M = look(c, np.cross(d, rg.normal(size=3)), d)
            for j in range(5):
                q = M @ Rz(j * TAU / 5)
                _leafpoly(m, [(0, .004, 0), (.022, .034, .010), (.012, .060, .018), (0, .052, .014), (-.012, .060, .018), (-.022, .034, .010)]
                          if lod == 0 else [(-.012, 0, 0), (.055, .085, .025), (-.055, .085, .025)], mat, q)
        out[nm] = m
    # maple sprays
    for nm in ("maple", "maple2", "maple3"):
        m = MB()
        for k in range(7 if lod == 0 else 3):
            a = k * 2.4 + rg.uniform(0, .5)
            r = .17 * math.sqrt((k + .5) / 7)
            M = T(r * math.cos(a), r * math.sin(a), rg.uniform(-.03, .03)) @ Rz(a - math.pi / 2) @ Rx(rg.uniform(-.45, .15)) @ Ry(rg.uniform(-.3, .3))
            if lod == 0:
                maple_leaf(m, M, nm, rg.uniform(.075, .11))
            else:
                s = .16
                _leafpoly(m, [(0, -.35 * s, 0), (.62 * s, .25 * s, 0), (0, 1.15 * s, -.05), (-.62 * s, .25 * s, 0)], nm, M)
        out[nm] = m
    # pine tufts
    for nm in ("pine", "pinew"):
        m = MB()
        k = 34 if lod == 0 else 8
        for i in range(k):
            z = rg.uniform(.05, 1)
            a = i * 2.39996
            d = np.array([math.cos(a) * math.sqrt(1 - z * z), math.sin(a) * math.sqrt(1 - z * z), z])
            L = rg.uniform(.13, .19)
            n = norm(np.cross(d, rg.normal(size=3))) * (.0050 if lod == 0 else .032)
            V = [d * .01 - n, d * .01 + n, d * L]
            m.add(V, [[0, 1, 2]], nm, np.zeros((1, 3, 2)))
        out[nm] = m
    # bamboo spray
    m = MB()
    for k in range(7 if lod == 0 else 4):
        a = rg.uniform(0, TAU)
        M = Rz(a) @ Rx(-rg.uniform(.2, 1.1)) @ T(0, .02, 0)
        L, w = rg.uniform(.16, .26), .017 if lod == 0 else .026
        _leafpoly(m, [(0, 0, 0), (w, L * .3, .01), (0, L, -.05), (-w, L * .3, .01)], "bleaf", M)
    out["bleaf"] = m
    # clipped-shrub leaves, azalea flower
    m = MB()
    for k in range(6 if lod == 0 else 3):
        M = Rz(k * 2.4) @ Rx(-rg.uniform(.2, 1.0))
        _leafpoly(m, [(0, 0, 0), (.014, .025, .004), (0, .062, 0), (-.014, .025, .004)] if lod == 0
                  else [(0, 0, 0), (.035, .05, .004), (0, .12, 0), (-.035, .05, .004)], "shrub", M)
    out["shrub"] = m
    m = MB()
    for k in range(5):
        M = Rz(k * TAU / 5) @ Rx(.5)
        _leafpoly(m, [(0, 0, 0), (.022, .03, .008), (0, .055, .004), (-.022, .03, .008)], "azalea", M)
    out["azalea"] = m
    # fallen petals and leaves
    for nm, mat in (("petal", "sakura"),):
        m = MB()
        _leafpoly(m, [(0, -.03, 0), (.026, .006, .006), (.012, .034, 0), (0, .026, 0), (-.012, .034, 0), (-.026, .006, .006)], mat, np.eye(4))
        out[nm] = m
    for nm, mat in (("fallen", "maple"), ("fallen2", "maple3")):
        m = MB()
        if lod == 0:
            maple_leaf(m, np.eye(4), mat, .09)
        else:
            _leafpoly(m, [(0, -.05, 0), (.08, .0, 0), (0, .10, 0), (-.08, 0, 0)], mat, np.eye(4))
        out[nm] = m
    # grass tuft
    m = MB()
    for k in range(9 if lod == 0 else 4):
        a = rg.uniform(0, TAU)
        t = rg.uniform(.05, .5)
        L, w = rg.uniform(.14, .32), .007 if lod == 0 else .014
        M = Rz(a) @ Rx(-t)
        q = np.array([(-w, 0, 0), (w, 0, 0), (w * .7, .03, L * .55), (0, .09, L)])
        m.add(q @ M[:3, :3].T, [[0, 1, 2, 3]], "bleaf" if k % 3 else "shrub", np.zeros((1, 4, 2)))
    out["grass"] = m
    return out


# ------------------------------------------------------------------ branching
class Tree:
    def __init__(self, seed, cfg):
        self.rg = np.random.default_rng(seed)
        self.c, self.m, self.tw = cfg, MB(), []

    def limb(self, p, d, L, r, lv):
        c, rg = self.c, self.rg
        n = max(4, int(L / c["step"][lv]))
        P, D = [np.array(p, float)], [norm(d)]
        d = norm(d)
        cur = rg.normal(size=3) * c["wind"][lv]
        for i in range(n):
            cur = cur * .7 + rg.normal(size=3) * c["wind"][lv]
            d = norm(d + cur + np.array([0, 0, c["up"][lv]]) * (1 if i > n * .3 else .4))
            P.append(P[-1] + d * L / n)
            D.append(d)
        P, D = np.array(P), np.array(D)
        t = np.linspace(0, 1, n + 1)
        rr = r * (1 - t * c["tap"][lv])
        if lv == 0:
            rr = rr * (1 + .7 * np.exp(-t * 14))
        self.m.tube(P, np.maximum(rr, .006), (12, 8, 6, 5, 4)[lv], c["bark"], cap=lv < 2 and CFG["lod"] == 0)
        last = lv == len(c["kids"])
        if CFG["lod"] and lv == 3:
            self.m.b.pop()
        if lv >= c["leaf_from"]:
            self.tw.append((P, D, lv))
        if last:
            return
        k = c["kids"][lv]
        a0 = rg.uniform(0, TAU)
        for i in range(k):
            q = c["start"][lv] + (1 - c["start"][lv]) * (i + rg.uniform(.2, .8)) / k
            j = min(int(q * n), n - 1)
            b = P[j] + (P[j + 1] - P[j]) * (q * n - j)
            az = a0 + i * 2.39996 + rg.normal(0, .25)
            ax = norm(np.cross(D[j], [0.3, .1, 1.0]))
            bx = np.cross(D[j], ax)
            an = c["ang"][lv] + rg.normal(0, .14)
            if c.get("flat") and lv >= 1:                 # keep twigs in horizontal fans
                h = norm(np.array([D[j][0], D[j][1], 0]) + 1e-6)
                s = np.array([-h[1], h[0], 0]) * (1 if i % 2 else -1)
                nd = h * math.cos(an) + s * math.sin(an) + np.array([0, 0, rg.normal(.04, .10)])
            else:
                nd = D[j] * math.cos(an) + (ax * math.cos(az) + bx * math.sin(az)) * math.sin(an)
            self.limb(b, nd, L * c["len"][lv] * (1.15 - .55 * q) * rg.uniform(.8, 1.2), max(rr[j] * c["rad"][lv], .008), lv + 1)

    def twigs(self, per_m, spread):
        """Random points around the leaf-bearing shoots."""
        rg = self.rg
        Ps, Ds = [], []
        for P, D, lv in self.tw:
            L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            k = rg.poisson(L * per_m)
            if k == 0:
                continue
            t = rg.uniform(.12, 1, k) * (len(P) - 1)
            i = np.minimum(t.astype(int), len(P) - 2)
            q = P[i] + (P[i + 1] - P[i]) * (t - i)[:, None]
            o = rg.normal(size=(k, 3))
            Ps.append(q + o * spread)
            Ds.append(norm(o + D[i] * .5))
        return np.concatenate(Ps), np.concatenate(Ds)


SAKURA = dict(step=(.30, .35, .3, .25), wind=(.10, .11, .10, .10), up=(.04, .035, -.02, -.06), tap=(.45, .75, .8, .8),
              kids=(6, 6, 6), start=(.55, .22, .15), ang=(.95, .75, .8), len=(1.9, .50, .48), rad=(.62, .5, .5), leaf_from=2, bark="barkc")
MAPLE = dict(step=(.30, .35, .3, .25), wind=(.075, .11, .08, .07), up=(.05, .015, .0, -.03), tap=(.5, .75, .8, .8),
             kids=(10, 6, 6), start=(.26, .22, .12), ang=(1.05, .7, .7), len=(.95, .48, .48), rad=(.5, .5, .5), leaf_from=2, bark="bark", flat=True)


def place(tree, M, scale=1.0):
    """Move a finished tree's points through M."""
    def f(P):
        return P @ M[:3, :3].T + M[:3, 3]
    return f, (lambda D: norm(D @ M[:3, :3].T))


def sakura(wood, p, s=1.0, seed=0, dens=1.0):
    t = Tree(seed, SAKURA)
    rg = t.rg
    t.limb((0, 0, -.25), (rg.normal(0, .22), rg.normal(0, .22), 1), 2.5, .30, 0)
    M = T(*p) @ Rz(rg.uniform(0, TAU)) @ S(s)
    wood.merge(t.m, M)
    P, D = t.twigs(34 * dens, .085)
    f, g = place(t, M)
    P, D = f(P), g(D)
    k = rg.random(len(P)) < .62
    scatter("sakura", P[k], D[k], rg.uniform(.9, 1.5, k.sum()) * s)
    scatter("sakura2", P[~k], D[~k], rg.uniform(.9, 1.5, (~k).sum()) * s)
    return len(P)


def maple(wood, p, s=1.0, seed=0, hue=(.6, .3, .1), dens=1.0):
    t = Tree(seed, MAPLE)
    rg = t.rg
    t.limb((0, 0, -.25), (rg.normal(0, .16), rg.normal(0, .16), 1), 4.8, .22, 0)
    M = T(*p) @ Rz(rg.uniform(0, TAU)) @ S(s)
    wood.merge(t.m, M)
    P, D = t.twigs(24 * dens, .07)
    D = norm(D * .35 + [0, 0, 1])
    f, g = place(t, M)
    P, D = f(P), g(D)
    r = rg.random(len(P)) + .25 * fbm(P * .5, 2, seed)
    e = np.cumsum(hue)
    for nm, a, b in (("maple", -9, e[0]), ("maple2", e[0], e[1]), ("maple3", e[1], 9)):
        k = (r >= a) & (r < b)
        scatter(nm, P[k], D[k], rg.uniform(.9, 1.45, k.sum()) * s)
    return len(P)


def pine(wood, p, s=1.0, seed=0, lean=(0, 0), snow=None, H=6.0, pads=11):
    """Garden pine: a bent trunk carrying flat clouds of needles."""
    rg = np.random.default_rng(seed)
    M = T(*p) @ Rz(rg.uniform(0, TAU) if lean == (0, 0) else 0) @ S(s)
    n = 22
    t = np.linspace(0, 1, n)
    amp = rg.uniform(.35, .75)
    ph = rg.uniform(0, TAU)
    C = np.stack([lean[0] * t ** 1.3 + amp * np.sin(t * 7 + ph) * t * (1.15 - t), lean[1] * t ** 1.3 + amp * np.cos(t * 6 + ph) * t * (1.15 - t), H * t - .3], 1)
    m = MB()
    m.tube(C, .24 * (1 - .75 * t) * (1 + .6 * np.exp(-t * 12)), 11, "bark")
    nm = "pinew" if snow is not None else "pine"
    f = lambda Q: Q @ M[:3, :3].T + M[:3, 3]
    for i in range(pads):
        q = .30 + .70 * i / (pads - 1)
        c = np.array([np.interp(q, t, C[:, k]) for k in range(3)])
        a = i * 2.39996 + rg.normal(0, .3)
        L = (2.5 * (1 - q) ** .7 + .25) * rg.uniform(.75, 1.2) if i < pads - 1 else .05
        d = np.array([math.cos(a), math.sin(a), 0])
        e = c + d * L + [0, 0, .12 * L + .12]
        u = np.linspace(0, 1, 8)
        B = c + (e - c) * u[:, None] + np.stack([0 * u, 0 * u, -.30 * L * .5 * np.sin(u * math.pi)], 1) + np.array([-d[1], d[0], 0]) * (np.sin(u * 5) * .10 * L)[:, None]
        if L > .1:
            m.tube(B, .085 * (1 - .6 * u) * (1.2 - q), 7, "bark")
        rx = (1.05 * (1 - q) + .62) * rg.uniform(.85, 1.15)
        rz = rx * .26
        for w in range(6 if CFG["lod"] == 0 else 2):          # twigs under the pad
            b = rg.uniform(0, TAU)
            m.cyl(B[-1] if L > .1 else c, e + [math.cos(b) * rx * .7, math.sin(b) * rx * .7, rz * .3], .022, .008, 5, "bark")
        k = int(330 * rx ** 1.6)
        z = rg.uniform(-.15, 1, k)
        b = rg.uniform(0, TAU, k)
        rr = np.sqrt(np.maximum(1 - z * z, 0)) * rg.uniform(.75, 1.02, k)
        lump = 1 + .22 * np.sin(b * 3 + i) * rr
        Q = np.stack([np.cos(b) * rr * rx * lump, np.sin(b) * rr * rx * lump, z * rz * rg.uniform(.7, 1.1, k)], 1)
        N = norm(np.stack([np.cos(b) * rr * .7, np.sin(b) * rr * .7, z * .9 + .55], 1))
        scatter(nm, f(e + Q), norm(N @ M[:3, :3].T), rg.uniform(.9, 1.4, k) * s)
        if snow is not None:
            for w in range(int(5 + 4 * rx) if CFG["lod"] == 0 else 4):
                b = rg.uniform(0, TAU)
                r0 = math.sqrt(rg.random()) * rx * .78
                snow.blob(f(e + np.array([math.cos(b) * r0, math.sin(b) * r0, rz * .92 * math.sqrt(max(0, 1 - (r0 / rx) ** 2))])),
                          np.array([.36, .36, .13]) * (1 if CFG["lod"] == 0 else 1.35) * rg.uniform(.7, 1.35) * s * min(1, rx), "snow", 10, 6, noise=.30, seed=i * 7 + w)
    wood.merge(m, M)
    return f(C[-1])


def bamboo(wood, c, n=36, spread=2.4, H=9.0, seed=0, ground=None):
    rg = np.random.default_rng(seed)
    for i in range(n):
        x, y = c[0] + rg.normal(0, spread * .5), c[1] + rg.normal(0, spread * .5)
        z = ground(x, y) if ground else c[2]
        h = H * rg.uniform(.7, 1.1)
        r = rg.uniform(.035, .055)
        a = rg.uniform(0, TAU)
        b = rg.uniform(.5, 1.7)
        t = np.linspace(0, 1, 15)
        P = np.stack([x + math.cos(a) * b * t ** 2.6, y + math.sin(a) * b * t ** 2.6, z - .1 + h * t * (1 - .05 * t * b)], 1)
        wood.tube(P, r * (1 - .7 * t), 8, "bamboo", cap=False)
        L = np.linspace(.05, .92, int(h / .42))
        for q in L if CFG["lod"] == 0 else []:
            p = np.array([np.interp(q, t, P[:, k]) for k in range(3)])
            rr = r * (1 - .7 * q)
            wood.lathe([(rr * 1.0, -.02), (rr * 1.18, 0), (rr * 1.0, .02)], 8, "bamboo", T(*p), cap=False)
        k = int(h * 15)
        q = rg.uniform(.38, 1, k)
        p = np.stack([np.interp(q, t, P[:, j]) for j in range(3)], 1)
        o = rg.normal(size=(k, 3)) * [1, 1, .5]
        o = norm(o) * (rg.uniform(.1, .85, k) * (1.25 - q))[:, None]
        scatter("bleaf", p + o + [0, 0, -.05], norm(o + [0, 0, -.25]), rg.uniform(.9, 1.6, k))


def shrub(wood, p, r, seed=0, flower=0.0, mat="shrub"):
    """Clipped azalea mound."""
    rg = np.random.default_rng(seed)
    r = np.asarray(r, float)
    wood.blob(p, r * .93, "moss", 16, 9, noise=.12, seed=seed)
    k = int(900 * (r[0] * r[1]) ** .8)
    z = rg.uniform(-.1, 1, k)
    b = rg.uniform(0, TAU, k)
    q = np.sqrt(np.maximum(1 - z * z, 0))
    N = np.stack([np.cos(b) * q, np.sin(b) * q, z], 1)
    bump = 1 + .12 * fbm(N * 1.7 + np.asarray(p) * 3.1 + seed, 3)[:, None]
    P = p + N * r * bump * rg.uniform(.93, 1.02, k)[:, None]
    fl = rg.random(k) < flower
    scatter("shrub", P[~fl], norm(N + rg.normal(0, .35, (len(N), 3))[...])[~fl], rg.uniform(.9, 1.5, (~fl).sum()))
    if flower:
        scatter("azalea", P[fl] + N[fl] * .03, N[fl], rg.uniform(.9, 1.4, fl.sum()))


def lilies(m, c, z, n, seed=0, flowers=5, keep=None):
    rg = np.random.default_rng(seed)
    got = []
    for _ in range(n * 6):
        a, q = rg.uniform(0, TAU), math.sqrt(rg.random()) * .84
        x, y = c[0] + math.cos(a) * q * c[2], c[1] + math.sin(a) * q * c[3]
        r = rg.uniform(.16, .36)
        if len(got) >= n or any(math.hypot(x - u, y - v) < r + w for u, v, w in got) or (keep and not keep(x, y)):
            continue
        got.append((x, y, r))
        th = np.linspace(.18, TAU - .18, 18) + rg.uniform(0, TAU)
        ring = np.stack([x + np.cos(th) * r, y + np.sin(th) * r, 0 * th + z + .016], 1)
        V = np.vstack([ring, [x, y, z + .010]])
        i = np.arange(17)
        m.add(V, np.stack([i, i + 1, 0 * i + 18], 1), "lily", V[np.stack([i, i + 1, 0 * i + 18], 1)][..., :2], True)
    for x, y, r in got[:flowers]:
        for k, (cnt, tilt, L) in enumerate(((8, 1.05, .20), (8, .62, .19), (5, .25, .15))):
            for j in range(cnt):
                M = T(x + r * .4, y, z + .04) @ Rz((j + k * .5) * TAU / cnt) @ Rx(-tilt + 0)
                q = np.array([(0, 0, 0), (.045, .02, L * .45), (.0, .0, L), (-.045, .02, L * .45)])
                m.add(q @ M[:3, :3].T + M[:3, 3], [[0, 1, 2, 3]], "lotus", np.zeros((1, 4, 2)))
        m.blob((x + r * .4, y, z + .08), (.035, .035, .04), "goldleaf", 8, 5)


def litter(name, c, r, n, zf, seed=0, ok=None, s=(0.9, 1.5), tilt=.25):
    """Fallen leaves or petals on whatever lies below."""
    rg = np.random.default_rng(seed)
    a, q = rg.uniform(0, TAU, n), np.sqrt(rg.random(n)) * r
    x, y = c[0] + np.cos(a) * q, c[1] + np.sin(a) * q
    z = zf(x, y)
    k = np.isfinite(z)
    if ok is not None:
        k &= ok(x, y)
    P = np.stack([x, y, z + .015], 1)[k]
    scatter(name, P, norm(rg.normal(0, tilt, (len(P), 3)) + [0, 0, 1]), rg.uniform(*s, len(P)))

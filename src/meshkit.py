"""Small numpy mesh-building kit.

An ``MB`` (mesh builder) collects vertex/face blocks with a material name, UVs in
metres (grain runs along U) and a random value per part. Builders can be merged into
each other through one or many 4x4 matrices, warped, and finally turned into a
Blender mesh.
"""
import math
import numpy as np

RNG = np.random.default_rng(7)
TAU = 2 * math.pi
CFG = {"lod": 0}          # 1 = light version for real-time use


# ---------------------------------------------------------------- matrices
def T(x=0, y=0, z=0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def S(x, y=None, z=None):
    y = x if y is None else y
    z = x if z is None else z
    return np.diag([x, y, z, 1.0])


def frame(o, x, y, z):
    """Matrix taking local axes to the given world axes at origin o."""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, o
    return m


def norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-12, 1, n)


def look(o, fwd, up=(0, 0, 1)):
    """Local +Y -> fwd, +Z -> close to up."""
    f = norm(fwd)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x = norm(x)
    return frame(o, x, f, np.cross(x, f))


# ---------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed=0):
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def vnoise(p, seed=0):
    """Value noise in [-1, 1] at points p (n,3)."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) \
                    * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + w * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out * 2 - 1


def fbm(p, oct=4, seed=0, gain=0.5, lac=2.03):
    p = np.asarray(p, float)
    a, s, t = 1.0, 0.0, 0.0
    for k in range(oct):
        s = s + a * vnoise(p, seed + k * 17)
        t += a
        p = p * lac + 11.3
        a *= gain
    return s / t


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spline(poly, n=4, sharp=65, closed=True):
    """Catmull-Rom smoothing of an outline that keeps corners sharper than `sharp` degrees."""
    P = np.asarray(poly, float)
    if CFG["lod"]:
        n = max(1, n // 2)
    m = len(P)
    c = math.cos(math.radians(sharp))
    e = norm(np.roll(P, -1, 0) - P)
    hard = np.sum(e * np.roll(e, 1, 0), 1) < c
    if not closed:
        hard[0] = hard[-1] = True
    out = []
    for i in range(m if closed else m - 1):
        p1, p2 = P[i], P[(i + 1) % m]
        p0 = p1 - (p2 - p1) if hard[i] else P[i - 1]
        p3 = p2 + (p2 - p1) if hard[(i + 1) % m] else P[(i + 2) % m]
        for t in np.arange(n) / n:
            out.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                             + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


# ---------------------------------------------------------------- templates
def _cbox_template():
    """Chamfered box: V = sign*half - sign*inset*bevel."""
    sg, ins, faces = [], [], []
    idx = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                for a in range(3):
                    idx[(sx, sy, sz, a)] = len(sg)
                    sg.append((sx, sy, sz))
                    ins.append([0 if k == a else 1 for k in range(3)])
    sg, ins = np.array(sg, float), np.array(ins, float)
    P = sg - sg * ins * 0.2
    quads, tris = [], []

    def orient(f):
        p = P[f]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        return f if np.dot(n, p.mean(0)) > 0 else f[::-1]
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (-1, 1):
            f = []
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                k = [0, 0, 0]
                k[a], k[b], k[c] = s, u, v
                f.append(idx[(*k, a)])
            quads.append(orient(f))
        for u in (-1, 1):
            for v in (-1, 1):
                k0, k1 = [0, 0, 0], [0, 0, 0]
                k0[a], k0[b], k0[c] = -1, u, v
                k1[a], k1[b], k1[c] = 1, u, v
                quads.append(orient([idx[(*k0, b)], idx[(*k1, b)], idx[(*k1, c)], idx[(*k0, c)]]))
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                tris.append(orient([idx[(sx, sy, sz, a)] for a in range(3)]))
    return sg, ins, np.array(quads), np.array(tris)


_CB = _cbox_template()
_BX_V = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
_BX_F = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])


class Block:
    __slots__ = ("V", "F", "mat", "sm", "uv", "rnd")

    def __init__(s, V, F, mat, sm, uv, rnd):
        s.V, s.F, s.mat, s.sm, s.uv, s.rnd = V, F, mat, sm, uv, rnd


def auto_uv(V, F, g):
    """Box-projected UVs in metres, U along grain axis g."""
    P = V[F]                                   # m,k,3
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n = norm(n)
    g = norm(np.asarray(g, float))
    end = np.abs(n @ g) > 0.85
    alt = np.array([1.0, 0, 0]) if abs(g[0]) < 0.8 else np.array([0, 1.0, 0])
    alt = norm(alt - g * (alt @ g))
    G = np.where(end[:, None], alt, g)
    B = norm(np.cross(n, G))
    G = np.cross(B, n)
    return np.stack([np.einsum("mkc,mc->mk", P, G), np.einsum("mkc,mc->mk", P, B)], -1)


class MB:
    def __init__(self):
        self.b = []

    # ------------------------------------------------------------ core
    def add(self, V, F, mat, uv=None, smooth=False, rnd=None, grain=(1, 0, 0)):
        V = np.asarray(V, float).reshape(-1, 3)
        F = np.asarray(F, int)
        if F.size == 0:
            return self
        if uv is None:
            uv = auto_uv(V, F, grain) + RNG.random(2) * 20
        if rnd is None:
            rnd = np.full(len(F), RNG.random())
        elif np.isscalar(rnd):
            rnd = np.full(len(F), rnd)
        self.b.append(Block(V, F, mat, smooth, np.asarray(uv, float), np.asarray(rnd, float)))
        return self

    def merge(self, o, M=None, mat=None):
        """Add another builder, optionally through one matrix or a stack of them."""
        Ms = np.eye(4)[None] if M is None else np.asarray(M, float)
        if Ms.ndim == 2:
            Ms = Ms[None]
        k = len(Ms)
        if k == 0:
            return self
        flip = np.linalg.det(Ms[0, :3, :3]) < 0
        jit = RNG.random(k)
        for b in o.b:
            n, m = len(b.V), len(b.F)
            V = np.einsum("kij,nj->kni", Ms[:, :3, :3], b.V) + Ms[:, None, :3, 3]
            F = (b.F[None] + (np.arange(k) * n)[:, None, None]).reshape(-1, b.F.shape[1])
            uv = np.tile(b.uv, (k, 1, 1)) + np.repeat(jit, m)[:, None, None] * 13.7
            rnd = (np.tile(b.rnd, k) + np.repeat(jit, m)) % 1.0 if k > 1 or M is not None else b.rnd
            if flip:
                F, uv = F[:, ::-1], uv[:, ::-1]
            mt = b.mat if mat is None else mat.get(b.mat, b.mat)
            self.b.append(Block(V.reshape(-1, 3), F, mt, b.sm, uv, rnd))
        return self

    def warp(self, fn):
        for b in self.b:
            b.V = fn(b.V)
        return self

    def tf(self, M):
        M = np.asarray(M)
        return self.warp(lambda V: V @ M[:3, :3].T + M[:3, 3])

    @property
    def tris(self):
        return sum(len(b.F) * (b.F.shape[1] - 2) for b in self.b)

    # ------------------------------------------------------------ boxes
    def boxes(self, C, size, mat, bevel=0.0, R=None, grain=None, rnd=None):
        """Many boxes at once. C (n,3), size (3,) or (n,3), R (3,3) or (n,3,3)."""
        C = np.atleast_2d(np.asarray(C, float))
        n = len(C)
        if n == 0:
            return self
        H = np.broadcast_to(np.asarray(size, float), (n, 3)) / 2
        R = np.broadcast_to(np.eye(3) if R is None else np.asarray(R, float), (n, 3, 3))
        ax = int(np.argmax(H[0])) if grain is None else grain
        if CFG["lod"] and H.min() * 2 < .5:
            bevel = 0
        if rnd is None:
            rnd = RNG.random(n)
        off = RNG.random((n, 2)) * 20

        def emit(L, F):
            k = L.shape[1]
            V = np.einsum("nij,nkj->nki", R, L) + C[:, None]
            f = (F[None] + (np.arange(n) * k)[:, None, None]).reshape(-1, F.shape[1])
            g = np.zeros(3)
            g[ax] = 1
            uv = auto_uv(L.reshape(-1, 3), f, g) + np.repeat(off, len(F), 0)[:, None]
            self.b.append(Block(V.reshape(-1, 3), f, mat, False, uv, np.repeat(rnd, len(F))))
        if bevel > 0:
            sg, ins, Q, Tr = _CB
            bv = np.minimum(bevel, H.min(1) * 0.6)[:, None, None]
            L = sg[None] * H[:, None] - sg[None] * ins[None] * bv
            emit(L, Q)
            emit(L, Tr)
        else:
            emit(_BX_V[None] * H[:, None], _BX_F)
        return self

    def box(self, c, size, mat, bevel=0.012, M=None, grain=None):
        R = None
        c = np.asarray(c, float)
        if M is not None:
            M = np.asarray(M)
            R, c = M[:3, :3], M[:3, :3] @ c + M[:3, 3]
        return self.boxes([c], size, mat, bevel, R, grain)

    def beam(self, p0, p1, w, h, mat, up=(0, 0, 1), bevel=0.012, ext=0.0):
        """Rectangular beam from p0 to p1; w is sideways, h is along up."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        M = look((p0 + p1) / 2, d, up)
        return self.boxes([M[:3, 3]], (w, L + 2 * ext, h), mat, bevel, M[:3, :3], 1)

    def beams(self, P0, P1, w, h, mat, up=(0, 0, 1), bevel=0.0):
        P0, P1 = np.atleast_2d(P0).astype(float), np.atleast_2d(P1).astype(float)
        if len(P0) == 0:
            return self
        d = P1 - P0
        L = np.linalg.norm(d, axis=1)
        f = d / L[:, None]
        x = norm(np.cross(f, np.asarray(up, float)))
        z = np.cross(x, f)
        R = np.stack([x, f, z], -1)
        sz = np.stack([np.full(len(L), w), L, np.full(len(L), h)], 1)
        return self.boxes((P0 + P1) / 2, sz, mat, bevel, R, 1)

    # ------------------------------------------------------------ surfaces
    def grid(self, P, mat, smooth=True, uv=None, close_u=False, close_v=False, rnd=None, flip=False):
        """Quad grid from P (nu,nv,3)."""
        P = np.asarray(P, float)
        nu, nv = P.shape[:2]
        if uv is None:
            du = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
            dv = np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0)
            u = np.concatenate([[0], np.cumsum(du)])
            v = np.concatenate([[0], np.cumsum(dv)])
            if close_u:
                u = np.append(u, u[-1] + np.linalg.norm(P[0] - P[-1], axis=1).mean())
            if close_v:
                v = np.append(v, v[-1] + np.linalg.norm(P[:, 0] - P[:, -1], axis=1).mean())
            o = RNG.random(2) * 20
            uv = np.stack(np.meshgrid(u + o[0], v + o[1], indexing="ij"), -1)
        i = np.arange(nu if close_u else nu - 1)
        j = np.arange(nv if close_v else nv - 1)
        I, J = np.meshgrid(i, j, indexing="ij")
        I, J = I.ravel(), J.ravel()
        I1, J1 = (I + 1), (J + 1)
        F = np.stack([(I % nu) * nv + J % nv, (I1 % nu) * nv + J % nv,
                      (I1 % nu) * nv + J1 % nv, (I % nu) * nv + J1 % nv], 1)
        UV = np.stack([uv[I, J], uv[I1, J], uv[I1, J1], uv[I, J1]], 1)
        if flip:
            F, UV = F[:, ::-1], UV[:, ::-1]
        return self.add(P.reshape(-1, 3), F, mat, UV, smooth, rnd)

    def fan(self, ring, mat, flip=False, center=None):
        """Cap a closed ring with triangles around its centre."""
        ring = np.asarray(ring, float)
        n = len(ring)
        c = ring.mean(0) if center is None else center
        V = np.vstack([ring, c])
        i = np.arange(n)
        F = np.stack([i, (i + 1) % n, np.full(n, n)], 1)
        if flip:
            F = F[:, ::-1]
        nrm = norm(np.cross(ring[1] - ring[0], ring[2] - ring[0]))
        g = (1, 0, 0) if abs(nrm[0]) < 0.8 else (0, 1, 0)
        return self.add(V, F, mat, grain=g)

    def lathe(self, prof, seg, mat, M=None, smooth=True, phase=0.0, cap=True, split=None, squash=(1, 1)):
        """Revolve [(r, z), ...] about local Z. Sharp profile corners are split so they stay crisp."""
        prof = np.asarray(prof, float)
        if CFG["lod"] and seg > 8:
            seg = max(6, int(seg * .55))
        a = np.arange(seg) * TAU / seg + phase
        cs = np.stack([np.cos(a) * squash[0], np.sin(a) * squash[1]], 1)

        def ring(r, z):
            return np.column_stack([cs * r, np.full(seg, z)])
        M = np.eye(4) if M is None else M
        R, o = M[:3, :3], M[:3, 3]
        runs, cur = [], [prof[0]]
        lim = math.cos(math.radians(32 if split is None else split))
        for k in range(1, len(prof)):
            cur.append(prof[k])
            if k < len(prof) - 1:
                d0, d1 = norm(prof[k] - prof[k - 1]), norm(prof[k + 1] - prof[k])
                if d0 @ d1 < lim:
                    runs.append(cur)
                    cur = [prof[k]]
        runs.append(cur)
        rn = RNG.random()
        for run in runs:
            P = np.stack([ring(r, z) for r, z in run], 1) @ R.T + o
            if smooth:
                self.grid(P, mat, True, close_u=True, rnd=rn)
            else:
                for s in range(seg):
                    q = P[[s, (s + 1) % seg]]
                    self.grid(q, mat, False, rnd=rn)
        if cap:
            if prof[-1, 0] > 1e-6:
                self.fan(ring(*prof[-1]) @ R.T + o, mat)
            if prof[0, 0] > 1e-6:
                self.fan(ring(*prof[0]) @ R.T + o, mat, flip=True)
        return self

    def cyl(self, p0, p1, r0, r1, seg, mat, smooth=True, cap=True):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        up = (0, 1, 0) if abs(d[2]) > 0.9 * L else (0, 0, 1)
        z = d / L
        x = norm(np.cross(up, z))
        return self.lathe([(r0, 0), (r1, L)], seg, mat, frame(p0, x, np.cross(z, x), z), smooth, cap=cap)

    def sweep(self, path, prof, mat, up=(0, 0, 1), smooth=False, cap=True, scale=None, closed=True, mats=None):
        """Sweep a 2D profile (side, up) along a path. Flat shading splits every profile edge."""
        path = np.asarray(path, float)
        prof = np.asarray(prof, float)
        t = norm(np.gradient(path, axis=0))
        up = np.broadcast_to(np.asarray(up, float), path.shape)
        x = norm(np.cross(t, up))
        z = np.cross(x, t)
        sc = np.ones((len(path), 1)) if scale is None else np.asarray(scale, float).reshape(len(path), -1)
        P = path[:, None] + x[:, None] * (prof[None, :, 0] * sc[:, :1])[..., None] \
            + z[:, None] * (prof[None, :, 1] * sc[:, -1:])[..., None]
        # orientation: make faces look outward for a CCW profile
        area = 0.5 * np.sum(prof[:, 0] * np.roll(prof[:, 1], -1) - np.roll(prof[:, 0], -1) * prof[:, 1])
        fl = area < 0
        m = len(prof)
        rn = RNG.random()
        if smooth and mats is None:
            self.grid(P, mat, True, close_v=closed, rnd=rn, flip=fl)
        else:
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            o = RNG.random(2) * 20
            for j in range(m if closed else m - 1):
                k = (j + 1) % m
                w = np.linalg.norm(prof[k] - prof[j])
                uv = np.stack(np.meshgrid(L + o[0], np.array([0, w]) + o[1] + j * .37, indexing="ij"), -1)
                self.grid(P[:, [j, k]], mat if mats is None else mats[j], smooth, uv, rnd=rn, flip=fl)
        if cap and closed:
            self.ngon(P[0], mat, fl)
            self.ngon(P[-1], mat, not fl)
        return self

    def tube(self, path, r, seg, mat, smooth=True, cap=True):
        if CFG["lod"]:
            seg = max(3, int(seg * .6))
        a = np.arange(seg) * TAU / seg
        r = np.broadcast_to(np.asarray(r, float), (len(path),))
        t = norm(np.gradient(np.asarray(path, float), axis=0))
        up = np.array([0, 0, 1.0]) if np.abs(t[:, 2]).max() < 0.95 else np.array([0.31, 0.95, 0.05])
        return self.sweep(path, np.stack([np.cos(a), np.sin(a)], 1), mat, up, smooth, cap, r[:, None])

    def ngon(self, ring, mat, flip=False):
        ring = np.asarray(ring, float)
        F = np.arange(len(ring))[None]
        if flip:
            F = F[:, ::-1]
        n = np.zeros(3)
        for i in range(len(ring)):
            n += np.cross(ring[i], ring[(i + 1) % len(ring)])
        n = norm(n)
        g = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0])
        g = norm(g - n * (g @ n))
        b = np.cross(n, g)
        P = ring[F[0]]
        uv = np.stack([P @ g, P @ b], -1)[None] + RNG.random(2) * 20
        return self.add(ring, F, mat, uv, False)

    def extrude(self, poly, depth, mat, M=None, bevel=0.0, side=None, smooth_side=False):
        """Extrude a CCW polygon (x,y) symmetric about local Z=0."""
        poly = np.asarray(poly, float)
        if CFG["lod"]:
            bevel = 0
        a = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
        if a < 0:
            poly = poly[::-1]
        M = np.eye(4) if M is None else M
        n = len(poly)
        e0, e1 = norm(poly - np.roll(poly, 1, 0)), norm(np.roll(poly, -1, 0) - poly)
        nn = np.stack([e0[:, 1] + e1[:, 1], -e0[:, 0] - e1[:, 0]], 1)
        ln = np.sum(nn * nn, 1, keepdims=True)
        nn = 2 * nn / np.maximum(ln, 0.7)
        h = depth / 2

        def lay(inset, z):
            p = poly - nn * inset
            return np.column_stack([p, np.full(n, z)]) @ M[:3, :3].T + M[:3, 3]
        flip = np.linalg.det(M[:3, :3]) < 0
        rn = RNG.random()
        zs = [(bevel, -h), (0, -h + bevel), (0, h - bevel), (bevel, h)] if bevel > 0 else [(0, -h), (0, h)]
        R = [lay(*q) for q in zs]
        for k in range(len(R) - 1):
            mt = mat if side is None else side
            P = np.stack([R[k], R[k + 1]], 1)
            if smooth_side:
                self.grid(P, mt, True, close_u=True, rnd=rn, flip=flip)
            else:
                i = np.arange(n)
                j = (i + 1) % n
                V = np.concatenate([P[i, 0], P[j, 0], P[j, 1], P[i, 1]])
                F = np.stack([i, i + n, i + 2 * n, i + 3 * n], 1)
                if flip:
                    F = F[:, ::-1]
                self.add(V, F, mt, None, False, rn, grain=M[:3, 0])
        self.ngon(R[0], mat, not flip)
        self.ngon(R[-1], mat, flip)
        return self

    def blob(self, c, r, mat, seg=10, rings=6, noise=0.0, M=None, seed=0):
        """Ellipsoid, optionally lumpy."""
        if CFG["lod"]:
            seg, rings = max(5, int(seg * .7)), max(3, int(rings * .7))
        th = np.linspace(0, math.pi, rings + 1)
        ph = np.arange(seg) * TAU / seg
        n = np.stack([np.outer(np.cos(ph), np.sin(th)), np.outer(np.sin(ph), np.sin(th)),
                      np.outer(np.ones(seg), np.cos(th))], -1)
        c = np.asarray(c, float)
        k = 1.0
        if noise:
            k = 1 + noise * fbm(n * 1.7 + c * 3.1 + seed, 3)[..., None]
        P = n * np.broadcast_to(np.asarray(r, float), (3,)) * k
        if M is not None:
            P = P @ np.asarray(M)[:3, :3].T
        return self.grid(P + c, mat, True, close_u=True, flip=True)


# ---------------------------------------------------------------- to Blender
def to_mesh(mb, name, get_mat):
    import bpy
    blocks = [b for b in mb.b if len(b.F)]
    names = []
    for b in blocks:
        if b.mat not in names:
            names.append(b.mat)
    V = np.concatenate([b.V for b in blocks])
    off = np.cumsum([0] + [len(b.V) for b in blocks[:-1]])
    loops = np.concatenate([(b.F + o).ravel() for b, o in zip(blocks, off)])
    tot = np.concatenate([np.full(len(b.F), b.F.shape[1]) for b in blocks])
    start = np.concatenate([[0], np.cumsum(tot)[:-1]])
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", (np.round(V * 4096) / 4096).astype(np.float32).ravel())     # quarter-millimetre grid: the file packs far smaller
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(tot))
    me.polygons.foreach_set("loop_start", start.astype(np.int32))
    me.polygons.foreach_set("material_index",
                            np.concatenate([np.full(len(b.F), names.index(b.mat)) for b in blocks]).astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.concatenate([np.full(len(b.F), b.sm) for b in blocks]))
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", (np.round(np.concatenate([b.uv.reshape(-1, 2) for b in blocks]) * 1024) / 1024).astype(np.float32).ravel())
    at = me.attributes.new("rnd", "FLOAT", "FACE")
    at.data.foreach_set("value", (np.round(np.concatenate([b.rnd for b in blocks]) * 1024) / 1024).astype(np.float32))
    for n in names:
        me.materials.append(get_mat(n))
    me.update(calc_edges=True)
    return me

"""Real-time version: writes a GLB with baked occlusion and lantern light.
python3 web_export.py out.glb"""
import json, math, struct, sys, time
import bpy
import numpy as np
from embreex import rtcore_scene as rtcs
from embreex.mesh_construction import TriangleMesh
from mathutils.geometry import tessellate_polygon
from meshkit import *
import flora as F
import materials
import scatter_bl
import scene
import setdress
import terrain as G
import timber

t0 = time.time()
log = lambda *a: print("[%.1fs]" % (time.time() - t0), *a, flush=True)
PARTS, LAMPS = [], []


def grab(mb, name, c, loc=(0, 0, 0), rot=0.0):
    M = T(*loc) @ Rz(rot)
    PARTS.append((name, mb, M))
    for p, s in timber.HOOKS:
        LAMPS.append(((M @ np.append(p, 1))[:3], 11.0 * s, .30 * s))
    timber.HOOKS.clear()


def grab_lamp(kind, name, p, c, **kw):
    LAMPS.append((np.array(p, float), kw["energy"], kw["shadow_soft_size"]))
    return {}


def grab_text(s, size, p, rot, c, mat="gold", font=None, depth=.02):
    ob = TEXT(s, size, p, rot, c, mat, font, depth, True)
    ob.data.bevel_depth, ob.data.resolution_u = 0, 3
    bpy.context.view_layer.update()
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    me.calc_loop_triangles()
    V = np.array([v.co for v in me.vertices])
    Fc = np.array([t.vertices for t in me.loop_triangles])
    m = MB()
    m.add(V, Fc, "gold")
    PARTS.append(("text", m, np.array(ob.matrix_world)))


# ------------------------------------------------------------------ material groups in the GLB
GROUP = {}
for g, names in dict(paint="verm ochre green black redlac cloth white board bamboo", wood="wood woodold deck bark barkc rope",
                     tile="tile", stone="stone stoned basalt turtle moss soil ", sand="gravel snow", gold="gold goldleaf", bronze="bronze",
                     glow="paper shoji flame", glowred="redpaper", water="water", fall="fall", eye="eye",
                     leaf="lily lotus sakura sakura2 maple maple2 maple3 pine pinew bleaf shrub azalea").items():
    for n in names.split():
        GROUP[n] = g


def triangulate(mb, M):
    """World-space, subdivided, flat arrays: V, N, uv, mat id, rnd (three corners per triangle)."""
    out = []
    R, o = M[:3, :3], M[:3, 3]
    for b in mb.b:
        V = b.V @ R.T + o
        k = b.F.shape[1]
        if b.sm:
            fn = np.cross(V[b.F[:, 1]] - V[b.F[:, 0]], V[b.F[:, 2]] - V[b.F[:, 0]])
            if k == 4:
                fn = fn + np.cross(V[b.F[:, 2]] - V[b.F[:, 0]], V[b.F[:, 3]] - V[b.F[:, 0]])
            vn = np.zeros_like(V)
            for j in range(k):
                np.add.at(vn, b.F[:, j], fn)
            NN = norm(vn)[b.F]
        else:
            P = V[b.F]
            fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            if k > 3:
                fn = np.zeros((len(P), 3))
                for j in range(k):
                    fn += np.cross(P[:, j], P[:, (j + 1) % k])
            NN = np.repeat(norm(fn)[:, None], k, 1)
        P, uv, rnd = V[b.F], b.uv, b.rnd
        if k == 4:                                       # split long quads so baked light has somewhere to live
            a = np.maximum(np.linalg.norm(P[:, 1] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 3], axis=1))
            c = np.maximum(np.linalg.norm(P[:, 3] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 1], axis=1))
            lim = 1.7
            nu, nv = np.clip(np.ceil(a / lim), 1, 24).astype(int), np.clip(np.ceil(c / lim), 1, 24).astype(int)
            for key in np.unique(nu * 100 + nv):
                q = (nu * 100 + nv) == key
                u_, v_ = key // 100, key % 100
                s, t = np.linspace(0, 1, u_ + 1), np.linspace(0, 1, v_ + 1)
                I, J = np.meshgrid(np.arange(u_), np.arange(v_), indexing="ij")
                I, J = I.ravel(), J.ravel()
                cs = np.stack([np.stack([s[I], t[J]], 1), np.stack([s[I + 1], t[J]], 1), np.stack([s[I + 1], t[J + 1]], 1), np.stack([s[I], t[J + 1]], 1)], 1)
                W = np.stack([(1 - cs[..., 0]) * (1 - cs[..., 1]), cs[..., 0] * (1 - cs[..., 1]), cs[..., 0] * cs[..., 1], (1 - cs[..., 0]) * cs[..., 1]], -1)
                f = lambda A: np.einsum("cwk,mkd->mcwd", W, A[q]).reshape(-1, 4, A.shape[-1])
                p4, n4, u4 = f(P), f(NN), f(uv)
                r4 = np.repeat(rnd[q], u_ * v_)
                tri = np.array([0, 1, 2, 0, 2, 3])
                out.append((p4[:, tri].reshape(-1, 3), n4[:, tri].reshape(-1, 3), u4[:, tri].reshape(-1, 2), b.mat, np.repeat(r4, 6)))
        elif k == 3:
            out.append((P.reshape(-1, 3), NN.reshape(-1, 3), uv.reshape(-1, 2), b.mat, np.repeat(rnd, 3)))
        else:
            for i in range(len(P)):
                tr = np.array(tessellate_polygon([P[i].tolist()])).ravel()
                if len(tr) == 0:
                    continue
                q = P[i][tr].reshape(-1, 3, 3)
                s = np.sum(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * NN[i, 0], 1)
                tr = tr.reshape(-1, 3)
                tr[s < 0] = tr[s < 0][:, ::-1]
                tr = tr.ravel()
                out.append((P[i][tr], NN[i][tr], uv[i][tr], b.mat, np.full(len(tr), rnd[i])))
    return out


# ------------------------------------------------------------------ colour, the numpy twin of materials.py
def colour(mat, P, N, rnd):
    hx, rough, metal, kind = materials.PALETTE[mat]
    c = np.array(materials.lin(hx))
    col = c[None] * (.82 + .32 * rnd)[:, None]
    L = lambda h: np.array(materials.lin(h))
    mix = lambda f, a, b: a * (1 - f[:, None]) + b * f[:, None]
    if kind in ("glow", "glowred", "flame", "eye", "fall", "water"):
        return np.repeat(c[None], len(P), 0)
    big = .5 + .5 * fbm(P * .35, 3, 1)
    if kind in ("stone", "hide", "gravel", "moss", "bark"):
        g = .5 + .5 * fbm(P * 1.1, 4, 4) * 1.5
        col = col * (.55 + .9 * g)[:, None]
    if kind == "tile":
        col = mix(smooth(.42, .68, big) * .35, col, L("6f7568"))
    if mat in ("basalt", "turtle", "stone", "stoned"):
        up = smooth(.88 if mat != "stone" else 1.12, 1.3, N[:, 2] + (.5 + .5 * fbm(P * .9, 4, 6)) * .9)
        m = up * smooth(.15, 1.6, P[:, 2]) * (.92 if mat in ("basalt", "turtle") else .5)
        if mat == "basalt":
            m = m * smooth(.18, .62, rnd)
        if mat == "turtle":
            m = m * smooth(.47, .60, .5 + .5 * fbm(P * .22, 4, 9))
        mv = .5 + .5 * fbm(P * 3, 3, 12)
        col = mix(m, col, L("2c3a1c") * (1 - mv)[:, None] + L("66753a") * mv[:, None])
        col = mix(smooth(1.3, .1, P[:, 2]) * .6, col, c * .22)
    if kind == "moss":
        mv = np.clip(.5 + .9 * fbm(P * 2.2, 4, 12), 0, 1)
        col = L("283718") * (1 - mv)[:, None] + L("66763a") * mv[:, None]
        col = mix(smooth(.45, .7, .5 + .5 * fbm(P * .8, 3, 3)) * .6, col, L("5b5a2c"))
    if kind in ("tile", "stone", "hide", "wood", "moss", "bark", "gravel", "paint", "patina") and mat != "bamboo":
        reach = P[:, 1] - .6 * P[:, 0] + (big - .5) * 22 + N[:, 1] * (14 if kind == "tile" else 3)
        hi = smooth(13, 20, P[:, 2]) * smooth(22, 30, P[:, 1] - P[:, 0])
        f = np.maximum(smooth(11, 19, reach), hi) * smooth(.52, .72, N[:, 2] + .35 * fbm(P * 2.5, 3, 20))
        col = mix(f, col, L("eef3f8"))
    return np.clip(col, 0, 1)


# ------------------------------------------------------------------ light baking with Embree
def relax(v, tri, P, reach=.22, rounds=3):
    """Average a per-vertex value along short edges: removes ray noise on fine meshes, leaves large faces alone."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = e[np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) < reach]
    a, b, n = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]), len(v)
    c = np.bincount(a, minlength=n)
    for _ in range(rounds):
        v = np.where(c > 0, .4 * v + .6 * np.bincount(a, v[b], n) / np.maximum(c, 1), v)
    return v


def bake(scn, P, N, nray=28, dist=7.0):
    n = len(P)
    ao = np.zeros(n)
    rg = np.random.default_rng(1)
    O = (P + N * .035).astype(np.float32)
    for k in range(nray):
        z = math.sqrt((k + .5) / nray)
        a = k * 2.39996 + rg.uniform(0, TAU, n)
        x = norm(np.cross(N, np.where(np.abs(N[:, :1]) < .8, [[1.0, 0, 0]], [[0, 1.0, 0]])))
        y = np.cross(N, x)
        s = math.sqrt(1 - z * z)
        D = (x * (np.cos(a) * s)[:, None] + y * (np.sin(a) * s)[:, None] + N * z).astype(np.float32)
        h = scn.run(O, D, dists=np.full(n, dist, np.float32), query="OCCLUDED")
        ao += (np.asarray(h) == -1) if h.dtype != bool else ~h
    ao /= nray
    lamp = np.zeros(n)
    for p, e, r in LAMPS:
        d = p - P
        l = np.linalg.norm(d, axis=1)
        q = np.where(l < 5 + math.sqrt(e) * .75)[0]
        if len(q) == 0:
            continue
        D = d[q] / l[q][:, None]
        nl = np.clip(np.sum(D * N[q], 1) * .8 + .2, 0, 1)
        h = scn.run(O[q], D.astype(np.float32), dists=np.maximum(l[q] - max(r, .16) * 2.2, .05).astype(np.float32), query="OCCLUDED")
        vis = (np.asarray(h) == -1) if h.dtype != bool else ~h
        lamp[q] += vis * nl * e / (l[q] ** 2 + .6)
    return ao, lamp


# ------------------------------------------------------------------ detail textures (tileable)
def tnoise(n, f, seed, oct=5, ax=(1, 1)):
    """Periodic value noise."""
    rg = np.random.default_rng(seed)
    out, amp, tot = np.zeros((n, n)), 1.0, 0
    for o in range(oct):
        fx, fy = int(f * ax[0] * 2 ** o), int(f * ax[1] * 2 ** o)
        if max(fx, fy) > n // 2:
            break
        g = rg.random((fx, fy))
        x, y = np.arange(n) / n * fx, np.arange(n) / n * fy
        i, j = x.astype(int), y.astype(int)
        u, v = x - i, y - j
        u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
        a = g[np.ix_(i % fx, j % fy)] * (1 - v) + g[np.ix_(i % fx, (j + 1) % fy)] * v
        b = g[np.ix_((i + 1) % fx, j % fy)] * (1 - v) + g[np.ix_((i + 1) % fx, (j + 1) % fy)] * v
        out += amp * (a * (1 - u)[:, None] + b * u[:, None])
        tot += amp
        amp *= .55
    return out / tot


def png(a):
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def nmap(h, k):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    n = norm(np.stack([-dx, dy, np.ones_like(h)], -1))
    return n * .5 + .5


def textures(n=512):
    """name -> (detail albedo, normal). Rows run across the grain, columns along it."""
    w = tnoise(n, 3, 1, 6, (14, 1))
    s = tnoise(n, 6, 2, 7)
    r = 1 - np.abs(tnoise(n, 4, 3, 6) * 2 - 1)
    p = tnoise(n, 3, 5, 5, (8, 1)) * .6 + tnoise(n, 8, 6, 5) * .4
    g = tnoise(n, 48, 4, 3)
    f = lambda h, a, b: np.repeat(np.clip(a + (h - h.mean()) / (h.std() * 4) * b, 0, 1)[..., None], 3, 2)
    # one repeat = four tile courses: each course lips over the one below
    y = np.arange(n) / n * 4 % 1
    lip = np.repeat((np.exp(-((y - .06) / .05) ** 2) * .0 + (1 - y) * .55 + .45)[:, None], n, 1)
    tl = lip * .8 + tnoise(n, 8, 9, 5) * .35
    sh = np.repeat(np.clip(np.minimum(y / .10, 1), .30, 1)[:, None], n, 1) * (.86 + .28 * (tnoise(n, 6, 10, 5) - .5))
    TL = (np.repeat(np.clip(sh * .92, 0, 1)[..., None], 3, 2)[::-1], nmap(tl[::-1], 3.0))
    return dict(tile=TL, wood=(f(w, .80, .55), nmap(w, 7)), stone=(f(s * .6 + r * .4, .80, .60), nmap(s * .6 + r * .4, 11)), paint=(f(p, .90, .20), nmap(p, 2.2)), sand=(f(g, .90, .22), nmap(g, 5)))


class GLB:
    def __init__(self):
        self.bin, self.views, self.acc = bytearray(), [], []
        self.j = dict(asset=dict(version="2.0", generator="Horai-ji generator"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[],
                      textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])

    def view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            v["target"] = target
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, a, typ, norm_=False, target=34962, bounds=False):
        ct = {np.dtype("float32"): 5126, np.dtype("uint8"): 5121, np.dtype("uint32"): 5125, np.dtype("uint16"): 5123}[a.dtype]
        d = dict(bufferView=self.view(a.tobytes(), target), componentType=ct, count=len(a), type=typ)
        if norm_:
            d["normalized"] = True
        if bounds:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.acc.append(d)
        return len(self.acc) - 1

    def image(self, data):
        self.j["images"].append(dict(bufferView=self.view(data), mimeType="image/png"))
        self.j["textures"].append(dict(sampler=0, source=len(self.j["images"]) - 1))
        return len(self.j["textures"]) - 1

    def save(self, fn):
        self.j["bufferViews"], self.j["accessors"], self.j["buffers"] = self.views, self.acc, [dict(byteLength=len(self.bin))]
        js = json.dumps(self.j, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        while len(self.bin) % 4:
            self.bin.append(0)
        with open(fn, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(self.bin)))
            f.write(struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin))


UVR = 64.0             # metres covered by the packed UV range
Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)     # Z-up to glTF


def weld(cols):
    """Merge identical vertices; cols are quantised so shading survives."""
    key = np.concatenate([np.round(np.asarray(c, float) * s).astype(np.int32) for c, s in cols], 1)
    kv = np.ascontiguousarray(key).view([("", key.dtype)] * key.shape[1]).ravel()
    _, first, inv = np.unique(kv, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return first[order], rank[inv.ravel()]


def main(out):
    global TEXT
    TEXT = scene.text
    scene.add, scene.lamp, scene.text = grab, grab_lamp, grab_text
    scatter_bl.build = lambda *a: 0
    setdress.sea_and_sky = setdress.cameras = lambda c: None
    scene.build(lod=1)
    log("built", sum(m.tris for _, m, _ in PARTS), "tris;", len(LAMPS), "lamps")
    objs = [(n, triangulate(m, M)) for n, m, M in PARTS]
    solid = [q[0] for n, o in objs for q in o if GROUP[q[3]] not in ("water", "fall", "leaf", "glow", "glowred")]
    tri = np.concatenate(solid).astype(np.float32).reshape(-1, 3, 3)
    scn = rtcs.EmbreeScene()
    TriangleMesh(scn, tri)
    log("triangles", len(tri))
    g = GLB()
    tex = {k: (g.image(png(a)), g.image(png(b))) for k, (a, b) in textures().items()}
    MATS = dict(
        paint=dict(r=.50, m=0, t="paint", s=.45), wood=dict(r=.74, m=0, t="wood", s=.5), tile=dict(r=.46, m=.1, t="tile", s=1 / 1.12),
        stone=dict(r=.90, m=0, t="stone", s=.40), sand=dict(r=.95, m=0, t="sand", s=.9), gold=dict(r=.28, m=1), bronze=dict(r=.5, m=.7, t="stone", s=1.0),
        glow=dict(r=.8, m=0, e=1), glowred=dict(r=.7, m=0, e=1), water=dict(r=.08, m=0), fall=dict(r=.4, m=0, a=1), eye=dict(r=.08, m=0), leaf=dict(r=.7, m=0, d=1))
    ids = {}
    for k, v in MATS.items():
        pb = dict(roughnessFactor=v["r"], metallicFactor=v["m"])
        d = dict(name=k, pbrMetallicRoughness=pb)
        if "t" in v:
            tt = dict(KHR_texture_transform=dict(scale=[v["s"] * UVR] * 2, offset=[-.5 * v["s"] * UVR] * 2))
            pb["baseColorTexture"] = dict(index=tex[v["t"]][0], extensions=tt)
            d["normalTexture"] = dict(index=tex[v["t"]][1], scale=.8, extensions=tt)
        if v.get("e"):
            d["emissiveFactor"] = [1.0, .62, .30] if k == "glow" else [.75, .08, .03]
        if v.get("a"):
            d["alphaMode"], pb["baseColorFactor"] = "BLEND", [1, 1, 1, .75]
        if v.get("d") or v.get("a"):
            d["doubleSided"] = True
        ids[k] = len(g.j["materials"])
        g.j["materials"].append(d)
    g.j["extensionsUsed"] = ["KHR_texture_transform", "EXT_mesh_gpu_instancing"]
    total = 0
    for name, o in objs:
        prims = []
        for grp in MATS:
            q = [x for x in o if GROUP[x[3]] == grp]
            if not q:
                continue
            P, N, uv = (np.concatenate([x[i] for x in q]) for i in range(3))
            rn = np.concatenate([x[4] for x in q])
            mats = sorted({x[3] for x in q})
            mi = np.concatenate([np.full(len(x[0]), mats.index(x[3])) for x in q])
            # colour and light once per distinct vertex
            idx, inv = weld([(P, 400), (N, 24), (rn[:, None], 60), (mi[:, None], 1)])
            Pu, Nu = P[idx], N[idx]
            C = np.zeros((len(idx), 3))
            for j, mt in enumerate(mats):
                k = mi[idx] == j
                C[k] = colour(mt, Pu[k], Nu[k], rn[idx][k])
            C = C[inv]
            if grp in ("glow", "glowred", "water", "fall"):
                ao, lamp = np.ones(len(idx)), np.zeros(len(idx))
            else:
                ao, lamp = bake(scn, Pu, Nu, 28 if len(idx) > 3000 else 48)
                ao, lamp = (relax(q_, inv.reshape(-1, 3), Pu) for q_ in (ao, lamp))
            ao, lamp = ao[inv], lamp[inv]
            k = np.clip(.16 + .84 * ao ** 1.15, 0, 1)
            C = np.clip(C, 0, 1) * k[:, None] if grp not in ("glow", "glowred") else C
            lam = np.clip(1 - np.exp(-lamp * .085), 0, 1)
            per = 1 / MATS[grp]["s"] if "t" in MATS[grp] else 1.0        # textures repeat, so stay near zero
            if grp != "fall":
                tri_uv = uv.reshape(-1, 3, 2)
                uv = (tri_uv - np.floor(tri_uv.min(1, keepdims=True) / (per * 8)) * per * 8 - UVR / 2 + 1).reshape(-1, 2)
            if "t" not in MATS[grp]:
                uv = uv * (1 if grp == "fall" else 0)
            srgb8 = np.round(np.clip(C, 0, 1) ** .5 * 255) / 255                    # stable welding key
            idx, inv = weld([(P, 500), (N, 40), (uv, 60), (srgb8, 90), (lam[:, None], 60)])
            uvw = np.clip(uv[idx] / UVR + .5, 0, 1)                    # packed so it quantises to 16 bits
            c8 = np.concatenate([np.round(C[idx] * 65535), np.full((len(idx), 1), 65535)], 1).astype(np.uint16)
            l8 = np.zeros((len(idx), 4), np.uint8)
            l8[:, 0], l8[:, 1] = np.round(lam[idx] * 255), np.round(k[idx] * 255)
            attr = dict(POSITION=g.accessor((P[idx] @ Y_UP.T).astype(np.float32), "VEC3", bounds=True), NORMAL=g.accessor(norm(N[idx] @ Y_UP.T).astype(np.float32), "VEC3"),
                        COLOR_0=g.accessor(c8, "VEC4", True), _LAMP=g.accessor(l8, "VEC4", True))
            if "t" in MATS[grp] or grp == "fall":
                attr["TEXCOORD_0"] = g.accessor(uvw.astype(np.float32), "VEC2")
            prims.append(dict(attributes=attr, indices=g.accessor(inv.astype(np.uint32), "SCALAR", target=34963), material=ids[grp]))
            total += len(inv) // 3
        g.j["meshes"].append(dict(name=name, primitives=prims))
        g.j["nodes"].append(dict(name=name, mesh=len(g.j["meshes"]) - 1))
        log(name, sum(g.acc[p["indices"]]["count"] // 3 for p in prims))
    # ---------------------------------------------------------------- foliage as GPU instances
    pr = F.protos(1)
    allP = np.concatenate([p[0] for k, v in F.PTS.items() if k not in ("grass", "petal", "fallen", "fallen2") for p in v])
    lo = allP.min(0) - 1
    cell = .55
    dim = ((allP.max(0) - lo) / cell).astype(int) + 3
    den = np.zeros(dim)
    ii = ((allP - lo) / cell).astype(int)
    np.add.at(den, tuple(ii.T), 1)
    from scipy.ndimage import gaussian_filter
    den = gaussian_filter(den, .8)
    above = np.cumsum(den[:, :, ::-1], 2)[:, :, ::-1] - den
    KEEP = dict(sakura=(.29, 1.9), sakura2=(.29, 1.9), maple=(.40, 1.55), maple2=(.40, 1.55), maple3=(.40, 1.55), pine=(.40, 1.45), pinew=(.30, 1.65),
                bleaf=(.45, 1.45), shrub=(.34, 1.6), azalea=(.7, 1.3), grass=(.55, 1.2), petal=(.40, 1.35), fallen=(.6, 1.2), fallen2=(.6, 1.2))
    rg = np.random.default_rng(5)
    ni = 0
    for name, parts in F.PTS.items():
        P, D, s = (np.concatenate([p[i] for p in parts]) for i in range(3))
        k, b = KEEP[name]
        q = rg.random(len(P)) < k
        P, D, s = P[q], D[q], s[q] * b
        ground_ = name in ("grass", "petal", "fallen", "fallen2")
        lampv = np.zeros(len(P))
        for p, e, r in LAMPS:
            l2 = ((p - P) ** 2).sum(1)
            lampv += np.where(l2 < 90, e / (l2 + 1.0), 0) * .30
        if ground_:
            sh, _ = bake(scn, P + [0, 0, .08], np.repeat([[0, 0, 1.0]], len(P), 0), 16)
            sh = .3 + .7 * sh
        else:
            j = ((P - lo) / cell).astype(int)
            sh = .34 + .66 * np.exp(-above[tuple(j.T)] * .055)
        lam = 1 - np.exp(-lampv * .085)
        mb = pr[name]
        T3 = triangulate(mb, np.eye(4))
        V, N, U = (np.concatenate([x[i] for x in T3]) for i in range(3))
        col = np.concatenate([np.repeat(np.array(materials.lin(materials.PALETTE[x[3]][0]))[None], len(x[0]), 0) * (.88 + .24 * x[4][:, None]) for x in T3])
        # soft normals: leaves shade as a mass, not as flat cards
        N2 = norm(N * .35 + norm(V + [0, 0, .06]) * .8 + [0, 0, .25])
        attr = dict(POSITION=g.accessor((V @ Y_UP.T).astype(np.float32), "VEC3", bounds=True), NORMAL=g.accessor((N2 @ Y_UP.T).astype(np.float32), "VEC3"),
                    COLOR_0=g.accessor(np.concatenate([np.round(np.clip(col, 0, 1) * 65535), np.full((len(col), 1), 65535)], 1).astype(np.uint16), "VEC4", True))
        idx = np.arange(len(V), dtype=np.uint32)
        g.j["meshes"].append(dict(name="plant_" + name, primitives=[dict(attributes=attr, indices=g.accessor(idx, "SCALAR", target=34963), material=ids["leaf"])]))
        R = scatter_bl.frames(D, 7)
        R = np.einsum("ij,njk,lk->nil", Y_UP, R, Y_UP)
        from scipy.spatial.transform import Rotation
        quat = Rotation.from_matrix(R).as_quat().astype(np.float32)
        hue = rg.random(len(P))
        ic = np.zeros((len(P), 4), np.uint8)
        ic[:, 0], ic[:, 1], ic[:, 2], ic[:, 3] = np.round(sh * 255), np.round(lam * 255), np.round(hue * 255), 255
        ext = dict(attributes=dict(TRANSLATION=g.accessor((P @ Y_UP.T).astype(np.float32), "VEC3", target=None),
                                   ROTATION=g.accessor(quat, "VEC4", target=None),
                                   SCALE=g.accessor(np.repeat(s[:, None], 3, 1).astype(np.float32), "VEC3", target=None),
                                   _SHADE=g.accessor(ic, "VEC4", True, target=None)))
        g.j["nodes"].append(dict(name="plant_" + name, mesh=len(g.j["meshes"]) - 1, extensions=dict(EXT_mesh_gpu_instancing=ext)))
        ni += len(P)
        total += len(P) * len(V) // 3
        log("plant", name, len(P), len(V) // 3)
    g.j["scenes"][0]["nodes"] = list(range(len(g.j["nodes"])))
    g.save(out)
    log("total drawn triangles", total, "instances", ni, "MB", len(g.bin) / 1e6)


if __name__ == "__main__":
    main(sys.argv[1])

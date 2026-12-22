"""Palette and procedural Cycles materials.

Every material starts from the same recipe: base colour x per-part variation x grain or
stone noise, with darkening in crevices, wear on edges and optional snow on upward faces
on the north (winter) side of the island.
"""
import bpy

# name: (sRGB hex, roughness, metallic, kind)
PALETTE = {
    "verm":     ("b8321c", .42, 0, "paint"),
    "ochre":    ("e0b454", .55, 0, "paint"),
    "board":    ("c9a47a", .65, 0, "wood"),
    "white":    ("e6dfd0", .80, 0, "plaster"),
    "green":    ("2c6a55", .50, 0, "paint"),
    "black":    ("17110f", .22, 0, "lacquer"),
    "redlac":   ("7e1410", .20, 0, "lacquer"),
    "gold":     ("e2a83c", .26, 1, "metal"),
    "goldleaf": ("f0bb52", .30, 1, "metal"),
    "bronze":   ("4f6b57", .48, .75, "patina"),
    "tile":     ("565757", .40, .15, "tile"),
    "wood":     ("7a5438", .66, 0, "wood"),
    "woodold":  ("6b5a4a", .78, 0, "wood"),
    "deck":     ("9a7a58", .62, 0, "wood"),
    "stone":    ("8f8b82", .85, 0, "stone"),
    "stoned":   ("625f59", .88, 0, "stone"),
    "basalt":   ("3d3e42", .74, 0, "stone"),
    "turtle":   ("5a5b50", .80, 0, "hide"),
    "moss":     ("51682a", .95, 0, "moss"),
    "soil":     ("5a4734", .95, 0, "stone"),
    "gravel":   ("b9b0a0", .92, 0, "gravel"),
    "snow":     ("eef3f8", .55, 0, "snow"),
    "bark":     ("4a3a2e", .90, 0, "bark"),
    "barkc":    ("4b3634", .75, 0, "bark"),
    "bamboo":   ("7f9b3f", .38, 0, "paint"),
    "rope":     ("bfa36d", .90, 0, "wood"),
    "cloth":    ("5b2a6e", .85, 0, "paint"),
    "paper":    ("ffd9a0", .80, 0, "glow"),
    "shoji":    ("ffc988", .80, 0, "glow"),
    "redpaper": ("a8160c", .60, 0, "glowred"),
    "flame":    ("ffb45a", .80, 0, "flame"),
    "water":    ("123c40", .05, 0, "water"),
    "fall":     ("e6f3f5", .30, 0, "fall"),
    "eye":      ("84481a", .06, 0, "eye"),
    # foliage: two-sided, translucent
    "sakura":   ("f7c3cf", .60, 0, "leaf"),
    "sakura2":  ("fbe3e4", .60, 0, "leaf"),
    "maple":    ("c5281a", .50, 0, "leaf"),
    "maple2":   ("e2661c", .50, 0, "leaf"),
    "maple3":   ("eba42c", .50, 0, "leaf"),
    "pine":     ("2c5232", .55, 0, "leaf"),
    "pinew":    ("38564a", .55, 0, "leaf"),
    "bleaf":    ("6f9a3a", .50, 0, "leaf"),
    "shrub":    ("48702f", .55, 0, "leaf"),
    "lily":     ("3f7a44", .40, 0, "leaf"),
    "lotus":    ("f3a5bd", .50, 0, "leaf"),
    "azalea":   ("d2457e", .55, 0, "leaf"),
}


def lin(hexs):
    c = [int(hexs[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)


class N:
    """Terse node-tree helper."""

    def __init__(s, nt):
        s.nt = nt

    def __call__(s, typ, **kw):
        n = s.nt.nodes.new(typ)
        ins = kw.pop("i", {})
        for k, v in kw.items():
            setattr(n, k, v)
        for k, v in ins.items():
            s.set(n, k, v)
        return n

    def set(s, n, k, v):
        sock = n.inputs[k]
        if isinstance(v, bpy.types.NodeSocket):
            s.nt.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            s.nt.links.new(v.outputs[0], sock)
        else:
            sock.default_value = v

    def math(s, op, a, b=0.0, clamp=False):
        return s("ShaderNodeMath", operation=op, use_clamp=clamp, i={0: a, 1: b}).outputs[0]

    def ramp(s, x, lo, hi, a=0.0, b=1.0):
        return s("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", i={0: x, 1: lo, 2: hi, 3: a, 4: b}).outputs[0]

    def mix(s, f, a, b, mode="MIX"):
        n = s("ShaderNodeMix", data_type="RGBA", blend_type=mode)
        s.set(n, 0, f)
        s.set(n, 6, a)
        s.set(n, 7, b)
        return n.outputs[2]

    def noise(s, vec, scale, detail=5, rough=.55, dist=0.0):
        n = s("ShaderNodeTexNoise", i={"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist})
        return n.outputs[0]

    def scale(s, vec, xyz):
        return s("ShaderNodeVectorMath", operation="MULTIPLY", i={0: vec, 1: xyz}).outputs[0]


def rgba(c, k=1.0):
    return (c[0] * k, c[1] * k, c[2] * k, 1)


def make(name):
    m = bpy.data.materials.get(name)
    if m:
        return m
    hx, rough, metal, kind = PALETTE[name]
    c = lin(hx)
    m = bpy.data.materials.new(name)
    m.diffuse_color = rgba(c)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    n = N(nt)
    out = n("ShaderNodeOutputMaterial")
    bs = n("ShaderNodeBsdfPrincipled", i={"Roughness": rough, "Metallic": metal})
    nt.links.new(bs.outputs[0], out.inputs[0])
    geo = n("ShaderNodeNewGeometry")
    pos, nor = geo.outputs["Position"], geo.outputs["Normal"]
    uv = n("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    rnd = n("ShaderNodeAttribute", attribute_name="rnd").outputs["Fac"]
    sep = n("ShaderNodeSeparateXYZ", i={0: pos})
    sn = n("ShaderNodeSeparateXYZ", i={0: nor})

    if kind == "leaf":
        oi = n("ShaderNodeObjectInfo").outputs["Random"]
        r = n.math("FRACT", n.math("ADD", oi, rnd))
        hsv = n("ShaderNodeHueSaturation", i={"Hue": n.ramp(r, 0, 1, .485, .515), "Saturation": n.ramp(r, 0, 1, .85, 1.1),
                                              "Value": n.ramp(r, 0, 1, .7, 1.2), "Color": rgba(c)})
        col = hsv.outputs[0]
        n.set(bs, "Base Color", col)
        tr = n("ShaderNodeBsdfTranslucent", i={"Color": col})
        mx = n("ShaderNodeMixShader", i={0: .42 if "pine" not in name else .15, 1: bs, 2: tr})
        nt.links.new(mx.outputs[0], out.inputs[0])
        return m

    if kind in ("glow", "glowred", "flame", "eye"):
        k = {"glow": 5.0, "glowred": .55, "flame": 30.0, "eye": .22}[kind]
        if name == "shoji":
            k = 3.2
        nz = n.noise(pos, 3.0, 2)
        n.set(bs, "Base Color", rgba(c))
        n.set(bs, "Emission Color", rgba(c) if kind != "glowred" else rgba(lin("e81a06")))
        n.set(bs, "Emission Strength", n.ramp(nz, .25, .75, k * .75, k * 1.15))
        return m

    if kind == "water":
        w1 = n.noise(n.scale(pos, (1, .55, 1)), .55, 5, .55, .6)
        w2 = n.noise(pos, 2.6, 3, .5)
        h = n.math("ADD", w1, n.math("MULTIPLY", w2, .16))
        b = n("ShaderNodeBump", i={"Strength": .30, "Distance": .45, "Height": h})
        n.set(bs, "Base Color", rgba(c))
        n.set(bs, "IOR", 1.33)
        n.set(bs, "Normal", b)
        return m

    if kind == "fall":
        st = n.noise(n.scale(uv, (.6, 7, 1)), 1.0, 5, .6, .4)
        f = n.ramp(st, .34, .60)
        n.set(bs, "Base Color", rgba(c))
        n.set(bs, "Emission Color", rgba(c))
        n.set(bs, "Emission Strength", .06)
        tr = n("ShaderNodeBsdfTransparent")
        mx = n("ShaderNodeMixShader", i={0: n.math("ADD", f, .15, True), 1: tr, 2: bs})
        nt.links.new(mx.outputs[0], out.inputs[0])
        return m

    # ---- common recipe
    var = n.ramp(rnd, 0, 1, .82, 1.14)
    col = n("ShaderNodeVectorMath", operation="SCALE", i={0: rgba(c)[:3], 3: var}).outputs[0]
    rgh = rough
    height, bstr, bdist = None, .3, .02
    big = n.noise(pos, .35, 4)
    if kind in ("wood", "paint", "lacquer"):
        g = n.noise(n.scale(uv, (1.1, 16, 1)), 1.6, 6, .62, .8)
        amt = {"wood": .55, "paint": .20, "lacquer": .06}[kind]
        col = n.mix(amt, col, n.mix(n.ramp(g, .3, .7), rgba(c, .32), rgba(c, 1.35)))
        height, bstr, bdist = g, {"wood": .35, "paint": .14, "lacquer": .03}[kind], .012
        if kind == "paint":
            # lacquer worn thin near edges, dulled by weather
            fade = n.ramp(n.noise(pos, 1.3, 6, .7), .52, .72)
            col = n.mix(n.math("MULTIPLY", fade, .30), col, rgba([x * .55 + .10 for x in c]))
            rgh = n.ramp(g, .2, .8, rough - .08, rough + .16)
    elif kind == "plaster":
        g = n.noise(pos, 6, 6, .6)
        st = n.noise(n.scale(pos, (3, 3, .35)), 1.2, 5, .6)
        col = n.mix(n.ramp(st, .5, .75, 0, .35), col, rgba(lin("9c9280")))
        height, bstr = g, .12
    elif kind == "tile":
        g = n.noise(pos, 9, 5, .6)
        pat = n.ramp(big, .42, .68)
        col = n.mix(n.math("MULTIPLY", pat, .35), col, rgba(lin("6f7568")))
        col = n.mix(n.ramp(n.noise(pos, 2.2, 6, .7), .60, .74, 0, .45), col, rgba(lin("5d6b3a")))
        rgh = n.ramp(g, .2, .8, .30, .58)
        height, bstr = g, .15
    elif kind in ("stone", "hide", "bark", "gravel"):
        sc = {"stone": 2.4, "hide": 1.5, "bark": 5, "gravel": 26}[kind]
        g = n.noise(pos if kind != "bark" else n.scale(uv, (1.4, 9, 1)), sc, 9, .66, .25)
        col = n.mix(.62, col, n.mix(n.ramp(g, .28, .74), rgba(c, .35), rgba(c, 1.65)))
        lich = n.ramp(n.noise(pos, 1.1, 8, .72), .57, .66)
        if kind != "gravel":
            col = n.mix(n.math("MULTIPLY", lich, .32), col, rgba(lin("9a9a80")))
        height, bstr, bdist = g, {"stone": .55, "hide": .8, "bark": .9, "gravel": .6}[kind], {"gravel": .01}.get(kind, .06)
        if name in ("basalt", "turtle", "stone", "stoned"):
            up = n.ramp(n.math("ADD", sn.outputs[2], n.math("MULTIPLY", n.noise(pos, .9, 6, .7), .9)), .88 if name != "stone" else 1.12, 1.3)
            low = n.ramp(sep.outputs[2], .15, 1.6)
            msk = n.math("MULTIPLY", n.math("MULTIPLY", up, low), .92 if name in ("basalt", "turtle") else .5)
            mv = n.noise(pos, 14, 5, .7)
            if name in ("basalt", "turtle"):
                pick = n.ramp(rnd, .18, .62) if name == "basalt" else n.ramp(n.noise(pos, .22, 5, .65), .47, .60)
                msk = n.math("MULTIPLY", msk, pick)
            col = n.mix(msk, col, n.mix(n.ramp(mv, .3, .7), rgba(lin("2c3a1c")), rgba(lin("66753a"))))
            wet = n.ramp(sep.outputs[2], .1, 1.3, 1, 0)
            col = n.mix(n.math("MULTIPLY", wet, .6), col, rgba(c, .22))
            rgh = n.math("SUBTRACT", rough, n.math("MULTIPLY", wet, .5))
    elif kind == "moss":
        g = n.noise(pos, 12, 6, .7)
        g2 = n.noise(pos, .8, 5, .6)
        col = n.mix(n.ramp(g, .3, .7), rgba(lin("283718")), rgba(lin("66763a")))
        col = n.mix(n.ramp(g2, .45, .7, 0, .6), col, rgba(lin("5b5a2c")))
        height, bstr, bdist = g, .9, .06
    elif kind == "snow":
        g = n.noise(pos, 5, 5, .5)
        height, bstr = g, .15
        n.set(bs, "Subsurface Weight", .3)
        n.set(bs, "Subsurface Radius", (.4, .6, .9))
        n.set(bs, "Subsurface Scale", .08)
    elif kind in ("metal", "patina"):
        g = n.noise(pos, 7, 6, .65)
        rgh = n.ramp(g, .2, .8, rough - .06, rough + .14)
        if kind == "metal":
            col = n.mix(n.ramp(g, .56, .8, 0, .5), col, rgba(lin("8a5a22")))
        else:
            col = n.mix(n.ramp(g, .35, .65), rgba(lin("3a3324")), rgba(lin("6d9483")))
        height, bstr = g, .06
    if kind not in ("snow", "gravel", "moss"):
        ao = n("ShaderNodeAmbientOcclusion", samples=4, i={"Distance": .5 if kind != "stone" else 1.2})
        dirt = n.ramp(ao.outputs["AO"], .15, .85, .35 if metal < .5 else .55, 1)
        col = n.mix(1.0, col, n("ShaderNodeCombineColor", i={0: dirt, 1: dirt, 2: dirt}).outputs[0], "MULTIPLY")
    # winter side: snow settles on upward faces
    if kind in ("tile", "stone", "hide", "wood", "moss", "bark", "gravel", "paint", "patina") and name != "bamboo":
        reach = n.math("ADD", n.math("ADD", n.math("MULTIPLY", sep.outputs[1], 1.0), n.math("MULTIPLY", sep.outputs[0], -.6)),
                       n.math("MULTIPLY", n.math("SUBTRACT", big, .5), 22))
        reach = n.math("ADD", reach, n.math("MULTIPLY", sn.outputs[1], 14 if kind == "tile" else 3))
        amt = n.ramp(reach, 11, 19)
        hi = n.ramp(sep.outputs[2], 13, 20, 0, 1)
        flat = n.ramp(n.math("ADD", sn.outputs[2], n.math("MULTIPLY", n.math("SUBTRACT", n.noise(pos, 2.5, 5, .6), .5), .7)),
                      .52, .72)
        hi = n.math("MULTIPLY", hi, n.ramp(n.math("SUBTRACT", sep.outputs[1], sep.outputs[0]), 22, 30))
        f = n.math("MULTIPLY", n.math("MAXIMUM", amt, hi), flat, True)
        col = n.mix(f, col, rgba(lin("eef3f8")))
        rgh = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", 1.0, f), rgh), n.math("MULTIPLY", f, .6))
        met = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, f), metal)
        n.set(bs, "Metallic", met)
    n.set(bs, "Base Color", col)
    n.set(bs, "Roughness", rgh)
    if kind == "lacquer":
        n.set(bs, "Coat Weight", .6)
        n.set(bs, "Coat Roughness", .08)
    if height is not None:
        b = n("ShaderNodeBump", i={"Strength": bstr, "Distance": bdist, "Height": height})
        n.set(bs, "Normal", b)
    return m

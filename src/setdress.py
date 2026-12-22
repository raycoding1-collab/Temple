"""Sea, distant mountains, sky, moon, sun and cameras."""
import math
import bpy
import numpy as np
from mathutils import Vector
from meshkit import *
import materials
from materials import N, lin, rgba
import terrain as G


def sea_material():
    m = bpy.data.materials.new("sea")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    n = N(nt)
    out = n("ShaderNodeOutputMaterial")
    bs = n("ShaderNodeBsdfPrincipled", i={"Roughness": .06, "IOR": 1.33})
    nt.links.new(bs.outputs[0], out.inputs[0])
    pos = n("ShaderNodeNewGeometry").outputs["Position"]
    s = n("ShaderNodeSeparateXYZ", i={0: pos})
    x, y = s.outputs[0], s.outputs[1]
    # superellipse distance from the shell
    px = n.math("POWER", n.math("ABSOLUTE", n.math("DIVIDE", x, G.AX)), G.PW)
    py = n.math("POWER", n.math("ABSOLUTE", n.math("DIVIDE", y, G.BY)), G.PW)
    rho = n.math("POWER", n.math("ADD", px, py), 1 / G.PW)
    w1 = n.noise(n.scale(pos, (1, .5, 1)), .30, 6, .55, .8)
    w2 = n.noise(pos, 1.7, 4, .55)
    ring = n.math("SINE", n.math("ADD", n.math("MULTIPLY", rho, 95), n.math("MULTIPLY", w1, 7)))
    rf = n.ramp(rho, 1.0, 1.45, .10, 0)
    h = n.math("ADD", n.math("ADD", w1, n.math("MULTIPLY", w2, .10)), n.math("MULTIPLY", ring, rf))
    b = n("ShaderNodeBump", i={"Strength": .55, "Distance": .55, "Height": h})
    shal = n.ramp(n.math("ADD", rho, n.math("MULTIPLY", n.math("SUBTRACT", w1, .5), .15)), .98, 1.22, 1, 0)
    col = n.mix(shal, rgba(lin("0b2a33")), rgba(lin("1f6a66")))
    fm = n.noise(pos, 1.1, 8, .75, .6)
    near = n.ramp(rho, .985, 1.055, 1, 0)
    foam = n.ramp(n.math("ADD", fm, n.math("MULTIPLY", near, .20)), .66, .76)
    foam = n.math("MULTIPLY", foam, n.ramp(rho, 1.02, 1.12, 1, 0))
    n.set(bs, "Base Color", n.mix(foam, col, rgba(lin("dfeaea"))))
    n.set(bs, "Roughness", n.ramp(foam, 0, 1, .06, .7))
    n.set(bs, "Normal", b)
    # distance haze towards the horizon
    dist = n("ShaderNodeVectorMath", operation="LENGTH", i={0: pos}).outputs["Value"]
    em = n("ShaderNodeEmission", name="haze")
    mx = n("ShaderNodeMixShader", i={0: n.math("MULTIPLY", n.ramp(dist, 90, 1500), .96), 1: bs, 2: em})
    nt.links.new(mx.outputs[0], out.inputs[0])
    return m


def mountain_material(name, h):
    """Silhouette that dissolves into haze at its foot."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    n = N(nt)
    out = n("ShaderNodeOutputMaterial")
    pos = n("ShaderNodeNewGeometry").outputs["Position"]
    z = n("ShaderNodeSeparateXYZ", i={0: pos}).outputs[2]
    nz = n.noise(n.scale(pos, (1, 1, 2.2)), .012, 6, .62)
    f = n.ramp(n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", nz, .5), h * .5)), 0, h * .85)
    rock = n("ShaderNodeRGB", name="rock").outputs[0]
    haze = n("ShaderNodeRGB", name="hazecol").outputs[0]
    snow = n("ShaderNodeRGB", name="snowcol").outputs[0]
    streak = n.noise(n.scale(pos, (1, 1, .22)), .045, 6, .6)
    sn = n.ramp(n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", streak, .5), 190)), 150, 176)
    col = n.mix(sn if h > 200 else 0.0, rock, snow)
    e = n("ShaderNodeEmission", i={0: n.mix(f, haze, col), 1: 1.0})
    nt.links.new(e.outputs[0], out.inputs[0])
    return m


def flat_material(name, hexs, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    n = N(nt)
    out = n("ShaderNodeOutputMaterial")
    e = n("ShaderNodeEmission", i={0: rgba(lin(hexs)), 1: strength})
    nt.links.new(e.outputs[0], out.inputs[0])
    return m


def mist(c, z1=6.5):
    """Low bank of drifting mist on the water, thinner close to the shell."""
    me = bpy.data.meshes.new("mist")
    a, b = 190, 230
    v = [(x, y, z) for z in (.02, z1) for x, y in ((-a, -95), (a, -95), (a, b), (-a, b))]
    me.from_pydata(v, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    m = bpy.data.materials.new("mist")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    n = N(nt)
    out = n("ShaderNodeOutputMaterial")
    pos = n("ShaderNodeNewGeometry").outputs["Position"]
    z = n("ShaderNodeSeparateXYZ", i={0: pos}).outputs[2]
    nz = n.noise(n.scale(pos, (1, 1, 2.5)), .035, 4, .6, .5)
    d = n.math("MULTIPLY", n.ramp(nz, .44, .72), n.ramp(z, .0, z1, 1, 0))
    r = n("ShaderNodeVectorMath", operation="LENGTH", i={0: n.scale(pos, (1, 1.15, 0))}).outputs["Value"]
    d = n.math("MULTIPLY", d, n.ramp(r, 34, 80, .25, 1))
    vol = n("ShaderNodeVolumeScatter", name="fog", i={"Color": (1, .97, .95, 1), "Density": n.math("MULTIPLY", d, .030), "Anisotropy": .35})
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    me.materials.append(m)
    o = bpy.data.objects.new("mist", me)
    c.objects.link(o)


def sea_and_sky(c):
    me = bpy.data.meshes.new("sea")
    R = 3000
    me.from_pydata([(-R, -R, 0), (R, -R, 0), (R, R, 0), (-R, R, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(sea_material())
    o = bpy.data.objects.new("sea", me)
    c.objects.link(o)
    # far mountains: layered silhouettes that pale with distance
    rg = np.random.default_rng(9)
    for k, (d, h, seed) in enumerate(((620, 62, 1), (900, 120, 2), (1300, 215, 3))):
        a = np.linspace(math.radians(-10), math.radians(190), 4200)
        q = np.stack([np.cos(a) * 9, np.sin(a) * 9, 0 * a + seed * 7], 1)
        f = fbm(q * .55, 6, seed, .52) + .055 * fbm(q * 4.5, 6, seed + 3, .5)
        z = np.maximum(h * (f * 1.5 + .30) * (1 + .4 * np.sin(a * 5 + seed)), -2)
        if k == 2:
            z = np.maximum(z * .75, 262 * np.maximum(0, 1 - np.abs((a - math.radians(126.5)) / .30)) ** 1.55 - .02 * z)     # one great cone
        V = np.concatenate([np.stack([np.cos(a) * d, np.sin(a) * d, 0 * a - 3], 1), np.stack([np.cos(a) * d, np.sin(a) * d, z], 1)])
        n = len(a)
        F = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
        me = bpy.data.meshes.new("mountains%d" % k)
        me.from_pydata(V.tolist(), [], F)
        me.materials.append(mountain_material("mountain%d" % k, (62, 120, 240)[k]))
        o = bpy.data.objects.new("mountains%d" % k, me)
        o.visible_shadow = False
        c.objects.link(o)
    me = bpy.data.meshes.new("moon")
    a = np.arange(96) * TAU / 96
    me.from_pydata([(math.cos(t), 0, math.sin(t)) for t in a], [], [tuple(range(96))])
    m = flat_material("moon", "ffe9c8", 1.0)
    n = N(m.node_tree)
    tc = n("ShaderNodeTexCoord").outputs["Object"]
    nz = n.noise(tc, 2.1, 5, .55)
    e = next(x for x in m.node_tree.nodes if x.type == "EMISSION")
    n.set(e, 0, n.mix(n.ramp(nz, .42, .62), rgba(lin("ffeccb")), rgba(lin("edc490"))))
    me.materials.append(m)
    o = bpy.data.objects.new("moon", me)
    o.scale = (62,) * 3
    c.objects.link(o)
    for q in ("visible_glossy", "visible_diffuse", "visible_shadow"):
        setattr(o, q, q == "visible_glossy")
    mist(c)
    w = bpy.data.worlds.new("sky")
    bpy.context.scene.world = w
    l = bpy.data.lights.new("sun", "SUN")
    o = bpy.data.objects.new("sun", l)
    c.objects.link(o)


MOODS = {
    # sun: (elevation, azimuth from +X counter-clockwise, energy, colour, angle); sky stops: (elevation 0..1, hex); far: mountain tints
    "dusk": dict(sun=(18, 240, 7.4, (1, .68, .42), .03), stops=((0, "f4c39a"), (.05, "efb394"), (.15, "c3a3b2"), (.36, "7086b4"), (1, "2f4a80")),
                 sky=1.12, far=("5f6788", "8a8aa6", "a698aa"), haze="efb795", snowc="ecc4b4", farv=.80, lamp=1.0, glow=1.0, exp=.42, moon=(1.35, 104.5, 10.6)),
    "day": dict(sun=(38, 238, 6.6, (1, .90, .74), .012), stops=((0, "e4eef2"), (.08, "c6deec"), (.3, "8ab6de"), (1, "3d78bd")),
                sky=1.05, far=("7f9fb0", "9ab8c6", "a9c2d2"), haze="dfeaf0", snowc="f2f7fa", farv=.88, lamp=.25, glow=.5, exp=.30, moon=None),
    "night": dict(sun=(40, 262, 1.05, (.62, .74, 1.0), .02), stops=((0, "41557a"), (.10, "293c66"), (.4, "121f42"), (1, "070e22")),
                  sky=1.0, far=("16223c", "22305a", "2c3d66"), haze="3b4e74", snowc="5a6d94", farv=.8, lamp=3.0, glow=1.3, exp=1.35, moon=(2.2, 104.5, 10.6)),
}


def mood(name):
    """Apply a lighting mood to a loaded scene."""
    k = MOODS[name]
    sc = bpy.context.scene
    w = sc.world
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    n = N(nt)
    out = n("ShaderNodeOutputWorld")
    d = n("ShaderNodeNewGeometry").outputs["Incoming"]
    z = n("ShaderNodeSeparateXYZ", i={0: d}).outputs[2]
    r = n("ShaderNodeValToRGB", i={0: n.math("MULTIPLY", z, -1.0)})
    el = r.color_ramp.elements
    while len(el) < len(k["stops"]):
        el.new(.5)
    for e, (p, h) in zip(el, k["stops"]):
        e.position, e.color = p, rgba(lin(h))
    b = n("ShaderNodeBackground", i={0: r.outputs[0], 1: k["sky"]})
    nt.links.new(b.outputs[0], out.inputs[0])
    s = bpy.data.objects["sun"]
    el_, az, en, co, an = k["sun"]
    a, e = math.radians(az), math.radians(el_)
    v = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))
    s.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    s.data.energy, s.data.color, s.data.angle = en, co, an
    for i, h in enumerate(k["far"]):
        nd = bpy.data.materials["mountain%d" % i].node_tree.nodes
        for q, hx in (("rock", h), ("hazecol", k["haze"]), ("snowcol", k["snowc"])):
            nd[q].outputs[0].default_value = rgba(lin(hx), k["farv"])
    hz = bpy.data.materials["sea"].node_tree.nodes["haze"]
    hz.inputs[0].default_value, hz.inputs[1].default_value = rgba(lin(k["haze"])), k["farv"]
    mo = bpy.data.objects["moon"]
    mo.hide_render = k["moon"] is None
    if k["moon"]:
        st, az, elv = k["moon"]
        a, e = math.radians(az), math.radians(elv)
        v = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))
        mo.location = v * 1900
        mo.rotation_euler = v.to_track_quat("Y", "Z").to_euler()
        next(x for x in bpy.data.materials["moon"].node_tree.nodes if x.type == "EMISSION").inputs[1].default_value = st
    for o in bpy.data.objects:
        if o.type == "LIGHT" and o.get("group") == "lantern":
            o.data["base"] = o.data.get("base", o.data.energy)
            o.data.energy = o.data["base"] * k["lamp"]
    for nm in ("paper", "shoji", "redpaper", "flame"):
        m = bpy.data.materials.get(nm)
        if m:
            bs = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
            mr = bs.inputs["Emission Strength"].links[0].from_node
            for i in (3, 4):
                b0 = m.get("b%d" % i) or mr.inputs[i].default_value
                m["b%d" % i] = b0
                mr.inputs[i].default_value = b0 * k["glow"]
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = k["exp"]


NEAR = ("hall", "entrance", "altar", "eaves", "gate", "garden")     # close shots: the mist volume adds nothing there but time
CAM_EXPOSURE = {"altar": .3, "winter": .9, "eaves": .35, "garden": .25}

CAMS = {
    # name: eye, target, lens, (w, h)
    "hero": ((59, -108, 43), (4.0, -8, 13.6), 41, (1920, 1280)),
    "horizon": ((50, -116, 19.5), (3.0, -6, 17.5), 46, (1920, 1280)),
    "front": ((3, -132, 20), (1, 0, 15.5), 50, (1920, 1200)),
    "aerial": ((70, -78, 74), (0, -5, 8), 42, (1920, 1200)),
    "hall": ((21.5, -31, 15.5), (-1.5, -4, 14.6), 30, (1600, 1100)),
    "entrance": ((4.2, -15.6, 12.3), (-.4, -4, 13.5), 24, (1600, 1100)),
    "altar": ((.55, -4.7, 11.5), (-.05, 2.9, 12.45), 24, (1600, 1100)),
    "pagoda": ((2.0, -14.0, 29.0), (20.5, 16, 27.5), 34, (1200, 1500)),
    "eaves": ((12.5, 6.0, 14.4), (19.8, 14.0, 19.6), 30, (1600, 1100)),
    "gate": ((29.0, -38.5, 6.4), (20.0, -17, 8.8), 30, (1600, 1100)),
    "autumn": ((-40, -30, 14), (-15, -2, 11.0), 36, (1600, 1100)),
    "winter": ((9, 47, 21), (-7.5, 10, 16.5), 30, (1600, 1100)),
    "garden": ((13.2, -5.0, 13.0), (23.5, 9.5, 9.8), 26, (1600, 1100)),
    "turtle": ((31, -76, 5.2), (1.0, -36, 9.0), 40, (1600, 1100)),
}


def quality(sc, spp):
    """Cycles settings shared by the saved scene and render.py."""
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.samples, c.use_denoising, c.use_adaptive_sampling, c.adaptive_threshold = spp, True, True, .03
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 6, 3, 3, 2, 10
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect, c.volume_bounces = 6, 1
    sc.render.use_persistent_data = True


def cameras(c):
    for n, (e, t, l, _) in CAMS.items():
        d = bpy.data.cameras.new(n)
        d.lens, d.clip_end, d.clip_start = l, 6000, .1
        o = bpy.data.objects.new("cam_" + n, d)
        o.location = e
        o.rotation_euler = (Vector(t) - Vector(e)).to_track_quat("-Z", "Y").to_euler()
        c.objects.link(o)

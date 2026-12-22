"""Assemble the whole model and save it as a .blend.   python3 scene.py out.blend"""
import math, sys, time
import bpy
import numpy as np
from mathutils import Vector
from meshkit import *
import buildings as B
import flora as F
import materials
import scatter_bl
import terrain as G
from timber import *

t0 = time.time()
log = lambda *a: print("[%.1fs]" % (time.time() - t0), *a, flush=True)


def coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def add(mb, name, c, loc=(0, 0, 0), rot=0.0):
    ob = bpy.data.objects.new(name, to_mesh(mb, name, materials.make))
    ob.location = loc
    ob.rotation_euler = (0, 0, rot)
    c.objects.link(ob)
    log(name, mb.tris)
    return ob


def text(s, size, p, rot, c, mat="gold", font=None, depth=.02, live=False):
    cu = bpy.data.curves.new("text", "FONT")
    cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y = s, size, depth, "CENTER", "CENTER"
    cu.bevel_depth = .004
    if font:
        cu.font = bpy.data.fonts.load(font, check_existing=True)
    ob = bpy.data.objects.new("text_" + s, cu)
    ob.location, ob.rotation_euler = p, rot
    cu.materials.append(materials.make(mat))
    c.objects.link(ob)
    if live:
        return ob
    # keep the letters as a mesh so the file needs no font
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    mo = bpy.data.objects.new(ob.name + "_mesh", me)
    mo.location, mo.rotation_euler = p, rot
    c.objects.link(mo)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    return mo


def lamp(kind, name, p, c, **kw):
    l = bpy.data.lights.new(name, kind)
    for k, v in kw.items():
        setattr(l, k, v)
    o = bpy.data.objects.new(name, l)
    o.location = p
    c.objects.link(o)
    return o


# =================================================================== placement tables
def plant(wood, snow, extra):
    H = lambda x, y: G.height(x, y)
    gz = lambda x, y: float(G.height(np.float64(x), np.float64(y)))
    # ---- spring, east
    for i, (x, y, s) in enumerate(((29.3, 5.5, 1.15), (28.0, -3.0, 1.0), (30.0, 12.5, 1.05), (12.4, 14.6, .92), (31.0, -10.5, .95),
                                   (27.5, 23.0, 1.0), (14.3, 20.6, 1.0), (29.6, -16.5, 1.05), (31.8, .8, 1.15), (26.8, -9.2, 1.1), (33.0, 8.5, 1.0),
                                   (27.8, -13.2, .9), (24.6, -8.4, .85), (15.6, 12.2, .7))):
        F.sakura(wood, (x, y, gz(x, y)), s, 40 + i)
        F.litter("petal", (x, y), 5.0 * s, 900, lambda a, b: np.maximum(H(a, b) + .14, .03), i)
    # ---- autumn, west
    hue = [(.75, .2, .05), (.25, .5, .25), (.1, .3, .6), (.85, .12, .03), (.5, .35, .15), (.2, .55, .25), (.65, .25, .1), (.1, .4, .5)]
    for i, (x, y, s) in enumerate(((-26.5, 1.5, 1.25), (-27.3, -8.3, 1.1), (-15.9, -9.8, .85), (-30.5, -4.0, 1.05), (-23.5, -14.5, 1.1),
                                   (-19.0, -23.5, 1.05), (-32.0, 4.0, 1.05), (-28.8, -14.5, 1.1), (-24.4, -11.0, 1.2), (-32.0, -7.5, 1.0), (-21.5, -18.5, .95), (-26.2, -20.0, .9))):
        F.maple(wood, (x, y, gz(x, y)), s, 70 + i, hue[i % 8])
        F.litter("fallen", (x, y), 4.4 * s, 330, lambda a, b: np.maximum(H(a, b) + .14, .03), 50 + i, tilt=.4)
        F.litter("fallen2", (x, y), 4.4 * s, 170, lambda a, b: np.maximum(H(a, b) + .14, .03), 90 + i, tilt=.4)
    # ---- summer, south
    for i, (x, y, s, ln) in enumerate(((9.2, -21.5, 1.0, (1.4, -1.2)), (1.5, -24.0, .85, (-1.2, -1.5)), (11.8, -13.4, .95, (1.6, .1)),
                                       (30.0, -14.0, .8, (1.8, -.4)), (-6.0, -25.3, .8, (-.8, -1.6)), (18.9, -44.4, .62, (-1.6, -.9)))):
        F.pine(wood, (x, y, gz(x, y)), s, 20 + i, ln)
    F.bamboo(wood, (13.3, -9.6, 0), 26, 2.6, 7.5, 3, gz)
    # ---- winter, north
    for i, (x, y, s) in enumerate(((-9.0, 16.5, 1.05), (-3.0, 18.5, 1.15), (3.5, 17.5, .95), (-25.8, 17.0, .9), (8.6, 21.5, .95), (1.0, 24.5, .85), (-13.6, 14.4, .62), (-27.5, 9.4, .70), (-10.6, 18.6, .60),
                                   (-24.0, 16.0, .55), (-21.4, 13.4, .50), (-16.6, 18.6, .5))):
        F.pine(wood, (x, y, gz(x, y)), s, 30 + i, snow=snow)
    # a wind-bent pine on the turtle's brow
    F.pine(wood, tuple(extra["brow"] - np.array([0, 0, .25])), .62, 77, (1.7, 1.1), H=5.0, pads=8)
    # clipped azaleas and small stones
    rg = np.random.default_rng(12)
    for i, (x, y, r, fl) in enumerate(((14.9, 9.6, 1.0, .12), (16.4, 9.9, .7, .2), (27.7, 9.4, .9, .15), (15.2, -1.8, .8, .0), (16.4, -2.3, .55, .1),
                                       (24.6, -2.4, .9, .12), (26.0, -1.6, .65, .0), (-13.3, 3.4, .7, 0), (-22.9, 4.0, .9, .0), (-24.2, 6.4, .7, 0),
                                       (14.2, -20.4, .8, .15), (27.0, -19.5, .9, .1), (26.2, -13.0, .7, .2), (14.4, -14.0, .7, 0), (-17.6, -10.7, .6, 0),
                                       (17.4, 9.8, .5, .3), (13.6, 6.8, .6, 0.1))):
        F.shrub(wood, np.array([x, y, gz(x, y) + r * .12]), (r, r * .88, r * .72), i, fl)
    # grass tufts in the moss
    n = 5200
    x, y = rg.uniform(-37, 37, n), rg.uniform(-31, 22, n)
    z = H(x, y)
    ok = (z > .8) & (z < 9.2) & (G.winter(x, y) < .2) & (G.ell(x, y, G.POND) > .2) & (G.ell(x, y, G.POOL) > .2)
    ok &= (np.maximum(np.abs(x) - 14, np.abs(y - 1) - 12) > 0) & (np.maximum(np.abs(x - G.GATE_C[0]) - 5.6, np.abs(y - G.GATE_C[1]) - 9) > 0)
    ok &= np.maximum(np.abs(x - G.GARDEN[0]) - 6, np.abs(y - G.GARDEN[1]) - 5) > 0
    ok &= fbm(G.P3(x, y, .35), 3, 6) > -.05
    F.scatter("grass", np.stack([x, y, z - .02], 1)[ok], (0, 0, 1), rg.uniform(.7, 1.5, ok.sum()))


def build(lod=0):
    CFG["lod"] = lod
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    cA, cL, cP, cS, cG = coll("Architecture"), coll("Turtle and terrain"), coll("Planting"), coll("Set"), coll("Lights")
    cX = coll("Prototypes")
    # ---- terrain
    cols, snow = G.basalt()
    add(cols, "shell_basalt", cL)
    gr = G.ground(.20 if lod == 0 else .40)
    G.raked_garden(gr, G.COURT)
    sx, sy, sn, sr, st = G.STAIR
    G.hex_paving(gr, G.PATHS[0], 1.9, G.COURT)
    G.hex_paving(gr, G.PATHS[1], 1.6, G.COURT, seed=1)
    G.hex_paving(gr, [(sx, sy - sn * st - .2), (sx, -25.6)], 2.4, G.GATE_Z, seed=2)
    G.hex_paving(gr, [(-13.4, 1), (-13.4, -2)], 1.2, G.COURT, seed=4)
    add(gr, "ground", cL)
    # great stair from gate to court, with cheek walls and the slope up to the pagoda
    ms = MB()
    b = MB()
    stairs(b, 3.0, sn, sr, st, "stone", False, stone=True)
    for s in (-1, 1):
        L = sn * st
        b.beam((s * 1.72, -.3, .10), (s * 1.72, L + .2, -sn * sr + .10), .42, .30, "stone", bevel=.03)
        for i in range(12):
            y = (i + .5) * L / 12
            z = -y / st * sr
            b.box((s * 1.75, y, z - 1.55), (.46, L / 12 - .015, 3.1), "stoned", bevel=.03)
        for y, z in ((-.1, .2), (L + .2, -sn * sr + .2)):
            b.box((s * 1.72, y, z), (.56, .56, .9), "stone", bevel=.04)
            b.lathe([(.20, .45), (.26, .55), (.22, .66), (.12, .80), (0, .86)], 10, "stone", T(s * 1.72, y, z))
    ms.merge(b, T(sx, sy, G.COURT) @ Rz(math.pi))
    b = MB()
    stairs(b, 2.2, 10, .2, .32, "stone", False, stone=True)
    for s in (-1, 1):
        b.beam((s * 1.28, -.2, .08), (s * 1.28, 3.3, -1.92), .34, .28, "stone", bevel=.03)
    ms.merge(b, T(20.5, 9.5 + 3.0 - 2.6, G.PAG_Z) @ Rz(math.pi) @ T(0, -.4, 0))
    # stepping stones over the stream
    for i, (x, y) in enumerate(((-15.7, -2.4), (-14.9, -2.5), (-14.1, -2.3))):
        G.rock(ms, (x, y, 8.78), (.46, .40, .22), 60 + i, "stone", squash=1.0, rough=.25)
    # shoreline and pool boulders
    rg = np.random.default_rng(4)
    for i in range(30):
        c = G.POND if i < 15 else G.POOL
        a = i * TAU / 15 + rg.normal(0, .1)
        x, y = c[0] + math.cos(a) * c[2] * 1.10, c[1] + math.sin(a) * c[3] * 1.10
        if G.dpath(x, y, G.STREAM) < 1.5 or G.dpath(x, y, G.OUTFLOW) < 1.6 or (i >= 15 and x > -7.8):
            continue
        r = rg.uniform(.35, .85)
        G.rock(ms, (x, y, (8.8 if i < 15 else 2.95) + .1), (r, r * .85, r * .9), 100 + i, "stoned")
    for i, (x, y, r) in enumerate(((-15.6, 10.6, 1.0), (-18.8, 10.3, .8), (-15.7, -12.6, .9), (-11.6, -12.4, 1.1), (-9.7, -22.5, 1.0), (-15.9, -28.5, 1.0),
                                   (-11.3, -28.3, 1.2), (15.5, -24.4, 1.0), (25.6, -24.0, 1.1), (-22.4, 9.4, 1.1))):
        G.rock(ms, (x, y, float(G.height(np.float64(x), np.float64(y))) + .15 * r), (r, r * .9, r), 200 + i, "stoned")
    add(ms, "stonework", cL)
    hd, brow = G.head()
    add(hd, "turtle_head", cL)
    add(G.flippers(), "turtle_flippers", cL)
    add(G.rim(), "shell_rim", cL)
    add(G.child(), "turtle_child", cL)
    # ---- buildings
    hall = B.hondo()
    F0, VY = hall.meta["F"], hall.meta["VY"]
    hx, hy = G.HALL_C
    add(hall, "main_hall", cA, (hx, hy, G.COURT))
    stg = B.stage(lambda x, y: float(G.height(np.float64(x + hx), np.float64(y + hy))) - G.COURT, F0, -VY)
    B.incense_burner(stg, (0, -VY - 3.4, F0 + .10), .92)
    add(stg, "stage", cA, (hx, hy, G.COURT))
    pag = B.pagoda()
    add(pag, "pagoda", cA, (*G.PAG_C, G.PAG_Z))
    gt = B.gate()
    add(gt, "gate", cA, (*G.GATE_C, G.GATE_Z))
    add(B.belltower(), "bell_tower", cA, (*G.BELL_C, G.COURT + .55))
    add(B.bridge(13.2, 2.6, 2.2), "bridge", cA, (20.5, -32.6, 4.05))
    add(B.boat(1.25), "boat", cA, (38.0, -34.5, .05), math.radians(20))
    small = MB()
    lz = lambda x, y: float(G.height(np.float64(x), np.float64(y)))
    spots = [(17.6, -22.8, 2.3), (23.4, -22.8, 2.3), (17.9, -13.2, 2.1), (23.1, -13.2, 2.1), (18.3, -4.4, 2.2), (22.7, -4.4, 2.2), (15.6, -.6, 2.2),
             (15.6, 9.2, 2.0), (17.6, 9.4, 2.1), (23.4, 9.4, 2.1), (18.6, -40.6, 2.2), (22.4, -40.6, 2.2), (-13.2, 4.6, 2.1), (-17.5, -2.6, 2.2),
             (12.9, 12.9, 2.1), (-12.8, 12.6, 2.2)]
    for x, y, h in spots:
        z = max(lz(x, y), 0)
        stone_lantern(small, (x, y, z + .05), h, True, snow=G.winter(x, y) > .4)
        cG_l = lamp("POINT", "lantern", (x, y, z + h * .73), cG, energy=26, color=(1, .58, .26), shadow_soft_size=.16)
        cG_l["group"] = "lantern"
    yukimi(small, (-13.7, 7.2, 8.95), 1.05)
    yukimi(small, (-7.6, -23.0, lz(-7.6, -23.0) + .05), 1.1)
    for p in ((-13.7, 7.2, 9.85), (-7.6, -23.0, lz(-7.6, -23.0) + .95)):
        lamp("POINT", "lantern", p, cG, energy=26, color=(1, .58, .26), shadow_soft_size=.16)["group"] = "lantern"
    add(small, "lanterns", cA)
    # ---- name boards
    import os
    fonts = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "plaque.ttf"), "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
             "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc", "C:/Windows/Fonts/yumindb.ttf", "C:/Windows/Fonts/msmincho.ttc"]
    font = next((f for f in fonts if os.path.exists(f)), None)
    if not font:
        log("no Japanese font found: name boards left blank")
    else:
        px, py, pz = hall.meta["plaque"]
        text("寺莱蓬", .52, (hx + px, hy + py + .005, G.COURT + pz), (math.pi / 2, 0, 0), cA, font=font)   # read right to left
        px, py, pz = gt.meta["plaque"]
        text("門亀霊", .46, (G.GATE_C[0] + px, G.GATE_C[1] + py + .005, G.GATE_Z + pz), (math.pi / 2, 0, 0), cA, font=font)
    # ---- water
    w = G.waters()
    F.lilies(w, G.POOL, 2.86, 34, 3, 9, keep=lambda x, y: x < -8.2 and G.ell(x, y, G.POOL) < -.3 and math.hypot(x + 13.9, y + 12.6) > 2.6)
    F.lilies(w, G.POND, 8.78, 9, 5, 0, keep=lambda x, y: y < 5.5)
    add(w, "water", cL)
    # ---- plants
    wood, snow2 = MB(), MB()
    plant(wood, snow2, dict(brow=brow))
    add(wood, "plants_wood", cP)
    snow2.merge(snow)
    add(snow2, "snow", cL)
    n = scatter_bl.build(F.PTS, F.protos(lod), materials.make, cP, cX)
    log("instances", n)
    cX.hide_render = cX.hide_viewport = True
    # ---- building lamps
    org = {"hall": (hx, hy, G.COURT), "pagoda": (*G.PAG_C, G.PAG_Z), "gate": (*G.GATE_C, G.GATE_Z), "bell": (*G.BELL_C, G.COURT + .55)}
    for b, p, pw, c, r in B.LIGHTS:
        lamp("POINT", "lamp_" + b, np.array(org[b]) + p, cG, energy=pw, color=c, shadow_soft_size=r)["group"] = "lantern"
    import setdress
    setdress.sea_and_sky(cS)
    setdress.cameras(cS)
    return sc


if __name__ == "__main__":
    out = sys.argv[1]
    sc = build()
    # leave the file ready to open and render
    import setdress
    setdress.mood("dusk")
    setdress.quality(sc, 128)
    sc.camera = bpy.data.objects["cam_hero"]
    sc.render.resolution_x, sc.render.resolution_y = setdress.CAMS["hero"][3]
    bpy.data.objects["mist"].display_type = "WIRE"
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    log("saved", out)

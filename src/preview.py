"""Quick look at one builder: preview.shot(mb, "name", eye, target)."""
import math, os, time
import bpy
from mathutils import Vector
from meshkit import to_mesh
import materials

OUT = os.environ.get("TEMPLE_TMP", "/tmp") + "/prev"


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def shot(objs, name, eye, tgt, lens=50, res=(1000, 640), spp=16, sun=(50, -40), sky=.9, exposure=0.0):
    t = time.time()
    os.makedirs(OUT, exist_ok=True)
    sc = bpy.context.scene
    for o in objs if isinstance(objs, list) else [objs]:
        if o is not None:
            ob = bpy.data.objects.new(name, to_mesh(o, name, materials.make))
            sc.collection.objects.link(ob)
    if not sc.world:
        w = sc.world = bpy.data.worlds.new("w")
        w.use_nodes = True
        bg = w.node_tree.nodes["Background"]
        bg.inputs[0].default_value = (.55, .68, .9, 1)
        bg.inputs[1].default_value = sky
        l = bpy.data.lights.new("sun", "SUN")
        l.energy, l.angle, l.color = 4.0, .02, (1, .88, .72)
        lo = bpy.data.objects.new("sun", l)
        sc.collection.objects.link(lo)
        lo.rotation_euler = (math.radians(sun[0]), 0, math.radians(sun[1]))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    cam.data.lens = lens
    cam.data.clip_end = 2000
    cam.location = eye
    cam.rotation_euler = (Vector(tgt) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.samples, c.use_denoising, c.device = spp, True, "CPU"
    c.max_bounces = 5
    c.use_adaptive_sampling = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = exposure
    sc.render.resolution_x, sc.render.resolution_y = res
    th = int(os.environ.get("TEMPLE_THREADS", 0))
    if th:
        sc.render.threads_mode, sc.render.threads = "FIXED", th
    sc.render.filepath = f"{OUT}/{name}.png"
    bpy.ops.render.render(write_still=True)
    print(name, "rendered in %.1fs" % (time.time() - t), flush=True)

"""Render cameras from the saved scene.
python3 render.py temple.blend outdir mood cam[,cam...] [scale] [samples]
Threads: TEMPLE_THREADS (default all). GPU: set it up in Blender and render there instead."""
import os, sys, time
import bpy
import setdress

blend, out, md, cams = sys.argv[1:5]
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
spp = int(sys.argv[6]) if len(sys.argv) > 6 else 128
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
setdress.mood(md)
setdress.quality(sc, spp)
th = int(os.environ.get("TEMPLE_THREADS", 0))
if th:
    sc.render.threads_mode, sc.render.threads = "FIXED", th
os.makedirs(out, exist_ok=True)
base = sc.view_settings.exposure
for n in cams.split(","):
    t = time.time()
    sc.view_settings.exposure = base + setdress.CAM_EXPOSURE.get(n, 0)
    bpy.data.objects["mist"].hide_render = n in setdress.NEAR
    e, tg, l, (w, h) = setdress.CAMS[n]
    o = bpy.data.objects["cam_" + n]
    from mathutils import Vector
    o.location, o.data.lens = e, l
    o.rotation_euler = (Vector(tg) - Vector(e)).to_track_quat("-Z", "Y").to_euler()
    sc.camera = o
    sc.render.resolution_x, sc.render.resolution_y = int(w * scale), int(h * scale)
    sc.render.filepath = os.path.join(out, f"{n}_{md}.png")
    bpy.ops.render.render(write_still=True)
    print("DONE", n, md, "%.1fs" % (time.time() - t), flush=True)

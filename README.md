# Hōrai-ji 蓬莱寺

A Japanese temple on the back of a giant stone sea turtle, with a different season on each side.
The idea comes from Mount Hōrai, the legendary island of the immortals.

![The whole island at dusk](viewer/renders/hero.jpg)

| | |
|---|---|
| ![Main hall](viewer/renders/hall.jpg) | ![Gate](viewer/renders/gate.jpg) |
| ![Altar](viewer/renders/altar.jpg) | ![Garden](viewer/renders/garden.jpg) |

## What's here

| File | What it is |
|---|---|
| `model/temple.blend` | The full scene for Blender 5.3 or later. Opens lit for dusk with 14 cameras; press F12 to render. |
| `viewer/temple.glb` | The real-time model, with lighting baked per vertex. |
| `viewer/` | Interactive viewer: orbit, 11 camera stops, dusk, day and night. `site.mjs` packages it for hosts that don't serve `.glb`. |
| `viewer/renders/` | Still renders from Cycles. |
| `src/` | The Python that builds everything. There are no downloaded models or textures. |
| `DESIGN.md` | The plan: concept, site, buildings and how the roofs work. |

The full scene is about 3.9 million modelled triangles, or 24.6 million as rendered, with 265,760
blossoms, leaves, needles and other plant pieces placed as instances. The real-time version draws 1.9 million.

## Open the viewer

```sh
cd viewer && python3 -m http.server
```

Then go to http://localhost:8000. three.js is included in `viewer/lib`; only the two web fonts come from the network.

`temple.glb` uses the `EXT_mesh_gpu_instancing`, `EXT_meshopt_compression` and `EXT_texture_webp`
extensions, which three.js supports with its meshopt decoder. To work in Blender, use the `.blend`: it has the
full geometry, materials and lights.

## Rebuild it

```sh
pip install -r requirements.txt               # Python 3.13
cd src
python3 scene.py ../model/temple.blend        # about 30 seconds
python3 render.py ../model/temple.blend out dusk hero,hall,pagoda 1 64
python3 web_export.py raw.glb                 # about 90 seconds
cd ../viewer && npm install && node pack.mjs ../src/raw.glb temple.glb
```

`render.py` takes a mood (`dusk`, `day`, `night`), a list of cameras from `setdress.py`, a scale and a sample
count. The two name boards need a Japanese font on the machine that builds the scene; the saved `.blend` does not.

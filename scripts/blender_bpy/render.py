"""Studio render of a model-written bpy script (Cycles, backdrop, three soft lights). Display-only changes: uncoloured
objects get clay, a ground plane wider than the scene is hidden, curved faces shade smooth.
  blender -b --factory-startup --python render.py -- script.py out.png"""

import contextlib
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
script, out = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
err = ""
try:
    exec(compile(Path(script).read_text(), script, "exec"), {"__name__": "__main__"})
except Exception as e:
    err = f"{type(e).__name__}: {e}"
print("SCRIPT_ERROR:", err)
scene = bpy.context.scene
for o in [o for o in scene.objects if o.type in {"CAMERA", "LIGHT"}]:
    bpy.data.objects.remove(o)
meshes = [o for o in scene.objects if o.type == "MESH" and max(o.dimensions) > 1e-4]


def xy_extent(objs):
    ps = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return max(max(p.x for p in ps) - min(p.x for p in ps), max(p.y for p in ps) - min(p.y for p in ps)) if ps else 0.0


flat = [o for o in meshes if o.dimensions.z < 0.05]
solid = [o for o in meshes if o not in flat]
for o in flat:
    # the backdrop replaces a script's own ground plane: a flat slab much wider than everything standing on it
    if solid and max(o.dimensions.x, o.dimensions.y) > 1.5 * xy_extent(solid):
        o.hide_render = True
focus = [o for o in meshes if not o.hide_render]
print("FOCUS_COUNT:", len(focus))
# display-only: smooth curved surfaces, keep hard edges on boxes
for o in focus:
    try:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
    except Exception:
        pass


def principled(name, color, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


clay = principled("_clay", (0.80, 0.78, 0.74), 0.55)
for o in focus:
    if not o.data.materials or all(m is None for m in o.data.materials):
        o.data.materials.clear()
        o.data.materials.append(clay)

pts = [o.matrix_world @ Vector(c) for o in focus for c in o.bound_box] or [
    Vector((-0.6, -0.6, 0)),
    Vector((0.6, 0.6, 1.2)),
]
lo = Vector([min(p[i] for p in pts) for i in range(3)])
hi = Vector([max(p[i] for p in pts) for i in range(3)])
c = (lo + hi) / 2
r = max((hi - lo).length / 2, 0.6)
floor_z = lo.z
view = Vector((0.80, -1.30, 0.0)).normalized()  # horizontal direction from subject to camera
yaw = math.atan2(view.y, view.x)

# seamless cyclorama: floor that curves up into a back wall, facing the camera
bm = bmesh.new()
R, L, Hh, W = 3.0 * r, 6.0 * r, 8.0 * r, 24.0 * r
prof = (
    [(-L, 0.0)]
    + [(R * math.sin(a), R - R * math.cos(a)) for a in [i * (math.pi / 2) / 16 for i in range(17)]]
    + [(R, Hh)]
)
# profile runs from the camera side (negative u) to behind the subject (positive u)
rows = []
for x in (-W / 2, W / 2):
    rows.append(
        [
            bm.verts.new((x, u, z))
            for u, z in [(-L, 0.0)]
            + [(2.2 * r + R * math.sin(a), R - R * math.cos(a)) for a in [i * (math.pi / 2) / 16 for i in range(17)]]
            + [(2.2 * r + R, Hh)]
        ]
    )
for i in range(len(rows[0]) - 1):
    bm.faces.new((rows[0][i], rows[0][i + 1], rows[1][i + 1], rows[1][i]))
me = bpy.data.meshes.new("_cyc")
bm.to_mesh(me)
bm.free()
cyc = bpy.data.objects.new("_cyc", me)
scene.collection.objects.link(cyc)
for p in me.polygons:
    p.use_smooth = True
# local +Y (behind) must point away from the camera
cyc.matrix_world = Matrix.Translation((c.x, c.y, floor_z - 0.001)) @ Matrix.Rotation(yaw + math.pi / 2, 4, "Z")
cyc.data.materials.append(principled("_backdrop", (0.62, 0.60, 0.57), 0.95))


def area(name, power, size, pos, color=(1, 1, 1)):
    light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
    scene.collection.objects.link(light)
    light.data.shape = "DISK"
    light.data.size = size
    light.data.energy = power
    light.data.color = color
    light.location = pos
    light.rotation_euler = (c - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return light


def around(az_deg, el_deg, dist):
    az = yaw + math.radians(az_deg)
    el = math.radians(el_deg)
    return c + Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist


s = r * r
area("_key", 520 * s, 2.5 * r, around(-50, 45, 4 * r), (1.0, 0.96, 0.90))
area("_fill", 140 * s, 4.0 * r, around(60, 20, 4.5 * r), (0.90, 0.95, 1.0))
area("_rim", 420 * s, 1.5 * r, around(160, 55, 4 * r), (1.0, 1.0, 1.0))
w = bpy.data.worlds.new("_w")
scene.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.9, 0.92, 0.95, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.25

cam = bpy.data.objects.new("_cam", bpy.data.cameras.new("_cam"))
scene.collection.objects.link(cam)
cam.data.lens = 70
d = (view + Vector((0, 0, 0.26))).normalized()
cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam
scene.render.resolution_x = 900
scene.render.resolution_y = 900
bpy.context.view_layer.update()
corners = [v for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z) for v in (x, y, z)]
loc, _ = cam.camera_fit_coords(bpy.context.evaluated_depsgraph_get(), corners)
cam.location = c + (Vector(loc) - c) * 1.22
cam.data.clip_end = 1000 * r

scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for dv in prefs.devices:
        dv.use = True
    scene.cycles.device = "GPU"
except Exception:
    pass
scene.cycles.samples = 64
scene.cycles.adaptive_threshold = 0.03
scene.cycles.use_denoising = True
scene.view_settings.view_transform = "AgX"
with contextlib.suppress(TypeError):  # the look's name differs across Blender releases
    scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.film_transparent = False
scene.view_settings.exposure = -0.35
scene.render.filepath = out
bpy.ops.render.render(write_still=True)

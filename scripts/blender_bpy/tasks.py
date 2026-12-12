"""Parametric Blender tasks: a prompt, the checks a finished scene must pass, and a reference script."""

import json
import math
import random
import sys

PRIMS = {
    "cube": ("a cube", lambda r: {"size": r.choice([0.5, 1, 1.5, 2, 3])}),
    "uv_sphere": ("a UV sphere", lambda r: {"radius": r.choice([0.5, 0.75, 1, 1.5])}),
    "cylinder": ("a cylinder", lambda r: {"radius": r.choice([0.25, 0.5, 1]), "depth": r.choice([1, 2, 3])}),
    "cone": ("a cone", lambda r: {"radius1": r.choice([0.5, 1, 1.5]), "depth": r.choice([1, 2, 2.5])}),
    "torus": (
        "a torus",
        lambda r: {"major_radius": r.choice([1, 1.5, 2]), "minor_radius": r.choice([0.2, 0.25, 0.5])},
    ),
}
NAMES = ["Hero", "Base", "Pillar", "Orb", "Ring", "Tower", "Lamp", "Block", "Spire", "Disc", "Totem", "Anchor"]


def dims(kind, p):
    if kind == "cube":
        return [p["size"]] * 3
    if kind == "uv_sphere":
        return [2 * p["radius"]] * 3
    if kind == "cylinder":
        return [2 * p["radius"], 2 * p["radius"], p["depth"]]
    if kind == "cone":
        return [2 * p["radius1"], 2 * p["radius1"], p["depth"]]
    o = 2 * (p["major_radius"] + p["minor_radius"])
    return [o, o, 2 * p["minor_radius"]]


def describe(kind, p):
    if kind == "cube":
        return f"size {p['size']} m"
    if kind == "uv_sphere":
        return f"radius {p['radius']} m"
    if kind == "cylinder":
        return f"radius {p['radius']} m and depth {p['depth']} m"
    if kind == "cone":
        return f"base radius {p['radius1']} m and depth {p['depth']} m"
    return f"major radius {p['major_radius']} m and minor radius {p['minor_radius']} m"


def loc(r):
    return [r.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4]) for _ in range(2)] + [r.choice([0, 0.5, 1, 2])]


def add_line(kind, p, name, at):
    args = ", ".join(f"{k}={v}" for k, v in p.items())
    return (
        f"bpy.ops.mesh.primitive_{kind}_add({args}, location={tuple(at)})\nbpy.context.active_object.name = {name!r}\n"
    )


def primitive(r):
    kind = r.choice(list(PRIMS))
    p = PRIMS[kind][1](r)
    name = r.choice(NAMES)
    at = loc(r)
    prompt = f"Add {PRIMS[kind][0]} named '{name}' with {describe(kind, p)}, centered at {tuple(at)}."
    checks = [
        {"op": "mesh", "name": name},
        {"op": "location", "name": name, "value": at},
        {"op": "dimensions", "name": name, "value": dims(kind, p)},
    ]
    return prompt, checks, add_line(kind, p, name, at)


def material(r):
    prompt, checks, ref = primitive(r)
    name = checks[0]["name"]
    color = [round(r.random(), 2) for _ in range(3)]
    metal = r.choice([0, 0.5, 1])
    rough = r.choice([0.1, 0.3, 0.6, 0.9])
    mat = r.choice(["Paint", "Steel", "Clay", "Glass", "Brass"])
    prompt += (
        f" Give it a new material named '{mat}' whose Principled BSDF has base color RGB {tuple(color)}"
        f" (alpha 1), metallic {metal} and roughness {rough}."
    )
    checks.append(
        {"op": "material", "name": name, "material": mat, "color": color, "metallic": metal, "roughness": rough}
    )
    ref += (
        f"m = bpy.data.materials.new({mat!r}); m.use_nodes = True\n"
        f"b = m.node_tree.nodes['Principled BSDF']\n"
        f"b.inputs['Base Color'].default_value = (*{tuple(color)}, 1)\n"
        f"b.inputs['Metallic'].default_value = {metal}; b.inputs['Roughness'].default_value = {rough}\n"
        f"bpy.data.objects[{name!r}].data.materials.append(m)\n"
    )
    return prompt, checks, ref


def row(r):
    n = r.choice([3, 4, 5, 6])
    s = r.choice([0.5, 1])
    d = r.choice([1.5, 2, 2.5, 3])
    x0 = r.choice([-4, -2, 0])
    axis = r.choice(["X", "Y"])
    prompt = (
        f"Create {n} cubes of size {s} m named Cube_1 to Cube_{n}. Cube_1 is centered at "
        f"{(x0, 0, 0) if axis == 'X' else (0, x0, 0)}; each next cube is {d} m further along the +{axis} axis. All have Z = 0."
    )
    checks, ref = [], ""
    for i in range(n):
        at = [x0 + i * d, 0, 0] if axis == "X" else [0, x0 + i * d, 0]
        nm = f"Cube_{i + 1}"
        checks += [
            {"op": "mesh", "name": nm},
            {"op": "location", "name": nm, "value": at},
            {"op": "dimensions", "name": nm, "value": [s] * 3},
        ]
        ref += add_line("cube", {"size": s}, nm, at)
    checks.append({"op": "count", "type": "MESH", "value": n})
    return prompt, checks, ref


def light(r):
    kind = r.choice(["POINT", "SUN", "SPOT", "AREA"])
    name = r.choice(["Key", "Fill", "Rim", "Sky"])
    energy = r.choice([2, 5, 100, 500, 1000]) if kind != "SUN" else r.choice([1, 2, 3, 5])
    color = [round(r.uniform(0.5, 1), 2) for _ in range(3)]
    at = loc(r)
    at[2] = r.choice([3, 4, 5, 6])
    unit = "W/m²" if kind == "SUN" else "W"
    prompt = (
        f"Add a {kind.lower()} light object named '{name}' at {tuple(at)} with strength {energy} {unit} "
        f"and light color RGB {tuple(color)}."
    )
    checks = [
        {"op": "light", "name": name, "kind": kind, "energy": energy, "color": color},
        {"op": "location", "name": name, "value": at},
    ]
    ref = (
        f"d = bpy.data.lights.new({name!r}, {kind!r}); d.energy = {energy}; d.color = {tuple(color)}\n"
        f"o = bpy.data.objects.new({name!r}, d); o.location = {tuple(at)}\nbpy.context.collection.objects.link(o)\n"
    )
    return prompt, checks, ref


def modifier(r):
    prompt, checks, ref = primitive(r)
    name = checks[0]["name"]
    checks = [c for c in checks if c["op"] != "dimensions"]  # the modifier changes the evaluated size
    pick = r.choice(["subsurf", "bevel", "array"])
    if pick == "subsurf":
        lv = r.choice([1, 2, 3])
        prompt += f" Add a Subdivision Surface modifier with {lv} viewport levels."
        checks.append({"op": "modifier", "name": name, "type": "SUBSURF", "attrs": {"levels": lv}})
        ref += f"m = bpy.data.objects[{name!r}].modifiers.new('Subdivision', 'SUBSURF'); m.levels = {lv}\n"
    elif pick == "bevel":
        w = r.choice([0.05, 0.1, 0.2])
        sg = r.choice([2, 3, 4])
        prompt += f" Add a Bevel modifier with width {w} m and {sg} segments."
        checks.append({"op": "modifier", "name": name, "type": "BEVEL", "attrs": {"width": w, "segments": sg}})
        ref += f"m = bpy.data.objects[{name!r}].modifiers.new('Bevel', 'BEVEL'); m.width = {w}; m.segments = {sg}\n"
    else:
        c = r.choice([2, 3, 4, 5])
        off = r.choice([1.2, 1.5, 2])
        prompt += f" Add an Array modifier with count {c} and a relative offset of {off} along X."
        checks.append(
            {
                "op": "modifier",
                "name": name,
                "type": "ARRAY",
                "attrs": {"count": c, "relative_offset_displace": [off, 0, 0]},
            }
        )
        ref += (
            f"m = bpy.data.objects[{name!r}].modifiers.new('Array', 'ARRAY'); m.count = {c}\n"
            f"m.relative_offset_displace = ({off}, 0, 0)\n"
        )
    return prompt, checks, ref


def parent(r):
    deg = r.choice([30, 45, 60, 90])
    at = loc(r)
    off = r.choice([1, 2, 3])
    prompt = (
        f"Add an empty named 'Pivot' at {tuple(at)}. Add a cube of size 1 m named 'Child' located {off} m from "
        f"the pivot along +X in world space, and parent it to Pivot keeping its world position. Then rotate Pivot "
        f"{deg} degrees about its Z axis."
    )
    c = [at[0] + off * math.cos(math.radians(deg)), at[1] + off * math.sin(math.radians(deg)), at[2]]
    checks = [
        {"op": "parent", "name": "Child", "parent": "Pivot"},
        {"op": "rotation_z", "name": "Pivot", "value": math.radians(deg)},
        {"op": "world_location", "name": "Child", "value": c},
    ]
    ref = (
        f"p = bpy.data.objects.new('Pivot', None); p.location = {tuple(at)}; bpy.context.collection.objects.link(p)\n"
        + add_line("cube", {"size": 1}, "Child", [at[0] + off, at[1], at[2]])
        + "ch = bpy.data.objects['Child']; bpy.context.view_layer.update()\n"
        "ch.parent = p; ch.matrix_parent_inverse = p.matrix_world.inverted()\n"
        + f"p.rotation_euler[2] = {math.radians(deg)}\n"
    )
    return prompt, checks, ref


FAMILIES = {
    "primitive": primitive,
    "material": material,
    "row": row,
    "light": light,
    "modifier": modifier,
    "parent": parent,
}

PROMPT = (
    "Write a Python script for Blender 4.5 that uses the bpy module. It runs headless with `blender -b --python`, "
    "in a scene that starts completely empty (no default cube, camera or light). Use meters and the default unit "
    "scale.\n\nTask: {task}\n\nReply with exactly one ```python code block and nothing else."
)

if __name__ == "__main__":
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    r = random.Random(seed)
    fams = list(FAMILIES)
    with open(out, "w") as f:
        for i in range(n):
            fam = fams[i % len(fams)]
            prompt, checks, ref = FAMILIES[fam](r)
            f.write(
                json.dumps(
                    {
                        "id": f"{fam}-{seed}-{i}",
                        "family": fam,
                        "task": prompt,
                        "prompt": PROMPT.format(task=prompt),
                        "checks": checks,
                        "reference": "import bpy\n" + ref,
                    }
                )
                + "\n"
            )

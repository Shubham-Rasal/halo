"""Varied Blender tasks: many phrasings per task, multi-object scenes, and a split of phrasings kept for eval only.

  python tasks_v2.py N SEED {train,eval} out.jsonl

Every task is a list of objects (and an optional light) whose checks and reference script come from the same spec,
so the checks hold whatever words the prompt uses. The eval split draws every sentence from phrasings the train split
never uses."""

import json
import math
import random
import sys

from tasks import PROMPT, dims

ART = {"cube": "a cube", "uv_sphere": "a UV sphere", "cylinder": "a cylinder", "cone": "a cone", "torus": "a torus"}
NAMES = [
    "Hero",
    "Base",
    "Pillar",
    "Orb",
    "Ring",
    "Tower",
    "Lamp",
    "Block",
    "Spire",
    "Disc",
    "Totem",
    "Anchor",
    "Crate",
    "Dome",
    "Post",
    "Knob",
    "Barrel",
    "Beacon",
    "Plinth",
    "Marker",
    "Bollard",
    "Pebble",
    "Cap",
    "Stump",
    "Buoy",
]
MATS = ["Paint", "Steel", "Clay", "Glass", "Brass", "Rubber", "Wood", "Stone", "Chrome", "Plastic", "Copper", "Wax"]
LIGHTS = ["Key", "Fill", "Rim", "Sky", "Sun", "Glow", "Bounce"]

# phrasings: index 0 of each train list is the v1 wording, the eval lists are never used for training
OBJ = {
    "train": [
        "Add {a} named '{n}' with {d}, centered at {at}.",
        "Create {a} called {n} ({d}) at {at}.",
        "Put {a} '{n}' with {d} at {at}.",
        "{N} is {a} with {d}; its center is at {at}.",
        "Make {a} with {d}, name it {n}, and place its center at {at}.",
    ],
    "eval": [
        "There should be {a} named {n}: {d}, center {at}.",
        "Next, {a} with {d} goes at {at}; name it '{n}'.",
        'Somewhere at {at} there should be {a} with {d}, called "{n}".',
    ],
}
ROT = {
    "train": [" Rotate it {deg} degrees about its Z axis.", " It is turned {deg} degrees around Z."],
    "eval": [" Spin it by {deg} degrees on the Z axis."],
}
MAT = {
    "train": [
        " Give it a new material named '{m}' whose Principled BSDF has base color RGB {c} (alpha 1), metallic {me} and roughness {ro}.",
        " Its material, '{m}', has base color {c}, metallic {me} and roughness {ro}.",
    ],
    "eval": [" Use a material called {m} on it: color {c}, roughness {ro}, metallic {me}."],
}
SHARED = {
    "train": [" It uses the '{m}' material too.", " Assign it the same '{m}' material."],
    "eval": [" Reuse the {m} material on it."],
}
LIGHT = {
    "train": [
        "Add a {k} light object named '{n}' at {at} with strength {e} {u} and light color RGB {c}.",
        "Light it with a {k} light called {n} at {at}: power {e} {u}, color {c}.",
    ],
    "eval": ["For lighting, a {k} lamp named {n} sits at {at} with {e} {u} of power and color {c}."],
}


def num(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def fmt_at(r, at):
    x, y, z = (num(v) for v in at)
    return r.choice([f"({x}, {y}, {z})", f"x={x}, y={y}, z={z}", f"x {x}, y {y}, z {z}"])


def length(r, v):
    return f"{num(v * 100)} cm" if v < 1 and r.random() < 0.3 else f"{num(v)} m"


def describe(r, kind, p):
    if kind == "cube":
        return r.choice(["size {s}", "{s} edges", "edge length {s}"]).format(s=length(r, p["size"]))
    if kind == "uv_sphere":
        return f"radius {length(r, p['radius'])}" if r.random() < 0.6 else f"diameter {length(r, 2 * p['radius'])}"
    if kind in ("cylinder", "cone"):
        rad = p.get("radius", p.get("radius1"))
        size = f"radius {length(r, rad)}" if r.random() < 0.6 else f"diameter {length(r, 2 * rad)}"
        word = "base " if kind == "cone" and size.startswith("r") else ""
        return f"{word}{size} and {r.choice(['depth', 'height'])} {length(r, p['depth'])}"
    return f"major radius {length(r, p['major_radius'])} and minor radius {length(r, p['minor_radius'])}"


def params(r, kind):
    if kind == "cube":
        return {"size": r.choice([0.5, 1, 1.5, 2, 3])}
    if kind == "uv_sphere":
        return {"radius": r.choice([0.25, 0.5, 0.75, 1, 1.5])}
    if kind == "cylinder":
        return {"radius": r.choice([0.1, 0.25, 0.5, 1]), "depth": r.choice([0.5, 1, 2, 3])}
    if kind == "cone":
        return {"radius1": r.choice([0.5, 1, 1.5]), "depth": r.choice([1, 2, 2.5])}
    return {"major_radius": r.choice([1, 1.5, 2]), "minor_radius": r.choice([0.2, 0.25, 0.5])}


def loc(r):
    return [r.choice([-4, -3, -2, -1.5, -1, 0, 1, 1.5, 2, 3, 4]) for _ in range(2)] + [r.choice([0, 0.5, 1, 2])]


def color(r):
    return [round(r.random(), 2) for _ in range(3)]


def obj(kind, p, name, at, rz=None, box=None, mat=None):
    return {"kind": kind, "p": p, "name": name, "at": [num(v) for v in at], "rz": rz, "box": box, "mat": mat}


# --- checks and reference from the spec ---


def checks_of(objs, mats, light, exact_count=True):
    out = []
    for o in objs:
        out += [{"op": "mesh", "name": o["name"]}, {"op": "location", "name": o["name"], "value": o["at"]}]
        out.append({"op": "dimensions", "name": o["name"], "value": o["box"] or dims(o["kind"], o["p"])})
        if o["rz"] is not None:
            out.append({"op": "rotation_z", "name": o["name"], "value": math.radians(o["rz"])})
        if o["mat"]:
            c, me, ro = mats[o["mat"]]
            out.append(
                {
                    "op": "material",
                    "name": o["name"],
                    "material": o["mat"],
                    "color": c,
                    "metallic": me,
                    "roughness": ro,
                }
            )
    if light:
        out += [
            {"op": "light", "name": light["name"], "kind": light["kind"], "energy": light["e"], "color": light["c"]},
            {"op": "location", "name": light["name"], "value": light["at"]},
        ]
    if exact_count:
        out.append({"op": "count", "type": "MESH", "value": len(objs)})
    return out


def ref_of(objs, mats, light):
    s = "import bpy, math\nM = {}\n"
    for m, (c, me, ro) in mats.items():
        s += (
            f"m = bpy.data.materials.new({m!r}); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']\n"
            f"b.inputs['Base Color'].default_value = (*{tuple(c)}, 1); b.inputs['Metallic'].default_value = {me}\n"
            f"b.inputs['Roughness'].default_value = {ro}; M[{m!r}] = m\n"
        )
    for o in objs:
        p = {"size": 1} if o["box"] else o["p"]
        args = ", ".join(f"{k}={v}" for k, v in p.items())
        s += f"bpy.ops.mesh.primitive_{o['kind']}_add({args}, location={tuple(o['at'])})\nob = bpy.context.active_object\n"
        s += f"ob.name = {o['name']!r}\n"
        if o["box"]:
            s += f"ob.scale = {tuple(o['box'])}\n"
        if o["rz"] is not None:
            s += f"ob.rotation_euler[2] = math.radians({o['rz']})\n"
        if o["mat"]:
            s += f"ob.data.materials.append(M[{o['mat']!r}])\n"
    if light:
        s += (
            f"d = bpy.data.lights.new({light['name']!r}, {light['kind']!r}); d.energy = {light['e']}; "
            f"d.color = {tuple(light['c'])}\no = bpy.data.objects.new({light['name']!r}, d); "
            f"o.location = {tuple(light['at'])}\nbpy.context.collection.objects.link(o)\n"
        )
    return s


# --- prose ---


def obj_text(r, split, o, mats, said):
    a = ART[o["kind"]]
    t = r.choice(OBJ[split]).format(
        a=a, n=o["name"], N=o["name"], d=describe(r, o["kind"], o["p"]), at=fmt_at(r, o["at"])
    )
    if o["rz"] is not None:
        t += r.choice(ROT[split]).format(deg=o["rz"])
    if o["mat"]:
        if o["mat"] in said:
            t += r.choice(SHARED[split]).format(m=o["mat"])
        else:
            c, me, ro = mats[o["mat"]]
            t += r.choice(MAT[split]).format(m=o["mat"], c=tuple(c), me=me, ro=ro)
            said.add(o["mat"])
    return t


def light_of(r):
    k = r.choice(["POINT", "SUN", "SPOT", "AREA"])
    e = r.choice([1, 2, 3, 5]) if k == "SUN" else r.choice([50, 100, 500, 1000])
    at = loc(r)
    at[2] = r.choice([3, 4, 5, 6])
    return {
        "kind": k,
        "name": r.choice(LIGHTS),
        "e": e,
        "c": [round(r.uniform(0.5, 1), 2) for _ in range(3)],
        "at": at,
    }


def light_text(r, split, li):
    u = "W/m²" if li["kind"] == "SUN" else "W"
    return r.choice(LIGHT[split]).format(
        k=li["kind"].lower(), n=li["name"], at=fmt_at(r, li["at"]), e=li["e"], u=u, c=tuple(li["c"])
    )


# --- families ---


def single(r, split):
    kind = r.choice(list(ART))
    mats, mat = {}, None
    if r.random() < 0.5:
        mat = r.choice(MATS)
        mats[mat] = (color(r), r.choice([0, 0.5, 1]), r.choice([0.1, 0.3, 0.6, 0.9]))
    o = obj(kind, params(r, kind), r.choice(NAMES), loc(r), rz=r.choice([None, None, 30, 45, 90]), mat=mat)
    li = light_of(r) if r.random() < 0.3 else None
    text = obj_text(r, split, o, mats, set()) + (" " + light_text(r, split, li) if li else "")
    return text, [o], mats, li


def scene(r, split):
    n = r.choice([2, 3, 4, 5])
    names = r.sample(NAMES, n)
    pal = r.sample(MATS, r.choice([1, 2, 3]))
    mats = {m: (color(r), r.choice([0, 0.5, 1]), r.choice([0.1, 0.3, 0.6, 0.9])) for m in pal}
    objs, used = [], set()
    for nm in names:
        kind = r.choice(list(ART))
        at = loc(r)
        while any(at[:2] == o["at"][:2] for o in objs):
            at = loc(r)
        mat = r.choice(pal + [None])
        objs.append(obj(kind, params(r, kind), nm, at, rz=r.choice([None, None, None, 45, 90]), mat=mat))
        used.add(mat)
    mats = {m: v for m, v in mats.items() if m in used}
    li = light_of(r) if r.random() < 0.6 else None
    said = set()
    text = " ".join(obj_text(r, split, o, mats, said) for o in objs) + (" " + light_text(r, split, li) if li else "")
    lead = {"train": ["Build this scene. ", "", "Set up a small scene. "], "eval": ["Here is the layout I want. "]}
    return r.choice(lead[split]) + text, objs, mats, li


def stack(r, split):
    k = r.choice([2, 3, 4])
    kinds = [r.choice(["uv_sphere", "cube", "cylinder"]) for _ in range(k)]
    base = r.choice(["Snow", "Stack", "Tier", "Level"])
    x, y = r.choice([-2, 0, 1, 2]), r.choice([-2, 0, 1])
    objs, z = [], 0.0
    mat = r.choice(MATS)
    mats = {mat: (color(r), 0, r.choice([0.3, 0.6, 0.9]))}
    for i, kind in enumerate(kinds):
        p = params(r, kind)
        h = dims(kind, p)[2]
        objs.append(obj(kind, p, f"{base}_{i + 1}", [x, y, z + h / 2], mat=mat))
        z += h
    parts = [f"{ART[o['kind']]} with {describe(r, o['kind'], o['p'])} named {o['name']}" for o in objs]
    c, me, ro = mats[mat]
    tail = {
        "train": [
            f" All of them share one material named '{mat}' with base color {tuple(c)}, metallic {me} and roughness {ro}.",
            f" Give every part the same material, '{mat}': color {tuple(c)}, metallic {me}, roughness {ro}.",
        ],
        "eval": [
            f" Put a single shared material {mat} (color {tuple(c)}, roughness {ro}, metallic {me}) on all of them."
        ],
    }
    lead = {
        "train": [
            f"Stack these on top of each other, centered on x={x}, y={y}, bottom one resting on the ground (z = 0), "
            f"each resting on the one below it, from the bottom up: ",
            f"Build a vertical stack at x {x}, y {y}. The lowest piece sits on z = 0 and each next piece sits "
            f"directly on top of the previous one. Bottom to top: ",
        ],
        "eval": [
            f"I want a tower of parts above the point ({x}, {y}) on the floor (z = 0), with no gaps between them. "
            f"Going upward: "
        ],
    }
    return r.choice(lead[split]) + "; ".join(parts) + "." + r.choice(tail[split]), objs, mats, None


def table(r, split):
    L, W, T = r.choice([1.5, 2, 2.4]), r.choice([0.8, 1, 1.2]), r.choice([0.05, 0.1])
    H, lr, inset = r.choice([0.75, 0.9, 1]), r.choice([0.04, 0.05, 0.08]), r.choice([0.1, 0.15])
    wood, metal = r.choice(MATS), r.choice(MATS)
    mats = {wood: (color(r), 0, 0.6)}
    legm = wood if r.random() < 0.5 or metal == wood else metal
    mats[legm] = mats.get(legm, (color(r), 1, 0.3))
    objs = [obj("cube", {"size": 1}, "Top", [0, 0, H - T / 2], box=[L, W, T], mat=wood)]
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for i, (sx, sy) in enumerate(corners):
        objs.append(
            obj(
                "cylinder",
                {"radius": lr, "depth": num(H - T)},
                f"Leg_{i + 1}",
                [sx * (L / 2 - inset), sy * (W / 2 - inset), (H - T) / 2],
                mat=legm,
            )
        )
    cw, me_w, ro_w = mats[wood]
    leg_mat = (
        "the same material"
        if legm == wood
        else (
            f"a material '{legm}' with color {tuple(mats[legm][0])}, metallic {mats[legm][1]} and roughness {mats[legm][2]}"
        )
    )
    body = {
        "train": [
            f"Model a table centered on the origin, standing on z = 0. The top is a box named Top, {num(L)} m along X, "
            f"{num(W)} m along Y and {num(T)} m thick, with its upper face at z = {num(H)}. Four cylinder legs of radius "
            f"{num(lr)} m run from the floor to the underside of the top, their centers {num(inset)} m in from the top's "
            f"edges along both X and Y: Leg_1 at the -X -Y corner, Leg_2 at +X -Y, Leg_3 at +X +Y, Leg_4 at -X +Y."
        ],
        "eval": [
            f"Make a {num(H)} m tall table on the floor (z = 0), centered at the world origin. Its tabletop, called "
            f"Top, is a {num(L)} by {num(W)} m slab (X by Y), {num(T)} m thick, whose top surface is {num(H)} m up. "
            f"Under it, four round legs (radius {num(lr)} m) fill the gap down to the floor; each leg's axis is "
            f"{num(inset)} m inside the slab's edges in X and Y. Name them Leg_1 (-X, -Y), Leg_2 (+X, -Y), Leg_3 "
            f"(+X, +Y) and Leg_4 (-X, +Y)."
        ],
    }
    mtxt = (
        f" Give Top a material named '{wood}' with color {tuple(cw)}, metallic {me_w} and roughness {ro_w}, and give "
        f"the legs {leg_mat}."
    )
    return r.choice(body[split]) + mtxt, objs, mats, None


def ring(r, split):
    n, R = r.choice([4, 5, 6, 8]), r.choice([1.5, 2, 3])
    rad, h = r.choice([0.2, 0.25, 0.3]), r.choice([0, 0.5, 1])
    mat = r.choice(MATS)
    mats = {mat: (color(r), r.choice([0, 1]), r.choice([0.2, 0.5]))}
    objs = [
        obj(
            "uv_sphere",
            {"radius": rad},
            f"Bead_{i + 1}",
            [R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n), h],
            mat=mat,
        )
        for i in range(n)
    ]
    c, me, ro = mats[mat]
    body = {
        "train": [
            f"Arrange {n} UV spheres of radius {num(rad)} m, named Bead_1 to Bead_{n}, evenly on a circle of radius "
            f"{num(R)} m around the Z axis at height z = {num(h)}. Bead_1 is on the +X axis and the rest follow "
            f"counterclockwise seen from above.",
            f"Place {n} spheres (radius {num(rad)} m) in a ring: centers on a circle of radius {num(R)} m in the plane "
            f"z = {num(h)}, centered on the Z axis, equally spaced. Name them Bead_1 ... Bead_{n}, starting at +X and "
            f"going counterclockwise.",
        ],
        "eval": [
            f"A necklace of {n} equal beads: UV spheres with radius {num(rad)} m whose centers are spread at equal "
            f"angles around a {num(R)} m radius circle about the Z axis, {num(h)} m above the ground. Bead_1 sits at "
            f"angle 0 (on +X); Bead_2 to Bead_{n} continue counterclockwise."
        ],
    }
    mtxt = f" One material '{mat}' on all beads: base color {tuple(c)}, metallic {me}, roughness {ro}."
    return r.choice(body[split]) + mtxt, objs, mats, None


def grid(r, split):
    nx, ny, s, d = r.choice([2, 3, 4]), r.choice([2, 3]), r.choice([0.5, 1]), r.choice([1.5, 2])
    objs = [
        obj("cube", {"size": s}, f"Tile_{i + 1}_{j + 1}", [i * d, j * d, s / 2]) for j in range(ny) for i in range(nx)
    ]
    body = {
        "train": [
            f"Make a {nx} by {ny} grid of cubes of size {num(s)} m resting on the ground (z = 0). Name them Tile_i_j "
            f"with i from 1 to {nx} along +X and j from 1 to {ny} along +Y; Tile_1_1 is above the origin and "
            f"neighbours are {num(d)} m apart center to center."
        ],
        "eval": [
            f"Lay out {nx * ny} cubes ({num(s)} m) on the floor in {ny} rows of {nx}: columns step {num(d)} m along X "
            f"and rows step {num(d)} m along Y, starting with Tile_1_1 centered over the world origin. Tile_i_j is "
            f"column i, row j. Each cube sits on z = 0."
        ],
    }
    return r.choice(body[split]), objs, {}, None


FAMILIES = {"single": single, "scene": scene, "stack": stack, "table": table, "ring": ring, "grid": grid}
WEIGHTS = {"single": 2, "scene": 4, "stack": 2, "table": 1, "ring": 1, "grid": 1}

if __name__ == "__main__":
    n, seed, split, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    r = random.Random(seed)
    fams = [f for f, w in WEIGHTS.items() for _ in range(w)]
    with open(out, "w") as f:
        for i in range(n):
            fam = fams[i % len(fams)]
            text, objs, mats, li = FAMILIES[fam](r, split)
            f.write(
                json.dumps(
                    {
                        "id": f"v2{split[0]}-{fam}-{seed}-{i}",
                        "family": fam,
                        "task": text,
                        "prompt": PROMPT.format(task=text),
                        "checks": checks_of(objs, mats, li),
                        "reference": ref_of(objs, mats, li),
                    }
                )
                + "\n"
            )

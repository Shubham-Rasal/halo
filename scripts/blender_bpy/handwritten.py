"""Hand-written scene tasks, phrased the way a person would ask, with checks worked out by hand. No generator made
these prompts, so they test past the training templates. Writes data/v2/handwritten_tasks.jsonl.

  python handwritten.py out.jsonl"""

import json
import math
import sys

from tasks import PROMPT


def mesh(n, at, d):
    return [
        {"op": "mesh", "name": n},
        {"op": "location", "name": n, "value": at},
        {"op": "dimensions", "name": n, "value": d},
    ]


def mat(n, m, c, me=0.0, ro=0.5):
    return [{"op": "material", "name": n, "material": m, "color": c, "metallic": me, "roughness": ro}]


def count(k):
    return [{"op": "count", "type": "MESH", "value": k}]


def light(n, kind, e, c, at):
    return [
        {"op": "light", "name": n, "kind": kind, "energy": e, "color": c},
        {"op": "location", "name": n, "value": at},
    ]


HEAD = """import bpy, math
def M(name, c, me=0.0, ro=0.5):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Metallic'].default_value = me
    b.inputs['Roughness'].default_value = ro
    return m
def P(kind, name, at, scale=None, mat=None, **kw):
    getattr(bpy.ops.mesh, f'primitive_{kind}_add')(location=at, **kw)
    o = bpy.context.active_object; o.name = name
    if scale: o.scale = scale
    if mat: o.data.materials.append(mat)
    return o
def L(name, kind, e, c, at):
    d = bpy.data.lights.new(name, kind); d.energy = e; d.color = c
    o = bpy.data.objects.new(name, d); o.location = at; bpy.context.collection.objects.link(o); return o
"""

T = []

T.append(
    (
        "snowman",
        "Make a snowman out of three spheres: Bottom (radius 1 m), Middle (radius 0.7 m) and Head (radius "
        "0.45 m). Stack them at the origin so the bottom one rests on the ground (z = 0) and each sphere touches the "
        "one below it. All three use one material called Snow with base color (0.95, 0.95, 0.95) and roughness 0.8.",
        mesh("Bottom", [0, 0, 1], [2, 2, 2])
        + mesh("Middle", [0, 0, 2.7], [1.4] * 3)
        + mesh("Head", [0, 0, 3.85], [0.9] * 3)
        + mat("Bottom", "Snow", [0.95] * 3, ro=0.8)
        + mat("Head", "Snow", [0.95] * 3, ro=0.8)
        + count(3),
        "s = M('Snow', (.95, .95, .95), ro=.8)\nP('uv_sphere', 'Bottom', (0, 0, 1), radius=1, mat=s)\n"
        "P('uv_sphere', 'Middle', (0, 0, 2.7), radius=.7, mat=s)\nP('uv_sphere', 'Head', (0, 0, 3.85), radius=.45, mat=s)\n",
    )
)

T.append(
    (
        "traffic_light",
        "Build a traffic light. A pole named Pole: a cylinder of radius 0.08 m and height 3 m standing on "
        "the ground at the origin. On top of it sits a box named Housing, 0.4 m wide in X, 0.3 m deep in Y and 1.2 m "
        "tall, resting directly on the pole. Three lamps are UV spheres of radius 0.12 m with centers on the plane "
        "y = -0.15: Green 0.35 m below the housing's center, Amber at its center and Red 0.35 m above it. Give each lamp "
        "a material named after it: Green (0, 1, 0), Amber (1, 0.5, 0), Red (1, 0, 0). The housing is dark grey: "
        "material Body, color (0.05, 0.05, 0.05).",
        mesh("Pole", [0, 0, 1.5], [0.16, 0.16, 3])
        + mesh("Housing", [0, 0, 3.6], [0.4, 0.3, 1.2])
        + mesh("Green", [0, -0.15, 3.25], [0.24] * 3)
        + mesh("Amber", [0, -0.15, 3.6], [0.24] * 3)
        + mesh("Red", [0, -0.15, 3.95], [0.24] * 3)
        + mat("Red", "Red", [1, 0, 0])
        + mat("Green", "Green", [0, 1, 0])
        + mat("Housing", "Body", [0.05] * 3)
        + count(5),
        "P('cylinder', 'Pole', (0, 0, 1.5), radius=.08, depth=3)\n"
        "P('cube', 'Housing', (0, 0, 3.6), scale=(.4, .3, 1.2), size=1, mat=M('Body', (.05, .05, .05)))\n"
        "for n, z, c in [('Green', 3.25, (0, 1, 0)), ('Amber', 3.6, (1, .5, 0)), ('Red', 3.95, (1, 0, 0))]:\n"
        "    P('uv_sphere', n, (0, -.15, z), radius=.12, mat=M(n, c))\n",
    )
)

T.append(
    (
        "bookshelf",
        "I need a simple bookshelf. Two side panels, Side_L and Side_R, are boxes 0.04 m thick (X), 0.3 m "
        "deep (Y) and 1.8 m tall, standing on the floor with their centers at x = -0.5 and x = 0.5 (y = 0). Between "
        "them are three shelves, Shelf_1 to Shelf_3, each a box 0.96 m wide, 0.3 m deep and 0.03 m thick, centered on "
        "x = 0, y = 0 at heights 0.3, 0.9 and 1.5 m. Every part uses the material Oak: color (0.55, 0.35, 0.2), "
        "roughness 0.7.",
        mesh("Side_L", [-0.5, 0, 0.9], [0.04, 0.3, 1.8])
        + mesh("Side_R", [0.5, 0, 0.9], [0.04, 0.3, 1.8])
        + mesh("Shelf_1", [0, 0, 0.3], [0.96, 0.3, 0.03])
        + mesh("Shelf_2", [0, 0, 0.9], [0.96, 0.3, 0.03])
        + mesh("Shelf_3", [0, 0, 1.5], [0.96, 0.3, 0.03])
        + mat("Side_L", "Oak", [0.55, 0.35, 0.2], ro=0.7)
        + mat("Shelf_3", "Oak", [0.55, 0.35, 0.2], ro=0.7)
        + count(5),
        "o = M('Oak', (.55, .35, .2), ro=.7)\n"
        "for n, x in [('Side_L', -.5), ('Side_R', .5)]:\n    P('cube', n, (x, 0, .9), scale=(.04, .3, 1.8), size=1, mat=o)\n"
        "for i, z in enumerate([.3, .9, 1.5]):\n    P('cube', f'Shelf_{i + 1}', (0, 0, z), scale=(.96, .3, .03), size=1, mat=o)\n",
    )
)

T.append(
    (
        "street_lamp",
        "A street lamp at (2, -1) on the ground: the post is a cylinder named Post, radius 0.05 m and 2.5 m "
        "tall, standing on z = 0. A cone named Shade (base radius 0.3 m, height 0.25 m) is centered 0.1 m above the "
        "top of the post. Inside it put a point light named Bulb at (2, -1, 2.45) with 60 W and a warm color "
        "(1, 0.85, 0.6).",
        mesh("Post", [2, -1, 1.25], [0.1, 0.1, 2.5])
        + mesh("Shade", [2, -1, 2.6], [0.6, 0.6, 0.25])
        + light("Bulb", "POINT", 60, [1, 0.85, 0.6], [2, -1, 2.45])
        + count(2),
        "P('cylinder', 'Post', (2, -1, 1.25), radius=.05, depth=2.5)\nP('cone', 'Shade', (2, -1, 2.6), radius1=.3, depth=.25)\n"
        "L('Bulb', 'POINT', 60, (1, .85, .6), (2, -1, 2.45))\n",
    )
)

T.append(
    (
        "temple",
        "Model a small temple. The floor is a box named Floor, 6 m by 4 m (X by Y) and 0.3 m thick, resting on "
        "the ground, centered on the origin. Six columns Col_1 to Col_6 are cylinders of radius 0.25 m and height 3 m "
        "standing on top of the floor: Col_1, Col_2, Col_3 at x = -2, 0, 2 along y = -1.5, and Col_4, Col_5, Col_6 at "
        "x = -2, 0, 2 along y = 1.5. A roof box named Roof, 6.4 m by 4.4 m and 0.4 m thick, rests on top of the columns.",
        mesh("Floor", [0, 0, 0.15], [6, 4, 0.3])
        + mesh("Col_1", [-2, -1.5, 1.8], [0.5, 0.5, 3])
        + mesh("Col_5", [0, 1.5, 1.8], [0.5, 0.5, 3])
        + mesh("Col_6", [2, 1.5, 1.8], [0.5, 0.5, 3])
        + mesh("Roof", [0, 0, 3.5], [6.4, 4.4, 0.4])
        + count(8),
        "P('cube', 'Floor', (0, 0, .15), scale=(6, 4, .3), size=1)\n"
        "for i, (x, y) in enumerate([(-2, -1.5), (0, -1.5), (2, -1.5), (-2, 1.5), (0, 1.5), (2, 1.5)]):\n"
        "    P('cylinder', f'Col_{i + 1}', (x, y, 1.8), radius=.25, depth=3)\n"
        "P('cube', 'Roof', (0, 0, 3.5), scale=(6.4, 4.4, .4), size=1)\n",
    )
)

a = math.radians(30)
T.append(
    (
        "orbit",
        "Put a sun sphere named Star (radius 1.5 m) at the origin. A planet sphere named Planet with radius 0.4 m "
        "is 5 m from the origin in the XY plane, 30 degrees counterclockwise from the +X axis. A moon named Moon, radius "
        "0.15 m, is 1 m further out along the same direction. Parent Moon to Planet, keeping Moon where it is.",
        mesh("Star", [0, 0, 0], [3, 3, 3])
        + mesh("Planet", [5 * math.cos(a), 5 * math.sin(a), 0], [0.8] * 3)
        + [
            {"op": "mesh", "name": "Moon"},
            {"op": "world_location", "name": "Moon", "value": [6 * math.cos(a), 6 * math.sin(a), 0]},
            {"op": "parent", "name": "Moon", "parent": "Planet"},
        ]
        + count(3),
        "P('uv_sphere', 'Star', (0, 0, 0), radius=1.5)\n"
        "p = P('uv_sphere', 'Planet', (5 * math.cos(math.radians(30)), 5 * math.sin(math.radians(30)), 0), radius=.4)\n"
        "m = P('uv_sphere', 'Moon', (6 * math.cos(math.radians(30)), 6 * math.sin(math.radians(30)), 0), radius=.15)\n"
        "bpy.context.view_layer.update(); m.parent = p; m.matrix_parent_inverse = p.matrix_world.inverted()\n",
    )
)

T.append(
    (
        "chair",
        "Make a chair at the origin. The seat is a box named Seat, 0.5 m by 0.5 m and 0.05 m thick, whose top "
        "surface is 0.45 m above the floor. Four legs Leg_1 to Leg_4 are cylinders of radius 0.025 m reaching from the "
        "floor to the underside of the seat, with centers at (-0.22, -0.22), (0.22, -0.22), (0.22, 0.22) and (-0.22, "
        "0.22). The backrest, Back, is a box 0.5 m wide (X), 0.05 m deep (Y) and 0.5 m tall standing on the seat along "
        "its +Y edge, so its back face is flush with the seat's back edge.",
        mesh("Seat", [0, 0, 0.425], [0.5, 0.5, 0.05])
        + mesh("Leg_1", [-0.22, -0.22, 0.2], [0.05, 0.05, 0.4])
        + mesh("Leg_3", [0.22, 0.22, 0.2], [0.05, 0.05, 0.4])
        + mesh("Back", [0, 0.225, 0.7], [0.5, 0.05, 0.5])
        + count(6),
        "P('cube', 'Seat', (0, 0, .425), scale=(.5, .5, .05), size=1)\n"
        "for i, (x, y) in enumerate([(-.22, -.22), (.22, -.22), (.22, .22), (-.22, .22)]):\n"
        "    P('cylinder', f'Leg_{i + 1}', (x, y, .2), radius=.025, depth=.4)\n"
        "P('cube', 'Back', (0, .225, .7), scale=(.5, .05, .5), size=1)\n",
    )
)

T.append(
    (
        "donut",
        "Place a donut on the ground at x = -3, y = 2: a torus named Donut with major radius 1 m and minor radius "
        "0.4 m, lying flat with its bottom touching z = 0. Give it a material Dough with color (0.8, 0.55, 0.3) and "
        "roughness 0.6.",
        mesh("Donut", [-3, 2, 0.4], [2.8, 2.8, 0.8]) + mat("Donut", "Dough", [0.8, 0.55, 0.3], ro=0.6) + count(1),
        "P('torus', 'Donut', (-3, 2, .4), major_radius=1, minor_radius=.4, mat=M('Dough', (.8, .55, .3), ro=.6))\n",
    )
)

T.append(
    (
        "fence",
        "Build a fence along x = -4. Five posts, Post_1 to Post_5, are cylinders (radius 0.06 m, height 1.2 m) "
        "standing on the ground at y = 0, 2, 4, 6 and 8. Two rails connect them: Rail_Low and Rail_High, boxes 8.2 m "
        "long in Y, 0.04 m wide in X and 0.1 m tall, centered on the middle of the fence at heights 0.4 m and 1.0 m.",
        mesh("Post_1", [-4, 0, 0.6], [0.12, 0.12, 1.2])
        + mesh("Post_5", [-4, 8, 0.6], [0.12, 0.12, 1.2])
        + mesh("Rail_Low", [-4, 4, 0.4], [0.04, 8.2, 0.1])
        + mesh("Rail_High", [-4, 4, 1], [0.04, 8.2, 0.1])
        + count(7),
        "for i in range(5):\n    P('cylinder', f'Post_{i + 1}', (-4, 2 * i, .6), radius=.06, depth=1.2)\n"
        "for n, z in [('Rail_Low', .4), ('Rail_High', 1)]:\n    P('cube', n, (-4, 4, z), scale=(.04, 8.2, .1), size=1)\n",
    )
)

T.append(
    (
        "three_point",
        "Light a subject with three-point lighting. The subject is a UV sphere named Subject, radius 1 m, "
        "resting on the ground at the origin. Key is an area light of 400 W at (4, -4, 5); Fill is an area light of "
        "100 W at (-4, -3, 3); Rim is a spot light of 300 W at (0, 5, 4). All three are pure white.",
        mesh("Subject", [0, 0, 1], [2, 2, 2])
        + light("Key", "AREA", 400, [1, 1, 1], [4, -4, 5])
        + light("Fill", "AREA", 100, [1, 1, 1], [-4, -3, 3])
        + light("Rim", "SPOT", 300, [1, 1, 1], [0, 5, 4])
        + count(1),
        "P('uv_sphere', 'Subject', (0, 0, 1), radius=1)\nL('Key', 'AREA', 400, (1, 1, 1), (4, -4, 5))\n"
        "L('Fill', 'AREA', 100, (1, 1, 1), (-4, -3, 3))\nL('Rim', 'SPOT', 300, (1, 1, 1), (0, 5, 4))\n",
    )
)

T.append(
    (
        "pillow",
        "Make a soft pillow: a cube named Pillow resting on the ground at (1, 0), scaled so the unmodified box "
        "is 1.2 m by 0.8 m by 0.3 m, with a Subdivision Surface modifier set to 2 viewport levels.",
        [
            {"op": "mesh", "name": "Pillow"},
            {"op": "location", "name": "Pillow", "value": [1, 0, 0.15]},
            {"op": "modifier", "name": "Pillow", "type": "SUBSURF", "attrs": {"levels": 2}},
        ]
        + count(1),
        "o = P('cube', 'Pillow', (1, 0, .15), scale=(1.2, .8, .3), size=1)\no.modifiers.new('S', 'SUBSURF').levels = 2\n",
    )
)

T.append(
    (
        "stairs_array",
        "Make a staircase from one step with an Array modifier. The step is a box named Step, 1 m wide "
        "(X), 0.3 m deep (Y) and 0.2 m tall, resting on the ground centered at the origin. The Array modifier has a "
        "count of 8 and a relative offset of (0, 1, 1), so each copy moves back and up by one step.",
        [
            {"op": "mesh", "name": "Step"},
            {"op": "location", "name": "Step", "value": [0, 0, 0.1]},
            {
                "op": "modifier",
                "name": "Step",
                "type": "ARRAY",
                "attrs": {"count": 8, "relative_offset_displace": [0, 1, 1]},
            },
        ]
        + count(1),
        "o = P('cube', 'Step', (0, 0, .1), scale=(1, .3, .2), size=1)\nm = o.modifiers.new('A', 'ARRAY'); m.count = 8\n"
        "m.relative_offset_displace = (0, 1, 1)\n",
    )
)

T.append(
    (
        "crate",
        "A wooden crate: cube named Crate, 1 m on each side, sitting on the ground at (1, 1). Round its edges "
        "with a Bevel modifier of width 0.05 m and 3 segments, and give it a material Wood with color (0.5, 0.33, "
        "0.15) and roughness 0.8.",
        [
            {"op": "mesh", "name": "Crate"},
            {"op": "location", "name": "Crate", "value": [1, 1, 0.5]},
            {"op": "modifier", "name": "Crate", "type": "BEVEL", "attrs": {"width": 0.05, "segments": 3}},
        ]
        + mat("Crate", "Wood", [0.5, 0.33, 0.15], ro=0.8)
        + count(1),
        "o = P('cube', 'Crate', (1, 1, .5), size=1, mat=M('Wood', (.5, .33, .15), ro=.8))\n"
        "m = o.modifiers.new('B', 'BEVEL'); m.width = .05; m.segments = 3\n",
    )
)

T.append(
    (
        "pyramid",
        "Stack 1 m cubes into a pyramid in the XZ plane, resting on the ground. The bottom row is Box_1, Box_2 "
        "and Box_3 centered at x = -1, 0 and 1; the middle row is Box_4 and Box_5 at x = -0.5 and 0.5; Box_6 sits alone "
        "on top at x = 0. Every cube is at y = 0 and rests on whatever is below it.",
        mesh("Box_1", [-1, 0, 0.5], [1] * 3)
        + mesh("Box_3", [1, 0, 0.5], [1] * 3)
        + mesh("Box_4", [-0.5, 0, 1.5], [1] * 3)
        + mesh("Box_6", [0, 0, 2.5], [1] * 3)
        + count(6),
        "for i, (x, z) in enumerate([(-1, .5), (0, .5), (1, .5), (-.5, 1.5), (.5, 1.5), (0, 2.5)]):\n"
        "    P('cube', f'Box_{i + 1}', (x, 0, z), size=1)\n",
    )
)

ticks = [
    [2 * math.cos(math.radians(90 - 30 * k)), 0, 3 + 2 * math.sin(math.radians(90 - 30 * k))] for k in range(1, 13)
]
T.append(
    (
        "clock",
        "Make a clock face standing upright in the XZ plane, facing -Y, centered at (0, 0, 3). Twelve cubes of "
        "size 0.2 m named Tick_1 to Tick_12 sit on a circle of radius 2 m around that center, like the hours: Tick_12 "
        "at the top, Tick_3 on the +X side, numbered clockwise as seen from -Y.",
        sum((mesh(f"Tick_{k}", ticks[k - 1], [0.2] * 3) for k in (12, 3, 6, 1, 8)), []) + count(12),
        "for k in range(1, 13):\n    a = math.radians(90 - 30 * k)\n"
        "    P('cube', f'Tick_{k}', (2 * math.cos(a), 0, 3 + 2 * math.sin(a)), size=.2)\n",
    )
)

T.append(
    (
        "mushroom",
        "A mushroom at (0, 2): the stem is a cylinder named Stem, radius 0.15 m and 0.6 m tall, standing on "
        "the ground. The cap is a UV sphere named Cap squashed to 0.8 m wide and 0.4 m tall, centered on the top of the "
        "stem. Materials: Stem gets 'Stalk' (0.9, 0.85, 0.75), Cap gets 'Spots' (0.8, 0.1, 0.1).",
        mesh("Stem", [0, 2, 0.3], [0.3, 0.3, 0.6])
        + mesh("Cap", [0, 2, 0.6], [0.8, 0.8, 0.4])
        + mat("Stem", "Stalk", [0.9, 0.85, 0.75])
        + mat("Cap", "Spots", [0.8, 0.1, 0.1])
        + count(2),
        "P('cylinder', 'Stem', (0, 2, .3), radius=.15, depth=.6, mat=M('Stalk', (.9, .85, .75)))\n"
        "P('uv_sphere', 'Cap', (0, 2, .6), radius=1, scale=(.4, .4, .2), mat=M('Spots', (.8, .1, .1)))\n",
    )
)

apples = [[0.5 * math.cos(math.radians(t)), 0.5 * math.sin(math.radians(t)), 0.25] for t in (0, 120, 240)]
T.append(
    (
        "fruit_plate",
        "Put a plate at the origin: a cylinder named Plate with radius 1 m and thickness 0.05 m, lying on "
        "the ground. Three apples, Apple_1 to Apple_3, are spheres of radius 0.2 m resting on the plate, 0.5 m from its "
        "center at angles 0, 120 and 240 degrees from +X. They share one material Apple with color (0.7, 0.05, 0.05).",
        mesh("Plate", [0, 0, 0.025], [2, 2, 0.05])
        + sum((mesh(f"Apple_{i + 1}", p, [0.4] * 3) for i, p in enumerate(apples)), [])
        + mat("Apple_2", "Apple", [0.7, 0.05, 0.05])
        + count(4),
        "P('cylinder', 'Plate', (0, 0, .025), radius=1, depth=.05)\nm = M('Apple', (.7, .05, .05))\n"
        "for i, t in enumerate([0, 120, 240]):\n    a = math.radians(t)\n"
        "    P('uv_sphere', f'Apple_{i + 1}', (.5 * math.cos(a), .5 * math.sin(a), .25), radius=.2, mat=m)\n",
    )
)

T.append(
    (
        "crane_arm",
        "Set up a simple rig: an empty named Rig at the origin, and a cube named Arm of size 0.5 m at "
        "(3, 0, 1). Parent Arm to Rig without moving it, then rotate Rig by 90 degrees around Z so the arm swings "
        "to +Y.",
        [
            {"op": "parent", "name": "Arm", "parent": "Rig"},
            {"op": "rotation_z", "name": "Rig", "value": math.pi / 2},
            {"op": "world_location", "name": "Arm", "value": [0, 3, 1]},
            {"op": "mesh", "name": "Arm"},
        ]
        + count(1),
        "r = bpy.data.objects.new('Rig', None); bpy.context.collection.objects.link(r)\n"
        "a = P('cube', 'Arm', (3, 0, 1), size=.5); bpy.context.view_layer.update()\n"
        "a.parent = r; a.matrix_parent_inverse = r.matrix_world.inverted(); r.rotation_euler[2] = math.pi / 2\n",
    )
)

T.append(
    (
        "desk_lamp_scene",
        "On a desk: a box named Desk, 1.6 m by 0.8 m and 0.05 m thick, with its top surface at "
        "z = 0.75, centered over the origin. On the desk sit a metal cylinder named Mug (radius 0.05 m, height 0.12 m) "
        "at x = 0.4, y = 0.1, and a 0.2 m cube named Box at x = -0.5, y = -0.2, both resting on the desk top. Give the "
        "mug a material Metal with color (0.8, 0.8, 0.8), metallic 1 and roughness 0.2. Light the scene with a sun "
        "named Sun of strength 3 placed at (0, 0, 5).",
        mesh("Desk", [0, 0, 0.725], [1.6, 0.8, 0.05])
        + mesh("Mug", [0.4, 0.1, 0.81], [0.1, 0.1, 0.12])
        + mesh("Box", [-0.5, -0.2, 0.85], [0.2] * 3)
        + mat("Mug", "Metal", [0.8] * 3, me=1, ro=0.2)
        + light("Sun", "SUN", 3, [1, 1, 1], [0, 0, 5])
        + count(3),
        "P('cube', 'Desk', (0, 0, .725), scale=(1.6, .8, .05), size=1)\n"
        "P('cylinder', 'Mug', (.4, .1, .81), radius=.05, depth=.12, mat=M('Metal', (.8, .8, .8), me=1, ro=.2))\n"
        "P('cube', 'Box', (-.5, -.2, .85), size=.2)\nL('Sun', 'SUN', 3, (1, 1, 1), (0, 0, 5))\n",
    )
)

T.append(
    (
        "rotated_row",
        "Line up four cylinders named Can_1 to Can_4 (radius 0.3 m, height 1 m) standing on the ground "
        "along a straight line through the origin that points 45 degrees between +X and +Y. Can_1 is at the origin "
        "and each next can is 1 m further along that line. Give them a shared material Tin: color (0.6, 0.6, 0.65), "
        "metallic 1, roughness 0.3.",
        sum(
            (
                mesh(f"Can_{i + 1}", [i * math.cos(math.pi / 4), i * math.sin(math.pi / 4), 0.5], [0.6, 0.6, 1])
                for i in range(4)
            ),
            [],
        )
        + mat("Can_4", "Tin", [0.6, 0.6, 0.65], me=1, ro=0.3)
        + count(4),
        "m = M('Tin', (.6, .6, .65), me=1, ro=.3)\nfor i in range(4):\n"
        "    P('cylinder', f'Can_{i + 1}', (i * math.cos(math.pi / 4), i * math.sin(math.pi / 4), .5), radius=.3, depth=1, mat=m)\n",
    )
)

if __name__ == "__main__":
    with open(sys.argv[1], "w") as f:
        for name, task, checks, ref in T:
            f.write(
                json.dumps(
                    {
                        "id": f"hand-{name}",
                        "family": "handwritten",
                        "task": task,
                        "prompt": PROMPT.format(task=task),
                        "checks": checks,
                        "reference": HEAD + ref,
                    }
                )
                + "\n"
            )
    print(len(T))

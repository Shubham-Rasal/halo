"""Run one script in a fresh empty Blender scene and score it against its checks. argv: task.json script.py out.json"""

import json
import sys
import traceback
from pathlib import Path

import bpy

task = json.loads(Path(sys.argv[1]).read_text())
script = Path(sys.argv[2]).read_text()
out = sys.argv[3]
bpy.ops.wm.read_factory_settings(use_empty=True)
result = {"ran": False, "error": None, "passed": [], "score": 0.0}
try:
    exec(compile(script, "model_script.py", "exec"), {"__name__": "__main__"})
    result["ran"] = True
except BaseException as e:
    result["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()[-400:]
bpy.context.view_layer.update()


def close(a, b, tol=0.02):
    a, b = list(a), list(b)
    return len(a) == len(b) and all(abs(x - y) <= tol * max(1.0, abs(y)) for x, y in zip(a, b, strict=True))


def check(c):
    o = bpy.data.objects.get(c.get("name", ""))
    op = c["op"]
    if op == "count":
        return sum(ob.type == c["type"] for ob in bpy.data.objects) == c["value"]
    if o is None:
        return False
    if op == "mesh":
        return o.type == "MESH"
    if op == "location":
        return close(o.location, c["value"])
    if op == "world_location":
        return close(o.matrix_world.translation, c["value"])
    if op == "dimensions":
        return close(o.dimensions, c["value"])
    if op == "rotation_z":
        return abs(o.rotation_euler[2] - c["value"]) < 0.01
    if op == "parent":
        return o.parent is not None and o.parent.name == c["parent"]
    if op == "light":
        return (
            o.type == "LIGHT"
            and o.data.type == c["kind"]
            and abs(o.data.energy - c["energy"]) < 1e-3 * max(1, c["energy"])
            and close(o.data.color, c["color"])
        )
    if op == "material":
        mats = [m for m in getattr(o.data, "materials", []) if m]
        m = next((m for m in mats if m.name == c["material"]), None)
        if m is None or not m.use_nodes:
            return False
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is None:
            return False
        return (
            close(list(b.inputs["Base Color"].default_value)[:3], c["color"])
            and abs(b.inputs["Metallic"].default_value - c["metallic"]) < 0.01
            and abs(b.inputs["Roughness"].default_value - c["roughness"]) < 0.01
        )
    if op == "modifier":
        m = next((m for m in o.modifiers if m.type == c["type"]), None)
        if m is None:
            return False
        for k, v in c["attrs"].items():
            got = getattr(m, k)
            if isinstance(v, list):
                if not close(got, v):
                    return False
            elif abs(got - v) > 1e-3 * max(1, abs(v)):
                return False
        return True
    raise ValueError(op)


if result["ran"]:
    result["passed"] = [bool(check(c)) for c in task["checks"]]
    result["score"] = sum(result["passed"]) / len(task["checks"])
Path(out).write_text(json.dumps(result))

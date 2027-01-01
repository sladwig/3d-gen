"""Runs inside Blender, started by local_finish.py. Blender's Python has numpy and nothing else of ours."""
import json
import math
from pathlib import Path
import subprocess
import sys

import bmesh
import bpy
import numpy as np


class Trouble(Exception):
    pass


def only(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[-1]


def triangles(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def load(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".glb":
        bpy.ops.import_scene.gltf(filepath=path)
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        bpy.ops.wm.ply_import(filepath=path)
    if any(o.type == "ARMATURE" for o in bpy.data.objects):
        raise Trouble("This mesh has a skeleton. Finish the static mesh first, then rig it.")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise Trouble("No mesh in this file.")
    only(*meshes)
    if len(meshes) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return o


def weld(o):
    """Generated meshes are cut open along texture seams. Closed, they can be slimmed without tearing."""
    only(o)
    if o.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    b = bmesh.new()
    b.from_mesh(o.data)
    bmesh.ops.remove_doubles(b, verts=b.verts, dist=max(o.dimensions) * 2e-6)
    bmesh.ops.triangulate(b, faces=[f for f in b.faces if len(f.verts) > 3])
    b.to_mesh(o.data)
    b.free()


def geometry(o):
    v = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", v)
    t = np.empty(len(o.data.polygons) * 3, "i")
    o.data.loops.foreach_get("vertex_index", t)
    return v.reshape(-1, 3), t.reshape(-1, 3)


def flood(free):
    """Everything in the free cells that can be reached from the edge of the grid."""
    wet = np.zeros_like(free)
    wet[0] = True
    count = 0
    while True:
        for axis in range(3):
            f, r = np.moveaxis(free, axis, 0), np.moveaxis(wet, axis, 0)
            for i in range(1, len(f)):
                r[i] |= r[i - 1] & f[i]
            for i in range(len(f) - 2, -1, -1):
                r[i] |= r[i + 1] & f[i]
        now = int(wet.sum())
        if now == count:
            return wet
        count = now


def grown(cells, times):
    cells = cells.copy()
    for _ in range(times):
        for axis in range(3):
            old = np.moveaxis(cells.copy(), axis, 0)
            new = np.moveaxis(cells, axis, 0)
            new[1:] |= old[:-1]
            new[:-1] |= old[1:]
    return cells


def shifted(a, by, axis):
    out = np.zeros_like(a)
    n = a.shape[axis]
    to, of = [slice(None)] * 2, [slice(None)] * 2
    to[axis], of[axis] = slice(max(by, 0), n + min(by, 0)), slice(max(-by, 0), n - max(by, 0))
    out[tuple(to)] = a[tuple(of)]
    return out


def enclosed(full):
    """In how many of 26 directions a wall stands in the way, for every cell."""
    count = np.zeros(full.shape, "u1")
    for way in np.ndindex(3, 3, 3):
        way = np.array(way) - 1
        if not way.any():
            continue
        axis = int(np.flatnonzero(way)[0])
        walls, sums = np.moveaxis(full, axis, 0), np.moveaxis(count, axis, 0)
        side = np.delete(way, axis)
        order = range(len(walls)) if way[axis] > 0 else range(len(walls) - 1, -1, -1)
        seen = np.zeros(walls.shape[1:], bool)
        for i in order:
            sums[i] += seen
            seen = seen | walls[i]
            for k in (0, 1):
                if side[k]:
                    seen = shifted(seen, side[k], k)
    return count


def solid(v, t, cells):
    """Everything a flood from outside cannot reach, as a grid. Gaps narrower than a cell hold the flood back."""
    low = v.min(0)
    size = v.max(0) - low
    # A cube at full resolution would take gigabytes. A standing figure is mostly empty space and may be finer.
    step = max(float(size.max()) / cells, float(np.prod(np.maximum(size, size.max() * .05)) / 5e7) ** (1 / 3))
    shape = np.ceil(size / step).astype(int) + 9
    wall = np.zeros(shape, bool)
    corners = v[t]
    longest = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2).max(1)
    parts = np.maximum(1, np.ceil(longest / step * 1.5)).astype(int)
    for n in np.unique(parts):
        some = corners[parts == n]
        for i in range(n + 1):
            for j in range(n + 1 - i):
                p = (some[:, 0] * i + some[:, 1] * j + some[:, 2] * (n - i - j)) / n
                wall[tuple((np.floor((p - low) / step).astype(int) + 4).T)] = True
    full = ~flood(~wall)
    # Generated bodies are often hollow, with holes that let the flood in, and then the inside would get a skin too. Where walls
    # block the view in all directions but one, it is inside.
    full |= enclosed(full) >= 25
    # What is left are pockets behind small holes: hollows that are cut off once all walls are a little thicker. Gaps that
    # vanish altogether, as between fingers, stay open.
    for thick in (1, 2):
        room = ~grown(full, thick)
        hollow = room & ~flood(room)
        if hollow.any():
            print("HOLLOW", thick, int(hollow.sum()))
            full |= grown(hollow, thick)
    print("SOLID", shape, "walls", int(wall.sum()), "filled", int(full.sum()))
    return full, low - 3.5 * step, step


def wrap(full, low, step):
    """Surface nets: one corner in every cell the surface passes through, one quad across every grid edge it cuts."""
    s = full.astype("f")
    for axis in range(3):
        s = (np.roll(s, 1, axis) + 2 * s + np.roll(s, -1, axis)) / 4
    s -= .5
    inside = s > 0
    faces = []
    shape = np.array(s.shape)
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    keys, places = [], []
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        cut = np.argwhere(inside[tuple(a)] != inside[tuple(b)])
        one = s[tuple(cut.T)]
        far = cut.copy()
        far[:, axis] += 1
        two = s[tuple(far.T)]
        at = cut.astype("f")
        at[:, axis] += one / (one - two)
        u, w = (axis + 1) % 3, (axis + 2) % 3
        around = []
        for du, dw in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            cell = cut.copy()
            cell[:, u] += du
            cell[:, w] += dw
            around.append(cell @ stride)
            places.append(at)
        keys += around
        quad = np.stack(around, 1)
        faces.append(np.where((one > 0)[:, None], quad, quad[:, ::-1]))
    names, which = np.unique(np.concatenate(keys), return_inverse=True)
    places = np.concatenate(places)
    n = np.bincount(which)
    v = np.stack([np.bincount(which, places[:, k]) / n for k in range(3)], 1)
    return v * step + low, np.searchsorted(names, np.concatenate(faces))


def skin(rich, cells=512):
    """A closed new surface around the rich mesh, pulled onto it. Inner walls, gaps and tangles stay behind."""
    v, t = geometry(rich)
    full, low, step = solid(v, t, cells)
    points, faces = wrap(full, low, step)
    data = bpy.data.meshes.new("model")
    data.from_pydata(points, [], faces.tolist())
    o = bpy.data.objects.new("model", data)
    bpy.context.scene.collection.objects.link(o)
    b = bmesh.new()
    b.from_mesh(data)
    seen, crumbs, least = set(), [], len(b.verts) // 1000
    for start in b.verts:
        if start in seen:
            continue
        seen.add(start)
        piece, todo = [start], [start]
        while todo:
            for e in todo.pop().link_edges:
                for w in e.verts:
                    if w not in seen:
                        seen.add(w)
                        piece.append(w)
                        todo.append(w)
        if len(piece) < least:
            crumbs += piece
    bmesh.ops.delete(b, geom=crumbs, context="VERTS")
    bmesh.ops.triangulate(b, faces=b.faces[:])
    print("SKIN", len(b.verts), "crumbs", len(crumbs), "open", sum(len(e.link_faces) != 2 for e in b.edges))
    b.to_mesh(data)
    b.free()
    only(o)
    loose, _ = geometry(o)
    m = o.modifiers.new("onto", "SHRINKWRAP")
    m.target = rich
    m.wrap_method = "NEAREST_SURFACEPOINT"
    bpy.ops.object.modifier_apply(modifier=m.name)
    # Where an opening was closed there is nothing to be pulled onto. Without this the lid would collapse onto its rim.
    tight, _ = geometry(o)
    far = np.linalg.norm(tight - loose, axis=1) > 2.5 * step
    tight[far] = loose[far]
    o.data.vertices.foreach_set("co", tight.ravel())
    o.data.update()
    print("LID", int(far.sum()))
    m = o.modifiers.new("calm", "SMOOTH")
    m.factor, m.iterations = .4, 2
    bpy.ops.object.modifier_apply(modifier=m.name)
    return o


def slim(o, faces):
    if triangles(o) <= faces:
        return
    m = o.modifiers.new("slim", "DECIMATE")
    m.ratio = faces / triangles(o)
    m.use_collapse_triangulate = True
    only(o)
    bpy.ops.object.modifier_apply(modifier=m.name)


def quads(o, faces, tool, work):
    """Hand a lighter copy to AutoRemesher. It cannot be told a triangle count exactly, so correct once."""
    slim(o, max(faces * 6, 120000))
    before, after = work / "dense.obj", work / "quads.obj"
    only(o)
    bpy.ops.wm.obj_export(filepath=str(before), export_selected_objects=True, export_materials=False, export_uv=False, export_normals=False)
    height, want = max(o.dimensions), faces // 2
    bpy.data.objects.remove(o)
    ask = want
    for attempt in range(2):
        after.unlink(missing_ok=True)
        done = subprocess.run([tool, "--input", str(before), "--output", str(after), "--report", str(work / "report.txt"),
                               "--target-quads", str(ask)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if done.returncode or not after.is_file():
            raise Trouble("AutoRemesher failed. Try --topology slim. " + done.stdout[-300:])
        bpy.ops.wm.obj_import(filepath=str(after))
        new = bpy.context.view_layer.objects.active
        got = triangles(new) / 2
        print("QUADS asked", ask, "got", got)
        if attempt or .85 < got / want < 1.15:
            break
        ask = max(50, round(ask * want / max(got, 1)))
        bpy.data.objects.remove(new)
    only(new)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if abs(max(new.dimensions) / height - 1) > .1:
        raise Trouble("AutoRemesher lost part of the shape. Try --topology slim.")
    return new


def lay_out(o):
    only(o)
    b = bmesh.new()
    b.from_mesh(o.data)
    bmesh.ops.dissolve_degenerate(b, edges=b.edges[:], dist=max(o.dimensions) * 1e-5)
    bmesh.ops.triangulate(b, faces=[f for f in b.faces if len(f.verts) > 4])
    b.to_mesh(o.data)
    b.free()
    for layer in list(o.data.uv_layers):
        o.data.uv_layers.remove(layer)
    bpy.ops.object.shade_smooth()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    # Folded pieces can come to lie on themselves, and then two places share one spot of the texture. Flatten those again,
    # in ever smaller pieces.
    for limit in (66, 40, 20):
        bpy.ops.uv.smart_project(angle_limit=math.radians(limit), island_margin=.002)
        bpy.ops.mesh.select_all(action="SELECT")
        # A second round comes back blown up to the full square.
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(rotate=True, margin=.003)
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.uv.select_overlap()
        shared = bmesh.from_edit_mesh(o.data)
        count = sum(f.select for f in shared.faces)
        print("OVERLAP", limit, count)
        if not count:
            break
    bpy.ops.object.mode_set(mode="OBJECT")


def emit(o, kind):
    """Let every material of the rich mesh glow with one of its inputs, so that it can be baked unlit."""
    if not o.data.materials:
        o.data.materials.append(bpy.data.materials.new("plain"))
    for m in o.data.materials:
        m.use_nodes = True
        t = m.node_tree
        bsdf = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
        glow = t.nodes.get("glow") or t.nodes.new("ShaderNodeEmission")
        glow.name = "glow"
        for link in list(glow.inputs[0].links):
            t.links.remove(link)

        def value(name):
            s = bsdf.inputs[name]
            return (s.links[0].from_socket if s.links else None), s.default_value

        if kind == "color":
            source, plain = value("Base Color") if bsdf else (None, (.8, .8, .8, 1))
            if source is None and o.data.color_attributes:
                node = t.nodes.new("ShaderNodeVertexColor")
                node.layer_name = o.data.color_attributes[0].name
                source = node.outputs[0]
            if source:
                t.links.new(source, glow.inputs[0])
            else:
                glow.inputs[0].default_value = plain
        else:
            mix = t.nodes.new("ShaderNodeCombineColor")
            mix.inputs[0].default_value = 1
            for i, name in ((1, "Roughness"), (2, "Metallic")):
                source, plain = value(name) if bsdf else (None, .8 if i == 1 else 0)
                if source:
                    t.links.new(source, mix.inputs[i])
                else:
                    mix.inputs[i].default_value = plain
            t.links.new(mix.outputs[0], glow.inputs[0])
        out = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL"), None) or t.nodes.new("ShaderNodeOutputMaterial")
        t.links.new(glow.outputs[0], out.inputs[0])


def bake(rich, light, size):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.view_settings.view_transform = "Standard"
    m = bpy.data.materials.new("finished")
    m.use_nodes = True
    t = m.node_tree
    light.data.materials.clear()
    light.data.materials.append(m)
    pictures = {}
    for kind in ("color", "surface", "normal"):
        image = bpy.data.images.new(kind, size, size, alpha=False)
        image.colorspace_settings.name = "sRGB" if kind == "color" else "Non-Color"
        pictures[kind] = t.nodes.new("ShaderNodeTexImage")
        pictures[kind].image = image
    height = max(light.dimensions)
    settings = scene.render.bake
    settings.use_selected_to_active = True
    settings.margin = max(4, size // 256)
    settings.cage_extrusion = height * .003
    settings.max_ray_distance = height * .01
    for kind in pictures:
        if kind != "normal":
            emit(rich, kind)
        t.nodes.active = pictures[kind]
        only(rich, light)
        bpy.ops.object.bake(type="NORMAL" if kind == "normal" else "EMIT")
        pictures[kind].image.pack()
    bsdf = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    split, bump = t.nodes.new("ShaderNodeSeparateColor"), t.nodes.new("ShaderNodeNormalMap")
    for a, b in ((pictures["color"].outputs[0], bsdf.inputs["Base Color"]), (pictures["surface"].outputs[0], split.inputs[0]),
                 (split.outputs[1], bsdf.inputs["Roughness"]), (split.outputs[2], bsdf.inputs["Metallic"]),
                 (pictures["normal"].outputs[0], bump.inputs["Color"]), (bump.outputs[0], bsdf.inputs["Normal"])):
        t.links.new(a, b)


def main(job):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rich = load(job["source"])
    before = triangles(rich)
    weld(rich)
    only(rich)
    bpy.ops.object.shade_smooth()
    light = skin(rich)
    if job["remesher"]:
        light = quads(light, job["faces"], job["remesher"], Path(job["work"]))
        light.name = "model"
    else:
        slim(light, job["faces"])
    lay_out(light)
    bake(rich, light, job["texture"])
    only(light)
    bpy.ops.export_scene.gltf(filepath=job["output"], export_format="GLB", use_selection=True, export_animations=False)
    return dict(before=before, after=triangles(light))


job = json.loads(sys.argv[sys.argv.index("--") + 1])
try:
    facts = main(job)
except Trouble as exc:
    Path(job["report"]).write_text(json.dumps(dict(error=str(exc))))
    raise
Path(job["report"]).write_text(json.dumps(facts))

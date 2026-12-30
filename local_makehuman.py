"""Generate a skinned MakeHuman GLB with a compact 17-joint skeleton."""
from collections import defaultdict
from pathlib import Path
import hashlib
import io
import json
import os
import struct
import urllib.request

import numpy as np
import trimesh
from PIL import Image

REV = "a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
BASE = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{REV}/makehuman/data/"
ASSETS = {
    "base.obj": ("3dobjs/base.obj", "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"),
    "weights.json": ("rigs/default_weights.mhw", "0f3641d651ae3d00ad6b4ccee43142edb109d3bd909d27d9e4139ef1beed8625"),
    "female.target": ("targets/macrodetails/caucasian-female-young.target", "118379f6e8ba9266247fdb8788a20e1df40a239f97ced0b9905bcbcc74f6e820"),
    "male.target": ("targets/macrodetails/caucasian-male-young.target", "70e228ba7164737dae664454394536fc5935fa48d333c1a97d77e2dc6eacc5f5"),
}


def asset(name, install):
    cache = Path(os.environ.get("MAKEHUMAN_CACHE", Path.home() / ".cache/3d-gen/makehuman"))
    source, digest = ASSETS[name]
    path = cache / name
    if path.exists():
        data = path.read_bytes()
    elif install:
        with urllib.request.urlopen(BASE + source, timeout=60) as response:
            data = response.read()
    else:
        raise ValueError(f"Missing MakeHuman asset {path}. Run once without --no-auto-install.")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"MakeHuman checksum mismatch for {name}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def generate(body_type, height, atlas, install):
    """Load landmarks before stripping the helper groups from the exported mesh."""
    base = asset("base.obj", install)
    target_file = asset(body_type + ".target", install)
    weight_file = asset("weights.json", install)
    # Keep the body topology and anatomical landmarks. Drop export helpers.
    V = []
    groups = defaultdict(list)
    tex = []
    uvfaces = []
    for line in base.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            V.append(list(map(float, p[1:])))
        if p[0] == "vt":
            tex.append(list(map(float, p[1:])))
        if p[0] == "g":
            g = p[1]
        if p[0] == "f":
            groups[g].append([int(k.split("/")[0]) - 1 for k in p[1:]])
            if g == "body":
                uvfaces.append([int(k.split("/")[1]) - 1 for k in p[1:]])
    v = np.array(V)
    for i, *q in np.loadtxt(target_file):
        v[int(i)] += q
    body = np.array(groups["body"])
    n = body.max() + 1
    weights = json.loads(weight_file.read_text())["weights"]

    def joint(name):
        return v[np.unique(groups["joint-" + name])].mean(0)

    bones = []
    parents = []
    anchors = []

    def bone(name, parent, p):
        bones.append(name)
        parents.append(parent)
        anchors.append(p)

    bone("Pelvis", None, joint("pelvis"))
    bone("Spine", "Pelvis", joint("spine-4"))
    bone("Chest", "Spine", joint("spine-2"))
    bone("Neck", "Chest", joint("neck"))
    bone("Head", "Neck", joint("head"))
    for side in ("L", "R"):
        for a, b, c in [
            ("Thigh", "Pelvis", "upper-leg"),
            ("Shin", "Thigh", "knee"),
            ("Foot", "Shin", "ankle"),
            ("Arm", "Chest", "shoulder"),
            ("Forearm", "Arm", "elbow"),
            ("Hand", "Forearm", "hand"),
        ]:
            bone(
                side + a,
                b if b in ("Pelvis", "Chest") else side + b,
                joint(side.lower() + "-" + c),
            )
    W = np.zeros((n, len(bones)))
    for name, pairs in weights.items():
        key = name.split(".")[0]
        prefix = name[-1]
        match = next(
            (
                target
                for stem, target in [
                    ("upperleg", "Thigh"),
                    ("lowerleg", "Shin"),
                    ("toe", "Foot"),
                    ("foot", "Foot"),
                    ("upperarm", "Arm"),
                    ("lowerarm", "Forearm"),
                    ("finger", "Hand"),
                    ("metacarpal", "Hand"),
                    ("wrist", "Hand"),
                ]
                if key.startswith(stem)
            ),
            None,
        )
        if match:
            target = prefix + match
        elif key in ("root", "pelvis", "spine05"):
            target = "Pelvis"
        elif key in ("spine03", "spine04"):
            target = "Spine"
        elif key.startswith(("spine", "clavicle", "shoulder", "breast")):
            target = "Chest"
        elif key.startswith("neck"):
            target = "Neck"
        else:
            target = "Head"
        for i, a in pairs:
            if i < n:
                W[i, bones.index(target)] += a
    if np.min(W.sum(axis=1)) <= 0.7:
        raise ValueError("Incomplete MakeHuman body weights")
    W /= W.sum(axis=1, keepdims=True)
    tri = np.array([0, 1, 2, 0, 2, 3])
    faces = body[:, tri].reshape(-1, 3)
    uvs = np.array(uvfaces)[:, tri].reshape(-1, 3)
    uv = np.array(tex) * [1, -1] + [0, 1]

    # Preserve the original rest pose when no explicit height is requested.
    scale = height / np.ptp(v[:n, 1]) if height else 0.105
    origin = [0, v[:n, 1].min() if height else -8.19, 0.25]
    mapping = np.zeros(uvs.max() + 1, int)
    mapping[uvs] = faces
    # Compute smooth normals before splitting vertices at UV seams.
    normals = np.zeros_like(v[:n])
    a, b, c = v[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    cross /= np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    # Match the original angle-weighted normals without a SciPy dependency.
    for corner, angle in zip(faces.T, trimesh.triangles.angles(v[faces]).T):
        np.add.at(normals, corner, cross * angle[:, None])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return encode(bones, parents, (np.array(anchors) - origin) * scale,
                  (v[mapping] - origin) * scale, normals[mapping], uvs,
                  uv[:len(mapping)], W[mapping], atlas)


def encode(bones, parents, anchors, points, normals, faces, uvs, weight, atlas):
    nodes = [dict(name="MakeHuman", children=[1, len(bones) + 1])]
    for i, name in enumerate(bones):
        parent = parents[i]
        children = [j + 1 for j, p in enumerate(parents) if p == name]
        nodes.append(
            dict(
                name=name,
                translation=(
                    anchors[i] - (anchors[bones.index(parent)] if parent else 0)
                ).tolist(),
                **({"children": children} if children else {}),
            )
        )
    nodes.append(dict(name="Body", mesh=0, skin=0))
    doc = dict(
        asset=dict(version="2.0", generator="3d-gen / MakeHuman CC0"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=nodes,
        meshes=[dict(primitives=[])],
        bufferViews=[],
        accessors=[],
        materials=[],
    )
    blob = bytearray()

    def view_binary(b):
        blob.extend(b"\0" * (-len(blob) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(b)))
        blob.extend(b)
        return len(doc["bufferViews"]) - 1

    def acc(a, kind="VEC3", dtype="f", bounds=False):
        a = np.array(a, dtype=dtype)
        obj = dict(
            bufferView=view_binary(a.tobytes()),
            componentType={"f": 5126, "H": 5123, "I": 5125}[dtype],
            count=len(a),
            type=kind,
        )
        if bounds:
            obj.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        doc["accessors"].append(obj)
        return len(doc["accessors"]) - 1

    mat = np.tile(np.eye(4), (len(bones), 1, 1))
    mat[:, 3, :3] = -anchors
    doc["skins"] = [
        dict(
            joints=list(range(1, 1 + len(bones))),
            skeleton=1,
            inverseBindMatrices=acc(mat, "MAT4"),
        )
    ]


    material = dict(metallicFactor=0, roughnessFactor=0.64)
    if atlas:
        buf = io.BytesIO()
        with Image.open(atlas) as image:
            image.convert("RGB").save(buf, "PNG")
        doc["images"] = [dict(bufferView=view_binary(buf.getvalue()), mimeType="image/png")]
        doc["textures"] = [dict(source=0)]
        material["baseColorTexture"] = dict(index=0)
    else:
        material["baseColorFactor"] = [0.38, 0.48, 0.56, 1]
    doc["materials"].append(dict(pbrMetallicRoughness=material))
    ids = np.argsort(-weight, axis=1)[:, :4]
    w = np.take_along_axis(weight, ids, axis=1)
    w /= w.sum(axis=1, keepdims=True)
    attrs = dict(
        POSITION=acc(points, bounds=True),
        NORMAL=acc(normals),
        TEXCOORD_0=acc(uvs, "VEC2"),
        JOINTS_0=acc(ids, "VEC4", "H"),
        WEIGHTS_0=acc(w, "VEC4"),
    )
    doc["meshes"][0]["primitives"].append(
        dict(
            attributes=attrs, indices=acc(faces.flatten(), "SCALAR", "H"), material=0
        )
    )

    blob.extend(b"\0" * (-len(blob) % 4))
    doc["buffers"] = [dict(byteLength=len(blob))]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(js) + len(blob), len(js), b"JSON")
        + js
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )

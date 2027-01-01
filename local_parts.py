"""Split a mesh into named parts such as hat, sleeves and shoes, with SAMPart3D on Apple Silicon."""
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

from local_glb import Glb
from local_mesh import fetch, python_env, snapshot

PORT = ("AssetFurnace/sampart3d-mac", "d155983e12d52b9eefcdc787b387251606da003d")
MODEL = ("Pointcept/SAMPart3D", "6a508d145be5cecd7e80bce6e4248ea7abbd71b7")
BACKBONE = ("yhyang-myron/SAMPart3D", "0a42085cbca42a3abdcd970a37ae48b94ff87ee2", ["ptv3-object.pth"])
MASKS = ("facebook/sam-vit-huge", "87aecf0df4ce6b30cd7de76e87673c49644bdf67", ["config.json", "preprocessor_config.json", "model.safetensors"])
PACKAGES = ["torch==2.11.0", "torchvision==0.26.0", "mlx", "numpy==2.3.5", "scipy", "scikit-learn", "trimesh", "pillow", "matplotlib", "addict", "timm",
            "transformers<6", "huggingface_hub", "opencv-python-headless", "einops", "yapf", "termcolor", "tensorboardX", "moderngl"]
LEVELS = {"fine": 0.0, "medium": 0.5, "coarse": 1.0}

# The runner loads its weights in a way that could run code hidden in them. Loading them the strict way first rules that out.
DRIVER = """
import sys, torch
home, mesh, out, weights, masks, *scales = sys.argv[1:]
torch.load(weights + "/ptv3-object.pth", map_location="cpu", weights_only=True)
sys.path.insert(0, home)
from sampart3d_runner import segment_mesh
segment_mesh(mesh, out, weights, scales=[float(s) for s in scales], iters=500, sam_model=masks, sam_points_per_side=24)
"""


def program(install):
    home = fetch(*PORT, install)
    model = home / "SAMPart3D"
    if not model.is_dir():
        source = fetch(*MODEL, install)
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            staged = Path(tmp) / "SAMPart3D"
            subprocess.run(["git", "clone", "-q", source, staged], check=True)
            subprocess.run(["git", "apply", home / "patches/sampart3d-mps.patch"], cwd=staged, check=True)
            staged.rename(model)
    return home, python_env(home, PACKAGES, install)


def labels(mesh, install):
    """A part number for each triangle, at every level of detail. Kept, since it takes minutes."""
    cache = Path.home() / ".cache/3d-gen/parts" / hashlib.sha256(mesh.read_bytes()).hexdigest()[:20]
    files = {level: cache / f"{level}.npy" for level in LEVELS}
    if not all(f.is_file() for f in files.values()):
        home, python = program(install)
        weights, masks = snapshot(*BACKBONE, install), snapshot(*MASKS, install)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            tmp = Path(tmp)
            (tmp / "mesh.glb").symlink_to(mesh.resolve())
            print("[INFO] Looking for parts ...", flush=True)
            subprocess.run([python, "-c", DRIVER, home, tmp / "mesh.glb", tmp / "out", weights, masks, *map(str, LEVELS.values())], check=True,
                           env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", HF_HUB_OFFLINE="1"))
            cache.mkdir(exist_ok=True)
            for level, scale in LEVELS.items():
                (tmp / f"out/results/mesh_{scale}.npy").replace(files[level])
    return {level: np.load(f) for level, f in files.items()}


def neighbours(corners):
    """Pairs of triangles that share an edge. Corners in the same place count as one, for textures cut meshes open."""
    size = np.ptp(corners.reshape(-1, 3), 0).max()
    _, v = np.unique(np.round(corners.reshape(-1, 3) / size * 2e5).astype(int), axis=0, return_inverse=True)
    t = v.reshape(-1, 3)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    face = np.tile(np.arange(len(t)), 3)
    order = np.lexsort(edges.T)
    edges, face = edges[order], face[order]
    same = (edges[1:] == edges[:-1]).all(1)
    return np.stack([face[:-1][same], face[1:][same]], 1)


def pieces(part, pairs):
    """Number the connected stretches of equal part number."""
    pairs = pairs[part[pairs[:, 0]] == part[pairs[:, 1]]]
    label = np.arange(len(part))
    while True:
        low = np.minimum(label[pairs[:, 0]], label[pairs[:, 1]])
        new = label.copy()
        np.minimum.at(new, pairs[:, 0], low)
        np.minimum.at(new, pairs[:, 1], low)
        new = new[new]
        if (new == label).all():
            return np.unique(label, return_inverse=True)[1]
        label = new


def tidy(corners, part, least=.004):
    """Every connected stretch becomes a part of its own, so left and right shoe come apart. Specks join the neighbor they
    share the longest border with."""
    pairs = neighbours(corners)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    label = pieces(part, pairs)
    while True:
        size = np.bincount(label, area)
        a, b = label[pairs].T
        border = a != b
        a, b = np.concatenate([a[border], b[border]]), np.concatenate([b[border], a[border]])
        small = np.flatnonzero(size < least * area.sum())
        small = small[np.isin(small, a)]
        if not len(small):
            break
        # The smallest first: what it joins may then be large enough.
        one = small[size[small].argmin()]
        label[label == one] = np.bincount(b[a == one]).argmax()
    # Loose specks that touch nothing stay with the part they were given.
    size = np.bincount(label, area)
    for one in np.flatnonzero((size > 0) & (size < least * area.sum())):
        mine = label == one
        alike = np.flatnonzero((part == part[mine][0]) & ~mine & (size[label] >= least * area.sum()))
        if len(alike):
            middle = corners[mine].mean((0, 1))
            label[mine] = label[alike[np.linalg.norm(corners[alike].mean(1) - middle, axis=1).argmin()]]
    order = np.argsort(-np.bincount(label, area), kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    return rank[label]


def split(mesh, output, level="medium", install=True):
    """Write the same model with one node per part. Textures, bones and clips stay."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Splitting into parts requires Apple Silicon.")
    mesh, output = Path(mesh), Path(output)
    if not mesh.is_file():
        raise ValueError(f"Mesh not found: {mesh}")
    if mesh.resolve() == output.resolve():
        raise ValueError("Choose a different output to preserve the input mesh.")
    glb = Glb(mesh)
    nodes = [i for i, _, _ in glb.world() if "mesh" in glb.doc["nodes"][i]]
    primitives = [p for i in nodes for p in glb.doc["meshes"][glb.doc["nodes"][i]["mesh"]]["primitives"]]
    if len(primitives) != 1 or "indices" not in primitives[0] or primitives[0].get("mode", 4) != 4:
        raise ValueError("parts needs a model made of one mesh. Run finish first.")
    shape = primitives[0]
    faces = glb.array(shape["indices"]).reshape(-1, 3)
    found = labels(mesh, install)
    if any(len(part) != len(faces) for part in found.values()):
        raise ValueError("SAMPart3D counted other triangles than the file holds. Run finish first.")
    corners = glb.array(shape["attributes"]["POSITION"])[faces].astype(float)
    tidied = {name: tidy(corners, part) for name, part in found.items()}
    part = tidied[level]
    count = part.max() + 1
    node = glb.doc["nodes"][nodes[0]]
    base = glb.doc["meshes"][node["mesh"]]
    made = []
    for k in range(count):
        mine = {**shape, "indices": glb.add_indices(faces[part == k])}
        part_mesh = {**base, "name": f"part-{k:02}", "primitives": [mine]}
        # The first takes the place of the whole, or that would stay in the file unseen.
        where = node["mesh"] if k == 0 else len(glb.doc["meshes"])
        glb.doc["meshes"][where:where + 1] = [part_mesh]
        made.append({"name": f"part-{k:02}", "mesh": where, **({"skin": node["skin"]} if "skin" in node else {})})
    # The node stays as the group of its parts, so its place and its children keep working.
    first = len(glb.doc["nodes"])
    glb.doc["nodes"] += made
    node["children"] = node.get("children", []) + list(range(first, first + count))
    node.pop("mesh")
    node.pop("skin", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        glb.save(Path(tmp) / "parts.glb")
        (Path(tmp) / "parts.glb").replace(output)
    print("[INFO] Parts: " + ", ".join(f"{name} {p.max() + 1}" for name, p in tidied.items()) + f". Written: {level}.")
    return int(count)

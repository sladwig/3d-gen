"""Give a rigged character a motion described in words, with NVIDIA's Kimodo running locally through kimodo.cpp."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from local_glb import Glb, local, turning
from local_mesh import fetch, snapshot

SOURCE = ("localai-org/kimodo.cpp", "75ed52d2d3ec767a9bac79d11060b65d99f61a89")
MOTION = ("LocalAI-io/Kimodo-SOMA-RP-v1.1-GGML", "65f8b8ab34ee7524161cc87b20ae4cb4f5d3a12d", "models/kimodo-soma-rp-v1.1-f32.gguf")
TEXT = ("LocalAI-io/Llama-3-Kimodo-GGML", "f583f3ee2b093f6d9ec524463b4152622abf11a6", "Llama-3-Kimodo-Q4_K.gguf", "tokenizer.gguf")
RATE = 30
STEPS = 50

# The skeleton the model moves: name, parent, and place from its parent in metres. At rest it stands with its arms out,
# looks towards +z, and no joint is turned. Only the joints we use, and those above them.
BONES = [("Hips", None, (0, .988, 0)), ("Spine1", 0, (0, .05, 0)), ("Spine2", 1, (0, .0713, 0)), ("Chest", 2, (0, .0755, -.0082)),
         ("Neck1", 3, (0, .2631, -.0055)), ("Neck2", 4, (0, .0771, .023)), ("Head", 5, (0, .0613, .0195)), ("Jaw", 6, (0, .0048, .0309)),
         ("LeftEye", 6, (.0321, .0538, .0759)), ("RightEye", 6, (-.0322, .0536, .0756)),
         ("LeftShoulder", 3, (.0162, .2324, .0511)), ("LeftArm", 10, (.1492, 0, -.055)), ("LeftForeArm", 11, (.2874, 0, 0)),
         ("LeftHand", 12, (.2709, 0, 0)), ("LeftHandThumbEnd", 13, (.1227, -.0322, .0483)), ("LeftHandMiddleEnd", 13, (.1901, -.0031, 0)),
         ("RightShoulder", 3, (-.0138, .2318, .0521)), ("RightArm", 16, (-.1504, 0, -.0555)), ("RightForeArm", 17, (-.2874, 0, 0)),
         ("RightHand", 18, (-.2713, 0, 0)), ("RightHandThumbEnd", 19, (-.1226, -.0321, .048)), ("RightHandMiddleEnd", 19, (-.19, -.0031, 0)),
         ("LeftLeg", 0, (.1004, -.0843, .026)), ("LeftShin", 22, (0, -.4322, -.008)), ("LeftFoot", 23, (0, -.4216, -.0348)),
         ("LeftToeBase", 24, (0, -.0506, .1323)), ("RightLeg", 0, (-.1005, -.083, .0262)), ("RightShin", 26, (0, -.4336, -.0081)),
         ("RightFoot", 27, (0, -.4212, -.0348)), ("RightToeBase", 28, (0, -.0508, .1328))]
NUMBER = {b[0]: i for i, b in enumerate(BONES)}
# Our bone, the joint that moves it, and for limbs the next bone and joint: arms may hang at rest here and stand out there.
PAIRS = {"Hips": ("Hips",), "Spine": ("Spine1",), "Spine1": ("Spine2",), "Spine2": ("Chest",), "Neck": ("Neck1",), "Head": ("Head",)}
for side in ("Left", "Right"):
    PAIRS |= {side + "Shoulder": (side + "Shoulder",),
              side + "Arm": (side + "Arm", side + "ForeArm", side + "ForeArm"),
              side + "ForeArm": (side + "ForeArm", side + "Hand", side + "Hand"),
              side + "Hand": (side + "Hand",),
              side + "UpLeg": (side + "Leg", side + "Leg", side + "Shin"),
              side + "Leg": (side + "Shin", side + "Foot", side + "Foot"),
              side + "Foot": (side + "Foot",), side + "ToeBase": (side + "ToeBase",)}
NEEDED = ["Hips", "Head"] + [s + b for s in ("Left", "Right") for b in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot")]


# ------------------------------------------------------------------ rotations

def quaternions(m):
    """x, y, z, w from rotation matrices, without sudden changes of sign along the first axis."""
    t = np.stack([1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                  1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]], -1)
    a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    d, e, f = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    ways = np.stack([np.stack([t[..., 0], d, e, a], -1), np.stack([d, t[..., 1], f, b], -1),
                     np.stack([e, f, t[..., 2], c], -1), np.stack([a, b, c, t[..., 3]], -1)], -2)
    q = np.take_along_axis(ways, t.argmax(-1)[..., None, None], -2)[..., 0, :]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    flips = np.where((q[1:] * q[:-1]).sum(-1) < 0, -1., 1.)
    return q * np.concatenate([np.ones_like(flips[:1]) if len(flips) else np.ones((1,) + q.shape[1:-1]), np.cumprod(flips, 0)])[..., None]


def between(a, b):
    """The shortest turn that brings direction a onto b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    if c < -.9999:
        raise ValueError("A limb of this skeleton points the wrong way.")
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def eased(a, b, k):
    """Between rotations a and b, both as quaternions."""
    b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
    q = a * (1 - k) + b * k
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# ------------------------------------------------------------------ motion

def looped(places, turns):
    """The stretch whose end comes closest to its start, with the end led over into the start. For walks and idles."""
    frames = len(places)
    least, lead = RATE * 2 // 3, 8
    if frames < least + lead + 4:
        raise ValueError("--loop needs a longer clip.")
    # Pose and how it changes. Where they are does not matter, only how high.
    pose = np.concatenate([turning(turns).reshape(frames, -1), places[:, 1:2] * 6], 1)
    speed = np.gradient(pose, axis=0) * 5
    f = np.concatenate([pose, speed], 1)
    apart = ((f[:, None] - f[None]) ** 2).sum(2)
    start, end = np.meshgrid(np.arange(frames), np.arange(frames), indexing="ij")
    # Starts and stops of the clip are where the figure sets off or halts.
    allowed = (end - start >= least) & (start >= lead)
    longer = 1 - .3 * (end - start) / frames
    a, b = np.unravel_index(np.where(allowed, apart * longer, np.inf).argmin(), apart.shape)
    p, q = places[a:b + 1].copy(), turns[a:b + 1].copy()
    step = p[-1] - p[0]
    for i in range(lead):
        k = (i + 1) / lead
        k = k * k * (3 - 2 * k)
        at = len(p) - lead + i
        before = a - lead + 1 + i
        q[at] = eased(q[at], turns[before], k)
        want = places[before] - places[a] + p[0] + step * (1, 0, 1)
        p[at] = p[at] * (1 - k) + want * k
    return p, q


def joints(places, turns):
    """Where every joint of the model's skeleton is and how it is turned, in the world."""
    own = turning(turns)
    turned, at = np.zeros_like(own), np.zeros(own.shape[:2] + (3,))
    for i, (_, parent, offset) in enumerate(BONES):
        if parent is None:
            turned[:, i], at[:, i] = own[:, i], places
        else:
            turned[:, i] = turned[:, parent] @ own[:, i]
            at[:, i] = at[:, parent] + turned[:, parent] @ np.array(offset, float)
    return turned, at


def retarget(glb, places, turns, still=False):
    """Local rotations for our bones and a path for the hips."""
    nodes = glb.doc["nodes"]
    name = {n.get("name", "").split(":")[-1]: i for i, n in enumerate(nodes)}
    missing = [n for n in NEEDED if n not in name]
    if missing:
        raise ValueError(f"animate needs a humanoid skeleton with Mixamo names, as rig makes them. Missing {', '.join(missing[:4])}.")
    parents, rest = {}, {}
    for i, parent, here in glb.world():
        parents[i], rest[i] = parent, here
    at = lambda n: rest[name[n]][:3, 3]

    def pure(m):
        return m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)

    # Which way do they look? Up is y, and their left hip tells the rest.
    left = at("LeftUpLeg") - at("RightUpLeg")
    turn = np.arctan2(-left[2], left[0])
    face = np.array([[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]])
    turned, _ = joints(places, turns)
    stand = joints(np.array([BONES[0][2]], float), np.tile([0., 0, 0, 1], (1, len(BONES), 1)))[1][0]
    wanted, lead = {}, {}
    for ours, (joint, *limb) in PAIRS.items():
        if ours not in name:
            continue
        side = ours[:4] if ours.startswith("Left") else ours[:5]
        fix = np.eye(3)
        if limb:
            fix = between(at(limb[0]) - at(ours), face @ (stand[NUMBER[limb[1]]] - stand[NUMBER[joint]]))
        elif ours.endswith("Hand"):
            fix = lead[side + "ForeArm"]
        lead[ours] = fix
        wanted[name[ours]] = face @ turned[:, NUMBER[joint]] @ face.T @ fix @ pure(rest[name[ours]])
    frames = len(places)
    world, moves = {}, {}
    for i in parents:                                  # parents come first
        above = world[parents[i]] if parents[i] is not None else np.tile(np.eye(3), (frames, 1, 1))
        if i in wanted:
            world[i] = wanted[i]
            moves[i] = quaternions(np.swapaxes(above, 1, 2) @ wanted[i])
        else:
            world[i] = above @ pure(local(nodes[i]))
    # The hips travel in proportion to the length of the legs.
    hips = name["Hips"]
    floor = min(at(n)[1] for n in name if n.endswith(("Foot", "ToeBase")) and n in PAIRS)
    ground = stand[[NUMBER["LeftToeBase"], NUMBER["LeftFoot"]], 1].min()
    scale = (at("Hips")[1] - floor) / (stand[0, 1] - ground)
    path = places - (places[0, 0], stand[0, 1], places[0, 2])
    if still:
        path = path * (0, 1, 0)
    path = at("Hips") + path @ face.T * scale
    path = lifted(path, name, parents, rest, world, floor)
    above = rest[parents[hips]] if parents[hips] is not None else np.eye(4)
    back = np.linalg.inv(above)
    return moves, hips, path @ back[:3, :3].T + back[:3, 3]


def lifted(path, name, parents, rest, world, floor):
    """Legs of other proportions would float or sink: move the whole clip so that its lowest step touches the ground."""
    lowest = np.full(len(path), np.inf)
    for foot in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"):
        if foot not in name:
            continue
        i, drop = name[foot], np.zeros((len(path), 3))
        base = rest[i][1, 3] - floor
        while parents[i] is not None and i != name["Hips"]:
            p = parents[i]
            offset = np.linalg.inv(rest[p]) @ rest[i][:, 3]
            drop += world[p] @ (offset[:3] * np.linalg.norm(rest[p][:3, :3], axis=0))
            i = p
        lowest = np.minimum(lowest, path[:, 1] + drop[:, 1] - base)
    # A single deep frame must not lift everything.
    return path + (0, floor - np.percentile(lowest, 5), 0)


# ------------------------------------------------------------------ the model

def binary(install):
    root = fetch(*SOURCE, install)
    build = root / "build"
    made = build / "kmd-generate"
    if not made.is_file():
        if not install:
            raise ValueError("Missing Kimodo build. Run once without --no-auto-install.")
        subprocess.run(["cmake", "-S", root, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DKIMODO_ENABLE_VULKAN=OFF",
                        "-DKIMODO_BUILD_TESTS=OFF"], check=True)
        subprocess.run(["cmake", "--build", build, "--target", "kmd-generate", "-j", "6"], check=True)
    return made


def imagine(prompt, seconds, seed, install):
    program = binary(install)
    motion = snapshot(MOTION[0], MOTION[1], list(MOTION[2:]), install) / MOTION[2]
    text = snapshot(TEXT[0], TEXT[1], list(TEXT[2:]), install)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # The program takes a folder with the tokenizer next to exactly one text model.
        (tmp / "text").mkdir()
        for name in TEXT[2:]:
            (tmp / "text" / name).symlink_to((text / name).resolve())
        (tmp / "prompt.txt").write_text(prompt)
        print(f"[INFO] Imagining \"{prompt}\" ...", flush=True)
        subprocess.run([program, motion, tmp / "text" / TEXT[2], tmp / "prompt.txt", str(round(seconds * RATE)), str(STEPS), str(seed), tmp / "out"],
                       check=True, env=dict(os.environ, KIMODO_BACKEND="cpu"))
        places = np.fromfile(tmp / "out/root_positions.f32", "<f4").reshape(-1, 3).astype(float)
        turns = np.fromfile(tmp / "out/local_rotations_xyzw.f32", "<f4").reshape(len(places), -1, 4).astype(float)
    if turns.shape[1] != len(BONES):
        raise ValueError("Kimodo returned another skeleton than expected.")
    return places, turns


def animate(mesh, prompt, output, seconds=4., seed=None, clip=None, loop=False, still=False, install=True):
    """Add one clip to a rigged GLB. Clips already in the file stay, except one of the same name."""
    mesh, output = Path(mesh), Path(output)
    if not mesh.is_file():
        raise ValueError(f"Mesh not found: {mesh}")
    glb = Glb(mesh)
    # Look at the skeleton before the long part.
    retarget(glb, np.array([BONES[0][2]], float), np.tile([0., 0, 0, 1], (1, len(BONES), 1)))
    places, turns = imagine(prompt, seconds, 42 if seed is None else seed, install)
    if loop:
        places, turns = looped(places, turns)
    moves, hips, path = retarget(glb, places, turns, still)
    clip = clip or re.sub(r"\W+", "-", prompt.lower()).strip("-")[:40]
    time = glb.add(np.arange(len(places)) / RATE)
    samplers, channels = [], []
    for node, kind, values in [(hips, "translation", path)] + [(i, "rotation", q) for i, q in moves.items()]:
        channels.append({"sampler": len(samplers), "target": {"node": node, "path": kind}})
        samplers.append({"input": time, "output": glb.add(values), "interpolation": "LINEAR"})
    for i in {hips, *moves}:
        # A node under animation may not carry a matrix.
        node = glb.doc["nodes"][i]
        if "matrix" in node:
            m = local(node)
            size = np.linalg.norm(m[:3, :3], axis=0)
            node.update(translation=m[:3, 3].tolist(), scale=size.tolist(), rotation=quaternions((m[:3, :3] / size)[None])[0].tolist())
            del node["matrix"]
    kept = [a for a in glb.doc.get("animations", []) if a.get("name") != clip]
    glb.doc["animations"] = kept + [{"name": clip, "samplers": samplers, "channels": channels}]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        glb.save(Path(tmp) / "moving.glb")
        (Path(tmp) / "moving.glb").replace(output)
    print(f"[INFO] Clip \"{clip}\": {len(places)} frames, {len(places) / RATE:.1f} s. The file holds {len(kept) + 1}.")
    return clip

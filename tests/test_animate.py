import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import local_3dgen as cli
import local_animate as motion
from local_glb import Glb

ARMS = {"Left": 1, "Right": -1}


def figure(path, face=1, matrix=False):
    """A skeleton at ease, its arms hanging, looking towards +z or -z. Bones carry odd turns, as real ones do."""
    at = {"Hips": (0, 1, 0), "Spine": (0, 1.1, 0), "Spine1": (0, 1.2, 0), "Spine2": (0, 1.3, 0), "Neck": (0, 1.5, 0), "Head": (0, 1.6, 0)}
    above = {"Hips": None, "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck"}
    for side, s in ARMS.items():
        for bone, parent, place in (("Arm", "Spine2", (.2, 1.45, 0)), ("ForeArm", "Arm", (.35, 1.2, 0)), ("Hand", "ForeArm", (.5, .95, 0)),
                                    ("UpLeg", "Hips", (.1, .95, 0)), ("Leg", "UpLeg", (.1, .5, 0)), ("Foot", "Leg", (.1, .08, 0)), ("ToeBase", "Foot", (.1, 0, .15))):
            at[side + bone] = (place[0] * s * face, place[1], place[2] * face)
            above[side + bone] = parent if parent in at and parent in ("Hips", "Spine2") else side + parent
    names, rng = list(at), np.random.default_rng(3)
    world = {}
    for n in names:
        q = rng.normal(size=4)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = motion.turning(q / np.linalg.norm(q)), at[n]
        world[n] = m
    nodes = []
    for n in names:
        m = world[n] if above[n] is None else np.linalg.inv(world[above[n]]) @ world[n]
        node = {"name": "mixamorig:" + n, "children": [names.index(c) for c in names if above[c] == n]}
        if matrix:
            node["matrix"] = m.T.ravel().tolist()
        else:
            node |= {"translation": m[:3, 3].tolist(), "rotation": motion.quaternions(m[None, :3, :3])[0].tolist()}
        nodes.append({k: v for k, v in node.items() if v != []})
    glb = Glb.__new__(Glb)
    glb.doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "buffers": [{"byteLength": 0}], "bufferViews": [], "accessors": []}
    glb.bin, glb.changed = b"", {}
    glb.save(path)


def posed(path, frame, clip=0):
    """Where every bone is in one frame of a clip."""
    glb = Glb(path)
    a = glb.doc["animations"][clip]
    for c in a["channels"]:
        glb.doc["nodes"][c["target"]["node"]][c["target"]["path"]] = glb.array(a["samplers"][c["sampler"]]["output"])[frame].tolist()
    return {glb.doc["nodes"][i]["name"].split(":")[1]: m[:3, 3] for i, _, m in glb.world()}


def rest(frames):
    return np.tile(np.array(motion.BONES[0][2], float), (frames, 1)), np.tile([0., 0, 0, 1], (frames, len(motion.BONES), 1))


class AnimateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mesh, self.out = Path(tmp.name) / "rigged.glb", Path(tmp.name) / "out.glb"

    def run_with(self, places, turns, **more):
        with patch("local_animate.imagine", return_value=(places, turns)):
            motion.animate(self.mesh, "a person does it", self.out, **more)

    def test_pose_arrives(self):
        # At rest the model's arms point sideways. Then the left forearm bends forward and the figure walks ahead.
        places, turns = rest(3)
        turns[2, motion.NUMBER["LeftForeArm"]] = (0, -np.sin(np.pi / 4), 0, np.cos(np.pi / 4))
        places[2, 2] += 1
        for face, matrix in ((1, False), (-1, False), (-1, True)):
            with self.subTest(face=face, matrix=matrix):
                figure(self.mesh, face, matrix)
                self.run_with(places, turns)
                first, last = posed(self.out, 0), posed(self.out, 2)
                arm = first["LeftHand"] - first["LeftArm"]
                np.testing.assert_allclose(arm / np.linalg.norm(arm), (face, 0, 0), atol=1e-3)
                fore = last["LeftHand"] - last["LeftForeArm"]
                np.testing.assert_allclose(fore / np.linalg.norm(fore), (0, 0, face), atol=1e-3)
                self.assertGreater((last["Hips"] - first["Hips"])[2] * face, .9)
                self.assertAlmostEqual(first["Hips"][1], 1, delta=.05)

    def test_in_place(self):
        figure(self.mesh)
        places, turns = rest(3)
        places[:, 2] = (0, 1, 2)
        self.run_with(places, turns, still=True)
        self.assertAlmostEqual(posed(self.out, 2)["Hips"][2], posed(self.out, 0)["Hips"][2], places=5)

    def test_clips_collect(self):
        figure(self.mesh)
        self.run_with(*rest(3), clip="a")
        self.mesh = self.out
        self.run_with(*rest(4), clip="b")
        self.run_with(*rest(5), clip="a")
        self.assertEqual([a["name"] for a in Glb(self.out).doc["animations"]], ["b", "a"])

    def test_loop_closes(self):
        frames = 90
        places, turns = rest(frames)
        beat = np.arange(frames) / 30 * 2 * np.pi
        half = np.sin(beat) * .3
        turns[:, motion.NUMBER["LeftLeg"]] = np.stack([np.sin(half), half * 0, half * 0, np.cos(half)], 1)
        places[:, 2] = np.arange(frames) * .03
        p, q = motion.looped(places, turns)
        self.assertEqual((len(p) - 1) % 30, 0)
        np.testing.assert_allclose(q[-1], q[0], atol=1e-6)
        self.assertAlmostEqual(p[-1, 2] - p[0, 2], (len(p) - 1) * .03, places=5)

    def test_quaternions(self):
        rng = np.random.default_rng(1)
        q = rng.normal(size=(200, 3, 4))
        m = motion.turning(q / np.linalg.norm(q, axis=-1, keepdims=True))
        back = motion.quaternions(m)
        np.testing.assert_allclose(motion.turning(back), m, atol=1e-9)
        self.assertTrue(((back[1:] * back[:-1]).sum(-1) >= 0).all())

    def test_other_skeletons_are_refused_early(self):
        figure(self.mesh)
        glb = Glb(self.mesh)
        for n in glb.doc["nodes"]:
            n["name"] = n["name"].replace("LeftUpLeg", "hip")
        glb.save(self.mesh)
        with patch("local_animate.imagine") as run, self.assertRaisesRegex(ValueError, "LeftUpLeg"):
            motion.animate(self.mesh, "x", self.out)
        run.assert_not_called()

    def test_bad_arguments(self):
        with patch("local_animate.animate") as run, contextlib.redirect_stderr(io.StringIO()):
            for args in (["animate", "--mesh", "a.glb"], ["animate", "-p", "x"], ["animate", "--mesh", "a.obj", "-p", "x"], ["animate", "--mesh", "a.glb", "-p", " "],
                         ["animate", "--mesh", "a.glb", "-p", "x", "--seconds", "60"], ["animate", "--mesh", "a.glb", "-p", "x", "--rig"],
                         ["rig", "--mesh", "a.glb", "--loop"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

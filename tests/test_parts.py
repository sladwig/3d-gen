import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

import local_3dgen as cli
import local_parts as parts
from local_glb import Glb


class PartsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mesh, self.out = Path(tmp.name) / "ball.glb", Path(tmp.name) / "out.glb"
        self.ball = trimesh.creation.icosphere(subdivisions=4)
        self.ball.export(self.mesh)
        for name, value in (("system", "Darwin"), ("machine", "arm64")):
            mock = patch("local_parts.platform." + name, return_value=value)
            self.addCleanup(mock.stop)
            mock.start()

    def test_caps_come_apart_and_specks_go(self):
        # Two caps share one number, as two shoes would, and a speck sits in the middle.
        z = self.ball.triangles_center[:, 2]
        part = (np.abs(z) > .6).astype(int)
        part[np.abs(z).argmin()] = 7
        with patch("local_parts.labels", return_value={"fine": part, "medium": part * 0}):
            self.assertEqual(parts.split(self.mesh, self.out, "fine"), 3)
            glb = Glb(self.out)
            names = [n["name"] for n in glb.doc["nodes"] if "mesh" in n]
            self.assertEqual(names, ["part-00", "part-01", "part-02"])
            self.assertEqual(sum(glb.doc["accessors"][m["primitives"][0]["indices"]]["count"] for m in glb.doc["meshes"]), self.ball.faces.size)
            scene = trimesh.load(self.out)
            heights = sorted(float(g.triangles_center[:, 2].mean()) for g in scene.geometry.values())
            self.assertLess(heights[0], -.6)
            self.assertAlmostEqual(heights[1], 0, delta=.05)
            self.assertGreater(heights[2], .6)
            self.assertEqual(parts.split(self.mesh, self.out, "medium"), 1)

    def test_cut_open_mesh_still_has_neighbours(self):
        corners = self.ball.triangles
        self.assertEqual(len(parts.neighbours(corners)), len(corners) * 3 // 2)

    def test_wrong_count_is_refused(self):
        with patch("local_parts.labels", return_value={"fine": np.zeros(5, int)}), self.assertRaisesRegex(ValueError, "other triangles"):
            parts.split(self.mesh, self.out, "fine")
        self.assertFalse(self.out.exists())

    def test_bad_arguments(self):
        with patch("local_parts.split") as run, contextlib.redirect_stderr(io.StringIO()):
            for args in (["parts"], ["parts", "--mesh", "a.obj"], ["parts", "--mesh", "a.glb", "--rig"], ["rig", "--mesh", "a.glb", "--detail", "fine"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

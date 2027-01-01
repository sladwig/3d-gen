import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import local_3dgen as cli
import local_finish


def has_blender():
    try:
        return bool(local_finish.blender())
    except ValueError:
        return False


class FinishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "dense.glb"
        self.output = self.root / "light.glb"

    def test_bad_arguments(self):
        with patch("local_finish.finish") as finish, contextlib.redirect_stderr(io.StringIO()):
            for args in (["finish"], ["finish", "--mesh", "a.glb", "-o", "a.glb"], ["finish", "--mesh", "a.glb", "-f", "obj"],
                         ["finish", "--mesh", "a.glb", "--faces", "3"], ["rig", "--mesh", "a.glb", "--faces", "900"],
                         ["-m", "mh", "--finish"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)
        finish.assert_not_called()

    def test_finish_comes_before_rig(self):
        order = []
        with patch("local_finish.finish", side_effect=lambda source, output, *a: order.append(("finish", source, output))), \
                patch("local_rig.rig", side_effect=lambda source, output, a: order.append(("rig", source, output))):
            cli.main(["finish", "--mesh", str(self.source), "--rig", "-o", str(self.output)])
        self.assertEqual([step[0] for step in order], ["finish", "rig"])
        self.assertEqual(order[0][2], order[1][1])
        self.assertEqual(order[1][2], str(self.output))

    def test_checksum(self):
        with patch("local_finish.Path.home", return_value=self.root), patch("local_finish.shutil.which", return_value=None), \
                patch("local_finish.platform.system", return_value="Darwin"), patch("local_finish.platform.machine", return_value="arm64"), \
                patch.dict("os.environ", {"AUTOREMESHER": ""}):
            with self.assertRaisesRegex(ValueError, "Missing AutoRemesher"):
                local_finish.remesher(False)
            with patch("local_finish.urlopen", return_value=io.BytesIO(b"bad")), self.assertRaisesRegex(ValueError, "checksum"):
                local_finish.remesher(True)

    @unittest.skipUnless(has_blender(), "needs Blender")
    def test_inner_wall_goes(self):
        import numpy as np
        import trimesh
        outer = trimesh.creation.icosphere(subdivisions=5, radius=1)
        inner = trimesh.creation.icosphere(subdivisions=5, radius=.8)
        inner.invert()
        trimesh.util.concatenate([outer, inner]).export(self.source)
        facts = local_finish.finish(self.source, self.output, faces=2000, texture=64)
        self.assertLessEqual(facts["after"], 2000)
        made = trimesh.load(self.output, force="mesh")
        self.assertGreater(np.linalg.norm(made.vertices, axis=1).min(), .95)
        self.assertLess(np.linalg.norm(made.vertices, axis=1).max(), 1.05)
        data = self.output.read_bytes()
        doc = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
        self.assertIn("normalTexture", doc["materials"][0])
        self.assertIn("baseColorTexture", doc["materials"][0]["pbrMetallicRoughness"])

    @unittest.skipUnless(has_blender(), "needs Blender")
    def test_hollow_with_a_small_hole(self):
        import numpy as np
        import trimesh
        outer = trimesh.creation.icosphere(subdivisions=6, radius=1)
        inner = trimesh.creation.icosphere(subdivisions=6, radius=.8)
        # One open triangle in each, joined by a channel: a way in, two or three cells wide.
        top = [int(m.triangles_center[:, 2].argmax()) for m in (outer, inner)]
        rims = [m.triangles[k] for m, k in zip((outer, inner), top)]
        for m, k in zip((outer, inner), top):
            m.update_faces(np.arange(len(m.faces)) != k)
        inner.invert()
        ring = np.concatenate(rims)
        channel = trimesh.Trimesh(ring, [f for i in range(3) for f in ((i, 3 + i, (i + 1) % 3), ((i + 1) % 3, 3 + i, 3 + (i + 1) % 3))], process=False)
        trimesh.util.concatenate([outer, inner, channel]).export(self.source)
        local_finish.finish(self.source, self.output, faces=2000, texture=64)
        made = trimesh.load(self.output, force="mesh")
        self.assertGreater(np.linalg.norm(made.vertices, axis=1).min(), .95)

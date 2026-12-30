import contextlib
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess

import local_3dgen as cli
import local_rig


class RigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "character.glb"
        self.source.write_bytes(b"original")
        self.output = self.root / "output.glb"
        self.argv = ["rig", "--mesh", str(self.source), "-o", str(self.output)]

    def test_bad_arguments_fail_before_inference(self):
        with patch("local_rig.executable") as install, contextlib.redirect_stderr(io.StringIO()):
            for args in (["rig"], ["rig", "--mesh", str(self.source), "-o", str(self.source)],
                         [*self.argv, "-f", "obj"], [*self.argv, "--seed", "-1"],
                         ["preview", "--rig"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)
            install.assert_not_called()

    @patch("local_rig.executable", return_value="skintokens")
    @patch("local_rig.checkpoint", return_value="checkpoint")
    @patch("local_rig.subprocess.run")
    def test_standalone(self, run, checkpoint, executable):
        def backend(cmd, env):
            self.assertEqual(cmd[:3], ["skintokens", "rig", self.source.resolve()])
            self.assertEqual(cmd[4:10], ["--class", "custom", "--transfer", "surface", "--seed", "42"])
            self.assertEqual(env["SKINTOKENS_DEVICE"], "metal")
            Path(cmd[3]).write_bytes(b"rigged")
            return subprocess.CompletedProcess(cmd, 0)
        run.side_effect = backend
        cli.main([*self.argv, "--device", "mps", "--seed", "42", "--rig-class", "custom",
                  "--rig-transfer", "surface", "--no-auto-install"])
        executable.assert_called_once_with(False, "mps")
        checkpoint.assert_called_once_with(False)
        self.assertEqual(self.output.read_bytes(), b"rigged")
        self.assertEqual(self.source.read_bytes(), b"original")

    @patch("local_rig.executable", return_value="skintokens")
    @patch("local_rig.checkpoint", return_value="checkpoint")
    @patch("local_rig.subprocess.run")
    def test_failure_does_not_replace_output(self, run, *_):
        self.output.write_bytes(b"previous")
        def fail(cmd, env):
            Path(cmd[3]).write_bytes(b"partial")
            Path(cmd[-1]).write_text('{"ok":false,"reason":"missing spine"}')
            return subprocess.CompletedProcess(cmd, 1)
        run.side_effect = fail
        with self.assertRaisesRegex(SystemExit, "missing spine"):
            cli.main(self.argv)
        self.assertEqual(self.output.read_bytes(), b"previous")

    @patch("local_3dgen.get_dtype")
    @patch("local_3dgen.detect_device", return_value="cpu")
    @patch("local_3dgen.run_shape_e")
    @patch("local_3dgen.run_rig")
    def test_chained_shape_e(self, rig, generate, *_):
        import trimesh
        generate.return_value = trimesh.creation.box()
        def verify(path, output, args):
            self.assertEqual(path.suffix, ".ply")
            self.assertEqual(Path(output), self.output)
            self.assertTrue(path.is_file())
        rig.side_effect = verify
        cli.main(["-m", "shap-e", "-p", "robot", "--rig", "-o", str(self.output)])
        rig.assert_called_once()
        self.assertFalse(rig.call_args.args[0].exists())

    def test_weight_download_and_offline_cache(self):
        with patch.dict(os.environ, {"SKINTOKENS_HOME": str(self.root),
                                     "HF_HUB_CACHE": str(self.root)}, clear=True):
            with self.assertRaises(ValueError):
                local_rig.checkpoint(False)
            with patch("local_rig.urlopen", return_value=io.BytesIO(b"bad")), self.assertRaisesRegex(ValueError, "checksum"):
                local_rig.checkpoint(True)
            self.assertFalse(list((self.root / "weights").iterdir()))
            with patch("local_rig.urlopen", return_value=io.BytesIO(b"ok")), patch.object(
                    local_rig, "SHA256", hashlib.sha256(b"ok").hexdigest()):
                path = local_rig.checkpoint(True)
            self.assertEqual(local_rig.checkpoint(False), path)

    @unittest.skipUnless(os.getenv("RIG_TEST_GLB"), "set RIG_TEST_GLB for local inference")
    def test_real_humanoid(self):
        import json
        import numpy as np

        def read_glb(path):
            data = path.read_bytes()
            end = 20 + int.from_bytes(data[12:16], "little")
            return json.loads(data[20:end]), data[end + 8:]

        source = Path(os.environ["RIG_TEST_GLB"])
        original, _ = read_glb(source)
        self.assertFalse(original.get("skins"))
        cli.main(["rig", "--mesh", str(source), "-o", str(self.output), "--no-auto-install"])
        model, binary = read_glb(self.output)
        for key in ("materials", "images", "textures"):
            self.assertEqual(original.get(key), model.get(key))
        joints = model["skins"][0]["joints"]
        names = {model["nodes"][i]["name"] for i in joints}
        self.assertTrue({"mixamorig:Hips", "mixamorig:Head", "mixamorig:LeftLeg"} <= names)

        def vectors(index):
            accessor = model["accessors"][index]
            view = model["bufferViews"][accessor["bufferView"]]
            offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            dtype = {5121: "u1", 5123: "<u2", 5126: "<f4"}[accessor["componentType"]]
            return np.frombuffer(binary, dtype, accessor["count"] * 4, offset).reshape(-1, 4)

        for mesh in model["meshes"]:
            for primitive in mesh["primitives"]:
                attrs = primitive["attributes"]
                weights = vectors(attrs["WEIGHTS_0"])
                self.assertEqual(len(weights), model["accessors"][attrs["POSITION"]]["count"])
                self.assertTrue((weights >= 0).all())
                np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
                self.assertLess(int(vectors(attrs["JOINTS_0"]).max()), len(joints))

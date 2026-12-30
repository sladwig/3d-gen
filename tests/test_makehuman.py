import contextlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import local_3dgen as cli
import local_makehuman as mh


class MakeHumanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bad_arguments(self):
        with patch.object(mh, "generate") as generate, contextlib.redirect_stderr(io.StringIO()):
            for args in (["-i", "photo.png"], ["-f", "obj"], ["--mh-height", "nan"],
                         ["--mh-height", "0"], ["--mh-atlas", "a.png", "--no-texture"],
                         ["--rig-class", "quadruped"], ["--mesh", "some.glb"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(["generate", "-m", "mh", *args])
                self.assertEqual(error.exception.code, 2)
            generate.assert_not_called()

    def test_offline_and_checksum(self):
        with patch.dict(os.environ, MAKEHUMAN_CACHE=str(self.root)), patch("urllib.request.urlopen") as web:
            with self.assertRaisesRegex(ValueError, "Missing"):
                mh.asset("base.obj", False)
            (self.root / "base.obj").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                mh.asset("base.obj", True)
            web.assert_not_called()

    def test_native_rig_does_not_run_skintokens(self):
        with patch.object(mh, "generate", return_value=b"glTF") as generate, patch.object(cli, "run_rig") as rig:
            cli.main(["generate", "-m", "mh", "--rig", "--no-auto-install", "-o", str(self.root / "test")])
            generate.assert_called_once_with("female", None, None, False)
            rig.assert_not_called()
            self.assertTrue((self.root / "test.glb").exists())

    def test_cached_exports(self):
        cache = Path(os.environ.get("MAKEHUMAN_CACHE", Path.home() / ".cache/3d-gen/makehuman"))
        if not all((cache / key).exists() for key in mh.ASSETS):
            self.skipTest("Run both MakeHuman presets to cache the assets")
        atlas = self.root / "atlas.png"
        Image.new("RGB", (8, 8), "blue").save(atlas)
        for body, height in [("female", 1.65), ("male", 1.8)]:
            data = mh.generate(body, height, atlas if body == "female" else None, False)
            magic, version, length, size = struct.unpack_from("<4sIII", data)
            self.assertEqual((magic, version, length), (b"glTF", 2, len(data)))
            doc = json.loads(data[20:20+size])
            self.assertEqual(len(doc["skins"][0]["joints"]), 17)
            self.assertEqual("images" in doc, body == "female")
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]

            def attribute(key, dtype="<f4"):
                acc = doc["accessors"][attrs[key]]
                view = doc["bufferViews"][acc["bufferView"]]
                start = 28 + size + view["byteOffset"]
                raw = data[start:start + view["byteLength"]]
                return np.frombuffer(raw, dtype).reshape(acc["count"], -1)

            self.assertAlmostEqual(float(np.ptp(attribute("POSITION")[:, 1])), height, places=5)
            self.assertLess(attribute("JOINTS_0", "<u2").max(), 17)
            np.testing.assert_allclose(attribute("WEIGHTS_0").sum(axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(attribute("NORMAL"), axis=1), 1, atol=1e-6)

import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import local_3dgen as cli
import local_views as views


class ViewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "front.png"
        self.picture((40, 100)).save(self.image)
        for name, result in (("platform.system", "Darwin"), ("platform.machine", "arm64"), ("painter", ["paint"])):
            mock = patch("local_views." + name, return_value=result)
            self.addCleanup(mock.stop)
            mock.start()

    def picture(self, size):
        image = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((50, 50, 49 + size[0], 49 + size[1]), fill="red")
        return image

    def paint(self, cmd, **kwargs):
        # Every drawn view comes back in another size.
        self.sizes = getattr(self, "sizes", [(20, 50), (40, 120), (60, 90)])
        self.picture(self.sizes.pop(0)).save(cmd[cmd.index("--output") + 1])
        return subprocess.CompletedProcess(cmd, 0)

    def test_four_views_share_one_height(self):
        out = self.root / "views"
        with patch("local_views.subprocess.run", side_effect=self.paint):
            cli.main(["views", "-i", str(self.image), "-o", str(out), "--no-auto-install"])
        files = sorted(out.iterdir())
        self.assertEqual([f.name for f in files], ["01-front.png", "02-right.png", "03-back.png", "04-left.png"])
        for f in files:
            with Image.open(f) as image:
                box = image.getchannel("A").getbbox()
                self.assertEqual(image.size, (views.SIDE, views.SIDE))
            self.assertAlmostEqual(box[3] - box[1], views.SIDE * views.FILL, delta=2)
            self.assertAlmostEqual((box[0] + box[2]) / 2, views.SIDE / 2, delta=2)

    def test_wide_subject_fits(self):
        frames = views.same_scale({"a": Image.new("RGBA", (300, 100), "red"), "b": Image.new("RGBA", (50, 100), "red")})
        boxes = [f.getbbox() for f in frames.values()]
        self.assertLessEqual(boxes[0][2] - boxes[0][0], views.SIDE * views.FILL + 1)
        self.assertAlmostEqual(boxes[0][3] - boxes[0][1], boxes[1][3] - boxes[1][1], delta=1)

    def test_existing_pictures_are_kept(self):
        with patch("local_views.subprocess.run") as run, self.assertRaisesRegex(SystemExit, "other pictures"):
            cli.main(["views", "-i", str(self.image), "-o", str(self.root)])
        run.assert_not_called()

    def test_failure_leaves_nothing(self):
        out = self.root / "views"
        with patch("local_views.subprocess.run", side_effect=subprocess.CalledProcessError(1, "paint")), self.assertRaises(SystemExit):
            cli.main(["views", "-i", str(self.image), "-o", str(out)])
        self.assertFalse(out.exists())

    def test_draw_views_feeds_pixal(self):
        with patch("local_views.draw") as draw, patch("local_mesh.generate") as generate:
            cli.main(["-m", "pixal3d", "-i", str(self.image), "--draw-views", "-o", str(self.root / "a.glb")])
        args = generate.call_args.args[0]
        self.assertEqual(args.views, str(draw.call_args.args[1]))
        self.assertEqual(args.mesh_scale, 1.0)

    def test_bad_arguments(self):
        with patch("local_views.draw") as draw, contextlib.redirect_stderr(io.StringIO()):
            for args in (["views", "-o", "x"], ["views", "-i", str(self.image)], ["-m", "trellis2", "-i", str(self.image), "--draw-views"],
                         ["-m", "pixal3d", "-i", str(self.image), "--views-model", "x"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)
        draw.assert_not_called()

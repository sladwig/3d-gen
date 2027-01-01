import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import trimesh

import local_3dgen as cli
from local_mesh import fill_pinholes
from local_repaint import Glb, repaint


def box(path, mime="PNG"):
    """A grey box, one texture square for each side."""
    mesh = trimesh.creation.box((.4, 1, .2))
    v, n = mesh.triangles.reshape(-1, 3), np.repeat(mesh.face_normals, 3, 0)
    uv = np.zeros((len(v), 2))
    for side in range(6):
        axis, sign = side // 2, 1 if side % 2 else -1
        mine = n[:, axis] * sign > .9
        rest = np.delete(v[mine], axis, 1)
        rest = (rest - rest.min(0)) / np.ptp(rest, 0)
        uv[mine] = (rest * .8 + .1 + (side % 3, side // 3)) / (3, 2)
    texture = Image.new("RGB", (192, 128), (128, 128, 128))
    texture.format = mime
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture)
    trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), vertex_normals=n, process=False,
                    visual=trimesh.visual.TextureVisuals(uv, material=material)).export(path)


def color(path, normal):
    """The texture color in the middle of one side."""
    glb = Glb(path)
    (v, n, uv), image = glb.surface()
    side = (n[:, 0] @ normal) > .9
    x, y = uv[side].reshape(-1, 2).mean(0)
    with Image.open(io.BytesIO(glb.view(glb.doc["images"][image]["bufferView"]))) as picture:
        return picture.convert("RGB").getpixel((int(x * picture.width), int(y * picture.height)))


class RepaintTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mesh, self.out, self.views = self.root / "box.glb", self.root / "out.glb", self.root / "views"
        box(self.mesh)
        self.views.mkdir()

    def draw(self, colors, widths=(344, 172, 344, 172)):
        for i, (c, w) in enumerate(zip(colors, widths)):
            image = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
            ImageDraw.Draw(image).rectangle((512 - w // 2, 82, 512 + w // 2, 942), fill=c)
            image.save(self.views / f"{i}.png")

    def test_each_picture_lands_on_its_side(self):
        # Shades close to each other, since a strong difference would rightly be taken for another part.
        self.draw([(200, 200, 200), (170, 170, 170), (185, 185, 185), (155, 155, 155)])
        repaint(self.mesh, self.views, self.out)
        for normal, shade in (((0, 0, -1), 200), ((-1, 0, 0), 170), ((0, 0, 1), 185), ((1, 0, 0), 155)):
            self.assertAlmostEqual(color(self.out, normal)[0], shade, delta=4)
        repaint(self.mesh, self.views, self.out, "+z")
        self.assertAlmostEqual(color(self.out, (0, 0, 1))[0], 200, delta=6)

    def test_front_picture_alone(self):
        self.draw([(200, 60, 60)])
        repaint(self.mesh, self.views / "0.png", self.out)
        front = color(self.out, (0, 0, -1))
        self.assertGreater(front[0], front[1] + 60)
        self.assertEqual(Glb(self.out).surface()[0][0].shape, Glb(self.mesh).surface()[0][0].shape)

    def test_another_shape_is_refused(self):
        self.draw([(200, 60, 60)], (900,))
        with self.assertRaisesRegex(ValueError, "No picture matches"):
            repaint(self.mesh, self.views / "0.png", self.out)
        self.assertFalse(self.out.exists())

    def test_order(self):
        order = []
        with patch("local_mesh.generate"), patch("local_finish.finish", side_effect=lambda s, o, *a: order.append(("finish", s, o))), \
                patch("local_repaint.repaint", side_effect=lambda s, v, o, *a: order.append(("repaint", s, o))), \
                patch("local_rig.rig", side_effect=lambda s, o, a: order.append(("rig", s, o))):
            cli.main(["-m", "pixal3d", "-i", str(self.mesh), "--rig", "--repaint", "--finish", "-o", str(self.out)])
        self.assertEqual([o[0] for o in order], ["finish", "repaint", "rig"])
        self.assertEqual([order[0][2], order[1][2]], [order[1][1], order[2][1]])
        self.assertEqual(order[2][2], str(self.out))

    def test_bad_arguments(self):
        m = str(self.mesh)
        with patch("local_repaint.repaint") as run, contextlib.redirect_stderr(io.StringIO()):
            for args in (["repaint", "--mesh", m], ["repaint", "-i", m], ["repaint", "--mesh", m, "-i", m, "--views", str(self.views)],
                         ["repaint", "--mesh", m, "-i", "gone.png"], ["repaint", "--mesh", m, "-i", m, "-o", m],
                         ["-m", "triposr", "-i", m, "--repaint"], ["mesh", "-m", "pixal3d", "-i", m, "--repaint"], ["rig", "--mesh", m, "--face", "+z"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_pinholes(self):
        original = Image.new("RGB", (200, 200), "white")
        cut = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        draw = ImageDraw.Draw(cut)
        draw.rectangle((20, 20, 180, 199), fill="red")
        draw.rectangle((50, 50, 54, 54), fill=(0, 0, 0, 0))
        draw.rectangle((90, 90, 130, 130), fill=(0, 0, 0, 0))
        path = self.root / "cut.png"
        cut.save(path)
        fill_pinholes(original, path)
        with Image.open(path) as image:
            self.assertEqual(image.getpixel((52, 52)), (255, 255, 255, 255))
            self.assertEqual([image.getpixel(p)[3] for p in ((110, 110), (5, 5))], [0, 0])

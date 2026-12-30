import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import local_3dgen as cli
import local_mesh as mesh


class MeshBackendTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / 'character image.png'
        self.output = self.root / 'out.glb'
        image = Image.new('RGBA', (8, 8), 'red')
        image.putpixel((0, 0), (0, 0, 0, 0))
        image.save(self.image)
        self.inputs = ['-i', str(self.image), '-o', str(self.output), '--no-auto-install']
        for name, result in [('platform.system', 'Darwin'), ('platform.machine', 'arm64'),
                             ('pixal_binary', 'trellis-cli'), ('pixal_weights', self.root),
                             ('checkout', self.root), ('trellis_weights', None), ('python_env', 'python')]:
            mock = patch('local_mesh.' + name, return_value=result)
            self.addCleanup(mock.stop)
            setattr(self, name.split('.')[-1], mock.start())

    def generate(self, cmd, **kwargs):
        if '--output' in cmd:
            Path(cmd[cmd.index('--output') + 1]).write_bytes(b'glTF\x02\0\0\0')
        return subprocess.CompletedProcess(cmd, 0)

    @patch('local_mesh.subprocess.run')
    def test_single_view_mesh(self, run):
        run.side_effect = self.generate
        cli.main(['mesh', '-m', 'pixal', *self.inputs, '--seed', '0'])
        cmd = run.call_args.args[0]
        self.assertIn('--no-texture', cmd)
        self.assertEqual(cmd[cmd.index('--seed') + 1], '0')
        self.assertFalse(Path(cmd[cmd.index('--sv-image') + 1]).exists())
        self.pixal_weights.assert_called_once_with('sv', False)
        self.assertTrue(self.output.is_file())

    @patch('local_mesh.subprocess.run')
    def test_four_views(self, run):
        run.side_effect = self.generate
        for index in range(4):
            (self.root / f'view{index}.png').write_bytes(self.image.read_bytes())
        self.image.unlink()
        cli.main(['-m', 'pixal3d', '--views', str(self.root), '--mesh-scale', '1', '-o', str(self.output)])
        self.pixal_weights.assert_called_once_with('mv', True)
        cmd = run.call_args.args[0]
        self.assertIn('--mesh-scale', cmd)
        self.assertNotIn('--no-texture', cmd)

    @patch('local_3dgen.run_rig')
    @patch('local_mesh.subprocess.run')
    def test_trellis_rig(self, run, rig):
        run.side_effect = self.generate
        cli.main(['generate', '-m', 'trellis.2', *self.inputs, '--rig', '--resolution', '768', '--steps', '9'])
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index('--steps') + 1], '9')
        self.assertNotIn('--no-cascade', cmd)
        self.trellis_weights.assert_called_once_with(768, False)
        rig.assert_called_once()
        self.assertEqual(rig.call_args.args[1], str(self.output))
        self.assertFalse(rig.call_args.args[0].exists())

    @patch('local_mesh.subprocess.run')
    def test_failed_backend_preserves_output(self, run):
        self.output.write_bytes(b'previous')
        run.side_effect = subprocess.CalledProcessError(1, 'trellis-cli')
        with self.assertRaises(SystemExit):
            cli.main(['-m', 'pixal3d', *self.inputs])
        self.assertEqual(self.output.read_bytes(), b'previous')

    def test_invalid_args_before_setup(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (['-m', 'pixal', '--views', str(self.root)],
                         ['-m', 'pixal', *self.inputs, '--steps', '8'],
                         ['-m', 'trellis2', *self.inputs, '--no-texture'],
                         ['-m', 'trellis2', *self.inputs, '-f', 'ply'],
                         ['preview', '-m', 'pixal', *self.inputs]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                    cli.main(args)
                self.assertEqual(exc.exception.code, 2)
        self.checkout.assert_not_called()
        self.pixal_binary.assert_not_called()

    def test_cache_incomplete(self):
        with patch('huggingface_hub.snapshot_download', return_value=self.root) as get:
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                mesh.snapshot('example/model', 'a', ['missing'], False)
            self.assertTrue(get.call_args.kwargs['local_files_only'])

    def test_bad_views_before_fetch(self):
        with self.assertRaisesRegex(ValueError, 'four views'):
            mesh.validate_views(self.root)
        for i in range(3):
            Image.new('RGB', (8, 8)).save(self.root / f'view-{i}.png')
        with self.assertRaisesRegex(ValueError, 'transparent'):
            mesh.validate_views(self.root)

    def test_alpha_preserved(self):
        dest = self.root / 'cutout.png'
        mesh.cutout(self.image, dest, False)
        with Image.open(dest) as result:
            self.assertEqual(result.getchannel('A').getextrema(), (0, 255))
        self.python_env.assert_not_called()

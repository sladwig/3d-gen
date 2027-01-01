from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import local_mesh as mesh


class EnvironmentTests(unittest.TestCase):
    def test_changed_pins_are_installed_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / '.venv/bin/python'
            python.parent.mkdir(parents=True)
            python.touch()
            (root / '.venv/.3d-gen-ready').touch()
            with self.assertRaisesRegex(ValueError, 'Missing environment'):
                mesh.python_env(root, ['a==1'], False)
            with patch('local_mesh.subprocess.run') as run:
                mesh.python_env(root, ['a==1', 'b<2'], True)
                self.assertEqual(run.call_args.args[0][-2:], ['a==1', 'b<2'])
                mesh.python_env(root, ['a==1', 'b<2'], False)
                self.assertEqual(run.call_count, 1)

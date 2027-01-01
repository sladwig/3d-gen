"""Turn a dense generated mesh into a light one: outer skin only, new topology, detail baked into textures."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

VERSION = "1.2.0"
URL = f"https://github.com/huxingyi/autoremesher/releases/download/{VERSION}/autoremesher-{VERSION}.dmg"
SHA256 = "4d3295fa2f87567e6b97a732afff511d82ec73a49825476038ce0997c641e9a7"


def blender():
    places = [os.getenv("BLENDER"), shutil.which("blender"), "/Applications/Blender.app/Contents/MacOS/Blender"]
    for place in places:
        if place and Path(place).is_file():
            return place
    raise ValueError("finish needs Blender 4.2 or newer (https://www.blender.org). Put it on PATH or set BLENDER.")


def remesher(install):
    """AutoRemesher, from AUTOREMESHER, PATH or our cache. Only its Mac build can be fetched automatically."""
    if explicit := os.getenv("AUTOREMESHER"):
        if not Path(explicit).is_file():
            raise ValueError(f"Missing AUTOREMESHER file {explicit}")
        return explicit
    if found := shutil.which("autoremesher"):
        return found
    home = Path.home() / ".cache/3d-gen/autoremesher" / VERSION
    binary = home / "autoremesher.app/Contents/MacOS/autoremesher"
    if binary.is_file():
        return str(binary)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Install AutoRemesher (https://github.com/huxingyi/autoremesher) and set AUTOREMESHER, or use --topology slim.")
    if not install:
        raise ValueError("Missing AutoRemesher. Run once without --no-auto-install, or use --topology slim.")
    print("[INFO] Downloading AutoRemesher (17 MB) ...", flush=True)
    home.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home.parent) as tmp:
        image, mount, staged = Path(tmp) / "app.dmg", Path(tmp) / "mount", Path(tmp) / "app"
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("AutoRemesher checksum mismatch. Download discarded.")
        image.write_bytes(data)
        mount.mkdir()
        staged.mkdir()
        subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-readonly", "-mountpoint", mount, image], check=True)
        try:
            shutil.copytree(mount / "autoremesher.app", staged / "autoremesher.app", symlinks=True)
        finally:
            subprocess.run(["hdiutil", "detach", "-quiet", mount], check=False)
        staged.replace(home)
    return str(binary)


def finish(source, output, faces=15000, texture=2048, topology="slim", install=True):
    source, output = Path(source).resolve(), Path(output)
    if not source.is_file():
        raise ValueError(f"Mesh not found: {source}")
    if source == output.resolve():
        raise ValueError("Choose a different output to preserve the input mesh.")
    program = blender()
    tool = remesher(install) if topology == "quads" else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp).resolve()
        staged, report = tmp / "finished.glb", tmp / "report.json"
        job = dict(source=str(source), output=str(staged), report=str(report), work=str(tmp),
                   faces=faces, texture=texture, remesher=tool)
        print(f"[INFO] Finishing with Blender ({topology}, about {faces} triangles) ...", flush=True)
        result = subprocess.run([program, "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                                 Path(__file__).with_name("finish_blender.py"), "--", json.dumps(job)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        facts = json.loads(report.read_text()) if report.is_file() else {}
        if result.returncode or not staged.is_file():
            raise ValueError(facts.get("error") or "Blender failed:\n" + "\n".join(result.stdout.splitlines()[-15:]))
        staged.replace(output)
    print(f"[INFO] {facts['before']} -> {facts['after']} triangles")
    return facts

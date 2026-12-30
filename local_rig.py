"""Local SkinTokens inference. Only public code and weights cross the network."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

REV = "42e815c5f9ab17ca19736e0ea62302a698302d48"
MODEL_REV = "79736cad0fd84de384d5eede659b4ebd24effe33"
MODEL_PATH = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
SHA256 = "f4e4706a11cfb520cdde65156a0358545e4fbf8f36237aca01ea5e79d5cb5692"


def executable(auto_install, device):
    if binary := shutil.which("skintokens"):
        return Path(binary)
    variant = "cuda" if device == "cuda" else "metal" if sys.platform == "darwin" else "cpu"
    root = Path.home() / ".cache" / "3d-gen" / REV / variant
    binary = root / "bin" / "skintokens"
    if not binary.is_file():
        if not auto_install:
            raise ValueError("Missing skintokens. Run once without --no-auto-install.")
        if not shutil.which("cargo"):
            raise ValueError("Install Rust with Cargo (https://rustup.rs) or put skintokens on PATH.")
        print(f"[INFO] Building SkinTokens ({variant}) with Cargo ...", flush=True)
        cmd = ["cargo", "install", "--locked", "--root", str(root), "--git",
               "https://github.com/chris-straka/skintokens", "--rev", REV, "skintokens"]
        if variant != "metal":
            cmd.append("--no-default-features")
        if variant == "cuda":
            cmd.extend(["--features", "cuda"])
        subprocess.run(cmd, check=True)
    return binary


def checkpoint(auto_install):
    if explicit := os.getenv("SKINTOKENS_CKPT"):
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise ValueError(f"Missing SKINTOKENS_CKPT file {path}")
        return path
    home = Path(os.getenv("SKINTOKENS_HOME", Path.home() / ".local/share/skintokens"))
    dest = home / "weights" / "grpo_1400.ckpt"
    hf = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    cache = Path(os.getenv("HF_HUB_CACHE", hf / "hub"))
    for path in (dest, cache / "models--VAST-AI--SkinTokens/snapshots" / MODEL_REV / MODEL_PATH):
        if path.is_file():
            return path
    if not auto_install:
        raise ValueError("Missing SkinTokens checkpoint. Run once without --no-auto-install.")
    print("[INFO] Downloading SkinTokens weights (1.1 GB) ...", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/VAST-AI/SkinTokens/resolve/{MODEL_REV}/{MODEL_PATH}"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / dest.name
        with urlopen(url, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024**2)
        with part.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError("SkinTokens checkpoint checksum mismatch. Download discarded.")
        part.replace(dest)
    return dest


def rig(source, output, args):
    source, output = Path(source).resolve(), Path(output)
    if not source.is_file():
        raise ValueError(f"Mesh not found: {source}")
    if source == output.resolve():
        raise ValueError("Choose a different output to preserve the input mesh.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if source.suffix.lower() != ".glb":
            import trimesh
            scene = trimesh.load_scene(source, process=False)
            source = Path(tmp) / "input.glb"
            scene.export(source)
        binary = executable(args.auto_install, args.device)
        env = dict(os.environ, SKINTOKENS_CKPT=str(checkpoint(args.auto_install)))
        if args.device:
            env["SKINTOKENS_DEVICE"] = "metal" if args.device == "mps" else args.device
        staged = Path(tmp) / "rigged.glb"
        report = Path(tmp) / "report.json"
        print(f"[INFO] Rigging locally with SkinTokens ({args.rig_class}) ...", flush=True)
        result = subprocess.run([binary, "rig", source, staged, "--class", args.rig_class,
                                 "--transfer", args.rig_transfer, "--seed", str(args.seed or 0),
                                 "--report", report], env=env)
        if result.returncode:
            details = json.loads(report.read_text()) if report.exists() else {}
            raise ValueError(details.get("reason", f"SkinTokens exited with code {result.returncode}"))
        staged.replace(output)

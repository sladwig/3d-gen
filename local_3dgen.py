#!/usr/bin/env python3
"""
local_3dgen.py — Run local AI text/image-to-3D generation.

Design goal: a low-level plumbing tool. It can run a
single stage explicitly, or the common "generate a usable 3D asset" path.

Commands:
  generate   Best complete asset the backend can produce (mesh + texture if supported)
  mesh       Geometry-focused generation
  texture    Texture an existing mesh where the backend supports it
  views      Draw back and side views of a front picture, for Pixal3D's --views
  finish     Slim a dense mesh and bake its detail into textures
  repaint    Paint the source pictures back onto a mesh made from them
  rig        Predict a skeleton and skin weights locally with SkinTokens
  animate    Add a motion described in words to a rigged character
  parts      Split a mesh into separate parts
  preview    Produce a simple preview artifact where supported

Supported local backends:
  makehuman        Parametric human → GLB with a built-in 17-joint skin
  pixal3d          Metal single-view or four-view image → GLB
  trellis2-mlx     Native MLX image → PBR GLB
  shape-e          OpenAI Shap-E via diffusers; text/image → mesh or GIF preview
  triposr          Stability AI TripoSR; image → mesh
  stable-fast-3d   Stability AI Stable Fast 3D; image → textured-ish GLB
  hunyuan3d-2      Tencent Hunyuan3D 2; image → mesh/texture
  hunyuan3d-mlx    Hunyuan3D-MLX wrapper; Apple Silicon shape + MLX paint

Notes:
  - Some 3D models publish weights on Hugging Face but use repo-specific Python
    packages instead of diffusers pipelines. This tool auto-installs those backend
    packages on first use unless --no-auto-install is passed.

Usage examples:
  uv run 3d-gen -m pixal3d -i character.png --rig -o character.glb
  uv run 3d-gen -m pixal3d -i character.png --draw-views --finish --repaint --rig -o character.glb
  uv run 3d-gen views -i character.png -o views/
  uv run 3d-gen finish --mesh dense.glb --faces 15000 -o light.glb
  uv run 3d-gen repaint --mesh light.glb --views views/ -o painted.glb
  uv run 3d-gen -m trellis2-mlx -i character.png --resolution 768 -o detailed.glb
  uv run 3d-gen rig --mesh character.glb -o character-rigged.glb
  uv run 3d-gen animate --mesh character-rigged.glb -p "a person walks forward" --loop --clip walk -o walking.glb
  uv run 3d-gen generate -m triposr -i character.png --rig -o character.glb

  # Common one-shot path; with Shap-E this creates a mesh-only asset.
  uv run 3d-gen generate -m shape-e -p "A low poly red dragon" -o dragon.ply

  # Backwards-compatible shorthand; command defaults to generate.
  uv run 3d-gen -m shape-e -p "A wooden chair" -o chair.obj

  # Explicit mesh stage.
  uv run 3d-gen mesh -m shape-e -p "A toy robot" -o robot.ply

  # Shap-E turntable/preview generation from prompt.
  uv run 3d-gen preview -m shape-e -p "A small castle" -o castle.gif

  # Fast image-to-mesh with TripoSR; backend package auto-installs on first use.
  uv run 3d-gen mesh -m triposr -i concept.png -o mesh.glb

  # Image-to-asset with Stable Fast 3D; backend package auto-installs on first use.
  uv run 3d-gen generate -m stable-fast-3d -i concept.png -o asset.glb

  # Hunyuan3D image-to-textured-asset; backend package auto-installs on first use.
  uv run 3d-gen generate -m hunyuan3d-2 -i concept.png -o asset.glb

  # Hunyuan3D explicit two-stage workflow.
  uv run 3d-gen mesh -m hunyuan3d-2 -i concept.png -o mesh.glb
  uv run 3d-gen texture -m hunyuan3d-2 --mesh mesh.glb -i concept.png -o textured.glb
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────────────────────

MODELS = {
    "shape-e": {
        "backend": "shape-e",
        "repo_t23d": "openai/shap-e",
        "repo_i23d": "openai/shap-e-img2img",
        "default_format": "ply",
        "default_frame_size": 256,
        "dtype": "float16",
        "supports_prompt": True,
        "supports_image": True,
        "supports_mesh": True,
        "supports_texture": False,
        "supports_preview": True,
        "complete_asset": "mesh-only",
        "note": "OpenAI Shap-E; local text/image-to-mesh baseline, no texture stage",
    },
    "triposr": {
        "backend": "triposr",
        "repo": "stabilityai/TripoSR",
        "install": "git+https://github.com/VAST-AI-Research/TripoSR.git",
        "default_format": "glb",
        "dtype": "float16",
        "supports_prompt": False,
        "supports_image": True,
        "supports_mesh": True,
        "supports_texture": False,
        "supports_preview": False,
        "complete_asset": "mesh-only",
        "note": "Stability AI TripoSR; fast image-to-mesh backend",
    },
    "stable-fast-3d": {
        "backend": "stable-fast-3d",
        "repo": "stabilityai/stable-fast-3d",
        "install": "git+https://github.com/Stability-AI/stable-fast-3d.git",
        "default_format": "glb",
        "dtype": "float16",
        "supports_prompt": False,
        "supports_image": True,
        "supports_mesh": True,
        "supports_texture": True,
        "supports_preview": False,
        "complete_asset": "mesh+material",
        "note": "Stability AI Stable Fast 3D; image-to-asset with material/texture outputs",
    },
    "hunyuan3d-mlx": {
        "backend": "hunyuan3d-mlx",
        "repo_git": "https://github.com/ZimengXiong/Hunyuan3D-MLX.git",
        "default_format": "glb",
        "dtype": "float16",
        "supports_prompt": False,
        "supports_image": True,
        "supports_mesh": True,
        "supports_texture": True,
        "supports_preview": False,
        "complete_asset": "mesh+texture",
        "note": "Apple Silicon Hunyuan3D wrapper; MPS shape + MLX paint in isolated uv project",
    },
    "hunyuan3d-2": {
        "backend": "hunyuan3d",
        "repo_shape": "tencent/Hunyuan3D-2",
        "repo_texture": "tencent/Hunyuan3D-2",
        "install": "git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git",
        "default_format": "glb",
        "dtype": "float16",
        "supports_prompt": False,
        "supports_image": True,
        "supports_mesh": True,
        "supports_texture": True,
        "supports_preview": False,
        "complete_asset": "mesh+texture",
        "note": "Tencent Hunyuan3D-2 via optional hy3dgen; image-to-mesh + texture",
    },
}

for name, note in {
    "pixal3d": "Metal, single image or four --views. Supports geometry-only export.",
    "trellis2-mlx": "Apple Silicon, textured GLB. Requires DINOv3 access.",
}.items():
    MODELS[name] = dict(backend=name, default_format="glb", supports_prompt=False,
                        supports_image=True, supports_mesh=True, supports_texture=False,
                        supports_preview=False, complete_asset="mesh+texture", note=note)

MODELS["makehuman"] = dict(
    backend="makehuman", default_format="glb", supports_prompt=False,
    supports_image=False, supports_mesh=True, supports_texture=False,
    supports_preview=False, complete_asset="mesh+skin",
    note="CPU, female or male body, built-in 17-joint rig, optional --mh-atlas",
)

MODEL_ALIASES = {
    "mh": "makehuman",
    "make-human": "makehuman",
    "pixal": "pixal3d",
    "pixal3d.cpp": "pixal3d",
    "trellis2mlx": "trellis2-mlx",
    "trellis2": "trellis2-mlx",
    "trellis.2": "trellis2-mlx",
    "shape-e": "shape-e",
    "shapee": "shape-e",
    "shap-e": "shape-e",
    "triposr": "triposr",
    "tripo-sr": "triposr",
    "tripo": "triposr",
    "tsr": "triposr",
    "stable-fast-3d": "stable-fast-3d",
    "sf3d": "stable-fast-3d",
    "stable-fast3d": "stable-fast-3d",
    "stablefast3d": "stable-fast-3d",
    "hunyuan3d-mlx": "hunyuan3d-mlx",
    "hy3d-mlx": "hunyuan3d-mlx",
    "mlx-hunyuan3d": "hunyuan3d-mlx",
    "hunyuan3d": "hunyuan3d-2",
    "hunyuan3d-2": "hunyuan3d-2",
    "hunyuan-3d": "hunyuan3d-2",
    "hunyuan-3d-2": "hunyuan3d-2",
    "hy3d": "hunyuan3d-2",
    "hy3d-2": "hunyuan3d-2",
}

MESH_FORMATS = {"ply", "obj", "glb", "gltf"}
PREVIEW_FORMATS = {"gif"}
OUTPUT_FORMATS = MESH_FORMATS | PREVIEW_FORMATS
COMMANDS = {"generate", "mesh", "texture", "preview", "rig", "views", "finish", "repaint", "animate", "parts"}


# ─────────────────────────────────────────────────────────────────────────────
# Generic helpers
# ─────────────────────────────────────────────────────────────────────────────

def require_torch():
    try:
        import torch
    except ModuleNotFoundError:
        sys.exit("[ERROR] Missing dependency: torch. Install project dependencies first with `uv sync`.")
    return torch


def auto_install_package(package_spec: str, package_label: str, args) -> None:
    if not getattr(args, "auto_install", True):
        sys.exit(
            f"[ERROR] Missing backend package for {package_label}. Re-run without --no-auto-install "
            "or install the backend package yourself."
        )
    print(f"[INFO] Backend package for {package_label} is missing; installing automatically ...")

    # uv-created environments do not necessarily contain pip, so prefer `uv pip`
    # when uv is available. Fall back to `python -m pip` for non-uv environments.
    commands = []
    uv_bin = shutil.which("uv")
    if uv_bin:
        commands.append([uv_bin, "pip", "install", package_spec])
    commands.append([sys.executable, "-m", "pip", "install", package_spec])

    errors = []
    for cmd in commands:
        try:
            subprocess.check_call(cmd)
            return
        except subprocess.CalledProcessError as exc:
            errors.append(f"{cmd}: exit {exc.returncode}")

    sys.exit(
        f"[ERROR] Failed to auto-install {package_label} backend. Tried:\n  "
        + "\n  ".join(errors)
    )


def import_or_auto_install(module_name: str, package_spec: str, package_label: str, args):
    try:
        return __import__(module_name, fromlist=["*"])
    except ModuleNotFoundError:
        auto_install_package(package_spec, package_label, args)
        try:
            return __import__(module_name, fromlist=["*"])
        except ModuleNotFoundError as exc:
            sys.exit(
                f"[ERROR] Installed {package_label} backend, but Python still cannot import `{module_name}`: {exc}"
            )


def detect_device(requested: str | None) -> str:
    torch = require_torch()
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_dtype(model_cfg: dict, device: str):
    torch = require_torch()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dt = dtype_map[model_cfg["dtype"]]
    if device == "cpu" and dt == torch.float16:
        print("[INFO] CPU detected: switching from float16 → float32 for compatibility")
        return torch.float32
    return dt


def normalize_model_name(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower().replace("_", "-")
    if not normalized:
        return None
    return MODEL_ALIASES.get(normalized, normalized if normalized in MODELS else None)


def load_image_pil(path: str):
    from PIL import Image
    return Image.open(path).convert("RGB")


def infer_format(output: str | None, explicit_format: str | None, model_cfg: dict, command: str) -> str:
    if explicit_format:
        return explicit_format.lower()
    if output:
        suffix = Path(output).suffix.lower().lstrip(".")
        if suffix in OUTPUT_FORMATS:
            return suffix
    if command == "preview":
        return "gif"
    return model_cfg["default_format"]


def output_filename(model: str, command: str, mode: str, fmt: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"3dgen_{model}_{command}_{mode}_{ts}.{fmt}"


def ensure_output_suffix(path: str, fmt: str) -> str:
    p = Path(path)
    if p.suffix:
        return str(p)
    return str(p.with_suffix(f".{fmt}"))


def make_generator(device: str, seed: int | None):
    if seed is None:
        return None
    torch = require_torch()
    gen_device = "cuda" if device == "cuda" else "cpu"
    return torch.Generator(device=gen_device).manual_seed(seed)


def export_mesh(mesh, out_path: str, output_format: str):
    """Export either a mesh object or copy an already-exported artifact path."""
    if isinstance(mesh, (str, Path)):
        shutil.copyfile(str(mesh), out_path)
        return
    if hasattr(mesh, "export") and output_format in {"glb", "gltf", "obj", "ply"}:
        mesh.export(out_path)
        return

    if output_format == "ply":
        from diffusers.utils import export_to_ply
        export_to_ply(mesh, out_path)
        return
    if output_format == "obj":
        from diffusers.utils import export_to_obj
        export_to_obj(mesh, out_path)
        return

    sys.exit(
        f"[ERROR] Cannot export this backend's mesh as .{output_format}. "
        "Try --format ply or --format obj, or use a backend that returns trimesh assets."
    )


def export_preview(frames, out_path: str):
    from diffusers.utils import export_to_gif
    export_to_gif(frames, out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Shap-E backend
# ─────────────────────────────────────────────────────────────────────────────

def load_shape_e_pipeline(model_cfg: dict, mode: str, dtype, device: str):
    from diffusers import ShapEPipeline, ShapEImg2ImgPipeline

    if mode == "i23d":
        pipe = ShapEImg2ImgPipeline.from_pretrained(model_cfg["repo_i23d"], torch_dtype=dtype)
    else:
        pipe = ShapEPipeline.from_pretrained(model_cfg["repo_t23d"], torch_dtype=dtype)
    pipe.to(device)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
        print("[INFO] Attention slicing enabled")
    return pipe


def run_shape_e(args, model_cfg: dict, mode: str, output_format: str, image):
    if args.command == "texture":
        sys.exit("[ERROR] shape-e does not support a separate texture stage.")
    if args.command == "generate" and args.with_texture:
        print("[WARN] shape-e cannot create a separate texture/material stage; generating mesh-only asset.")
    if output_format in {"glb", "gltf"}:
        print("[WARN] shape-e exports are best supported as .ply/.obj. Attempting mesh export may fail.")

    output_type = "pil" if args.command == "preview" or output_format == "gif" else "mesh"
    pipe = load_shape_e_pipeline(model_cfg, mode, args.dtype_resolved, args.device_resolved)
    kwargs = dict(
        prompt=args.prompt,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.steps,
        frame_size=args.frame_size,
        output_type=output_type,
    )
    generator = make_generator(args.device_resolved, args.seed)
    if generator is not None:
        kwargs["generator"] = generator
    if mode == "i23d":
        kwargs["image"] = image
    return pipe(**kwargs).images[0]


# ─────────────────────────────────────────────────────────────────────────────
# TripoSR backend (auto-installed from GitHub on first use)
# ─────────────────────────────────────────────────────────────────────────────

def run_triposr(args, model_cfg: dict, mode: str, output_format: str, image):
    if args.command in {"texture", "preview"}:
        sys.exit("[ERROR] triposr supports mesh/generate only; no texture or preview stage.")
    if not args.image:
        sys.exit("[ERROR] triposr is image-to-3D; pass --image.")
    if output_format == "gif":
        sys.exit("[ERROR] triposr outputs mesh assets, not .gif.")
    if args.with_texture:
        print("[WARN] triposr does not run a texture stage; generating mesh-only asset.")

    tsr_mod = import_or_auto_install("tsr.system", model_cfg["install"], "TripoSR", args)
    TSR = getattr(tsr_mod, "TSR")
    repo = args.repo or model_cfg["repo"]
    print(f"[INFO] Loading TripoSR weights from {repo} ...")
    try:
        model = TSR.from_pretrained(repo, config_name="config.yaml", weight_name="model.ckpt")
    except TypeError:
        model = TSR.from_pretrained(repo)
    if hasattr(model, "renderer") and hasattr(model.renderer, "set_chunk_size"):
        model.renderer.set_chunk_size(args.render_chunk_size)
    model.to(args.device_resolved)
    model.eval()

    print("[INFO] Running TripoSR reconstruction ...")
    try:
        scene_codes = model([image], device=args.device_resolved)
    except TypeError:
        scene_codes = model([image])
    try:
        meshes = model.extract_mesh(scene_codes, has_vertex_color=args.vertex_color, resolution=args.octree_resolution)
    except TypeError:
        meshes = model.extract_mesh(scene_codes, resolution=args.octree_resolution)
    return meshes[0] if isinstance(meshes, (list, tuple)) else meshes


# ─────────────────────────────────────────────────────────────────────────────
# Stable Fast 3D backend (auto-installed from GitHub on first use)
# ─────────────────────────────────────────────────────────────────────────────

def run_stable_fast_3d(args, model_cfg: dict, mode: str, output_format: str, image):
    if args.command in {"texture", "preview"}:
        sys.exit("[ERROR] stable-fast-3d supports generate/mesh from an image; no separate texture command here.")
    if not args.image:
        sys.exit("[ERROR] stable-fast-3d is image-to-3D; pass --image.")
    if output_format == "gif":
        sys.exit("[ERROR] stable-fast-3d outputs mesh assets, not .gif.")

    sf3d_mod = import_or_auto_install("sf3d.system", model_cfg["install"], "Stable Fast 3D", args)
    SF3D = getattr(sf3d_mod, "SF3D")
    repo = args.repo or model_cfg["repo"]
    print(f"[INFO] Loading Stable Fast 3D weights from {repo} ...")
    model = SF3D.from_pretrained(repo)
    model.to(args.device_resolved)
    model.eval()

    print("[INFO] Running Stable Fast 3D reconstruction ...")
    run_kwargs = {
        "bake_resolution": args.texture_resolution,
        "remesh": args.remesh,
        "vertex_count": args.vertex_count,
    }
    attempts = [
        lambda: model.run_image(image, **run_kwargs),
        lambda: model.run_image(image),
        lambda: model(image),
    ]
    last_error = None
    for attempt in attempts:
        try:
            result = attempt()
            if isinstance(result, tuple):
                return result[0]
            if isinstance(result, list):
                return result[0]
            if hasattr(result, "mesh"):
                return result.mesh
            return result
        except TypeError as exc:
            last_error = exc
    raise last_error


# ─────────────────────────────────────────────────────────────────────────────
# Hunyuan3D-MLX backend (isolated uv project; best Apple Silicon texture path)
# ─────────────────────────────────────────────────────────────────────────────

def ensure_metal_toolchain(args) -> None:
    """Hunyuan3D-MLX builds local Metal extensions; install Apple's toolchain if missing."""
    if sys.platform != "darwin":
        return
    if not shutil.which("xcrun") or not shutil.which("xcodebuild"):
        sys.exit("[ERROR] hunyuan3d-mlx requires Xcode Command Line Tools / Xcode on macOS.")

    probe = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-v"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    combined = (probe.stdout or "") + (probe.stderr or "")
    if probe.returncode == 0 and "missing Metal Toolchain" not in combined:
        return

    if not args.auto_install:
        sys.exit(
            "[ERROR] Apple's Metal Toolchain is missing. Install it with: "
            "xcodebuild -downloadComponent MetalToolchain"
        )

    print("[INFO] Apple's Metal Toolchain is missing; downloading it via xcodebuild ...")
    try:
        subprocess.check_call(["xcodebuild", "-downloadComponent", "MetalToolchain"])
    except subprocess.CalledProcessError as exc:
        sys.exit(
            "[ERROR] Failed to download Apple's Metal Toolchain automatically. "
            "Run `xcodebuild -downloadComponent MetalToolchain` and retry. "
            f"Underlying error: {exc}"
        )


def ensure_hunyuan_mlx_project(args, model_cfg: dict) -> Path:
    root = Path.cwd() / ".backends" / "Hunyuan3D-MLX"
    uv_bin = shutil.which("uv")
    if not uv_bin:
        sys.exit("[ERROR] hunyuan3d-mlx requires `uv` to manage its Python 3.14 backend environment.")
    ensure_metal_toolchain(args)
    if not root.exists():
        if not args.auto_install:
            sys.exit(f"[ERROR] Missing Hunyuan3D-MLX backend at {root}; re-run without --no-auto-install.")
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Cloning Hunyuan3D-MLX backend into {root} ...")
        subprocess.check_call(["git", "clone", "--depth", "1", model_cfg["repo_git"], str(root)])
    if not (root / ".venv").exists():
        if not args.auto_install:
            sys.exit(f"[ERROR] Hunyuan3D-MLX backend env is missing at {root}/.venv; re-run without --no-auto-install.")
        print("[INFO] Setting up Hunyuan3D-MLX backend env (uv may install Python 3.14) ...")
        subprocess.check_call([uv_bin, "sync"], cwd=root)
    return root


def run_hunyuan3d_mlx(args, model_cfg: dict, mode: str, output_format: str, image):
    if output_format not in {"glb", "gltf"}:
        sys.exit("[ERROR] hunyuan3d-mlx currently exports .glb/.gltf assets; use -o asset.glb.")
    if args.prompt and not args.image and args.command != "texture":
        sys.exit("[ERROR] hunyuan3d-mlx is image-to-3D; pass --image.")
    if args.command == "preview":
        sys.exit("[ERROR] hunyuan3d-mlx preview is not implemented here.")
    if args.device_resolved not in {"mps", "cpu"}:
        print("[WARN] hunyuan3d-mlx is intended for Apple Silicon; continuing anyway.")

    root = ensure_hunyuan_mlx_project(args, model_cfg)
    uv_bin = shutil.which("uv") or "uv"
    tmp = Path(tempfile.mkdtemp(prefix="3dgen-hymlx-"))
    image_arg = []
    if args.image:
        image_arg = ["--image", str(Path(args.image).resolve())]

    base = [uv_bin, "run", "python", "main.py"]
    if args.command == "mesh" or (args.command == "generate" and not args.with_texture):
        out = tmp / "shape.glb"
        cmd = base + [
            "shape", *image_arg,
            "--output", str(out),
            "--shape-preset", args.hymlx_shape_preset,
            "--shape-steps", str(args.steps),
            "--shape-octree-resolution", str(args.octree_resolution),
        ]
    elif args.command == "texture":
        if not args.mesh:
            sys.exit("[ERROR] texture requires --mesh PATH.")
        out = tmp / "paint.glb"
        cmd = base + [
            "paint", *image_arg,
            "--mesh", str(Path(args.mesh).resolve()),
            "--output", str(out),
            "--paint-preset", args.hymlx_paint_preset,
            "--paint-diffusion-backend", args.hymlx_paint_backend,
            "--paint-render-size", str(args.texture_resolution),
            "--paint-texture-size", str(args.texture_resolution),
        ]
    else:
        out_dir = tmp / "full"
        out = out_dir / "paint.glb"
        cmd = base + [
            "full", *image_arg,
            "--output-dir", str(out_dir),
            "--shape-preset", args.hymlx_shape_preset,
            "--shape-steps", str(args.steps),
            "--shape-octree-resolution", str(args.octree_resolution),
            "--paint-preset", args.hymlx_paint_preset,
            "--paint-diffusion-backend", args.hymlx_paint_backend,
            "--paint-render-size", str(args.texture_resolution),
            "--paint-texture-size", str(args.texture_resolution),
        ]
    print("[INFO] Running Hunyuan3D-MLX backend command ...")
    subprocess.check_call(cmd, cwd=root)
    if not out.exists():
        sys.exit(f"[ERROR] Hunyuan3D-MLX completed but expected output was not found: {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Hunyuan3D backend (auto-installed from GitHub on first use)
# ─────────────────────────────────────────────────────────────────────────────

def explain_hunyuan_install_and_exit(args=None, model_cfg=None):
    if args is not None and model_cfg is not None:
        auto_install_package(model_cfg["install"], "Hunyuan3D", args)
        return
    sys.exit("[ERROR] Hunyuan3D backend package `hy3dgen` is missing.")


def load_hunyuan_shape_pipeline(args, model_cfg: dict):
    try:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    except ModuleNotFoundError:
        explain_hunyuan_install_and_exit(args, model_cfg)
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    repo = args.repo or model_cfg["repo_shape"]
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        repo,
        device=args.device_resolved,
        dtype=args.dtype_resolved,
    )
    if hasattr(pipe, "to"):
        pipe.to(args.device_resolved)
    return pipe


def ensure_hunyuan_texture_runtime(args, model_cfg: dict):
    """Hunyuan3D's texture pipeline depends on a CUDA-only rasterizer extension."""
    if args.device_resolved != "cuda":
        raise RuntimeError(
            "Hunyuan3D texture generation requires the CUDA-only `custom_rasterizer` extension. "
            f"Current device is `{args.device_resolved}`; falling back to mesh-only is required on this machine."
        )
    try:
        import custom_rasterizer  # noqa: F401
        return
    except ModuleNotFoundError:
        package = model_cfg["install"] + "#subdirectory=hy3dgen/texgen/custom_rasterizer"
        auto_install_package(package, "Hunyuan3D custom_rasterizer", args)


def load_hunyuan_texture_pipeline(args, model_cfg: dict):
    ensure_hunyuan_texture_runtime(args, model_cfg)
    try:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
    except ModuleNotFoundError:
        explain_hunyuan_install_and_exit(args, model_cfg)
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

    repo = args.texture_repo or args.repo or model_cfg["repo_texture"]
    try:
        pipe = Hunyuan3DPaintPipeline.from_pretrained(repo)
    except TypeError:
        # Some hy3dgen versions expose a parameterless constructor.
        pipe = Hunyuan3DPaintPipeline(repo)
    if hasattr(pipe, "to"):
        pipe.to(args.device_resolved)
    return pipe


def load_mesh_for_hunyuan(path: str):
    try:
        import trimesh
    except ModuleNotFoundError:
        sys.exit("[ERROR] Loading existing meshes for Hunyuan texture requires `trimesh`. Run `uv sync`.")
    return trimesh.load(path, force="mesh")


def call_hunyuan_shape(pipe, args, image):
    kwargs = {
        "image": image,
        "num_inference_steps": args.steps,
        "octree_resolution": args.octree_resolution,
    }
    if args.seed is not None:
        kwargs["seed"] = args.seed
    if args.guidance_scale is not None:
        kwargs["guidance_scale"] = args.guidance_scale
    if args.mc_level is not None:
        kwargs["mc_level"] = args.mc_level

    result = pipe(**kwargs)
    if isinstance(result, (list, tuple)):
        return result[0]
    if hasattr(result, "meshes"):
        return result.meshes[0]
    return result


def call_hunyuan_texture(pipe, args, mesh, image):
    # hy3dgen texture APIs have changed across releases. Try the common call
    # shapes in a narrow order rather than pinning to one version.
    attempts = [
        lambda: pipe(mesh, image=image),
        lambda: pipe(mesh=mesh, image=image),
        lambda: pipe(mesh, image),
    ]
    last_error = None
    for attempt in attempts:
        try:
            result = attempt()
            if isinstance(result, (list, tuple)):
                return result[0]
            if hasattr(result, "meshes"):
                return result.meshes[0]
            return result
        except TypeError as exc:
            last_error = exc
    raise last_error


def run_hunyuan3d(args, model_cfg: dict, mode: str, output_format: str, image):
    if args.prompt and not args.image and args.command != "texture":
        sys.exit("[ERROR] hunyuan3d-2 is image-to-3D in this wrapper; pass --image. Prompt-only can be added later via image-gen.")
    if args.command == "preview":
        sys.exit("[ERROR] hunyuan3d-2 preview is not implemented here yet. Generate a .glb and preview it in Blender/viewer.")
    if output_format not in MESH_FORMATS:
        sys.exit(f"[ERROR] hunyuan3d-2 outputs mesh assets, not .{output_format}.")

    mesh = None
    if args.command == "texture":
        if not args.mesh:
            sys.exit("[ERROR] texture command requires --mesh PATH.")
        if not args.image:
            sys.exit("[ERROR] Hunyuan3D texture command requires --image as texture condition/reference.")
        mesh = load_mesh_for_hunyuan(args.mesh)
    else:
        shape_pipe = load_hunyuan_shape_pipeline(args, model_cfg)
        mesh = call_hunyuan_shape(shape_pipe, args, image)

    should_texture = args.command in {"generate", "texture"} and args.with_texture
    if should_texture:
        print("[INFO] Running Hunyuan3D texture stage ...")
        try:
            tex_pipe = load_hunyuan_texture_pipeline(args, model_cfg)
            mesh = call_hunyuan_texture(tex_pipe, args, mesh, image)
        except RuntimeError as exc:
            if args.command == "texture":
                sys.exit(f"[ERROR] {exc}")
            print(f"[WARN] {exc}")
            print("[WARN] Saving the generated mesh without texture instead.")
    elif args.command == "generate":
        print("[INFO] --no-texture selected; generating mesh-only asset.")

    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--model", "-m", required=False, help=model_help_text())
    p.add_argument("--prompt", "-p", required=False, help="Text prompt describing the 3D asset")
    p.add_argument("--image", "-i", default=None, help="Input/reference image for image-to-3D or texture conditioning")
    p.add_argument("--mesh", default=None, help="Input mesh for texture, finish, repaint, rig, animate or parts")
    p.add_argument("--rig", action="store_true", help="Rig the generated mesh and export a skinned GLB")
    p.add_argument("--rig-class", choices=["humanoid", "quadruped", "custom"], default="humanoid",
                   help="SkinTokens skeleton class (default humanoid)")
    p.add_argument("--rig-transfer", choices=["straight", "surface", "facing"], default="straight",
                   help="Skin weight transfer method (default straight)")
    p.add_argument("--draw-views", action="store_true", help="Pixal3D: draw the back and sides from --image first, then build from all four")
    p.add_argument("--views-model", help="Local FLUX.2 klein 4B directory for drawing views (default: the Hugging Face model)")
    p.add_argument("--finish", action="store_true", help="Slim the generated mesh and bake its detail, before any rigging")
    p.add_argument("--repaint", action="store_true", help="Pixal3D: paint the input pictures back onto the mesh, after finishing and before rigging")
    p.add_argument("--face", choices=["-z", "+z"], help="repaint: where the mesh looks, in glTF axes (default -z, as Pixal3D makes them)")
    p.add_argument("--faces", type=int, help="Triangle count after finishing (default 15000)")
    p.add_argument("--topology", choices=["slim", "quads"], help="finish: slim keeps small parts (default), quads makes an even grid")
    p.add_argument("--detail", choices=["fine", "medium", "coarse"], help="parts: how finely to split (default medium)")
    p.add_argument("--seconds", type=float, help="animate: length of the clip (default 4, at most 10)")
    p.add_argument("--clip", help="animate: name of the clip (default: from the prompt)")
    p.add_argument("--loop", action="store_true", help="animate: cut the clip so that its end leads back into its start")
    p.add_argument("--in-place", action="store_true", help="animate: leave out the distance walked, for games that move the figure themselves")
    p.add_argument("--format", "-f", choices=sorted(OUTPUT_FORMATS), default=None, help="Output format")
    p.add_argument("--output", "-o", default=None, help="Output file path")
    p.add_argument("--mh-body", choices=["female", "male"], help="MakeHuman adult preset (default female)")
    p.add_argument("--mh-height", type=float, help="MakeHuman height in metres (default: the preset's native scale)")
    p.add_argument("--mh-atlas", type=Path, help="MakeHuman body UV texture, e.g. a PNG or JPEG")
    p.add_argument("--views", help="Pixal3D directory with four transparent views in front, right, back, left order")
    p.add_argument("--mesh-scale", type=float, help="Pixal3D four-view projection scale (positive)")
    p.add_argument("--resolution", type=int, choices=[512, 768, 1024], help="TRELLIS.2 MLX resolution (default 512)")
    p.add_argument("--target-faces", type=int, help="TRELLIS.2 MLX face budget (default 200000)")
    p.add_argument("--steps", type=int, help="Inference steps (TRELLIS.2 defaults to 12, Pixal3D uses fixed settings, others 64)")
    p.add_argument("--guidance-scale", type=float, default=15.0, dest="guidance_scale", help="Guidance scale")
    p.add_argument("--frame-size", type=int, default=None, help="Shap-E render frame size")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"], help="Force a specific device")
    p.add_argument("--repo", default=None, help="Override backend/model repository")
    p.add_argument("--texture-repo", default=None, help="Override texture model repository")
    p.add_argument("--octree-resolution", type=int, default=256, help="Mesh extraction resolution for supported backends")
    p.add_argument("--mc-level", type=float, default=None, help="Hunyuan3D marching-cubes level")
    p.add_argument("--texture-resolution", type=int, default=None, help="Texture bake resolution for supported backends (default 1024, finish 2048)")
    p.add_argument("--vertex-color", action="store_true", help="Ask supported mesh backends for vertex colors")
    p.add_argument("--render-chunk-size", type=int, default=8192, help="TripoSR renderer chunk size")
    p.add_argument("--remesh", default="none", choices=["none", "triangle", "quad"], help="Stable Fast 3D remesh mode")
    p.add_argument("--vertex-count", type=int, default=-1, help="Stable Fast 3D target vertex count (-1 = backend default)")
    p.add_argument("--hymlx-shape-preset", default="2.0-turbo", help="Hunyuan3D-MLX shape preset")
    p.add_argument("--hymlx-paint-preset", default="2.0-turbo", help="Hunyuan3D-MLX paint preset")
    p.add_argument("--hymlx-paint-backend", default="mlx", choices=["mlx", "pytorch"], help="Hunyuan3D-MLX paint diffusion backend")
    p.add_argument("--texture", dest="with_texture", action="store_true", default=None, help="Request texture/material stage")
    p.add_argument("--no-texture", dest="with_texture", action="store_false", help="Skip texture/material stage")
    p.add_argument("--auto-install", dest="auto_install", action="store_true", default=True, help="Auto-install repo-specific backend packages when missing")
    p.add_argument("--no-auto-install", dest="auto_install", action="store_false", help="Do not auto-install backend packages")


def model_help_text() -> str:
    canonical = ", ".join(MODELS.keys())
    return f"Model to use. Canonical names: {canonical}. Common aliases like shap-e and hy3d also work."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="3d-gen",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(__doc__),
    )
    add_common_args(p)
    p.add_argument("--list-models", action="store_true", help="Print available models and exit")
    p.add_argument("command", nargs="?", choices=sorted(COMMANDS), help="Operation to run; defaults to generate")
    return p


def normalize_argv(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backwards-compatible shorthand: `3d-gen -m shape-e ...` means generate.
    if argv and argv[0] in COMMANDS:
        command = argv.pop(0)
        argv.append(command)
    return argv


def list_models():
    print("\nAvailable models:\n")
    for name, cfg in MODELS.items():
        caps = []
        if cfg["supports_prompt"]:
            caps.append("prompt")
        if cfg["supports_image"]:
            caps.append("image")
        if cfg["supports_mesh"]:
            caps.append("mesh")
        if cfg["supports_texture"]:
            caps.append("texture")
        if cfg["supports_preview"]:
            caps.append("preview")
        print(f"  {name:<14} {cfg['complete_asset']:<12} {', '.join(caps):<28} {cfg['note']}")
    print("\nPictures: views -i FILE -o DIR   Finishing: finish --mesh FILE or append --finish to generation")
    print("Repainting: repaint --mesh FILE with -i FILE or --views DIR, or append --repaint to Pixal3D")
    print("Parts: parts --mesh FILE.glb --detail fine|medium|coarse")
    print("Motion: animate --mesh RIGGED.glb -p \"a person waves\"")
    print("Local rigging: skintokens (rig --mesh FILE or append --rig to generation)")
    print("\nCommon aliases:")
    print("  shap-e, shapee                 -> shape-e")
    print("  triposr, tripo-sr, tripo, tsr  -> triposr")
    print("  sf3d, stablefast3d             -> stable-fast-3d")
    print("  hy3d-mlx, mlx-hunyuan3d        -> hunyuan3d-mlx")
    print("  hy3d, hy3d-2, hunyuan3d        -> hunyuan3d-2")
    print()


def validate_args(parser, args, model_cfg: dict, output_format: str):
    if args.command in {None, "generate"}:
        args.command = "generate"
    if args.command in {"generate", "mesh", "preview"}:
        if not args.prompt and not args.image:
            parser.error("--prompt/-p or --image/-i is required.")
    if args.command == "texture" and not args.mesh:
        parser.error("texture requires --mesh PATH.")
    if args.command == "preview" and output_format not in PREVIEW_FORMATS:
        parser.error("preview currently outputs --format gif only.")
    if args.command != "preview" and output_format in PREVIEW_FORMATS:
        parser.error("--format gif is only valid with the preview command.")
    if args.command == "texture" and not model_cfg["supports_texture"]:
        parser.error(f"{args.model} does not support texture stage.")


def run_rig(source, output, args):
    from local_rig import rig
    try:
        rig(source, output, args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] Rigging failed: {exc}")
    print(f"[OK]  Rigged GLB saved → {output}")


def run_finish(source, output, args):
    from local_finish import finish
    try:
        finish(source, output, args.faces or 15000, args.finish_texture, args.topology or "slim", args.auto_install)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] Finishing failed: {exc}")
    print(f"[OK]  Finished GLB saved → {output}")


def run_views(directory, args):
    from local_views import draw
    try:
        draw(args.image, directory, args.auto_install, args.seed, args.views_model)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] Drawing views failed: {exc}")
    print(f"[OK]  Four views saved → {directory}")


def run_repaint(source, output, args):
    from local_repaint import repaint
    try:
        repaint(source, args.views or args.image, output, args.face or "-z", args.auto_install)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] Repainting failed: {exc}")
    print(f"[OK]  Repainted GLB saved → {output}")


def run_parts(parser, args):
    from local_parts import split
    if not args.mesh or Path(args.mesh).suffix.lower() != ".glb":
        parser.error("parts requires --mesh PATH (.glb).")
    if args.model or args.image or args.prompt or args.rig or args.finish or args.repaint:
        parser.error("parts only splits an existing mesh.")
    if args.format not in (None, "glb") or Path(args.output or "").suffix.lower() not in ("", ".glb"):
        parser.error("parts requires .glb output.")
    level = args.detail or "medium"
    output = ensure_output_suffix(args.output, "glb") if args.output else output_filename("sampart3d", "parts", level, "glb")
    try:
        split(args.mesh, output, level, args.auto_install)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] Splitting failed: {exc}")
    print(f"[OK]  Parts saved → {output}")


def run_animate(parser, args):
    from local_animate import animate
    if not args.mesh or Path(args.mesh).suffix.lower() != ".glb" or not (args.prompt or "").strip():
        parser.error("animate requires --mesh PATH (a rigged .glb) and --prompt.")
    if args.model or args.image or args.rig or args.finish or args.repaint:
        parser.error("animate only adds a motion to a rigged mesh.")
    if args.format not in (None, "glb") or Path(args.output or "").suffix.lower() not in ("", ".glb"):
        parser.error("animate requires .glb output.")
    seconds = 4. if args.seconds is None else args.seconds
    if not 1 <= seconds <= 10:
        parser.error("--seconds must be between 1 and 10.")
    if args.seed is not None and not 0 <= args.seed < 2**64:
        parser.error("Use an unsigned 64-bit seed.")
    output = ensure_output_suffix(args.output, "glb") if args.output else output_filename("kimodo", "animate", "text", "glb")
    # The clip is added to the file, so writing over the input is fine: nothing is lost.
    try:
        animate(args.mesh, args.prompt.strip(), output, seconds, args.seed, args.clip, args.loop, args.in_place, args.auto_install)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] Animating failed: {exc}")
    print(f"[OK]  Animated GLB saved → {output}")


def after_generation(source, output, args):
    """The steps after generation, in the only order that works: finishing drops a skeleton and makes the texture to paint on."""
    steps = [step for wanted, step in ((args.finish, run_finish), (args.repaint, run_repaint), (args.rig, run_rig)) if wanted]
    with tempfile.TemporaryDirectory() as tmp:
        for i, step in enumerate(steps):
            made = output if step is steps[-1] else Path(tmp) / f"step-{i}.glb"
            step(source, made, args)
            source = made


def run_native_mesh(parser, args):
    from local_mesh import generate, PIXAL
    pixal = args.model == PIXAL
    if args.command not in ("generate", "mesh") or args.prompt or args.mesh:
        parser.error(f"{args.model} accepts image input for generate or mesh only.")
    if args.format not in (None, "glb") or Path(args.output or "").suffix.lower() not in ("", ".glb"):
        parser.error(f"{args.model} requires GLB output.")
    if args.draw_views:
        if not pixal or args.views or not args.image:
            parser.error("--draw-views requires Pixal3D and --image, without --views.")
        if args.mesh_scale is None:
            args.mesh_scale = 1.0
    elif args.views:
        if not pixal or args.image or not Path(args.views).is_dir():
            parser.error("--views requires Pixal3D and an existing directory, without --image.")
        if args.mesh_scale is None and not (Path(args.views) / "transforms.json").is_file():
            parser.error("Supply --mesh-scale for four views without transforms.json.")
    if not args.views and (not args.image or not Path(args.image).is_file()):
        parser.error(f"{args.model} requires an existing --image file.")
    if args.mesh_scale is not None and (not (args.views or args.draw_views) or not 0 < args.mesh_scale < float("inf")):
        parser.error("--mesh-scale requires --views and a positive finite value.")
    if pixal and any(v is not None for v in (args.steps, args.resolution, args.target_faces)):
        parser.error("Pixal3D uses a fixed 1024 pipeline. Drop --steps, --resolution and --target-faces.")
    if not pixal and args.with_texture is False:
        parser.error("TRELLIS.2 MLX always exports textured GLB.")
    if args.with_texture is None:
        args.with_texture = not pixal or args.command == "generate"
    args.steps = 12 if args.steps is None else args.steps
    args.resolution = args.resolution or 512
    args.target_faces = 200000 if args.target_faces is None else args.target_faces
    if args.steps < 1 or args.target_faces < 0 or args.texture_resolution < 1:
        parser.error("Use positive steps and texture resolution, and a nonnegative face budget.")
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error("Use a seed between 0 and 2147483647.")
    output = ensure_output_suffix(args.output or output_filename(args.model, args.command, "i23d", "glb"), "glb")
    if args.image and Path(output).resolve() == Path(args.image).resolve():
        parser.error("Choose a different output to preserve the input image.")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if args.draw_views:
                args.views = str(Path(tmp) / "views")
                run_views(args.views, args)
            if args.rig or args.finish or args.repaint:
                source = Path(tmp) / "mesh.glb"
                generate(args, source)
                return after_generation(source, output, args)
            generate(args, output)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[ERROR] {args.model}: {exc}")
    print(f"[OK]  3D artifact saved → {output}")


def run_makehuman(parser, args):
    from local_makehuman import generate

    if args.command not in ("generate", "mesh") or args.prompt or args.image or args.mesh or args.views:
        parser.error("MakeHuman generates a body from --mh-body and --mh-height. Use --mh-atlas for a UV texture.")
    if args.format not in (None, "glb") or Path(args.output or "").suffix.lower() not in ("", ".glb"):
        parser.error("MakeHuman requires .glb output.")
    if args.mh_height is not None and not 0 < args.mh_height < float("inf"):
        parser.error("--mh-height must be a positive finite height in metres.")
    if args.rig_class != "humanoid" or args.rig_transfer != "straight":
        parser.error("MakeHuman uses its own humanoid skin. SkinTokens options do not apply.")
    if args.mh_atlas and (args.command == "mesh" or args.with_texture is False):
        parser.error("Use generate with --mh-atlas to include a texture.")
    if args.with_texture and not args.mh_atlas:
        parser.error("MakeHuman textures require --mh-atlas.")
    body = args.mh_body or "female"
    dest = Path(ensure_output_suffix(args.output, "glb") if args.output else
                output_filename("makehuman", args.command, body, "glb"))
    if args.mh_atlas and args.mh_atlas.resolve() == dest.resolve():
        parser.error("Choose a different output to preserve the atlas.")
    try:
        data = generate(body, args.mh_height, args.mh_atlas, args.auto_install)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    except (OSError, ValueError) as exc:
        sys.exit(f"[ERROR] MakeHuman: {exc}")
    print(f"[INFO] Saved MakeHuman {body} with 17 joints to {dest}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(normalize_argv(argv))

    if args.list_models:
        list_models()
        sys.exit(0)

    if args.command is None:
        args.command = "generate"

    if args.faces is not None and args.faces < 100:
        parser.error("--faces must be at least 100.")
    if args.texture_resolution is not None and args.texture_resolution < 1:
        parser.error("--texture-resolution must be positive.")
    if (args.faces or args.topology) and not (args.finish or args.command == "finish"):
        parser.error("--faces and --topology require finish or --finish.")
    if args.views_model and not (args.draw_views or args.command == "views"):
        parser.error("--views-model requires views or --draw-views.")
    if args.face and not (args.repaint or args.command == "repaint"):
        parser.error("--face requires repaint or --repaint.")
    if args.repaint and (normalize_model_name(args.model) != "pixal3d" or args.with_texture is False or args.command == "mesh"):
        parser.error("--repaint requires -m pixal3d with textures. For an existing mesh use the repaint command.")
    if args.draw_views and normalize_model_name(args.model) != "pixal3d":
        parser.error("--draw-views requires -m pixal3d.")
    args.finish_texture = args.texture_resolution or 2048
    args.texture_resolution = args.texture_resolution or 1024

    if args.command == "parts":
        return run_parts(parser, args)
    if args.detail:
        parser.error("--detail requires parts.")
    if args.command == "animate":
        return run_animate(parser, args)
    if args.seconds is not None or args.clip or args.loop or args.in_place:
        parser.error("--seconds, --clip, --loop and --in-place require animate.")

    if args.command == "views":
        if not args.image or not Path(args.image).is_file() or not args.output:
            parser.error("views requires an existing --image and an --output directory.")
        if args.model or args.rig or args.finish or args.repaint or args.mesh:
            parser.error("views only draws pictures. Use generate -m pixal3d --draw-views to go on to a mesh.")
        return run_views(args.output, args)

    if normalize_model_name(args.model) == "makehuman":
        if args.finish:
            parser.error("MakeHuman bodies are light already. Drop --finish.")
        return run_makehuman(parser, args)
    if any(v is not None for v in (args.mh_body, args.mh_height, args.mh_atlas)):
        parser.error("--mh-body, --mh-height and --mh-atlas require -m makehuman.")

    if args.command in ("rig", "finish", "repaint") or args.rig or args.finish or args.repaint:
        if args.command == "preview":
            parser.error("--rig, --finish and --repaint require a mesh-producing command.")
        if args.format not in (None, "glb") or Path(args.output or "").suffix.lower() not in ("", ".glb"):
            parser.error("Rigging, finishing and repainting require .glb output.")
        if args.seed is not None and not 0 <= args.seed < 2**64:
            parser.error("Rigging requires an unsigned 64-bit seed.")
        args.format = "glb"
        destination = ensure_output_suffix(args.output, "glb") if args.output else None
        if args.mesh and destination and Path(args.mesh).resolve() == Path(destination).resolve():
            parser.error("Choose a different output to preserve the input mesh.")
        if args.command == "finish":
            if not args.mesh or Path(args.mesh).suffix.lower() not in (".glb", ".obj", ".ply"):
                parser.error("finish requires --mesh PATH (.glb, .obj or .ply).")
            if args.model:
                parser.error("finish works on an existing mesh. Omit --model.")
            args.finish = True
            return after_generation(args.mesh, destination or output_filename("mesh", "finish", args.topology or "slim", "glb"), args)
        if args.command == "repaint":
            if not args.mesh or Path(args.mesh).suffix.lower() != ".glb":
                parser.error("repaint requires --mesh PATH (.glb).")
            if args.model or args.finish:
                parser.error("repaint works on an existing mesh. Omit --model and finish first.")
            if bool(args.image) == bool(args.views):
                parser.error("repaint requires either --image with the front picture or --views with all four.")
            if not (Path(args.image).is_file() if args.image else Path(args.views).is_dir()):
                parser.error(f"Not found: {args.image or args.views}")
            args.repaint = True
            return after_generation(args.mesh, destination or output_filename("mesh", "repaint", "pictures", "glb"), args)
        if args.command == "rig":
            if not args.mesh or Path(args.mesh).suffix.lower() not in (".glb", ".obj", ".ply"):
                parser.error("rig requires --mesh PATH (.glb, .obj or .ply).")
            if args.model and args.model != "skintokens":
                parser.error("rig uses skintokens. Omit --model or use --model skintokens.")
            output = destination or output_filename("skintokens", "rig", args.rig_class, "glb")
            return run_rig(args.mesh, output, args)

    if not args.model:
        parser.error("--model/-m is required for generation, texture and preview.")

    args.model = normalize_model_name(args.model)
    if args.model is None:
        parser.error(f"Unknown model. Use one of: {', '.join(MODELS.keys())}.")

    model_cfg = MODELS[args.model]
    if args.model in {"pixal3d", "trellis2-mlx"}:
        return run_native_mesh(parser, args)
    if any(v is not None for v in (args.views, args.mesh_scale, args.resolution, args.target_faces)):
        parser.error("Use --views/--mesh-scale with Pixal3D and --resolution/--target-faces with TRELLIS.2 MLX.")
    if args.steps is None:
        args.steps = 64

    # Default texture behavior: generate/texture try to make complete assets when supported.
    if args.with_texture is None:
        args.with_texture = bool(model_cfg["supports_texture"] and args.command in {"generate", "texture"})

    output_format = infer_format(args.output, args.format, model_cfg, args.command)
    validate_args(parser, args, model_cfg, output_format)

    image = None
    mode = "t23d"
    if args.image:
        if not Path(args.image).exists():
            sys.exit(f"[ERROR] Image not found: {args.image}")
        image = load_image_pil(args.image)
        mode = "i23d"
        print(f"[INFO] Image input: {args.image}")
    else:
        print("[INFO] Prompt-only input")

    args.frame_size = args.frame_size or model_cfg.get("default_frame_size", 256)
    args.device_resolved = detect_device(args.device)
    args.dtype_resolved = get_dtype(model_cfg, args.device_resolved)

    if args.model == "hunyuan3d-2" and args.with_texture and args.device_resolved != "cuda":
        if args.command == "texture":
            sys.exit(
                "[ERROR] Hunyuan3D texture generation requires CUDA because upstream uses "
                "a CUDA-only custom_rasterizer extension. This machine is using "
                f"{args.device_resolved}."
            )
        print(
            "[WARN] Hunyuan3D texture generation requires CUDA-only custom_rasterizer; "
            f"current device is {args.device_resolved}. Continuing mesh-only."
        )
        args.with_texture = False

    print(f"[INFO] Command: {args.command}")
    print(f"[INFO] Device:  {args.device_resolved}")
    print(f"[INFO] Model:   {args.model} ({mode})")
    print(f"[INFO] Output:  .{output_format}, {args.steps} steps, texture={args.with_texture}")
    print(f"[INFO] dtype:   {args.dtype_resolved}")

    print("[INFO] Loading/running backend ...")
    try:
        if model_cfg["backend"] == "shape-e":
            artifact = run_shape_e(args, model_cfg, mode, "ply" if args.rig or args.finish else output_format, image)
        elif model_cfg["backend"] == "triposr":
            artifact = run_triposr(args, model_cfg, mode, output_format, image)
        elif model_cfg["backend"] == "stable-fast-3d":
            artifact = run_stable_fast_3d(args, model_cfg, mode, output_format, image)
        elif model_cfg["backend"] == "hunyuan3d-mlx":
            artifact = run_hunyuan3d_mlx(args, model_cfg, mode, output_format, image)
        elif model_cfg["backend"] == "hunyuan3d":
            artifact = run_hunyuan3d(args, model_cfg, mode, output_format, image)
        else:
            sys.exit(f"[ERROR] Unsupported backend: {model_cfg['backend']}")
    except ModuleNotFoundError as exc:
        sys.exit(f"[ERROR] Missing dependency: {exc.name}. Install project dependencies first with `uv sync` or backend docs.")

    out_path = ensure_output_suffix(args.output or output_filename(args.model, args.command, mode, output_format), output_format)
    if args.rig or args.finish:
        with tempfile.TemporaryDirectory() as tmp:
            # Diffusers Shap-E exposes a PLY exporter, not a GLB exporter.
            fmt = "ply" if args.model == "shape-e" else "glb"
            source = Path(tmp) / f"mesh.{fmt}"
            export_mesh(artifact, str(source), fmt)
            return after_generation(source, out_path, args)
    if output_format in PREVIEW_FORMATS:
        export_preview(artifact, out_path)
    else:
        export_mesh(artifact, out_path, output_format)
    print(f"[OK]  3D artifact saved → {out_path}")


if __name__ == "__main__":
    main()

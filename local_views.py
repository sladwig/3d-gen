"""Draw the missing sides of a character from one front picture, with FLUX.2 klein on MLX."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from PIL import Image

from local_mesh import cutout

MFLUX = "mflux==0.24.0"
MODEL = "flux2-klein-4b"
FRAME = (768, 992)
SIDE = 1024
FILL = 0.84

KEEP = ("Keep the same subject, proportions, clothes, colors, materials, art style, pose, size and position in the frame. "
        "Standing still, every foot flat on the ground. Whole figure visible, eye-level straight-on camera, plain pure white background, no shadow, no text.")
# Pixal3D's second camera stands on the subject's own left, so the face points to the left edge of that picture.
# Directions name picture edges: "left side" is ambiguous and gets mirrored.
VIEWS = {
    "02-right": "Show this exact subject in a strict side profile, turned 90 degrees, the nose and toes pointing to the left "
                "edge of the picture. Only the near side of the body is visible.",
    "03-back": "Show this exact subject from directly behind, a back view turned 180 degrees. We see the back of the head "
               "and the back of the body, no face.",
    "04-left": "Show this exact subject in a strict side profile, turned 90 degrees, the nose and toes pointing to the right "
               "edge of the picture. Only the near side of the body is visible.",
}


def painter(install):
    if binary := shutil.which("mflux-generate-flux2-edit"):
        return [binary]
    if not install:
        raise ValueError("Missing mflux. Run once without --no-auto-install, or `uv tool install mflux`.")
    if not shutil.which("uv"):
        raise ValueError("Drawing views needs mflux or uv on PATH.")
    return ["uv", "tool", "run", "--from", MFLUX, "mflux-generate-flux2-edit"]


def trimmed(path):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    # Faint matte noise far from the subject must not widen its box.
    box = rgba.getchannel("A").point(lambda a: 255 if a > 24 else 0).getbbox()
    if not box:
        raise ValueError(f"Nothing left of {Path(path).name} after removing its background.")
    return rgba.crop(box)


def fit(image, size, width, height):
    """Centre the image on a canvas of `size`, inside width x height."""
    scale = min(width / image.width, height / image.height)
    small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    canvas.paste(small, ((size[0] - small.width) // 2, (size[1] - small.height) // 2))
    return canvas


def same_scale(pictures):
    """Square frames in which the subject is equally tall everywhere and the widest view still fits."""
    widest = max(p.width / p.height for p in pictures.values())
    height = SIDE * FILL / max(1, widest)
    return {name: fit(p, (SIDE, SIDE), SIDE, height) for name, p in pictures.items()}


def draw(source, directory, install=True, seed=None, model=None):
    """Write 01-front, 02-right, 03-back and 04-left as transparent PNGs, ready for --views."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Drawing views requires Apple Silicon.")
    directory = Path(directory)
    names = ["01-front", *VIEWS]
    taken = [n for n in names if (directory / f"{n}.png").exists()]
    if taken:
        raise ValueError(f"{directory} already holds {taken[0]}.png. Choose another directory, or remove the views to redraw.")
    # Pixal3D reads every picture in the directory.
    if directory.is_dir() and any(p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tga"} for p in directory.iterdir()):
        raise ValueError(f"{directory} holds other pictures. Choose an empty directory.")
    command = painter(install)
    model = model or MODEL
    choice = ["--model", model] if model == MODEL else ["--model", model, "--base-model", MODEL]
    env = dict(os.environ) if install else dict(os.environ, HF_HUB_OFFLINE="1")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cutout(source, tmp / "front-cut.png", install)
        pictures = {"01-front": trimmed(tmp / "front-cut.png")}
        front = Image.new("RGB", FRAME, "white")
        figure = fit(pictures["01-front"], FRAME, FRAME[0] * .94, FRAME[1] * .9)
        front.paste(figure, mask=figure.getchannel("A"))
        front.save(tmp / "front.png")
        for name, prompt in VIEWS.items():
            print(f"[INFO] Drawing {name} ...", flush=True)
            drawn = tmp / f"{name}.png"
            # Four-bit weights and low-RAM mode peak near 10 GB. The defaults take 16.
            subprocess.run([*command, *choice, "--image-paths", tmp / "front.png", "--prompt", f"{prompt} {KEEP}",
                            "--width", str(FRAME[0]), "--height", str(FRAME[1]), "--quantize", "4", "--low-ram",
                            "--steps", "4", "--seed", str(42 if seed is None else seed), "--no-exif", "--output", drawn],
                           check=True, env=env, stdin=subprocess.DEVNULL)
            cutout(drawn, tmp / f"{name}-cut.png", install)
            pictures[name] = trimmed(tmp / f"{name}-cut.png")
        directory.mkdir(parents=True, exist_ok=True)
        for name, picture in same_scale(pictures).items():
            picture.save(directory / f"{name}.png")
    return directory

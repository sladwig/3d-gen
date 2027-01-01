"""Isolated Pixal3D.cpp and TRELLIS.2 MLX image-to-GLB adapters."""
import os
from pathlib import Path
import platform
import json
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageOps

PIXAL = 'pixal3d'
TRELLIS = 'trellis2-mlx'
SOURCES = {
    PIXAL: ('raven38/pixal3d.cpp', '142105033299568be2e889f55a4f36cef3723e7b'),
    TRELLIS: ('lyonsno/trellis2mlx', '449bfbc011401fe03d684a01f0b1068bfe8f6ceb'),
}
PIXAL_MODELS = {
    'sv': ('raven38/pixal3d-sv-q8_0-v1', '46d399ac986f45a0d7f5b1ca5058614d8729a131'),
    'mv': ('raven38/pixal3d-q8_0-v1', '1c4f4bdddb5fef1dc5efa512d4b88e899b10bd91'),
}
# Left alone, the resolver may take a numba beta together with a numpy it cannot work with.
REMBG = ['rembg[cpu]==2.0.76', 'numba==0.62.1', 'numpy==2.3.5']
DINO = 'facebook/dinov3-vitl16-pretrain-lvd1689m'


def checkout(model, install):
    return fetch(*SOURCES[model], install)


def fetch(repo, rev, install):
    """A pinned copy of a repository with its submodules."""
    root = Path.cwd() / '.backends' / repo.split('/')[1]
    if not root.exists():
        if not install:
            raise ValueError(f'Missing {root}. Run once without --no-auto-install.')
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            dest = Path(tmp) / 'source'
            subprocess.run(['git', 'init', '-q', dest], check=True)
            subprocess.run(['git', 'fetch', '--depth=1', f'https://github.com/{repo}.git', rev],
                           cwd=dest, check=True)
            subprocess.run(['git', 'checkout', '--detach', 'FETCH_HEAD'], cwd=dest, check=True)
            subprocess.run(['git', 'submodule', 'update', '--init', '--recursive', '--depth=1'], cwd=dest, check=True)
            dest.rename(root)
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    if actual != rev:
        raise ValueError(f'{root} is at {actual}, expected {rev}. Move it aside to install the pinned version.')
    return root


def pixal_binary(install):
    root = checkout(PIXAL, install)
    build = root / 'build'
    binary = build / 'trellis-cli'
    if not binary.is_file():
        if not install:
            raise ValueError('Missing Pixal3D build. Run once without --no-auto-install.')
        subprocess.run(['cmake', '-S', root, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
                        '-DGGML_METAL=ON'], check=True)
        subprocess.run(['cmake', '--build', build, '--target', 'trellis-cli', '-j', '6'], check=True)
    return binary


def python_env(root, packages, install):
    python = root / '.venv/bin/python'
    marker = root / '.venv/.3d-gen-ready'
    # The marker names what was installed, so that a changed pin reaches environments made before it.
    wanted = '\n'.join(packages)
    if not marker.exists() or marker.read_text() != wanted or not python.exists():
        if not install:
            raise ValueError(f'Missing environment in {root}. Run once without --no-auto-install.')
        root.mkdir(parents=True, exist_ok=True)
        if not python.exists():
            subprocess.run(['uv', 'venv', '--python', '3.12', '.venv'], cwd=root, check=True)
        subprocess.run(['uv', 'pip', 'install', '--python', python, *packages], cwd=root, check=True)
        marker.write_text(wanted)
    return python


def snapshot(repo, rev, files, install, cache=None):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError
    print(f'[INFO] Checking {repo} ...', flush=True)
    try:
        path = Path(snapshot_download(repo, revision=rev, allow_patterns=files, cache_dir=cache,
                                     local_files_only=not install, max_workers=3))
    except GatedRepoError as exc:
        raise ValueError(f'Access required for https://huggingface.co/{repo}. Request access and sign in with hf auth login.') from exc
    except (LocalEntryNotFoundError, HfHubHTTPError) as exc:
        raise ValueError(f'Cannot load {repo}. Check your cache, network and model access. {exc}') from exc
    missing = [name for name in files if not (path / name).is_file()]
    if missing:
        raise ValueError(f'Incomplete {repo} cache. Missing {", ".join(missing)}. Retry without --no-auto-install.')
    return path


def pixal_weights(variant, install):
    files = ['dinov3.gguf', 'pixal3d_naf.gguf', 'ss_dec.gguf', 'shape_dec.gguf', 'tex_dec.gguf']
    files += [f'pixal3d_{flow}_{variant}.gguf' for flow in
              ('shape_flow_512', 'shape_flow_1024', 'ss_flow', 'tex_flow_1024')]
    return snapshot(*PIXAL_MODELS[variant], files, install)


def trellis_weights(resolution, install):
    # generate.py reads these exact snapshot paths, independently of HF_HOME.
    cache = Path.home() / '.cache/huggingface/hub'
    dino = cache / f'models--{DINO.replace("/", "--")}/snapshots'
    if not any(dino.glob('*/model.safetensors')):
        snapshot(DINO, 'ea8dc2863c51be0a264bab82070e3e8836b02d51', ['model.safetensors'], install, cache)
    names = ['ss_flow_img_dit_1_3B_64_bf16', 'slat_flow_img2shape_dit_1_3B_512_bf16',
             'slat_flow_imgshape2tex_dit_1_3B_512_bf16', 'shape_dec_next_dc_f16c32_fp16',
             'tex_dec_next_dc_f16c32_fp16']
    if resolution > 512:
        names.append('slat_flow_img2shape_dit_1_3B_1024_bf16')
    snapshot('microsoft/TRELLIS.2-4B', 'af44b45f2e35a493886929c6d786e563ec68364d',
             [f'ckpts/{name}.safetensors' for name in names], install, cache)
    snapshot('microsoft/TRELLIS-image-large', '25e0d31ffbebe4b5a97464dd851910efc3002d96',
             ['ckpts/ss_dec_conv3d_16l8_fp16.safetensors'], install, cache)


def fill_pinholes(original, path):
    """Background removal takes the white of an eye for background. Give small enclosed holes back, keep large ones such as
    the gap between arm and body."""
    with Image.open(path) as image:
        cut = image.convert('RGBA')
    # 0 is a hole or outside, 255 the subject. The added border joins everything outside.
    solid = ImageOps.expand(cut.getchannel('A').point(lambda a: 255 if a > 200 else 0), 1, 0)
    size = solid.histogram()[255]
    ImageDraw.floodfill(solid, (0, 0), 128)
    fill = Image.new('L', solid.size, 0)
    while box := solid.point(lambda v: 255 if v == 0 else 0).getbbox():
        row = solid.crop((box[0], box[1], box[2], box[1] + 1))
        spot = (box[0] + row.tobytes().index(0), box[1])
        ImageDraw.floodfill(solid, spot, 64)
        hole = solid.point(lambda v: 255 if v == 64 else 0)
        if hole.histogram()[255] < size * .003:
            fill.paste(255, mask=hole)
        solid.paste(128, mask=hole)
    fill = fill.crop((1, 1, 1 + cut.width, 1 + cut.height))
    cut.paste(original.convert('RGBA'), mask=fill)
    cut.save(path)


def cutout(source, dest, install):
    with Image.open(source) as image:
        rgba = ImageOps.exif_transpose(image).convert('RGBA')
    lo, hi = rgba.getchannel('A').getextrema()
    if hi == 0:
        raise ValueError('Input is entirely transparent.')
    if lo < 250:
        rgba.save(dest)
        return
    weights = Path(os.environ.get('U2NET_HOME', Path.home() / '.u2net')) / 'u2net.onnx'
    if not install and not weights.is_file():
        raise ValueError('Use a transparent PNG or enable auto-install for background removal.')
    python = python_env(Path.cwd() / '.backends/rembg', REMBG, install)
    original = rgba.convert('RGB')
    original.save(dest)
    subprocess.run([python, '-c', 'from rembg import remove; from pathlib import Path; import sys; '
                    'p=Path(sys.argv[1]); p.write_bytes(remove(p.read_bytes()))', dest], check=True)
    fill_pinholes(original, dest)


def validate_views(directory):
    root = Path(directory)
    metadata = root / 'transforms.json'
    if metadata.is_file():
        try:
            frames = json.loads(metadata.read_text())['frames']
            images = [root / frame['file_path'] for frame in frames]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Invalid transforms.json. Expected frames with file_path entries.') from exc
    else:
        images = [p for p in root.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tga'}]
    if len(images) != 4:
        raise ValueError(f'Pixal3D expects four views. Found {len(images)}.')
    for path in images:
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Each view must be inside the views directory.')
        with Image.open(path) as image:
            lo, hi = image.convert('RGBA').getchannel('A').getextrema()
            if lo >= 250 or hi == 0:
                raise ValueError(f'Use a transparent cutout for each view. Check {path}.')


def generate(args, output):
    if platform.system() != 'Darwin' or platform.machine() != 'arm64' or args.device not in (None, 'mps'):
        raise ValueError('This adapter requires Apple Silicon and Metal (--device mps).')
    install = args.auto_install
    seed = str(42 if args.seed is None else args.seed)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp).resolve() / 'model.glb'
        if args.model == PIXAL:
            if args.views:
                validate_views(args.views)
                inputs = ['--views', Path(args.views).resolve(), '--pixal3d-weights', 'mv']
                if args.mesh_scale is not None:
                    inputs += ['--mesh-scale', str(args.mesh_scale)]
            else:
                image = dest.with_name('cutout.png')
                cutout(args.image, image, install)
                inputs = ['--sv-image', image]
            binary = pixal_binary(install)
            weights = pixal_weights('mv' if args.views else 'sv', install)
            cmd = [binary, *inputs, '--models', weights, '--seed', seed, '--res', '1024',
                   '--require-gpu', '--atlas', str(args.texture_resolution), '--webp', 'off', '--output', dest]
            if not args.with_texture:
                cmd.append('--no-texture')
        else:
            root = checkout(TRELLIS, install)
            python = python_env(root, ['.'], install)
            trellis_weights(args.resolution, install)
            image = dest.with_name('cutout.png')
            cutout(args.image, image, install)
            # The upstream default creates a rembg session even for transparent images.
            subprocess.run([python, '-c', 'from trellmlx.preprocess import preprocess_image_with_provenance as prepare; '
                            'import sys; prepare(sys.argv[1]).image.save(sys.argv[1])', image], cwd=root, check=True)
            cmd = [python, root / 'generate.py', '--image', image, '--output', dest, '--no-rembg',
                   '--steps', str(args.steps), '--seed', seed, '--texture-size', str(args.texture_resolution),
                   '--target-faces', str(args.target_faces), '--simplify-first', '--no-hole-fill',
                   '--repair-exterior-surface', '--resolution', str(args.resolution)]
            if args.resolution == 512:
                cmd.append('--no-cascade')
        print(f'[INFO] Running {args.model} locally ...', flush=True)
        subprocess.run(cmd, check=True, cwd=dest.parent)
        with dest.open('rb') as f:
            if f.read(8) != b'glTF\x02\x00\x00\x00':
                raise ValueError('Backend did not produce a GLB 2.0 file.')
        dest.replace(output)

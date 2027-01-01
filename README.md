# 3d-gen

One command line for local 3D generation and rigging: turn an image or a prompt into a mesh, and give a mesh a skeleton. Models run on your own machine.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Git. Backends fetch their own code and weights on first use, several gigabytes for the larger ones.

```sh
uv sync
uv run 3d-gen --list-models
```

Pixal3D, TRELLIS.2 MLX and Hunyuan3D-MLX need Apple Silicon. Large models can fill memory and swap: start with low resolutions.

## Use

Run `uv run 3d-gen --list-models` for generation backends. Rig an existing mesh without loading a generation model, or add `--rig` to a mesh-producing command.

```sh
uv run 3d-gen rig --mesh character.glb -o character-rigged.glb
uv run 3d-gen rig --mesh dog.obj --rig-class quadruped --seed 7 -o dog.glb
uv run 3d-gen generate -m triposr -i character.png --rig -o character.glb
```

## From one picture to a light, rigged character

```sh
uv run 3d-gen -m pixal3d -i character.png --draw-views --finish --repaint --rig -o character.glb
```

Or step by step, which lets you look at each result and repeat only what went wrong:

```sh
uv run 3d-gen views -i character.png -o views/
uv run 3d-gen -m pixal3d --views views/ --mesh-scale 1.0 -o dense.glb
uv run 3d-gen finish --mesh dense.glb --faces 15000 -o light.glb
uv run 3d-gen repaint --mesh light.glb --views views/ -o painted.glb
uv run 3d-gen rig --mesh painted.glb -o rigged.glb
uv run 3d-gen animate --mesh rigged.glb -p "a person walks forward" --loop --clip walk -o walking.glb
```

### Drawing the missing views

`views` draws the back and both sides of a front picture with [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) through [mflux](https://github.com/mflux-community/mflux), removes the backgrounds and brings all four to one scale. Apple Silicon only. The first use downloads about 5 GB. `--views-model DIR` uses a local copy of the model instead.

Look at the pictures before going on. The sides are drawn separately and can disagree about pockets, straps and arms. Redraw with another `--seed`, or replace a picture with one of your own. In `02-right.png` the face points to the left edge of the picture, in `04-left.png` to the right edge.

### Finishing

`finish` turns a dense generated mesh into a light one. It wraps a new closed surface around the outside, so that inner walls and tangles stay behind, slims it, and bakes color, roughness, metalness and relief into fresh textures. It needs [Blender](https://www.blender.org) 4.2 or newer on PATH, in `/Applications` or named by `BLENDER`.

- `--faces` is the triangle count, default 15000. `--texture-resolution` is the texture size, default 2048 here.
- `--topology slim`, the default, keeps small parts such as fingers and ears. `--topology quads` makes an even grid with [AutoRemesher](https://github.com/huxingyi/autoremesher), which suits plain shapes and loses thin ones. The Mac build is downloaded on first use. Elsewhere set `AUTOREMESHER`. The triangle count is then only approximate, and the GLB still holds triangles.
- Gaps narrower than about 1/500 of the height are closed. Parts that nearly touch can grow together.
- Bodies become solid. Deep hollows with a narrow opening are closed too, such as the inside of a bottle or high up under a skirt.
- Finish before rigging. A mesh that already has a skeleton is refused.

### Repainting

Generated textures are plain: faces lose their expression and colors drift. `repaint` lays the pictures the mesh was made from back onto it. Only the color texture changes, so it also works on a mesh that already has a skeleton. It needs no GPU and no Blender.

```sh
uv run 3d-gen repaint --mesh light.glb --views views/ -o painted.glb
uv run 3d-gen repaint --mesh light.glb -i front.png -o painted.glb
```

- The front picture wins where it saw the surface, the others fill in. What no picture shows keeps its generated color, corrected towards the pictures.
- Paint that would land on a part of another color, such as shirt on an arm that hangs differently in a side view, is left out.
- Light and shadow in the pictures become part of the texture. Evenly lit pictures give the best results.
- Side views whose arms hang differently from the front can leave a faint shadow of a hand on the clothes.
- The mesh must stand upright. Pixal3D's meshes look towards -z. For one that looks towards +z, as glTF recommends, add `--face +z`.

### Animating

`animate` turns a description into a motion with [Kimodo](https://github.com/nv-tlabs/kimodo) and adds it to a rigged GLB as an animation clip. Run it again on its own output to collect several clips in one file.

```sh
uv run 3d-gen animate --mesh rigged.glb -p "a person walks forward" --loop --in-place --clip walk -o moving.glb
uv run 3d-gen animate --mesh moving.glb -p "a person waves with the right hand" --seconds 3 --clip wave -o moving.glb
```

- It needs a humanoid skeleton with Mixamo names, as `rig` makes them. MakeHuman bodies and quadrupeds are not supported.
- Describe one person and what they do. `--seconds` is the length, 1 to 10, default 4. Try another `--seed` if you do not like the result.
- `--loop` cuts out the stretch that repeats best and leads its end back into its start. `--in-place` leaves out the distance walked.
- Fingers, faces, hair and loose clothes do not move by themselves. Feet can slide a little when the legs have other proportions than the model's.
- The first use builds [kimodo.cpp](https://github.com/localai-org/kimodo.cpp) with CMake and downloads about 5.5 GB. It runs on the CPU.
- The motion model has the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Its text encoder is made from Meta Llama 3 and keeps [those terms](https://www.llama.com/llama3/license/).

### Splitting into parts

`parts` splits a model into pieces such as hat, sleeves and shoes, so that a game can hide, swap or tint them. It uses [SAMPart3D](https://github.com/Pointcept/SAMPart3D) through its [Apple Silicon port](https://github.com/AssetFurnace/sampart3d-mac).

```sh
uv run 3d-gen parts --mesh rigged.glb --detail medium -o parts.glb
```

- `--detail` is `fine`, `medium` or `coarse`. All three are computed at once and kept, so trying another one is quick.
- Each part becomes a node named `part-00`, `part-01` and so on, the largest first. Textures, bones and animation clips stay.
- Parts follow what looks separate, so a hat may stay with the head, or a shirt with the skirt. Expect several minutes and up to 16 GB of memory.
- The parts are cut out of one surface. They are open where they were joined, and nothing is modelled underneath.
- The first use downloads about 3 GB. Backbone and port have the MIT licence, [SAM](https://huggingface.co/facebook/sam-vit-huge) has Apache 2.0.

## MakeHuman

Generate a human locally on CPU with a compact 17-joint skeleton and body weights. The default female body uses the preset's native scale and rest pose. Both presets include a skin automatically, so adding `--rig` keeps the built-in skeleton. Use SkinTokens for existing meshes.

```sh
uv run 3d-gen generate -m makehuman -o character.glb
uv run 3d-gen generate -m mh --mh-body male --mh-height 1.80 -o tall.glb
uv run 3d-gen generate -m mh --mh-atlas body.png -o textured.glb
```

- `--mh-body` selects the female or male adult morph. `--mh-height` sets the standing height in metres and places the feet at ground level.
- `--mh-atlas` embeds an image laid out for the MakeHuman base UVs. A photo or character sheet needs to be projected onto these UVs first. Without an atlas the body has a neutral material. The export includes the body alone. Hair, eyeballs, clothing meshes and animation clips are separate assets.
- The first run downloads the [pinned MakeHuman CC0 assets](https://github.com/makehumancommunity/makehuman/tree/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data) for the selected preset and verifies SHA-256 checksums. Set `MAKEHUMAN_CACHE` to override `~/.cache/3d-gen/makehuman`. Use `uv run --offline 3d-gen generate -m mh --no-auto-install` for cached use. No GPU, account or artwork upload is required.

## SkinTokens

The first rig builds a [pinned Rust CLI](https://github.com/chris-straka/skintokens/tree/42e815c5f9ab17ca19736e0ea62302a698302d48) with Cargo and downloads the [official checkpoint](https://huggingface.co/VAST-AI/SkinTokens) (1.1 GB, SHA-256 verified on download). Install Rust and platform build tools first, or provide a compatible `skintokens` executable on PATH. The binary is GPL-3.0-only and the weights are MIT. See [upstream provenance](https://github.com/chris-straka/skintokens/blob/42e815c5f9ab17ca19736e0ea62302a698302d48/PROVENANCE.md).

Inference is local. No mesh or artwork is uploaded. After setup, use `uv run --offline 3d-gen rig --no-auto-install --mesh character.glb -o ready.glb`. The binary cache lives under `~/.cache/3d-gen`. The checkpoint defaults to `~/.local/share/skintokens/weights/grpo_1400.ckpt`. Set `SKINTOKENS_CKPT` for an existing file or `SKINTOKENS_HOME` to relocate the weights directory.

- Prefer a self-contained, uncompressed GLB with one upright subject, separated limbs and no props. OBJ and PLY pass through trimesh and may lose material detail. Output is always GLB. An existing skin and animation clips are discarded in the new file. The source stays intact.
- The default humanoid mode checks for a recognizable body and gives core joints Mixamo names. Extra joints can have generic names. Quadruped and custom modes skip the humanoid naming check. Inspect bends before retargeting. The output contains a skeleton and skin weights, without motion clips.
- Use `--seed` to try another prediction. The rig seed defaults to 0. For a chained command the supplied seed is shared with generation. Try `--rig-transfer surface` if nearby limbs pull each other. The default `straight` uses spatial proximity. `facing` also considers surface orientation.
- macOS builds with Metal. `--device mps` selects Metal explicitly. `--device cpu` selects CPU inference. On Linux the default build is CPU and `--device cuda` requires the CUDA toolkit. Only the Apple Silicon path was exercised here.

Run `uv run python -m unittest discover -s tests` for offline tests. Set `RIG_TEST_GLB` to a static humanoid GLB to include real inference with cached weights.

## Apple Silicon image-to-3D

Run from the project directory. Both adapters pin their upstream source in `.backends/` and keep model weights in the Hugging Face cache. Use `--no-auto-install` after setup to require cached software and weights. The first run needs Git and uv. Pixal3D also needs CMake and Apple build tools. Images are processed locally. Use transparent PNGs to skip background removal. Opaque single images use a local rembg environment and a U²-Net download on first use.

### Pixal3D

```sh
uv run 3d-gen -m pixal3d -i front.png -o character.glb
uv run 3d-gen mesh -m pixal3d -i front.png -o geometry.glb
uv run 3d-gen -m pixal3d --views views/ --mesh-scale 1.0 -o turntable.glb
uv run 3d-gen -m pixal3d -i front.png --rig -o character-rigged.glb
```

[Pixal3D.cpp](https://github.com/raven38/pixal3d.cpp) runs the Metal 1024 cascade with fixed sampling settings. `generate` exports a textured GLB. `mesh` skips texture generation. `--texture-resolution` controls the atlas size, default 1024. The [single-view weights](https://huggingface.co/raven38/pixal3d-sv-q8_0-v1) are about 8.1 GB. The encoder has DINOv3 terms. The [four-view weights](https://huggingface.co/raven38/pixal3d-q8_0-v1) download separately only when requested.

For `--views`, supply four transparent cutouts in natural filename order, e.g. `01-front.png`, `02-right.png`, `03-back.png`, `04-left.png`. Keep framing consistent. `--mesh-scale` is a positive camera projection parameter. The example uses 1.0. Alternatively supply the upstream `transforms.json` with four frames, camera poses, field of view and mesh scale. With a three-view sheet, use one cropped view or supply the missing fourth view.

### TRELLIS.2 MLX

```sh
uv run 3d-gen -m trellis2-mlx -i front.png --steps 8 -o preview.glb
uv run 3d-gen -m trellis2-mlx -i front.png --resolution 768 --target-faces 300000 --texture-resolution 2048 -o detailed.glb
```

The [MLX port](https://github.com/lyonsno/trellis2mlx) requires [Meta DINOv3 access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). Request access through Hugging Face and authenticate locally with `uv run hf auth login` if needed. The adapter checks this model before fetching the required Microsoft checkpoints. The pinned port looks under `~/.cache/huggingface/hub`. It always produces a textured GLB. The default 512 pass uses 12 steps and a 200,000-face target. `--resolution 768` and `--resolution 1024` enable the high-resolution cascade. Use `--target-faces 0` to disable simplification.

Both backends support `--seed` and `--rig`. For expensive runs, save the static GLB first and run `rig` separately so that changes to the skeleton do not require new geometry inference. Only the final GLB is retained by a chained run.

## Licence

The code in this repository is under the [MIT licence](LICENSE). It contains no model weights or backend code. Each backend and its weights come from their own authors under their own terms, some of which restrict commercial use. Check them before using the results.

"""Paint the source pictures back onto a textured GLB. Everything but its color texture stays as it is, bones included."""
import io
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image

from local_glb import Glb
from local_mesh import cutout, validate_views

# Pixal3D's turntable: a long lens, 20 degrees wide, about three figure heights away.
LENS = 1 / math.tan(math.radians(10))
AWAY = 3.12 / .9
SIDE = 1024
# Which way the picture's right edge and the camera lie, in glTF axes, for a face towards -z as Pixal3D makes them.
CAMERAS = {
    "front": ((-1, 0, 0), (0, 0, -1)),
    "right": ((0, 0, 1), (-1, 0, 0)),
    "back": ((1, 0, 0), (0, 0, 1)),
    "left": ((0, 0, -1), (1, 0, 0)),
}


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ drawing triangles

def cover(corners, width, height, loose=0.):
    """Which pixels each triangle covers: triangle number, pixel number and the shares of its three corners, in batches."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    low = np.floor(corners.min(1) - .5 - loose).astype(int)
    span = np.maximum(1, np.ceil(corners.max(1) - .5 + loose).astype(int) - low + 1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = np.abs(area) > 1e-9
    # Triangles of similar size are drawn together.
    size = 2 ** np.ceil(np.log2(span)).astype(int)
    for w, h in np.unique(size[good], axis=0):
        some = np.flatnonzero(good & (size[:, 0] == w) & (size[:, 1] == h))
        gx, gy = [g.ravel() for g in np.meshgrid(np.arange(w), np.arange(h))]
        for part in np.array_split(some, max(1, len(some) * w * h // 4_000_000)):
            x, y = low[part, 0, None] + gx, low[part, 1, None] + gy
            px, py = x + .5, y + .5
            A, B, C, whole = a[part], b[part], c[part], area[part, None]
            r = ((C[:, 0, None] - B[:, 0, None]) * (py - B[:, 1, None]) - (C[:, 1, None] - B[:, 1, None]) * (px - B[:, 0, None])) / whole
            s = ((A[:, 0, None] - C[:, 0, None]) * (py - C[:, 1, None]) - (A[:, 1, None] - C[:, 1, None]) * (px - C[:, 0, None])) / whole
            t = 1 - r - s
            # `loose` pixels beyond the edge, so that no gap opens between a surface and its seam.
            edge = loose * np.stack([np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1), np.linalg.norm(B - A, axis=1)], 1) / np.abs(whole) + 1e-6
            hit = (r >= -edge[:, 0, None]) & (s >= -edge[:, 1, None]) & (t >= -edge[:, 2, None]) & (x >= 0) & (y >= 0) & (x < width) & (y < height)
            row, col = np.nonzero(hit)
            yield part[row], y[row, col] * width + x[row, col], np.stack([r[row, col], s[row, col], t[row, col]], 1)


def texels(v, n, uv, width, height):
    """Where in space every used pixel of the texture lies, and which way it faces."""
    spot = uv * (width, height)
    owner = np.full(width * height, -1)
    share = np.zeros((width * height, 3), "f")
    # First with a slim edge, then the pixels truly inside, which win.
    for loose in (.8, 0.):
        for tri, pixel, corner in cover(spot, width, height, loose):
            owner[pixel], share[pixel] = tri, corner
    used = np.flatnonzero(owner >= 0)
    tri, corner = owner[used], np.clip(share[used], 0, 1)[..., None]
    corner /= corner.sum(1, keepdims=True)
    point, normal = (v[tri] * corner).sum(1), (n[tri] * corner).sum(1)
    return used, point, normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)


def spread(a, times, how=np.minimum):
    """Each pixel takes the least (or with np.maximum the most) of its neighborhood."""
    for _ in range(times):
        p = np.pad(a, 1, mode="edge")
        a = how.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    return a


# ------------------------------------------------------------------ cameras

class Camera:
    def __init__(self, name, v, face="-z"):
        self.across, self.toward = (np.array(a, float) * (1 if face == "-z" else -1) for a in CAMERAS[name])
        low, high = v.reshape(-1, 3).min(0), v.reshape(-1, 3).max(0)
        self.middle, self.tall = (low + high) / 2, max(high - low)
        self.away = AWAY * self.tall
        self.scale, self.shift = 1., np.zeros(2)

    def look(self, p):
        """Pixel place and distance."""
        q = p - self.middle
        far = self.away - q @ self.toward
        k = LENS / 2 / far * SIDE * self.scale
        return np.stack([SIDE / 2 + (q @ self.across) * k + self.shift[0], SIDE / 2 - q[..., 1] * k + self.shift[1]], -1), far

    def facing(self, p, n):
        to = self.middle + self.toward * self.away - p
        return (n * to).sum(1) / np.linalg.norm(to, axis=1)

    def fit(self, v, alpha):
        """Lay the mesh's outline over the picture's. Returns how well they agree, 1 being perfectly."""
        g, step = 256, SIDE // 256
        want = alpha.reshape(g, step, g, step).mean((1, 3)) > .5
        ys, xs = np.nonzero(alpha > .5)
        place = self.look(v)[0]
        low, high = place.reshape(-1, 2).min(0), place.reshape(-1, 2).max(0)
        self.scale = np.ptp(ys) / (high - low)[1]
        place = self.look(v)[0]
        low, high = place.reshape(-1, 2).min(0), place.reshape(-1, 2).max(0)
        self.shift = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2]) - (low + high) / 2
        shape = np.zeros(SIDE * SIDE, bool)
        for _, pixel, _ in cover(self.look(v)[0], SIDE, SIDE):
            shape[pixel] = True
        ys, xs = np.divmod(np.flatnonzero(shape), SIDE)
        here = np.stack([xs, ys], 1) + .5
        origin = SIDE / 2 + self.shift

        def agree(scale, dx, dy):
            q = ((here - origin) * scale + origin + (dx, dy)) // step
            q = q[((q >= 0) & (q < g)).all(1)].astype(int)
            got = np.zeros((g, g), bool)
            got[q[:, 1], q[:, 0]] = True
            return (got & want).sum() / (got | want).sum()

        best = np.array([1., 0, 0])
        top = agree(*best)
        for size in (8, 4, 2, 1):
            moved = True
            while moved:
                moved = False
                for axis, unit in enumerate((1.5 / SIDE, 1, 1)):
                    for sign in (-1, 1):
                        new = best.copy()
                        new[axis] += sign * unit * size
                        value = agree(*new)
                        if value > top + 1e-6:
                            best, top, moved = new, value, True
        self.scale *= best[0]
        self.shift = self.shift + best[1:]
        return top


# ------------------------------------------------------------------ color

def linear(c):
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def encoded(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def sample(picture, spot):
    """Bilinear."""
    h, w = picture.shape[:2]
    q = np.clip(spot - .5, 0, (w - 1.001, h - 1.001))
    i = q.astype(int)
    fx, fy = (q - i).T[..., None]
    x, y = i.T
    return ((picture[y, x] * (1 - fx) + picture[y, x + 1] * fx) * (1 - fy) + (picture[y + 1, x] * (1 - fx) + picture[y + 1, x + 1] * fx) * fy)


def apart(a, b):
    """Squared distances between all rows of a and b."""
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T, 0)


def matched(made, drawn, known, place, groups=160, everywhere=False):
    """The generator colors things a little differently from the pictures. Learn the difference where both are known, for
    groups of similar color and place, and correct the rest with it. Everything in linear light."""
    rng = np.random.default_rng(1)
    pool = np.flatnonzero(known)
    if len(pool) < 500:
        return made
    pool = rng.choice(pool, min(30000, len(pool)), replace=False)
    groups = min(groups, len(pool) // 150)
    # Two blues that were drawn differently can only be told apart by where they are.
    feature = np.concatenate([np.sqrt(np.clip(made, 0, 1)), place], 1).astype("f")
    f = feature[pool]
    centre = f[rng.choice(len(f), groups, replace=False)]
    for _ in range(10):
        near = apart(f, centre).argmin(1)
        centre = np.stack([f[near == k].mean(0) if (near == k).any() else centre[k] for k in range(len(centre))])
    gain = np.ones((len(centre), 3))
    heard = np.zeros(len(centre), bool)
    for k in range(len(centre)):
        mine = pool[near == k]
        if len(mine) >= 40:
            gain[k] = np.clip((np.median(drawn[mine], 0) + .01) / (np.median(made[mine], 0) + .01), .25, 4)
            heard[k] = True
    if not heard.any():
        return made
    centre, gain = centre[heard], gain[heard]
    out = made.copy()
    rest = np.arange(len(made)) if everywhere else np.flatnonzero(~known)
    for chunk in np.array_split(rest, max(1, len(rest) // 50000)):
        d = apart(feature[chunk], centre)
        w = np.exp(-(d - d.min(1, keepdims=True)) / .004)
        out[chunk] = np.maximum((made[chunk] + .01) * ((w @ gain) / w.sum(1, keepdims=True)) - .01, 0)
    return out


def blurred(a, r):
    """Mean over a square of 2r+1 pixels."""
    for axis in (0, 1):
        p = np.pad(a, [(r + 1, r) if k == axis else (0, 0) for k in range(a.ndim)]).cumsum(axis)
        hi, lo = [slice(None)] * a.ndim, [slice(None)] * a.ndim
        hi[axis], lo[axis] = slice(2 * r + 1, None), slice(None, -2 * r - 1)
        a = (p[tuple(hi)] - p[tuple(lo)]) / (2 * r + 1)
    return a


def agreement(shot, guess, picture, limits, r=3):
    """A drawn arm may hang where the built one does not, and then shirt would land on skin. The generated colors are plain
    but on the right parts. Where picture and mesh, both blurred, differ in hue, the picture is not believed."""
    g = SIDE // 2
    x, y = np.clip(shot["spot"][shot["visible"]] // 2, 0, g - 1).astype(int).T
    cell = y * g + x
    count = np.bincount(cell, minlength=g * g).astype(float)
    made = np.stack([np.bincount(cell, np.sqrt(np.clip(guess[shot["visible"], k], 0, 1)), g * g) for k in range(3)], 1)
    made = (made / np.maximum(count, 1)[:, None]).reshape(g, g, 3)
    drawn = np.sqrt(linear(picture)).reshape(g, 2, g, 2, 4).mean((1, 3))[..., :3]
    both = ((count.reshape(g, g) > 0) & (picture[::2, ::2, 3] > .9)).astype(float)[..., None]
    weight = np.maximum(blurred(both, r), 1e-6)
    off = blurred((drawn - made) * both, r) / weight
    # Light and shade are no contradiction.
    off -= off.mean(2, keepdims=True) * .6
    x, y = np.clip(shot["spot"] // 2, 0, g - 1).astype(int).T
    return 1 - smooth(*limits, np.linalg.norm(off, axis=2)[y, x])


def natural(path):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path.name)]


def pictures(source, install, work):
    """The pictures by direction, as square RGBA arrays."""
    source = Path(source)
    if source.is_dir():
        if (source / "transforms.json").is_file():
            raise ValueError("repaint knows only the front, right, back, left turntable, not transforms.json.")
        validate_views(source)
        files = sorted((p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tga"}), key=natural)
        found = dict(zip(CAMERAS, files))
    else:
        cutout(source, work / "front.png", install)
        found = {"front": work / "front.png"}
    out = {}
    for name, path in found.items():
        with Image.open(path) as image:
            image = image.convert("RGBA")
        image.thumbnail((SIDE, SIDE), Image.LANCZOS)
        square = Image.new("RGBA", (SIDE, SIDE), (0, 0, 0, 0))
        square.paste(image, ((SIDE - image.width) // 2, (SIDE - image.height) // 2))
        out[name] = np.asarray(square, "f") / 255
    return out


def paint(surface, base, views, face="-z"):
    """The new color texture, from the old one and the pictures."""
    v, n, uv = surface
    height, width = base.shape[:2]
    used, point, normal = texels(v, n, uv - np.floor(uv.min((0, 1)) + 1e-6), width, height)
    low, high = v.reshape(-1, 3).min(0), v.reshape(-1, 3).max(0)
    where = (point - low) / max(high - low)
    old = linear(base.reshape(-1, base.shape[2])[used, :3].astype(float))
    fits, shots = {}, {}
    for name, picture in views.items():
        camera = Camera(name, v, face)
        fits[name] = camera.fit(v, picture[..., 3])
        if fits[name] < .6:
            print(f"[WARN] The {name} picture does not match the mesh ({fits[name]:.0%}) and is left out.")
            continue
        place, far = camera.look(v)
        near = np.full(SIDE * SIDE, np.inf)
        for tri, pixel, corner in cover(place, SIDE, SIDE):
            np.minimum.at(near, pixel, (far[tri] * corner).sum(1))
        spot, far = camera.look(point)
        x, y = np.clip(spot.astype(int), 0, SIDE - 1).T
        visible = far < near.reshape(SIDE, SIDE)[y, x] + camera.tall * .01
        # What stands in front may be drawn a little wider than it was built, so keep some distance from its edges.
        near = spread(near.reshape(SIDE, SIDE), 4)
        # Stay clear of the outline, where the background shines through.
        clear = spread(picture[..., 3], 4)
        facing = camera.facing(point, normal)
        seen = smooth(.25, .6, facing) * (far < near[y, x] + camera.tall * .02) * smooth(.8, 1, sample(clear[..., None], spot)[:, 0])
        shots[name] = dict(spot=spot, seen=seen, visible=visible & (facing > .1), color=linear(sample(picture[..., :3], spot)))
    if not shots:
        raise ValueError(f"No picture matches the mesh. It must stand upright and face {face} (see --face).")
    # First guess at the true colors everywhere, from the pictures that show the pose best.
    sure = [s for k, s in shots.items() if k in ("front", "back")] or list(shots.values())
    drawn, known = np.zeros_like(old), np.zeros(len(used), bool)
    for s in sure:
        fresh = (s["seen"] > .9) & ~known
        drawn[fresh] = s["color"][fresh]
        known |= fresh
    guess = matched(old, drawn, known, where, everywhere=True)
    color, trust = np.zeros_like(old), np.zeros(len(used))
    # The front picture is the original. It goes on last and wins.
    for name in sorted(shots, key=lambda k: (k == "front", k == "back")):
        s = shots[name]
        seen = s["seen"] * agreement(s, guess, views[name], (.16, .30) if name == "front" else (.10, .20))
        color += (s["color"] - color) * seen[:, None]
        trust = trust + (1 - trust) * seen
    # Where little was seen, `color` still leans to black.
    drawn = color / np.maximum(trust, 1e-3)[:, None]
    rest = matched(old, drawn, trust > .9, where)
    new = encoded(rest + (drawn - rest) * trust[:, None])
    out = base.copy().reshape(-1, base.shape[2])
    out[used, :3] = new
    out = out.reshape(base.shape)
    # Carry the colors a little beyond each piece, or the old ones shine through at the seams.
    known = np.zeros(width * height, bool)
    known[used] = True
    known = known.reshape(height, width)
    for _ in range(max(4, width // 256)):
        for axis, by in ((0, 1), (0, -1), (1, 1), (1, -1)):
            fresh = np.roll(known, by, axis) & ~known
            out[fresh] = np.roll(out, by, axis)[fresh]
            known = known | fresh
    return out, fits, float((trust > .5).mean())


def repaint(mesh, source, output, face="-z", install=True):
    """`source` is the front picture, or a directory with front, right, back and left views."""
    mesh, output = Path(mesh), Path(output)
    if not mesh.is_file():
        raise ValueError(f"Mesh not found: {mesh}")
    if mesh.resolve() == output.resolve():
        raise ValueError("Choose a different output to preserve the input mesh.")
    glb = Glb(mesh)
    surface, image = glb.surface()
    if "bufferView" not in glb.doc["images"][image]:
        raise ValueError("repaint needs its textures inside the GLB.")
    with Image.open(io.BytesIO(glb.view(glb.doc["images"][image]["bufferView"]))) as old:
        base = np.asarray(old.convert("RGBA" if "A" in old.getbands() else "RGB"), "f") / 255
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        views = pictures(source, install, tmp)
        print(f"[INFO] Painting {', '.join(views)} onto the mesh ...", flush=True)
        new, fits, share = paint(surface, base, views, face)
        glb.swap(image, Image.fromarray((new * 255 + .5).astype("u1")))
        glb.save(tmp / "painted.glb")
        (tmp / "painted.glb").replace(output)
    print(f"[INFO] {share:.0%} of the surface comes from the pictures. Outlines agree: "
          + ", ".join(f"{k} {v:.0%}" for k, v in fits.items()))
    return fits

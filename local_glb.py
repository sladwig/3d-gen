"""Read a GLB, change parts of it, and write it with everything else untouched."""
import io
import json
from pathlib import Path
import struct

import numpy as np

TYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def turning(q):
    """Rotation matrices from quaternions x, y, z, w."""
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def local(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = turning(node.get("rotation", (0, 0, 0, 1))) * node.get("scale", (1, 1, 1))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


class Glb:
    def __init__(self, path):
        data = Path(path).read_bytes()
        if data[:8] != b"glTF\x02\x00\x00\x00":
            raise ValueError(f"{Path(path).name} is not a GLB 2.0 file.")
        size = struct.unpack("<I", data[12:16])[0]
        self.doc = json.loads(data[20:20 + size])
        self.bin = data[28 + size:]
        self.changed = {}
        if len(self.doc.get("buffers", [])) != 1 or "uri" in self.doc["buffers"][0]:
            raise ValueError("The GLB must be self-contained.")
        packed = {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_texture_transform"} & set(self.doc.get("extensionsUsed", []))
        if packed:
            raise ValueError(f"Cannot read {', '.join(sorted(packed))}.")

    def view(self, index):
        v = self.doc["bufferViews"][index]
        start = v.get("byteOffset", 0)
        return self.bin[start:start + v["byteLength"]]

    def array(self, index):
        a = self.doc["accessors"][index]
        if "bufferView" not in a or "sparse" in a:
            raise ValueError("Cannot read sparse meshes.")
        kind, wide = np.dtype(TYPES[a["componentType"]]), WIDE[a["type"]]
        step = self.doc["bufferViews"][a["bufferView"]].get("byteStride") or kind.itemsize * wide
        out = np.ndarray((a["count"], wide), kind, self.view(a["bufferView"]), a.get("byteOffset", 0), (step, kind.itemsize))
        if a.get("normalized"):
            return out / float(np.iinfo(kind).max)
        return out.copy()

    def world(self):
        """Every node's place in the world, parents before children, and its parent."""
        nodes = self.doc.get("nodes", [])
        scenes = self.doc.get("scenes")
        roots = scenes[self.doc.get("scene", 0)].get("nodes", []) if scenes else range(len(nodes))
        todo = [(i, None, np.eye(4)) for i in roots]
        while todo:
            i, parent, above = todo.pop()
            here = above @ local(nodes[i])
            yield i, parent, here
            todo += [(c, i, here) for c in nodes[i].get("children", [])]

    def placed(self):
        """Every mesh in the scene with its place in the world. A skin replaces the place of its own node."""
        for i, _, here in self.world():
            node = self.doc["nodes"][i]
            if "mesh" in node:
                yield self.doc["meshes"][node["mesh"]], np.eye(4) if "skin" in node else here

    def base(self, material):
        """The material's color image."""
        slot = self.doc["materials"][material].get("pbrMetallicRoughness", {}).get("baseColorTexture") if material is not None else None
        if not slot or slot.get("texCoord", 0):
            return None
        t = self.doc["textures"][slot["index"]]
        return t.get("extensions", {}).get("EXT_texture_webp", {}).get("source", t.get("source"))

    def surface(self):
        """Corners, normals and texture places of all triangles, and the one color image they share."""
        parts, images, materials = [], set(), set()
        for mesh, place in self.placed():
            for p in mesh["primitives"]:
                a = p["attributes"]
                image = self.base(p.get("material"))
                if p.get("mode", 4) != 4 or image is None or "TEXCOORD_0" not in a:
                    raise ValueError("Every part of the mesh needs a color texture. Run finish first.")
                images.add(image)
                materials.add(p["material"])
                v = self.array(a["POSITION"]) @ place[:3, :3].T + place[:3, 3]
                t = self.array(p["indices"]).reshape(-1, 3).astype(int) if "indices" in p else np.arange(len(v)).reshape(-1, 3)
                if "NORMAL" in a:
                    n = (self.array(a["NORMAL"]) @ np.linalg.inv(place[:3, :3]))[t]
                else:
                    n = np.repeat(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])[:, None], 3, 1)
                parts.append((v[t], n, self.array(a["TEXCOORD_0"])[t]))
        if not parts:
            raise ValueError("No mesh in this file.")
        if len(images) > 1:
            raise ValueError("The mesh uses several color textures. Run finish first to join them.")
        if any(self.doc["materials"][m]["pbrMetallicRoughness"].get("baseColorFactor", [1] * 4)[:3] != [1] * 3 for m in materials):
            raise ValueError("The mesh tints its color texture. Run finish first to bake it.")
        return [np.concatenate(x) for x in zip(*parts)], images.pop()

    def swap(self, image, picture):
        """Put another picture in place of image number `image`."""
        entry = self.doc["images"][image]
        if "bufferView" not in entry:
            raise ValueError("repaint needs its textures inside the GLB.")
        mime = entry.get("mimeType", "image/png")
        data = io.BytesIO()
        if mime == "image/png":
            picture.save(data, "PNG")
        else:
            picture.convert("RGB").save(data, mime.split("/")[1].upper(), quality=93)
        self.changed[entry["bufferView"]] = data.getvalue()

    def add(self, values):
        """Store an array of floats and return its accessor number."""
        values = np.asarray(values, "<f4")
        self.doc["bufferViews"].append({"buffer": 0, "byteLength": values.nbytes})
        self.changed[len(self.doc["bufferViews"]) - 1] = values.tobytes()
        flat = values.reshape(len(values), -1)
        self.doc["accessors"].append({"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": 5126, "count": len(values),
                                      "type": {1: "SCALAR", 3: "VEC3", 4: "VEC4"}[flat.shape[1]],
                                      "min": flat.min(0).tolist(), "max": flat.max(0).tolist()})
        return len(self.doc["accessors"]) - 1

    def add_indices(self, faces):
        values = np.asarray(faces, "<u4").ravel()
        self.doc["bufferViews"].append({"buffer": 0, "byteLength": values.nbytes})
        self.changed[len(self.doc["bufferViews"]) - 1] = values.tobytes()
        self.doc["accessors"].append({"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": 5125, "count": len(values), "type": "SCALAR"})
        return len(self.doc["accessors"]) - 1

    def save(self, output):
        chunks, places, size = [], [], 0
        for i in range(len(self.doc["bufferViews"])):
            chunk = self.changed[i] if i in self.changed else self.view(i)
            places.append((size, len(chunk)))
            chunk += b"\0" * (-len(chunk) % 4)
            chunks.append(chunk)
            size += len(chunk)
        for v, (start, length) in zip(self.doc["bufferViews"], places):
            v["byteOffset"], v["byteLength"] = start, length
        self.doc["buffers"][0]["byteLength"] = size
        self.bin, self.changed = b"".join(chunks), {}
        head = json.dumps(self.doc, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 4)
        Path(output).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + size) + struct.pack("<I4s", len(head), b"JSON") + head
                                 + struct.pack("<I4s", size, b"BIN\0") + self.bin)

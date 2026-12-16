"""Prepare static inputs for the local viewer and the existing scene solver."""

from io import BytesIO

import numpy as np
import pygltflib as gl
from PIL import Image, UnidentifiedImageError

from .. import glb
from ..mesh import dot, norm, smooth_normals, unit
from ..scene import instances, transform
from .formats import read_model
from .rig import Rig


def tangents(src):
    """Split shared UV indices on handedness changes before accumulating dP/du."""
    a, b, c = src.pos[src.faces].transpose(1, 0, 2)
    s, t, u = src.uv[src.faces].transpose(1, 0, 2)
    x, y = t - s, u - s
    det = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    if np.any(det == 0):
        return src
    keys = 2 * src.faces + (det < 0)[:, None]
    unique, faces = np.unique(keys, return_inverse=True)
    faces = faces.reshape(-1, 3)
    ids = unique // 2
    normal = src.normal[ids]
    du = ((b - a) * y[:, 1, None] - (c - a) * x[:, 1, None]) / det[:, None]
    total = np.zeros_like(normal)
    for k in range(3):
        np.add.at(total, faces[:, k], du)
    total -= dot(total, normal)[:, None] * normal
    bad = norm(total) < 1e-14
    if bad.any():
        fallback = np.eye(3)[np.argmin(abs(normal[bad]), axis=1)]
        total[bad] = np.cross(normal[bad], fallback)
    return glb.Source(
        src.pos[ids],
        normal,
        src.uv[ids],
        faces,
        np.c_[unit(total), 1 - 2 * (unique % 2)],
        tuple(a[ids] for a in src.skin),
    )


def obj(path):
    """Read only OBJ geometry. Do not follow mtllib paths."""
    positions, tex, normals = [], [], []
    indexed = {}
    objects = []
    name = "OBJ"
    faces = []

    def index(token, seq):
        i = int(token)
        if i == 0 or i > len(seq) or i < -len(seq):
            raise ValueError("Неверный индекс в OBJ.")
        return i - 1 if i > 0 else len(seq) + i

    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            tag, *data = fields
            if tag in ("v", "vt", "vn"):
                values = {"v": positions, "vt": tex, "vn": normals}[tag]
                width = 2 if tag == "vt" else 3
                if len(data) < width:
                    raise ValueError("Неполные координаты в OBJ.")
                values.append(list(map(float, data[:width])))
            if tag == "o":
                if faces:
                    objects.append((name, faces))
                    faces = []
                name = " ".join(data) or "OBJ"
            if tag == "f":
                poly = []
                for corner in data:
                    tokens = corner.split("/")
                    key = (
                        index(tokens[0], positions),
                        index(tokens[1], tex) if len(tokens) > 1 and tokens[1] else -1,
                        index(tokens[2], normals)
                        if len(tokens) > 2 and tokens[2]
                        else -1,
                    )
                    poly.append(indexed.setdefault(key, len(indexed)))
                if len(poly) not in (3, 4):
                    raise ValueError(
                        "В OBJ нужны треугольники или выпуклые четырёхугольники. Триангулируйте сетку при экспорте."
                    )
                faces.append(poly[:3])
                if len(poly) == 4:
                    faces.append([poly[0], poly[2], poly[3]])
    if faces:
        objects.append((name, faces))
    if not objects:
        raise ValueError("В OBJ не найдено граней.")
    keys = np.array(list(indexed))
    pos, tex, normals = map(np.array, (positions, tex, normals))
    if not all(np.isfinite(v).all() for v in (pos, tex, normals)):
        raise ValueError("Некорректные координаты в OBJ.")
    for name, faces in objects:
        used, local = np.unique(faces, return_inverse=True)
        f = local.reshape(-1, 3)
        i, j, k = keys[used].T
        if (j < 0).any() and (j >= 0).any():
            raise ValueError("У части вершин OBJ отсутствуют UV-координаты.")
        uv = None if (j < 0).all() else tex[j]
        if uv is not None:
            uv[:, 1] = 1 - uv[:, 1]
        if (k < 0).any():
            indices, link = np.unique(i, return_inverse=True)
            normal = smooth_normals(pos[indices], link[f])[link]
        else:
            normal = unit(normals[k])
        yield name, glb.Source(pos[i], normal, uv, f)


def png(image):
    if image.width * image.height > 67108864:
        raise ValueError("Карта слишком большая. Используйте до 8192 × 8192 пикселей.")
    buf = BytesIO()
    image.convert("RGB").save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def read_map(path):
    try:
        with Image.open(
            path, formats=["PNG", "JPEG", "WEBP", "TGA", "BMP", "TIFF"]
        ) as image:
            if image.mode not in ("RGB", "RGBA", "P"):
                raise ValueError("Нужна цветная карта нормалей RGB, а не карта высот.")
            return png(image), image.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(
            "Не удалось открыть карту нормалей. Проверьте формат изображения и размер."
        ) from error


def prepare(path, dest, fbx_options=None):
    """Flatten the active scene exactly once, keeping a UV map slot per part."""
    parts, slots, images = [], [], {}
    skipped = 0
    rig = None
    fbx = None
    if path.suffix.lower() == ".obj":
        for name, src in obj(path):
            parts.append((name, tangents(src) if src.uv is not None else src))
            slots.append({"name": name, "uv": src.uv is not None})
    else:
        if fbx_options is not None:
            (dest / "converted.glb").hardlink_to(path)
        doc = read_model(path, dest)
        if path.suffix.lower() == ".fbx" or fbx_options is not None:
            fbx = {"parts": [], "up": (fbx_options or {}).get("up", "Y")}
            # Right-handed frames, applied to vertices and bind matrices alike.
            axes = {
                "Y": (1, 2, 3),
                "Z": (2, 3, 1),
                "X": (3, 1, 2),
                "-Y": (1, -2, -3),
                "-Z": (2, -3, -1),
                "-X": (3, -1, -2),
            }
            if fbx["up"] not in axes:
                raise ValueError("Выберите вертикальную ось.")
            frame = np.array(axes[fbx["up"]])
            basis = np.eye(4)
            basis[:3] = basis[np.abs(frame) - 1] * np.sign(frame)[:, None]
        rig = Rig(doc)
        cache = {}
        for node, i, j, world in instances(doc):
            p = doc.meshes[i].primitives[j]
            mat = doc.materials[p.material] if p.material is not None else None
            if mat and mat.alphaMode == "BLEND" and not mat.normalTexture:
                skipped += 1
                continue
            name = doc.meshes[i].name or doc.nodes[node].name or f"Сетка {i + 1}"
            if fbx:
                if mat and mat.name and mat.name != "Clay":
                    name += " · " + mat.name
                enabled = (
                    fbx_options is None or fbx_options["enabled"][len(fbx["parts"])]
                )
                fbx["parts"].append({"name": name, "enabled": enabled})
                if not enabled:
                    continue
            src, info, image = glb.read_primitive(
                doc, i, j, cache, allow_missing_uv=True, allow_missing_normal=True
            )
            rig.attach(node, world, p, src)
            has_uv = p.attributes.TEXCOORD_0 is not None
            slot = {"name": name, "uv": has_uv}
            if src.tangent is not None and (norm(src.tangent[:, :3]) <= 1e-14).any():
                src.tangent = None
            if has_uv and src.tangent is None:
                src = tangents(src)
            if has_uv and image is not None:
                key = info["image"]
                if key not in images:
                    images[key] = len(images)
                    (dest / f"map-{images[key]}.png").write_bytes(png(image))
                slot.update(
                    image=images[key],
                    size=info["size"],
                    scale=info["scale"],
                    wrap=info["wrap"],
                )
            # Scene removes unreferenced vertices. Keep the weight buffer in
            # exactly that order even for exporters with unused vertices.
            used, faces = np.unique(src.faces, return_inverse=True)
            if len(used) != len(src.pos):
                src = glb.Source(
                    src.pos[used],
                    src.normal[used],
                    src.uv[used],
                    faces.reshape(-1, 3),
                    src.tangent[used] if src.tangent is not None else None,
                    tuple(a[used] for a in src.skin),
                )
            slot["vertices"] = len(src.pos)
            slots.append(slot)
            flat = transform(src, basis @ world if fbx else world)
            flat.skin = src.skin
            if not has_uv:
                flat.uv = None
            parts.append((name, flat))
    if not parts:
        raise ValueError("В модели нет доступных полигональных сеток.")
    total = sum(len(src.faces) for _, src in parts)
    if total > 8000000:
        raise ValueError("Модель превышает предел в 8 млн треугольников.")
    glb.save_parts(dest / "source.glb", parts)
    skeleton = rig.save(dest, parts) if rig else None
    if skeleton and fbx:
        # Changing the display frame does not change the local joint angles.
        # Keep the rig fingerprint in its original frame for saved poses.
        for bone in skeleton["bones"][1:]:
            bind = np.array(bone["bind"]).reshape(4, 4).T
            bone["bind"] = (basis @ bind).T.ravel().tolist()
    return {
        "rig": skeleton,
        "fbx": fbx,
        "slots": slots,
        "maps": len(images),
        "skipped": skipped,
        "triangles": total,
        "vertices": sum(len(s.pos) for _, s in parts),
    }


def match_map(folder, meta):
    """Suggest orientation only for a unique match to an embedded normal map."""
    if not meta["maps"]:
        return None

    def channels(path):
        with Image.open(path) as image:
            data = np.asarray(image.resize((128, 128)), dtype=float)[:, :, :2]
        data -= data.mean(axis=(0, 1))
        # A nearly flat map provides little evidence about axis direction.
        spread = data.std(axis=(0, 1))
        if spread.min() < 1:
            return None
        return data / spread

    source = channels(folder / "external.png")
    if source is None:
        return None
    candidates = []
    for i in range(meta["maps"]):
        ref = channels(folder / f"map-{i}.png")
        if ref is None:
            continue
        for flip in (False, True):
            x, y = (ref * (source[::-1] if flip else source)).mean(axis=(0, 1))
            candidates.append((min(x, abs(y)), i, flip, bool(y < 0)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    score, image, flip, directx = candidates[0]
    if score < 0.9 or (len(candidates) > 1 and score - candidates[1][0] < 0.05):
        return None
    slots = [j for j, s in enumerate(meta["slots"]) if s.get("image") == image]
    if len(slots) != 1:
        return None
    return {"target": slots[0], "flipRows": flip, "directx": directx}


def oriented_map(path, flip_rows, directx):
    if not flip_rows and not directx:
        return path.read_bytes()
    with Image.open(path) as source:
        image = (
            source.transpose(Image.Transpose.FLIP_TOP_BOTTOM) if flip_rows else source
        )
        if directx:
            image = image.point(
                list(range(256)) + list(reversed(range(256))) + list(range(256))
            )
        return png(image)


def mapped_input(
    folder, meta, output, external, target, strength, flip_rows=False, directx=False
):
    """Create a private job GLB. Never rewrite a user's file."""
    doc = glb.document(folder / "source.glb")
    blob = bytearray(doc.binary_blob())
    images = {}
    for i, slot in enumerate(meta["slots"]):
        override = external and target in (-1, i)
        if not slot["uv"] or (not override and "image" not in slot):
            continue
        key = "external" if override else f"map-{slot['image']}"
        if key not in images:
            path = folder / (key + ".png")
            data = (
                oriented_map(path, flip_rows, directx)
                if override
                else path.read_bytes()
            )
            images[key] = len(doc.images)
            doc.images.append(
                gl.Image(bufferView=len(doc.bufferViews), mimeType="image/png")
            )
            doc.bufferViews.append(
                gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data))
            )
            blob.extend(data)
            blob.extend(bytes(-len(blob) % 4))
        s, t = slot.get("wrap", [10497, 10497])
        doc.textures.append(gl.Texture(source=images[key], sampler=len(doc.samplers)))
        doc.samplers.append(gl.Sampler(wrapS=s, wrapT=t))
        scale = strength * (1 if override else slot["scale"])
        doc.meshes[i].primitives[0].material = len(doc.materials)
        doc.materials.append(
            gl.Material(
                normalTexture=gl.NormalMaterialTexture(
                    index=len(doc.textures) - 1, scale=scale
                )
            )
        )
    if not images:
        raise ValueError("Добавьте карту нормалей для выбранной модели.")
    doc.buffers[0].byteLength = len(blob)
    doc.set_binary_blob(bytes(blob))
    doc.save_binary(str(output))

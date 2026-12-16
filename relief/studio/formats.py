"""Model interchange at the Studio boundary. The solver always receives GLB."""

import base64
import shutil
import subprocess
from pathlib import Path

import pygltflib as gl

from .. import glb

BLENDER_INPUTS = ("fbx", "ply", "stl")
BLENDER_OUTPUTS = ("fbx", "ply")
INPUTS = ("glb", "gltf", "obj", *BLENDER_INPUTS)
OUTPUTS = ("glb", "gltf", "obj", *BLENDER_OUTPUTS)
PRINT_OUTPUTS = ("stl", "3mf")


def convert(source, output):
    """Run only for supported conversions, outside the user's Blender session."""
    blender = shutil.which("blender")
    if not blender:
        raise ValueError(
            "Для этого формата нужен Blender. Установите его и перезапустите Studio."
        )
    kind = (source if output.suffix == ".glb" else output).suffix[1:].upper()
    try:
        process = subprocess.run(
            [
                blender,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).with_name("convert_blender.py")),
                "--",
                str(source.resolve()),
                str(output.resolve()),
            ],
            cwd=output.parent,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Blender не успел обработать {kind} за 3 минуты.") from exc
    if process.returncode or not output.is_file() or not output.stat().st_size:
        detail = (
            " Используйте бинарный FBX версии 7.1 или новее."
            if kind == "FBX" and output.suffix == ".glb"
            else ""
        )
        raise ValueError(
            f"Не удалось преобразовать {kind}. Проверьте файл и модули импорта и экспорта Blender.{detail}"
        )


def gltf_document(path):
    """Read data URIs only. Never resolve a path or URL specified by a model."""

    def decode(uri):
        header, sep, payload = uri.partition(",")
        if not (sep and header.startswith("data:") and header.endswith(";base64")):
            raise ValueError(
                "Для glTF добавьте связанные BIN и текстуры вместе с моделью или используйте GLB."
            )
        return base64.b64decode(payload, validate=True)

    doc = gl.GLTF2.from_json(path.read_text(encoding="utf-8-sig"))
    if doc.asset.version != "2.0":
        raise ValueError("Ожидается glTF 2.0.")
    blob = bytearray()

    def append(block):
        offset = len(blob)
        blob.extend(block)
        blob.extend(bytes(-len(blob) % 4))
        return offset

    offsets = []
    for buf in doc.buffers:
        block = decode(buf.uri or "")
        if len(block) != buf.byteLength:
            raise ValueError("Размер данных glTF не совпадает с описанием.")
        offsets.append(append(block))
    for view in doc.bufferViews:
        start = view.byteOffset or 0
        if (
            not 0 <= view.buffer < len(offsets)
            or start < 0
            or view.byteLength < 0
            or start + view.byteLength > doc.buffers[view.buffer].byteLength
        ):
            raise ValueError("Некорректный диапазон данных glTF.")
        view.byteOffset = offsets[view.buffer] + start
        view.buffer = 0
    for image in doc.images:
        if image.uri:
            block = decode(image.uri)
            image.mimeType = image.uri.split(";", 1)[0][5:]
            image.uri = None
            image.bufferView = len(doc.bufferViews)
            doc.bufferViews.append(
                gl.BufferView(buffer=0, byteOffset=append(block), byteLength=len(block))
            )
    doc.buffers = [gl.Buffer(byteLength=len(blob))]
    doc.set_binary_blob(bytes(blob))
    return doc


def read_model(path, folder):
    kind = path.suffix[1:].lower()
    if kind == "gltf":
        return gltf_document(path)
    if kind in BLENDER_INPUTS:
        output = folder / "converted.glb"
        convert(path, output)
        doc = glb.document(output)
        if kind != "fbx":
            output.unlink()
        return doc
    return glb.document(path)


def write_obj(path, parts):
    """Studio uses one shared index for position, UV and normal per corner."""
    with path.open("w", encoding="utf-8", newline="\n") as stream:

        def rows(fmt, values):
            for i in range(0, len(values), 8192):
                stream.writelines(fmt % tuple(row) for row in values[i : i + 8192])

        offset = tex_offset = 1
        for i, (name, part) in enumerate(parts):
            label = "_".join((name or f"Mesh_{i + 1}").split())
            stream.write(f"o {label}\n")
            rows("v %.9g %.9g %.9g\n", part.pos)
            rows("vn %.9g %.9g %.9g\n", part.normal)
            if part.uv is not None:
                uv = part.uv.copy()
                uv[:, 1] = 1 - uv[:, 1]
                rows("vt %.9g %.9g\n", uv)
            for batch in range(0, len(part.faces), 8192):
                for face in part.faces[batch : batch + 8192]:
                    if part.uv is None:
                        refs = (f"{j + offset}//{j + offset}" for j in face)
                    else:
                        refs = (
                            f"{j + offset}/{j + tex_offset}/{j + offset}" for j in face
                        )
                    stream.write("f " + " ".join(refs) + "\n")
            offset += len(part.pos)
            if part.uv is not None:
                tex_offset += len(part.uv)


def write_model(path, parts):
    if path.suffix == ".obj":
        return write_obj(path, parts)
    if path.suffix == ".glb":
        return glb.save_parts(path, parts)
    intermediate = path.with_name("intermediate.glb")
    try:
        glb.save_parts(intermediate, parts)
        if path.suffix == ".gltf":
            doc = glb.document(intermediate)
            doc.buffers[0].uri = (
                "data:application/octet-stream;base64,"
                + base64.b64encode(doc.binary_blob()).decode("ascii")
            )
            path.write_text(doc.to_json(), encoding="utf-8")
        else:
            convert(intermediate, path)
    finally:
        intermediate.unlink(missing_ok=True)

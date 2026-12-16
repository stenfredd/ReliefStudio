"""Static, uncompressed GLB primitives in object coordinates."""

import struct
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pygltflib as gl
from PIL import Image

DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class Source:
    pos: np.ndarray
    normal: np.ndarray
    uv: np.ndarray | None
    faces: np.ndarray
    tangent: np.ndarray | None = None
    skin: tuple = ()


def document(path):
    with open(path, "rb") as stream:
        data = stream.read()
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError(f"Invalid GLB 2.0 header or file length: {path}")
    try:
        doc = gl.GLTF2.load_from_bytes(data)
        if not doc or doc.binary_blob() is None:
            raise ValueError("Missing embedded GLB buffer")
        return doc
    except (struct.error, AttributeError, TypeError) as exc:
        raise ValueError(f"Invalid GLB structure: {path}") from exc


def read_accessor(doc, index):
    if index < 0:
        raise ValueError("Invalid accessor index")
    a = doc.accessors[index]
    if a.sparse or a.bufferView is None or a.bufferView < 0:
        raise ValueError("Sparse/empty accessors are unsupported")
    v = doc.bufferViews[a.bufferView]
    dtype = np.dtype(DTYPES[a.componentType])
    columns = WIDTH[a.type]
    stride = v.byteStride or dtype.itemsize * columns
    offset = a.byteOffset or 0
    if (
        v.buffer != 0
        or (v.byteOffset or 0) < 0
        or (v.byteOffset or 0) + v.byteLength > len(doc.binary_blob())
        or offset < 0
        or a.count <= 0
        or stride < columns * dtype.itemsize
        or offset + (a.count - 1) * stride + columns * dtype.itemsize > v.byteLength
    ):
        raise ValueError("Accessor outside the GLB buffer view")
    data = np.ndarray(
        (a.count, columns),
        dtype,
        doc.binary_blob(),
        (v.byteOffset or 0) + offset,
        (stride, dtype.itemsize),
    )
    if a.normalized:
        return np.maximum(data.astype(float) / np.iinfo(dtype).max, -1.0)
    return data


def load(path, mesh=0, primitive=0):
    return read_primitive(document(path), mesh, primitive)


def read_primitive(
    doc,
    mesh,
    primitive,
    images=None,
    *,
    allow_missing_uv=False,
    allow_missing_normal=False,
):
    if mesh < 0 or primitive < 0:
        raise ValueError("Negative mesh or primitive")
    p = doc.meshes[mesh].primitives[primitive]
    if p.mode not in (4, None) or "KHR_draco_mesh_compression" in p.extensions:
        raise ValueError("Expected uncompressed triangles")

    def attr(name):
        index = getattr(p.attributes, name, None)
        if index is None:
            raise ValueError(f"Missing {name}")
        data = read_accessor(doc, index).astype(float)
        width = {"TEXCOORD_0": 2, "NORMAL": 3, "POSITION": 3}.get(name, 4)
        if data.shape[1] != width:
            raise ValueError(f"Invalid attribute width: {name}")
        return data

    pos = attr("POSITION")
    idx = (
        np.arange(len(pos))
        if p.indices is None
        else read_accessor(doc, p.indices).ravel()
    )
    if (
        not len(idx)
        or idx.dtype.kind not in "ui"
        or idx.min() < 0
        or idx.max() >= len(pos)
    ):
        raise ValueError("Invalid triangle indices")
    skin = tuple(
        attr(k)
        for k, v in vars(p.attributes).items()
        if v is not None and k.startswith(("JOINTS_", "WEIGHTS_"))
    )
    faces = idx.astype(np.int64).reshape(-1, 3)
    if allow_missing_normal and p.attributes.NORMAL is None:
        from .mesh import smooth_normals

        normal = smooth_normals(pos, faces)
    else:
        normal = attr("NORMAL")
    src = Source(
        pos,
        normal,
        np.zeros((len(pos), 2))
        if allow_missing_uv and p.attributes.TEXCOORD_0 is None
        else attr("TEXCOORD_0"),
        faces,
        attr("TANGENT") if p.attributes.TANGENT is not None else None,
        skin,
    )
    for a in (src.pos, src.uv, src.normal, src.tangent, *skin):
        if a is not None and (len(a) != len(pos) or not np.isfinite(a).all()):
            raise ValueError("Invalid vertex attributes")
    materials = [
        {
            "name": m.name,
            "normal_texture": m.normalTexture.index if m.normalTexture else None,
        }
        for m in doc.materials
    ]
    info = {
        "mesh": mesh,
        "primitive": primitive,
        "meshes": [
            {"name": m.name, "materials": [q.material for q in m.primitives]}
            for m in doc.meshes
        ],
        "materials": materials,
        "material": p.material,
    }
    image = None
    nt = doc.materials[p.material].normalTexture if p.material is not None else None
    if nt:
        if nt.texCoord not in (0, None) or nt.extensions:
            raise ValueError("Expected untransformed TEXCOORD_0")
        texture = doc.textures[nt.index]
        im = doc.images[texture.source]
        if im.bufferView is None:
            raise ValueError("Expected embedded normal image")
        v = doc.bufferViews[im.bufferView]
        start = v.byteOffset or 0
        if images is not None and texture.source in images:
            image = images[texture.source]
        else:
            image = Image.open(BytesIO(doc.binary_blob()[start : start + v.byteLength]))
            if images is not None:
                images[texture.source] = image
        sampler = (
            doc.samplers[texture.sampler]
            if texture.sampler is not None
            else gl.Sampler()
        )
        info.update(
            image=texture.source,
            size=list(image.size),
            scale=nt.scale if nt.scale is not None else 1.0,
            wrap=[sampler.wrapS or 10497, sampler.wrapT or 10497],
        )
    return src, info, image


def save(path, src):
    """Write shared geometry as indexed UV copies with identical positions/normals."""
    save_parts(path, [(None, src)])


def save_parts(path, parts):
    """Write named static meshes in one common coordinate frame."""
    doc = gl.GLTF2(scene=0, scenes=[gl.Scene(nodes=list(range(len(parts))))])
    blob = bytearray()

    def add(data, kind, indices=False, position=False):
        a = np.ascontiguousarray(data, dtype="<u4" if indices else "<f4")
        number = len(doc.bufferViews)
        doc.bufferViews.append(
            gl.BufferView(
                buffer=0,
                byteOffset=len(blob),
                byteLength=a.nbytes,
                target=34963 if indices else 34962,
            )
        )
        blob.extend(a.tobytes())
        bounds = (
            {"min": a.min(axis=0).tolist(), "max": a.max(axis=0).tolist()}
            if position
            else {}
        )
        doc.accessors.append(
            gl.Accessor(
                bufferView=number,
                componentType=5125 if indices else 5126,
                count=len(a),
                type=kind,
                **bounds,
            )
        )
        return number

    for i, (name, src) in enumerate(parts):
        attrs = gl.Attributes(
            POSITION=add(src.pos, "VEC3", position=True),
            NORMAL=add(src.normal, "VEC3"),
            TEXCOORD_0=add(src.uv, "VEC2") if src.uv is not None else None,
        )
        if src.tangent is not None:
            attrs.TANGENT = add(src.tangent, "VEC4")
        prim = gl.Primitive(
            attributes=attrs, indices=add(src.faces.ravel(), "SCALAR", True), material=0
        )
        doc.meshes.append(gl.Mesh(name=name, primitives=[prim]))
        doc.nodes.append(gl.Node(name=name, mesh=i))
    doc.materials = [
        gl.Material(
            name="Clay",
            pbrMetallicRoughness=gl.PbrMetallicRoughness(
                metallicFactor=0, roughnessFactor=0.8
            ),
        )
    ]
    doc.buffers = [gl.Buffer(byteLength=len(blob))]
    doc.set_binary_blob(bytes(blob))
    doc.save_binary(str(path))

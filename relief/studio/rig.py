"""Bind-space skeletons shared by the low and high resolution Studio meshes."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .. import glb
from ..mesh import unit


def strongest(joints, weights):
    """Combine influences by joint before selecting four for WebGL skinning."""
    if not np.isfinite(weights).all() or np.any(weights < -1e-6):
        raise ValueError("Некорректные веса костей.")
    # Sort by joint first so equal weights have a deterministic tie breaker.
    order = np.argsort(joints, axis=1, kind="stable")
    ids = np.take_along_axis(joints, order, axis=1)
    w = np.take_along_axis(weights, order, axis=1).astype(float)
    for k in range(ids.shape[1] - 1, 0, -1):
        repeat = ids[:, k] == ids[:, k - 1]
        w[repeat, k - 1] += w[repeat, k]
        w[repeat, k] = 0
    best = np.argsort(-w, axis=1, kind="stable")[:, :4]
    j = np.take_along_axis(ids, best, axis=1)
    w = np.take_along_axis(w, best, axis=1).clip(min=0)
    if np.any(w.sum(axis=1) == 0):
        raise ValueError("У вершины нет привязки к скелету.")
    return np.where(w > 0, j, 0).astype("<u2"), (
        w / w.sum(axis=1, keepdims=True)
    ).astype("<f4")


def write_skin(path, parts):
    """Packed indices followed by weights, in the exact vertex order of the GLB."""
    with path.open("wb") as stream:
        for i, dtype in enumerate(("<u2", "<f4")):
            for pair in parts:
                np.asarray(pair[i], dtype=dtype).tofile(stream)


def read_skin(path):
    size = path.stat().st_size
    if size % 24:
        raise ValueError("Повреждена привязка вершин.")
    n = size // 24
    return (
        np.memmap(path, "<u2", "r", shape=(n, 4)),
        np.memmap(path, "<f4", "r", offset=n * 8, shape=(n, 4)),
    )


class Rig:
    """Map each GLB skin instance into the common coordinate frame of source.glb."""

    def __init__(self, doc):
        self.doc = doc
        self.parents = {
            child: i
            for i, node in enumerate(doc.nodes)
            for child in node.children or []
        }
        self.indices = {}
        # Joint 0 is an identity transform for rigid parts without skin weights.
        self.bones = [{"name": "", "parent": -1, "bind": np.eye(4).ravel().tolist()}]

    def _palette(self, index, world):
        key = (index, world.tobytes())
        if key in self.indices:
            return self.indices[key]
        if index < 0:
            raise ValueError("Некорректный индекс скелета.")
        skin = self.doc.skins[index]
        joints = skin.joints
        if (
            not joints
            or len(set(joints)) != len(joints)
            or len(self.bones) + len(joints) > 65535
        ):
            raise ValueError("Некорректный список костей.")
        if skin.inverseBindMatrices is None:
            bind = np.repeat(world[None], len(joints), axis=0)
        else:
            data = glb.read_accessor(self.doc, skin.inverseBindMatrices)
            if (
                data.shape[1] != 16
                or len(data) < len(joints)
                or not np.isfinite(data).all()
            ):
                raise ValueError("Некорректные матрицы привязки.")
            inverse = (
                data[: len(joints)].astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
            )
            bind = world @ np.linalg.inv(inverse)
        # Reconstruct the bind pose, not an arbitrary frame of the animation.
        # Non-joint ancestors are already included in the world-space matrices.
        lookup = {node: i for i, node in enumerate(joints)}
        palette = np.zeros(len(joints), dtype=int)
        for start in joints:
            chain, visited = [], set()
            node = start
            while node is not None:
                if node in visited or not 0 <= node < len(self.doc.nodes):
                    raise ValueError("Ошибочная иерархия костей.")
                visited.add(node)
                if node in lookup:
                    if palette[lookup[node]]:
                        break
                    chain.append(node)
                node = self.parents.get(node)
            parent = 0 if node is None else int(palette[lookup[node]])
            for child in reversed(chain):
                k = lookup[child]
                name = self.doc.nodes[child].name or f"Кость {child}"
                palette[k] = len(self.bones)
                self.bones.append(
                    {"name": name, "parent": parent, "bind": bind[k].T.ravel().tolist()}
                )
                parent = int(palette[k])
        self.indices[key] = palette
        return palette

    def attach(self, node, world, primitive, src):
        index = self.doc.nodes[node].skin
        src.skin = ()
        if index is None:
            return
        palette = self._palette(index, world)
        ids, weights = [], []
        attrs = primitive.attributes
        for name, acc in vars(attrs).items():
            if not name.startswith("JOINTS_") or acc is None:
                continue
            j = glb.read_accessor(self.doc, acc)
            w = glb.read_accessor(
                self.doc, getattr(attrs, name.replace("JOINTS_", "WEIGHTS_"))
            )
            if (
                j.dtype.kind != "u"
                or j.shape != (len(src.pos), 4)
                or w.shape != j.shape
                or j.max() >= len(palette)
            ):
                raise ValueError("Некорректные индексы костей.")
            ids.append(palette[j])
            weights.append(w)
        if not ids:
            raise ValueError("В GLB отсутствует привязка сетки к скелету.")
        src.skin = strongest(np.column_stack(ids), np.column_stack(weights))

    def save(self, folder, parts):
        if not self.indices:
            return None
        bindings = []
        active = set()
        for _, part in parts:
            if part.skin:
                indices, weights = part.skin
                active.update(np.unique(indices[weights > 0]).tolist())
            else:
                indices = np.zeros((len(part.pos), 4), dtype="<u2")
                weights = np.zeros_like(indices, dtype="<f4")
                weights[:, 0] = 1
            bindings.append((indices, weights))
        for i in reversed(range(1, len(self.bones))):
            self.bones[i]["active"] = i in active
            if i in active:
                active.add(self.bones[i]["parent"])
        write_skin(folder / "source.skin", bindings)
        identity = hashlib.sha256(json.dumps(self.bones).encode()).hexdigest()
        return {"bones": self.bones, "id": identity}


def transfer(source, output, meta, scene, mesh, partition):
    """Interpolate once per geometric point, including welded seams and UV splits."""
    bindings = read_skin(source)
    offsets = np.cumsum([0] + [s["vertices"] for s in meta["slots"]])

    def rows(part):
        i = part.record["mesh"]
        return np.arange(offsets[i], offsets[i + 1])

    active = np.concatenate([rows(p) for p in scene.active])
    # Each child corner locates a point in one original triangle. Choose the
    # same representative for all chart copies so a bend cannot open a seam.
    first = np.full(len(mesh.p), -1, dtype=int)
    first[mesh.faces.ravel()] = np.arange(mesh.f.size)
    if (first < 0).any():
        raise ValueError("В сетке остались вершины без исходной грани.")
    joints = np.empty((len(first), 4), "<u2")
    weights = np.empty((len(first), 4), "<f4")
    for start in range(0, len(first), 32768):
        end = start + 32768
        corners = first[start:end]
        face = partition.parent[corners // 3]
        bary = partition.corners.reshape(-1, 3)[corners]
        ids = active[scene.charts.f[face]]
        js = bindings[0][ids].reshape(-1, 12)
        ws = (bindings[1][ids] * bary[:, :, None]).reshape(-1, 12)
        joints[start:end], weights[start:end] = strongest(js, ws)
    # Match Scene.export: active charts, then unchanged parts in source order.
    result = []
    owner = scene.owner[partition.parent]
    for k in range(len(scene.active)):
        vertices = mesh.link[np.unique(mesh.f[owner == k])]
        result.append((joints[vertices], weights[vertices]))
    for part in scene.fixed:
        result.append(tuple(a[rows(part)] for a in bindings))
    write_skin(output, result)


def palette(rig, angles):
    """Local XYZ offsets about each joint pivot, in parent-first order."""
    bones = rig["bones"]
    euler = np.asarray(angles, float)
    if (
        euler.shape != (len(bones), 3)
        or not np.isfinite(euler).all()
        or (abs(euler) > 180).any()
    ):
        raise ValueError("Проверьте углы поворота костей.")
    rotations = Rotation.from_euler("XYZ", euler, degrees=True).as_matrix()
    matrices = np.repeat(np.eye(4)[None], len(bones), axis=0)
    for i, bone in enumerate(bones[1:], 1):
        parent = matrices[bone["parent"]]
        if not euler[i].any():
            matrices[i] = parent
            continue
        bind = np.array(bone["bind"]).reshape(4, 4).T
        local = np.eye(4)
        local[:3, :3] = rotations[i]
        matrices[i] = parent @ bind @ local @ np.linalg.inv(bind)
    return matrices


def deform(parts, skin, matrices):
    joints, weights = read_skin(skin)
    offset = 0
    for _, src in parts:
        for start in range(0, len(src.pos), 65536):
            end = min(start + 65536, len(src.pos))
            sl = slice(offset + start, offset + end)
            transform = np.einsum("ni,nijk->njk", weights[sl], matrices[joints[sl], :3])
            transform /= weights[sl].sum(axis=1, dtype=float)[:, None, None]

            linear = transform[:, :, :3]
            src.pos[start:end] = (
                np.einsum("nij,nj->ni", linear, src.pos[start:end]) + transform[:, :, 3]
            )
            src.normal[start:end] = unit(
                np.einsum("nij,nj->ni", linear, src.normal[start:end])
            )
        src.tangent = None
        offset += len(src.pos)
    if offset != len(joints):
        raise ValueError("Привязка не соответствует сетке.")

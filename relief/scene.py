"""Static reconstruction in a shared scene coordinate system."""

import json
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import glb
from .maps import normal_image, target
from .mesh import Mesh, analyze, edges, norm, unit


@dataclass
class Part:
    name: str
    src: glb.Source
    record: dict


def instances(doc):
    """Traverse the active scene. Matrices in glTF are column-major."""

    def visit(index, parent, ancestors):
        if index in ancestors:
            raise ValueError("Cycle in the scene graph")
        if index < 0:
            raise ValueError("Invalid node index")
        node = doc.nodes[index]
        if node.matrix is not None:
            local = np.array(node.matrix, dtype=float).reshape(4, 4).T
        else:
            local = np.eye(4)
            if node.rotation is not None:
                local[:3, :3] = Rotation.from_quat(node.rotation).as_matrix()
            if node.scale is not None:
                local[:3, :3] *= node.scale
            if node.translation is not None:
                local[:3, 3] = node.translation
        world = parent @ local
        if not np.isfinite(world).all() or np.linalg.det(world[:3, :3]) == 0:
            raise ValueError(f"Invalid transform on node {index}")
        if node.mesh is not None:
            if node.mesh < 0:
                raise ValueError("Invalid mesh index")
            for j in range(len(doc.meshes[node.mesh].primitives)):
                yield index, node.mesh, j, world
        for child in node.children or []:
            yield from visit(child, world, ancestors | {index})

    if not doc.scenes:
        raise ValueError("Expected a GLB scene")
    if (doc.scene or 0) < 0:
        raise ValueError("Invalid scene index")
    for root in doc.scenes[doc.scene or 0].nodes:
        yield from visit(root, np.eye(4), set())


def transform(src, world):
    basis = world[:3, :3]
    reflection = np.linalg.det(basis) < 0
    tangent = None
    if src.tangent is not None:
        tangent = src.tangent.copy()
        tangent[:, :3] = unit(tangent[:, :3] @ basis.T)
        if reflection:
            tangent[:, 3] *= -1
    return glb.Source(
        src.pos @ basis.T + world[:3, 3],
        unit(src.normal @ np.linalg.inv(basis)),
        src.uv,
        src.faces[:, [0, 2, 1]] if reflection else src.faces,
        tangent,
    )


def combine(parts):
    offsets = np.cumsum([0] + [len(p.src.pos) for p in parts[:-1]])
    return glb.Source(
        np.concatenate([p.src.pos for p in parts]),
        np.concatenate([p.src.normal for p in parts]),
        np.concatenate([p.src.uv for p in parts]),
        np.concatenate(
            [p.src.faces + offset for p, offset in zip(parts, offsets, strict=True)]
        ),
        np.concatenate([p.src.tangent for p in parts])
        if all(p.src.tangent is not None for p in parts)
        else None,
    )


def weld_boundaries(parts, tolerance):
    """Join only unambiguous vertex pairs supported by reversed boundary edges."""
    if tolerance == 0 or len(parts) < 2:
        return 0
    positions = []
    lookup = []
    owners = []
    boundary = set()
    offset = 0
    for i, part in enumerate(parts):
        unique, inverse = np.unique(part.src.pos, axis=0, return_inverse=True)
        a, b = edges(inverse[part.src.faces])
        key = np.minimum(a, b) * len(unique) + np.maximum(a, b)
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        idx = first[count == 1]
        boundary.update(zip(a[idx] + offset, b[idx] + offset, strict=True))
        positions.append(unique)
        owners.extend([i] * len(unique))
        lookup.append(inverse + offset)
        offset += len(unique)
    pos = np.concatenate(positions)
    ids = np.unique(np.array(list(boundary), dtype=int))
    if not len(ids):
        return 0
    candidates = cKDTree(pos[ids]).query_pairs(tolerance, output_type="ndarray")
    pairs = ids[candidates]
    owner = np.array(owners)[pairs]
    pairs = pairs[owner[:, 0] != owner[:, 1]]
    visits = np.bincount(pairs.ravel(), minlength=len(pos))
    pairs = pairs[(visits[pairs] == 1).all(axis=1)]
    peer = np.full(len(pos), -1, dtype=int)
    peer[pairs] = pairs[:, ::-1]
    matched = set()
    for a, b in boundary:
        if (peer[b], peer[a]) in boundary:
            matched.update((a, b))
    selected = pairs[np.isin(pairs[:, 0], list(matched))]
    if len(selected):
        pos[selected] = pos[selected].mean(axis=1, keepdims=True)
        for part, index in zip(parts, lookup, strict=True):
            part.src.pos = pos[index]
    return len(selected)


class Scene:
    def __init__(self, path, weld=0.0, neutral=False, flip_green=False):
        if not 0 <= weld <= 1e-3:
            raise ValueError("--weld must be between 0 and 0.001 of the diagonal")
        doc = glb.document(path)
        self.active = []
        self.fixed = []
        self.records = []
        self.maps = {}
        self.flip_green = flip_green
        images = {}
        keys = []
        for node, i, j, world in instances(doc):
            name = doc.meshes[i].name or f"Mesh {i}"
            record = {"node": node, "mesh": i, "primitive": j, "name": name}
            self.records.append(record)
            material = doc.meshes[i].primitives[j].material
            if material is not None and material < 0:
                raise ValueError("Invalid material index")
            mat = doc.materials[material] if material is not None else None
            if mat and mat.alphaMode == "BLEND" and not mat.normalTexture:
                record["status"] = "excluded_transparent"
                continue
            no_map = mat is None or mat.normalTexture is None
            raw, info, image = glb.read_primitive(
                doc, i, j, images, allow_missing_uv=no_map
            )
            if doc.meshes[i].primitives[j].attributes.TEXCOORD_0 is None:
                record["uv_placeholder"] = True
            used, faces = np.unique(raw.faces, return_inverse=True)
            if len(used) != len(raw.pos):
                raw = glb.Source(
                    raw.pos[used],
                    raw.normal[used],
                    raw.uv[used],
                    faces.reshape(-1, 3),
                    raw.tangent[used] if raw.tangent is not None else None,
                )
            src = transform(raw, world)
            part = Part(name, src, record)
            record["input_triangles"] = len(src.faces)
            report = analyze(src).report
            if image is None:
                record["status"] = "fixed_no_map"
            elif src.tangent is None:
                record["status"] = "fixed_no_tangents"
            elif (
                report["geometric"]["nonmanifold"]
                or report["geometric"]["wrong_winding"]
                or report["degenerate_faces"]
            ):
                record["status"] = "fixed_topology"
            elif report["degenerate_uv"]:
                record["status"] = "fixed_uv"
            else:
                record.update(status="reconstructed", size=info["size"])
                self.active.append(part)
                key = (info["image"], info["scale"], tuple(info["wrap"]))
                if key not in self.maps:
                    rgb = np.asarray(image.convert("RGB"))
                    plain, _ = normal_image(rgb)
                    corrected = normal_image(rgb, True)[0] if neutral else plain
                    self.maps[key] = (plain, corrected)
                keys.append(list(self.maps).index(key))
                continue
            self.fixed.append(part)
        if not self.active:
            raise ValueError("No compatible primitives with embedded normal maps")
        self.length = norm(
            np.ptp(np.concatenate([p.src.pos for p in self.active]), axis=0)
        )
        self.welded = weld_boundaries(self.active, weld * self.length)
        src = combine(self.active)
        self.top = analyze(src)
        geo = self.top.report["geometric"]
        if (
            geo["nonmanifold"]
            or geo["wrong_winding"]
            or self.top.report["degenerate_faces"]
        ):
            raise ValueError("Combining scene parts produced unsafe topology")
        # Map sampling keeps separate normals for each indexed corner. Geometry
        # uses a shared position for all corners connected by geometric edges.
        self.charts = Mesh(
            src.pos, src.normal, src.uv, src.tangent, src.faces, np.arange(len(src.pos))
        )
        link = self.top.link
        _, first = np.unique(link, return_index=True)
        self.base = Mesh(src.pos[first], None, src.uv, src.tangent, src.faces, link)
        counts = [len(p.src.faces) for p in self.active]
        self.owner = np.repeat(np.arange(len(counts)), counts)
        self.texture = np.repeat(keys, counts)
        self.obstacles = None
        if self.fixed:
            fixed = combine(self.fixed)
            self.obstacles = (fixed.pos.astype("<f4"), fixed.faces)

    def sample(self, ids, bary, corrected=False):
        normals = np.empty((len(ids), 3))
        base = np.empty_like(normals)
        if len(self.maps) == 1:
            (_, scale, wrap), images = next(iter(self.maps.items()))
            return target(
                self.charts,
                ids,
                bary,
                images[int(corrected)],
                scale,
                wrap,
                self.flip_green,
            )
        textures = self.texture[ids]
        for k, ((_, scale, wrap), images) in enumerate(self.maps.items()):
            mask = textures == k
            if mask.any():
                normals[mask], base[mask] = target(
                    self.charts,
                    ids[mask],
                    bary[mask],
                    images[int(corrected)],
                    scale,
                    wrap,
                    self.flip_green,
                )
        return normals, base

    def directions(self, mesh, part):
        # Reconstruct the local displacement direction from each original
        # chart even after adaptive splits, flips and vertex relocation.
        rep = np.full(len(mesh.uv), -1, int)
        rep[mesh.f.ravel()] = np.arange(mesh.f.size)
        if (rep < 0).any():
            raise ValueError("Scene contains unused vertices")
        corners = part.corners.reshape(-1, 3)[rep]
        ids = self.charts.f[part.parent[rep // 3]]
        local = unit(np.einsum("ij,ijk->ik", corners, self.charts.n[ids]))
        _, first = np.unique(mesh.link, return_index=True)
        directions = local[first]
        hard = np.zeros(len(mesh.p), bool)
        hard[mesh.link[norm(local - directions[mesh.link]) > 1e-5]] = True
        # Split shading at hard corners but retain a single locked position.
        shading = mesh.link.copy()
        if hard.any():
            mask = hard[mesh.link]
            _, group = np.unique(
                np.column_stack([mesh.link[mask], local[mask].round(6)]),
                axis=0,
                return_inverse=True,
            )
            shading[mask] = len(mesh.p) + group
            _, shading = np.unique(shading, return_inverse=True)
        return replace(mesh, n=directions, locked=hard, shading=shading)

    def export(self, path, result, parent):
        """Keep material charts in separate meshes, verify all arrays after reload."""
        parts = []
        owner = self.owner[parent]
        for k, part in enumerate(self.active):
            indices, faces = np.unique(result.faces[owner == k], return_inverse=True)
            out = glb.Source(
                result.pos[indices],
                result.normal[indices],
                result.uv[indices],
                faces.reshape(-1, 3),
            )
            parts.append((part.name, out))
        for part in self.fixed:
            parts.append((part.name, replace(part.src, tangent=None)))
        glb.save_parts(path, parts)
        doc = glb.document(path)
        for i, (part, (_, expected)) in enumerate(
            zip(self.active + self.fixed, parts, strict=True)
        ):
            actual = glb.read_primitive(doc, i, 0)[0]
            for key in ("pos", "normal", "faces", "uv"):
                values = getattr(expected, key)
                if key != "faces":
                    values = values.astype("<f4")
                if not np.array_equal(getattr(actual, key), values):
                    raise ValueError(
                        f"GLB round trip failed for mesh {i}, attribute {key}"
                    )
            part.record.update(output_mesh=i, triangles=len(actual.faces))
        return sum(len(src.faces) for _, src in parts)


def bake_pair(args, input_hash, result_hash):
    """Match one source instance to its exported mesh, in the same frame."""
    source = glb.document(args.input)
    src, info, image = glb.read_primitive(source, args.mesh, args.primitive)
    result = glb.document(args.result)
    path = args.result.with_name("report.json")
    report = (
        json.loads(path.read_text())
        if path.is_file() and args.result.name == "result.glb"
        else {}
    )
    output_mesh = 0
    node = None
    if report.get("parameters", {}).get("command") == "scene":
        if (
            report["input_sha256"] != input_hash
            or report["result_sha256"] != result_hash
        ):
            raise ValueError("Scene report does not match the input and result GLBs")
        matches = [
            p
            for p in report["parts"]
            if p["mesh"] == args.mesh
            and p["primitive"] == args.primitive
            and (args.node is None or p["node"] == args.node)
        ]
        if len(matches) != 1:
            raise ValueError(
                "Select exactly one scene instance using --mesh, --primitive and --node"
            )
        record = matches[0]
        if record["status"] != "reconstructed":
            raise ValueError(f"Part was not reconstructed ({record['status']})")
        node = record["node"]
        output_mesh = record["output_mesh"]
        worlds = [
            w
            for i, m, j, w in instances(source)
            if (i, m, j) == (node, args.mesh, args.primitive)
        ]
        if len(worlds) != 1:
            raise ValueError("Invalid instance in scene report")
        src = transform(src, worlds[0])
    elif args.node is not None or len(result.meshes) != 1:
        raise ValueError("Expected scene result.glb with adjacent report.json")
    out = glb.read_primitive(result, output_mesh, 0)[0]
    return src, info, image, out, node, output_mesh

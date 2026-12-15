"""Align interior diagonals with sharp changes of the target normal field."""

from dataclasses import dataclass, replace

import numpy as np

from .adaptive import Partition
from .mesh import dot, edges, norm


def changed_edges(before, after):
    """UV segments for highlighting removed and inserted diagonals in the viewer."""
    if before.faces.shape != after.faces.shape or not np.array_equal(
        before.uv, after.uv
    ):
        raise ValueError(
            "Edge comparison requires matching UV vertices and face counts"
        )
    changed = np.any(before.faces != after.faces, axis=1)
    count = len(after.uv)

    def keys(mesh):
        i, j = edges(mesh.faces[changed])
        return np.unique(np.minimum(i, j) * count + np.maximum(i, j))

    def lines(ids):
        a, b = np.divmod(ids, count)
        return np.column_stack((after.uv[a], after.uv[b])).round(7).tolist()

    old, new = keys(before), keys(after)
    return {
        "removed": lines(np.setdiff1d(old, new, assume_unique=True)),
        "added": lines(np.setdiff1d(new, old, assume_unique=True)),
    }


@dataclass
class FlipStep:
    """Map old child coordinates into one of two replacement triangles."""

    lookup: np.ndarray
    pairs: np.ndarray
    transforms: np.ndarray

    def locate(self, ids, bary):
        rows = self.lookup[ids]
        changed = rows >= 0
        if not changed.any():
            return ids, bary
        index = rows[changed]
        choices = np.einsum("ij,ikjl->ikl", bary[changed], self.transforms[index])
        inside = choices.min(axis=2) >= -1e-10
        if not inside.any(axis=1).all():
            raise ValueError("Control point outside flipped pair")
        side = inside.argmax(axis=1)
        result, local = ids.copy(), bary.copy()
        result[changed] = self.pairs[index // 2, side]
        local[changed] = choices[np.arange(len(side)), side]
        return result, local


def internal_edges(f, parent, vertex_count):
    i, j = edges(f)
    keys = np.minimum(i, j) * vertex_count + np.maximum(i, j)
    order = np.argsort(keys, kind="stable")
    a, b = order[:-1], order[1:]
    same = (i[a] == j[b]) & (j[a] == i[b]) & (parent[a // 3] == parent[b // 3])
    return np.column_stack((a[same], b[same]))


def quad_indices(pair):
    # Old faces ABC and BAD share AB. New faces ADC and BCD share CD.
    a, b = pair.T
    return (
        np.column_stack((a // 3, a // 3, a // 3, b // 3)),
        np.column_stack((a % 3, (a + 1) % 3, (a + 2) % 3, (b + 2) % 3)),
    )


def signed_area(a, b, c):
    # Last two barycentric components form a 2D coordinate system.
    u, v = b - a, c - a
    return u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]


def quality(a, b, c):
    # 1 on an equilateral triangle, tends to zero for a sliver.
    u, v = b - a, c - a
    return (
        2
        * np.sqrt(3)
        * norm(np.cross(u, v))
        / (dot(u, u) + dot(v, v) + dot(v - u, v - u))
    )


def scores(mesh, part, sampler, pairs, degrees):
    slot = quad_indices(pairs)
    a, b, c, d = part.corners[slot].transpose(1, 0, 2)
    left, right = signed_area(a, d, c), signed_area(b, c, d)
    convex = (left > 0) & (right > 0)
    # Avoid excessively thin replacement triangles, even across a sharp crease.
    x, y, z, w = mesh.p[mesh.link[mesh.f[slot]]].transpose(1, 0, 2)
    old = np.minimum(quality(x, y, z), quality(y, x, w))
    new = np.minimum(quality(x, w, z), quality(y, z, w))
    keep = convex & (new >= np.maximum(0.2, 0.45 * old))
    gain = np.zeros(len(pairs))
    if not keep.any():
        return gain
    a, b, c, d = a[keep], b[keep], c[keep], d[keep]
    left, right = left[keep], right[keep]
    total = left + right
    top = signed_area(a, b, c) / total
    bottom = 1 - top
    left = left / total
    right = 1 - left
    # The diagonals intersect at O. Sample each of ADO, DBO, BCO and CAO
    # exactly once and use its area for *both* candidate triangulations.
    o = right[:, None] * a + left[:, None] * b
    probes = (np.stack([a + d, d + b, b + c, c + a], axis=1) + o[:, None]) / 3
    source = part.parent[pairs[keep, 0] // 3]
    normals, _ = sampler(np.repeat(source, 4), probes.reshape(-1, 3))
    weights = np.column_stack([left * bottom, right * bottom, right * top, left * top])
    ad, db, bc, ca = (normals.reshape(-1, 4, 3) * weights[:, :, None]).transpose(
        1, 0, 2
    )
    first, second = ad + ca, db + bc
    # Minimized sum of area-weighted (1 - cos) for one direction per triangle.
    before = 1 - norm(ad + db) - norm(bc + ca)
    after = 1 - norm(first) - norm(second)
    product = norm(first) * norm(second)
    jump = (product > 1e-14) & (
        dot(first, second) <= np.cos(np.radians(degrees)) * product
    )
    improvement = before - after
    eligible = jump & (improvement > 1e-10) & (after <= 0.6 * before)
    area = norm(np.cross(y[keep] - x[keep], z[keep] - x[keep])) / top
    gain[keep] = np.where(eligible, area * improvement, 0)
    return gain


def align(mesh, part, sampler, degrees):
    """Perform one disjoint sweep before solving, preserving all source edges."""
    if not 0 < degrees < 180:
        raise ValueError("Crease angle must be between 0 and 180 degrees")
    pairs = internal_edges(mesh.f, part.parent, len(mesh.uv))
    gain = np.empty(len(pairs))
    for start in range(0, len(pairs), 32768):
        sl = slice(start, start + 32768)
        gain[sl] = scores(mesh, part, sampler, pairs[sl], degrees)
    candidates = np.flatnonzero(gain > 0)
    used = np.zeros(len(mesh.f), bool)
    chosen = []
    for k in candidates[np.argsort(-gain[candidates], kind="stable")]:
        i, j = pairs[k] // 3
        if not used[i] and not used[j]:
            chosen.append(k)
            used[i] = used[j] = True
    stats = {
        "angle_deg": degrees,
        "internal_edges": len(pairs),
        "candidates": len(candidates),
        "flipped": len(chosen),
        "source_faces": 0,
    }
    if not chosen:
        return mesh, part, stats
    selected = pairs[chosen]
    slot = quad_indices(selected)
    faces = selected // 3
    new = np.array([[0, 3, 2], [1, 2, 3]])
    f = mesh.f.copy()
    f[faces] = mesh.f[slot][:, new]
    corners = part.corners.copy()
    corners[faces] = part.corners[slot][:, new]
    lookup = np.full(len(f), -1, dtype=int)
    lookup[faces] = np.arange(faces.size).reshape(-1, 2)
    transforms = (
        part.corners[faces][:, :, None] @ np.linalg.inv(corners[faces])[:, None]
    )
    step = FlipStep(lookup, faces, transforms.reshape(-1, 2, 3, 3))
    stats["source_faces"] = len(np.unique(part.parent[faces[:, 0]]))
    return (
        replace(mesh, f=f),
        Partition(part.parent, corners, part.steps + [step]),
        stats,
    )

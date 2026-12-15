"""Move subdivision vertices towards sharp transitions within each source triangle."""

from dataclasses import dataclass, replace

import numpy as np

from .adaptive import Partition
from .creases import internal_edges, quality, signed_area
from .mesh import cross_faces, dot, norm, unit


@dataclass
class SnapStep:
    """Locate old probes in the new triangulation using source coordinates."""

    lookup: np.ndarray
    changed: np.ndarray
    old: np.ndarray
    inverse: np.ndarray
    neighbors: np.ndarray

    @classmethod
    def build(cls, mesh, part, corners, changed):
        lookup = np.full(len(part.parent), -1, int)
        lookup[changed] = np.arange(len(changed))
        pairs = internal_edges(mesh.f[changed], part.parent[changed], len(mesh.uv))
        neighbors = np.full((len(changed), 3), -1, int)
        # Coordinate k is negative across the edge opposite corner k.
        neighbors[pairs // 3, (pairs + 2) % 3] = pairs[:, ::-1] // 3
        return cls(
            lookup,
            changed,
            part.corners[changed],
            np.linalg.inv(corners[changed]),
            neighbors,
        )

    def locate(self, ids, bary):
        rows = self.lookup[ids]
        todo = np.flatnonzero(rows >= 0)
        if not len(todo):
            return ids, bary
        faces, weights = ids.copy(), bary.copy()
        cells = rows[todo]
        source = np.einsum("ij,ijk->ik", bary[todo], self.old[cells])
        # Each displacement is shorter than half the local minimum altitude.
        # Most points stay in their triangle, some cross an edge or a corner.
        for _ in range(len(self.changed)):
            local = np.einsum("ij,ijk->ik", source, self.inverse[cells])
            inside = local.min(axis=1) >= -1e-10
            faces[todo[inside]] = self.changed[cells[inside]]
            weights[todo[inside]] = local[inside]
            if inside.all():
                return faces, weights
            todo, source = todo[~inside], source[~inside]
            cells = self.neighbors[cells[~inside], local[~inside].argmin(axis=1)]
            if (cells < 0).any():
                break
        raise ValueError("Control point outside relocated triangles")


def proposals(base, sampler, ids, bary, radius, degrees):
    """Estimate a cross-crease direction, then find the middle of the normal jump."""
    a, b, c = base.p[base.link[base.f[ids]]].transpose(1, 0, 2)
    # Orthonormal frame on the source plane, expressed in barycentric units.
    x = unit(b - a)
    y = unit(np.cross(np.cross(x, c - a), x))
    du = np.array([-1, 1, 0]) / norm(b - a)[:, None]
    dv = (np.array([-1, 0, 1]) - dot(c - a, x)[:, None] * du) / dot(c - a, y)[:, None]
    axes = np.stack([du, dv], axis=1) * radius[:, None, None]
    angles = np.arange(8) * (np.pi / 4)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    probes = bary[:, None] + ring @ axes
    field = sampler(np.repeat(ids, 8), probes.reshape(-1, 3))[0].reshape(-1, 8, 3)
    diff = field[:, :4] - field[:, 4:]
    strongest = diff[np.arange(len(ids)), norm(diff).argmax(axis=1)]
    # First angular harmonic in the direction of greatest normal contrast.
    gradient = np.einsum("ijk,ik->ij", diff, strongest) @ ring[:4]
    threshold = 2 * np.sin(np.radians(degrees) / 2)
    active = np.flatnonzero((norm(strongest) >= threshold) & (norm(gradient) > 1e-12))
    delta = np.zeros_like(bary)
    if not len(active):
        return delta
    direction = np.einsum("ij,ijk->ik", unit(gradient[active]), axes[active])
    steps = np.linspace(-1, 1, 9)
    probes = bary[active, None] + steps[None, :, None] * direction[:, None]
    field = sampler(np.repeat(ids[active], len(steps)), probes.reshape(-1, 3))[0]
    field = field.reshape(len(active), -1, 3)
    contrast = field[:, -1] - field[:, 0]
    jump = norm(contrast)
    # Suppress broad gradients and profiles with several opposing transitions.
    changes = norm(np.diff(field, axis=1))
    keep = (
        (jump >= threshold)
        & (changes.sum(axis=1) <= 1.35 * jump)
        & (changes.max(axis=1) >= 0.24 * jump)
    )
    active, direction, contrast = active[keep], direction[keep], contrast[keep]
    if not len(active):
        return delta
    # Equal angular distance to the two endpoints. Keep exact centered folds still.
    lo, hi = np.full(len(active), -1.0), np.ones(len(active))
    for _ in range(9):
        mid = (lo + hi) / 2
        value = sampler(ids[active], bary[active] + mid[:, None] * direction)[0]
        side = dot(value, contrast)
        lo = np.where(side <= 1e-12, mid, lo)
        hi = np.where(side >= -1e-12, mid, hi)
    offset = (lo + hi) / 2
    offset[abs(offset) < 0.01] = 0
    delta[active] = direction * offset.clip(-0.6, 0.6)[:, None]
    return delta


def uv_area(triangles):
    """Signed double UV area after rounding coordinates to GLB precision."""
    a, b, c = triangles.astype("<f4").astype(float).transpose(1, 0, 2)
    u, v = b - a, c - a
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def snap(base, mesh, part, sampler, degrees):
    """Redistribute interior vertices without moving source edges or their UV copies."""
    if not 0 < degrees < 180:
        raise ValueError("Snap angle must be between 0 and 180 degrees")
    faces = mesh.faces
    # One representative incident corner per geometric vertex. All copies of
    # a boundary point have a zero source coordinate, including mirrored UVs.
    rep = np.full(len(mesh.p), -1, int)
    rep[faces.ravel()] = np.arange(faces.size)
    coords = part.corners.reshape(-1, 3)
    vertices = np.flatnonzero((rep >= 0) & (coords[rep].min(axis=1) > 0))
    stats = {
        "angle_deg": degrees,
        "interior": len(vertices),
        "candidates": 0,
        "moved": 0,
        "source_faces": 0,
        "max_altitude_fraction": 0.0,
    }
    if not len(vertices):
        return mesh, part, stats
    area = norm(cross_faces(mesh.p, faces))
    altitude = np.full(len(mesh.p), np.inf)
    for k in range(3):
        length = norm(mesh.p[faces[:, (k + 1) % 3]] - mesh.p[faces[:, (k + 2) % 3]])
        np.minimum.at(altitude, faces[:, k], area / length)
    delta = np.zeros_like(mesh.p)
    for start in range(0, len(vertices), 16384):
        v = vertices[start : start + 16384]
        delta[v] = proposals(
            base,
            sampler,
            part.parent[rep[v] // 3],
            coords[rep[v]],
            0.75 * altitude[v],
            degrees,
        )
    moved = np.any(delta != 0, axis=1)
    stats["candidates"] = int(moved.sum())
    # Roll back the largest relative move on each bad face. Adjacent
    # triangles may lose only some of their proposed displacements.
    while moved.any():
        changed = np.flatnonzero(moved[faces].any(axis=1))
        f = faces[changed]
        old = part.corners[changed]
        new = old + delta[f]
        src = part.parent[changed]
        p = new @ base.p[base.link[base.f[src]]]
        ratio = signed_area(*new.transpose(1, 0, 2)) / signed_area(
            *old.transpose(1, 0, 2)
        )
        q0 = quality(*mesh.p[f].transpose(1, 0, 2))
        q1 = quality(*p.transpose(1, 0, 2))
        # A tiny UV chart can lose orientation when exported as float32.
        old_uv = uv_area(mesh.uv[mesh.f[changed]])
        new_uv = uv_area(new @ base.uv[base.f[src]])
        bad = (ratio < 0.5) | (q1 < 0.65 * q0) | (new_uv * old_uv <= 0)
        if not bad.any():
            break
        size = norm(p[bad] - mesh.p[f[bad]]) / altitude[f[bad]]
        size[~moved[f[bad]]] = -1
        reject = f[bad][np.arange(len(size)), size.argmax(axis=1)]
        moved[reject] = False
        delta[reject] = 0
    if not moved.any():
        return mesh, part, stats
    v = np.flatnonzero(moved)
    uv = mesh.f.ravel()[rep[v]]
    source = part.parent[rep[v] // 3]
    bary = coords[rep[v]] + delta[v]

    def interpolate(data, indices, data_base):
        out = data.copy()
        out[indices] = np.einsum("ij,ijk->ik", bary, data_base)
        return out

    positions = interpolate(mesh.p, v, base.p[base.faces[source]])
    normals = None
    if mesh.n is not None:
        normals = interpolate(mesh.n, v, base.n[base.faces[source]])
        normals[v] = unit(normals[v])
    tex = interpolate(mesh.uv, uv, base.uv[base.f[source]])
    tangents = None
    if mesh.t is not None:
        tangents = interpolate(mesh.t, uv, base.t[base.f[source]])
    out = replace(mesh, p=positions, n=normals, uv=tex, t=tangents)
    corners = part.corners.copy()
    corners[changed] = new
    step = SnapStep.build(mesh, part, corners, changed)
    stats.update(
        moved=len(v),
        source_faces=len(np.unique(source)),
        max_altitude_fraction=float(
            (norm(positions[v] - mesh.p[v]) / altitude[v]).max()
        ),
    )
    return out, Partition(part.parent, corners, part.steps + [step]), stats

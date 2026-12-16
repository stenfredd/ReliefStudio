from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .glb import Source


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def norm(a):
    return np.sqrt(dot(a, a))


def unit(a):
    length = norm(a)
    if np.any(length <= 1e-14):
        raise ValueError("Undefined direction (zero length)")
    return a / length[..., None]


def cross_faces(pos, faces):
    a, b, c = pos[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def components(n, i, j):
    return connected_components(
        coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False
    )


def edges(f):
    return f.ravel(), f[:, [1, 2, 0]].ravel()


def pairing(f):
    i, j = edges(f)
    keys = np.minimum(i, j) * (f.max() + 1) + np.maximum(i, j)
    _, order, counts = np.unique(keys, return_index=True, return_counts=True)
    a = order[counts == 2]
    b = np.argsort(keys, kind="stable")[np.cumsum(counts)[counts == 2] - 1]
    ok = (i[a] == j[b]) & (i[b] == j[a])
    stats = {
        "edges": len(counts),
        "boundary": int(sum(counts == 1)),
        "nonmanifold": int(sum(counts > 2)),
        "wrong_winding": int(sum(~ok)),
        "components": int(components(len(f), a // 3, b // 3)[0]),
    }
    return a[ok], b[ok], stats


@dataclass
class Topology:
    link: np.ndarray
    neighbors: np.ndarray
    seam: np.ndarray
    mixed: np.ndarray
    seam_pairs: np.ndarray
    report: dict

    def region(self, seed, rings=6, padding=2):
        n = len(self.seam)
        if seed is None:
            return np.arange(n), np.ones(n, bool)
        if seed < 0 or seed >= n or min(rings, padding) < 0:
            raise ValueError("Invalid seed, rings or padding")
        seen = np.zeros(n, bool)
        seen[seed] = True
        for step in range(rings + padding + 1):
            if step == rings:
                core = seen.copy()
            if step < rings + padding:
                seen[self.neighbors[seen[self.neighbors].any(axis=1)]] = True
        return np.flatnonzero(seen), core[seen]


def analyze(s, size=None):
    f = s.faces
    _, first, g = np.unique(s.pos, axis=0, return_index=True, return_inverse=True)
    a, b, geo = pairing(g[f])
    i, j = edges(f)
    seam_pair = (s.uv[i[a]] != s.uv[j[b]]).any(axis=1) | (s.uv[j[a]] != s.uv[i[b]]).any(
        axis=1
    )
    neighbors = np.column_stack([a // 3, b // 3])
    seam = np.zeros(len(f), bool)
    seam[neighbors[seam_pair]] = True
    # Link only vertices joined by actual oppositely oriented face edges.
    _, link = components(len(s.pos), np.r_[i[a], j[a]], np.r_[j[b], i[b]])
    incompatible = np.zeros(len(s.pos), bool)
    for attr in (s.normal, *s.skin):
        incompatible |= (attr != attr[first[g]]).any(axis=1)
    mixed = np.zeros(len(f), bool)
    if s.tangent is not None:
        mixed = np.ptp(s.tangent[f, 3], axis=1) > 0
    uv = s.uv[f] * (size or [1, 1])
    u, v = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    area = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
    longest = norm(uv - uv[:, [1, 2, 0]]).max(axis=1)
    report = {
        "vertices": len(s.pos),
        "triangles": len(f),
        "positions": len(first),
        "indexed": pairing(f)[2],
        "geometric": geo,
        "seam_edges": int(sum(seam_pair)),
        "incompatible_vertices": np.flatnonzero(incompatible).tolist(),
        "disconnected_copies": int(len(np.unique(link)) - len(first)),
        "degenerate_faces": np.flatnonzero(norm(cross_faces(s.pos, f)) == 0).tolist(),
        "degenerate_uv": np.flatnonzero(area == 0).tolist(),
        "mixed_faces": np.flatnonzero(mixed).tolist(),
        "negative_tangents": int(sum(s.tangent[:, 3] < 0))
        if s.tangent is not None
        else None,
    }
    if size:
        report.update(
            subpixel_faces=int(sum(area < 1)),
            longest_uv_edge_px=np.percentile(longest, [50, 95, 100]).tolist(),
        )
    return Topology(
        link,
        neighbors,
        seam,
        mixed,
        np.column_stack([a[seam_pair], b[seam_pair]]),
        report,
    )


@dataclass
class Mesh:
    # f indexes uv/tangent. link maps each UV vertex to one geometric vertex.
    p: np.ndarray
    n: np.ndarray | None  # deferred on scenes with split normals
    uv: np.ndarray
    t: np.ndarray | None
    f: np.ndarray
    link: np.ndarray
    locked: np.ndarray | None = None
    shading: np.ndarray | None = None

    @property
    def faces(self):
        return self.link[self.f]

    def export(self, positions):
        p = positions.astype("<f4").astype(float)
        faces = self.faces
        c = cross_faces(p, faces)
        groups = self.link if self.shading is None else self.shading
        normal = np.zeros((int(groups.max()) + 1, 3))
        for k in range(3):
            np.add.at(normal, groups[self.f[:, k]], c)
        return Source(p[self.link], unit(normal)[groups], self.uv, self.f)

    def midpoints(self, selected):
        """Create a midpoint per selected geometric edge and per incident UV edge."""
        i, j = edges(self.f)
        if selected is not None:
            i, j = i[selected.ravel()], j[selected.ravel()]
        key = np.minimum(i, j) * len(self.uv) + np.maximum(i, j)
        _, at, idx = np.unique(key, return_index=True, return_inverse=True)
        a, b = i[at], j[at]
        x, y = self.link[a], self.link[b]
        _, at, g = np.unique(
            np.minimum(x, y) * len(self.p) + np.maximum(x, y),
            return_index=True,
            return_inverse=True,
        )

        def extend(data, l, r):
            return np.concatenate([data, (data[l] + data[r]) * 0.5])

        mid = idx + len(self.uv)
        if selected is not None:
            lookup = np.full(self.f.shape, -1, dtype=np.int64)
            lookup[selected] = mid
            mid = lookup
        # Keep normals unnormalized until the last subdivision, preserving barycentric interpolation.
        return Mesh(
            extend(self.p, x[at], y[at]),
            extend(self.n, x[at], y[at]) if self.n is not None else None,
            extend(self.uv, a, b),
            extend(self.t, a, b) if self.t is not None else None,
            self.f,
            np.r_[self.link, g + len(self.p)],
        ), mid.reshape(-1, 3)

    def split(self):
        mesh, mid = self.midpoints(None)
        ab, bc, ca = mid.T
        a, b, c = self.f.T
        mesh.f = np.column_stack([a, ab, ca, ab, b, bc, ca, bc, c, bc, ca, ab]).reshape(
            -1, 3
        )
        return mesh


def prepare(src, top, ids, level):
    r = top.report
    if (
        r["geometric"]["nonmanifold"]
        or r["geometric"]["wrong_winding"]
        or r["incompatible_vertices"]
        or r["degenerate_faces"]
    ):
        raise ValueError(
            "Unsafe topology or incompatible vertex attributes. See inspect."
        )
    used, faces = np.unique(src.faces[ids].ravel(), return_inverse=True)
    _, at, link = np.unique(top.link[used], return_index=True, return_inverse=True)
    mesh = Mesh(
        src.pos[used[at]],
        src.normal[used[at]],
        src.uv[used],
        src.tangent[used] if src.tangent is not None else None,
        faces.reshape(-1, 3),
        link,
    )
    for _ in range(level):
        mesh = mesh.split()
    mesh.n = unit(mesh.n)
    return mesh


def smooth_normals(pos, faces):
    vectors = cross_faces(pos, faces)
    total = np.zeros_like(pos)
    for k in range(3):
        np.add.at(total, faces[:, k], vectors)
    total[norm(total) < 1e-14] = (0, 1, 0)
    return unit(total)

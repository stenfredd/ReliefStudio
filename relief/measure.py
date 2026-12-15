import numpy as np

from .mesh import cross_faces, dot, norm, unit


def centroids(level, samples=1):
    # Child order is the same as Mesh.split(). The fourth child is inverted in barycentric space.
    if samples == 12:
        # Three probes in each of four equal subtriangles.
        bary = centroids(1, 3)
    elif samples == 3:
        bary = (np.eye(3) + 1 / 3) / 2
    elif samples == 1:
        bary = np.full((1, 3), 1 / 3)
    else:
        raise ValueError("Expected 1, 3 or 12 face samples")
    for _ in range(level):
        bary = np.concatenate([*(bary + v for v in np.eye(3)), 1 - bary]) / 2
    return bary


def locate(ids, bary, level):
    return coordinates(ids, bary, level)[0]


def coordinates(ids, bary, level):
    """Locate independent control points in the subdivided triangles."""
    for _ in range(level):
        outer = bary.max(axis=1) >= 0.5
        corner = bary.argmax(axis=1)
        ids = 4 * ids + np.where(outer, corner, 3)
        bary = np.where(outer[:, None], 2 * bary - np.eye(3)[corner], 1 - 2 * bary)
    return ids, bary


def angle(a, b):
    return np.degrees(np.arccos(np.clip(dot(a, b), -1, 1)))


def evaluate(
    base,
    mesh,
    positions,
    ids,
    core,
    top,
    level,
    sampler,
    samples,
    partition=None,
    exported=None,
):
    areas = norm(cross_faces(base.p, base.faces)) * core
    rng = np.random.default_rng(42)
    which = rng.choice(len(core), samples, p=areas / areas.sum())
    bary = rng.dirichlet([1, 1, 1], size=samples)
    truth, normal = sampler(which, bary)
    refined, local = (
        coordinates(which, bary, level)
        if partition is None
        else partition.coordinates(which, bary)
    )
    if exported is not None:
        smooth = unit(
            np.einsum("ij,ijk->ik", local, exported.normal[exported.faces[refined]])
        )
        shading_error = angle(smooth, truth)

    def errors(p):
        return angle(unit(cross_faces(p, mesh.faces[refined])), truth)

    before, after = errors(mesh.p), errors(positions)
    sets = {
        "all": np.ones(samples, bool),
        "seam_faces": top.seam[ids[which]],
        "mixed_faces": top.mixed[ids[which]],
        "steep": angle(truth, normal) > 45,
    }
    out = {}
    for name, mask in sets.items():
        if mask.any():
            out[name] = {
                "count": int(mask.sum()),
                "base_deg": np.percentile(before[mask], [50, 95]).tolist(),
                "result_deg": np.percentile(after[mask], [50, 95]).tolist(),
                "worst_source_face": int(
                    ids[which[np.argmax(np.where(mask, after, -1))]]
                ),
            }
            if exported is not None:
                out[name]["smooth_deg"] = np.percentile(
                    shading_error[mask], [50, 95]
                ).tolist()
    return out


def integrity(mesh, p, ids, parent):
    base = cross_faces(mesh.p, mesh.faces)
    new = cross_faces(p, mesh.faces)
    bad = dot(base, new) < 0
    zero = norm(new) <= norm(base) * 1e-10
    return {
        "inverted": int(bad.sum()),
        "collapsed": int(zero.sum()),
        "problem_faces": ids[np.unique(parent[bad | zero])].tolist(),
    }


def paired_seams(exported, top, ids, core, level, partition):
    """Check corresponding points on both UV copies in the reloaded GLB."""
    local = np.full(len(top.seam), -1, dtype=int)
    local[ids[core]] = np.flatnonzero(core)
    pairs = top.seam_pairs
    pairs = pairs[(local[pairs // 3] >= 0).all(axis=1)]
    if not len(pairs):
        return {"pairs": 0}
    # All subdivisions are dyadic. Avoid their vertices so each probe hits an edge interior.
    t = np.array([0.13, 0.37, 0.63, 0.87])
    along = np.tile(np.column_stack([t, 1 - t]).ravel(), len(pairs))
    half_edges = np.repeat(pairs, len(t), axis=0).ravel()
    which = local[half_edges // 3]
    corner = half_edges % 3
    eye = np.eye(3)
    bary = eye[corner] * (1 - along[:, None]) + eye[(corner + 1) % 3] * along[:, None]
    face, weights = (
        coordinates(which, bary, level)
        if partition is None
        else partition.coordinates(which, bary)
    )
    points = np.einsum("ij,ijk->ik", weights, exported.pos[exported.faces[face]])
    gap = norm(points[::2] - points[1::2])
    return {"pairs": len(pairs), "samples": len(gap), "max_gap": float(gap.max())}

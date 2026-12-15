"""Choose H2 constraints locally before solving for shared displacements."""

import numpy as np

from .maps import edge_means, edge_rule, face_probes
from .measure import centroids
from .mesh import dot, norm, unit

MODES = ("face1", "face3", "edge2", "face12")
CENTER, THREE, EDGE, DENSE = range(len(MODES))


def auto_targets(mesh, part, sampler, *, closure_limit=0.01):
    """Use a circulation test to distinguish consistent edge slopes from noisy samples."""
    count = len(part.parent)
    m = np.empty((count, 3))
    n = np.empty_like(m)
    edges = np.empty((count, 3, 3))
    modes = np.zeros(count, dtype=np.uint8)
    smooth = np.cos(np.radians(1.5))
    disagree = np.cos(np.radians(5))
    rule = edge_rule(2)
    dense_rule = centroids(0, 12)
    tested = invalid = refined = 0

    for sl, probes, _ in face_probes(sampler, part.parent, part, None, 3):
        parent = part.parent[sl]
        corners = part.corners[sl]
        center, normal = sampler(parent, corners.mean(axis=1))
        m[sl], n[sl] = center, normal
        edges[sl] = center[:, None]
        # Smooth faces retain the central constraint, including for XYZ.
        spread = dot(probes, center[:, None]).min(axis=1)
        active = np.flatnonzero(spread < smooth)
        if not len(active):
            continue
        tested += len(active)
        rows = sl.start + active
        avg, valid = edge_means(sampler, parent[active], corners[active], rule)
        safe = valid.all(axis=1)
        invalid += int((~safe).sum())
        # For a height field on a plane the three oriented height changes
        # telescope. Normalize by perimeter so the test is scale independent.
        p = mesh.p[mesh.link[mesh.f[rows]]]
        delta = p[:, [1, 2, 0]] - p
        gap = abs(dot(avg, delta).sum(axis=1))
        consistent = safe & (gap <= closure_limit * norm(delta).sum(axis=1))
        selected = rows[consistent]
        modes[selected] = EDGE
        edges[selected] = unit(avg[consistent].reshape(-1, 3)).reshape(-1, 3, 3)

        other = active[~consistent]
        if not len(other):
            continue
        rows = sl.start + other
        mean = probes[other].mean(axis=1)
        stable = norm(mean) > 1e-10
        mean[stable] = unit(mean[stable])
        dense = ~stable | (dot(mean, center[other]) < disagree)
        modes[rows] = THREE
        m[rows] = mean
        # Spend extra probes only where the center disagrees with the
        # three-point estimate. Cancellation falls back to the center.
        extra = rows[dense]
        refined += len(extra)
        for start in range(0, len(extra), 8192):
            ids = extra[start : start + 8192]
            coords = dense_rule @ part.corners[ids]
            values, _ = sampler(np.repeat(part.parent[ids], 12), coords.reshape(-1, 3))
            direction = values.reshape(-1, 12, 3).mean(axis=1)
            stable = norm(direction) > 1e-10
            modes[ids[stable]] = DENSE
            m[ids[stable]] = unit(direction[stable])
            modes[ids[~stable]] = CENTER
            m[ids[~stable]] = center[ids[~stable] - sl.start]
        edges[rows] = m[rows, None]

    counts = dict(
        zip(MODES, np.bincount(modes, minlength=len(MODES)).tolist(), strict=True)
    )
    stats = {
        "counts": counts,
        "edge_tests": tested,
        "unsafe_faces": invalid,
        "closure_limit": closure_limit,
        "probes": 4 * count + 6 * tested + 12 * refined,
    }
    return m, n, edges, modes, stats

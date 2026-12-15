"""Compare regularization strengths on independent interior normal samples."""

import numpy as np

from .measure import angle
from .mesh import components, cross_faces, edges, norm
from .solve import ConvergenceError, integrate

STRENGTHS = (1000.0, 10.0, 0.01)
MAX_SHIFT = 0.05
# Distinct from the training quadratures, including the adaptive edge rule.
PROBES = np.array([[0.58, 0.31, 0.11], [0.11, 0.58, 0.31], [0.31, 0.11, 0.58]])


def scales(mesh):
    """Use geometric connectivity, independent of UV charts and material IDs."""
    count, group = components(len(mesh.p), *edges(mesh.faces))
    low = np.full((count, 3), np.inf)
    high = -low
    np.minimum.at(low, group, mesh.p)
    np.maximum.at(high, group, mesh.p)
    size = norm(high - low)
    if np.any(size <= 0):
        raise ValueError("Isolated vertex in the reconstructed geometry")
    return group, size


def validation_targets(part, sampler):
    result = np.empty((len(part.parent), 3, 3))
    for start in range(0, len(part.parent), 32768):
        sl = slice(start, start + 32768)
        uvw = PROBES @ part.corners[sl]
        values, _ = sampler(np.repeat(part.parent[sl], 3), uvw.reshape(-1, 3))
        result[sl] = values.reshape(-1, 3, 3)
    return result


def assess(mesh, d, group, size, targets):
    """Area-weighted angular RMS. Degenerate triangles get the worst score."""
    faces = mesh.faces
    owner = group[faces[:, 0]]
    base = cross_faces(mesh.p, faces)
    area = norm(base)
    vectors = cross_faces(mesh.p + d[:, None] * mesh.n, faces)
    lengths = norm(vectors)
    directions = vectors / np.where(lengths > 0, lengths, 1)[:, None]
    error = np.mean(angle(directions[:, None, :], targets) ** 2, axis=1)
    error[lengths == 0] = 180**2
    rms = np.sqrt(
        np.bincount(owner, weights=error * area) / np.bincount(owner, weights=area)
    )
    unsafe = np.sum(base * vectors, axis=1) < 0.05 * area**2
    bad = np.bincount(owner[unsafe], minlength=len(size))
    maximum = np.zeros(len(size))
    np.maximum.at(maximum, group, abs(d))
    return rms, bad, maximum / size


def choose(mesh, part, sampler, m, n, edges_target, user_radius=None):
    """Every candidate is a block-diagonal solve, one block per component.

    Keep the stronger solution unless the next one improves validation by at
    least 3% and 0.02 degrees, with no increase in unsafe face count.
    """
    group, size = scales(mesh)
    radius = (
        MAX_SHIFT * size if user_radius is None else np.full_like(size, user_radius)
    )
    targets = validation_targets(part, sampler)
    chosen = np.full(len(size), STRENGTHS[0])
    best = np.zeros(len(mesh.p))
    best_rms = np.full(len(size), np.inf)
    best_bad = np.zeros(len(size), dtype=int)
    trials = []
    for strength in STRENGTHS:
        trial = {"lambda": strength}
        trials.append(trial)
        try:
            d, stats, _ = integrate(
                mesh,
                m,
                n,
                "h2",
                1.0,
                strength / size[group] ** 2,
                pin_folds=True,
                edge_normals=edges_target,
            )
        except ConvergenceError as exc:
            if strength == STRENGTHS[0]:
                raise
            trial["skipped"] = str(exc)
            continue
        rms, bad, shift = assess(mesh, d, group, size, targets)
        blocked = shift > radius / size
        if strength == STRENGTHS[0]:
            keep = np.ones(len(size), bool)
        else:
            keep = (
                (rms < best_rms - np.maximum(0.02, 0.03 * best_rms))
                & (bad <= best_bad)
                & ~blocked
            )
        chosen[keep] = strength
        best_rms[keep] = rms[keep]
        best_bad[keep] = bad[keep]
        update = keep[group]
        best[update] = d[update]
        trial.update(
            solver=stats,
            rms_deg=rms.tolist(),
            unsafe_faces=bad.tolist(),
            max_relative=shift.tolist(),
            accepted=np.flatnonzero(keep).tolist(),
            over_limit=np.flatnonzero(blocked).tolist(),
        )
    details = {
        "diagonal": size.tolist(),
        "selected": chosen.tolist(),
        "trials": trials,
        "max_shift": MAX_SHIFT if user_radius is None else None,
        "component_limits": (radius / size).tolist(),
        "validation_probes": len(targets) * 3,
        "faces": np.bincount(group[mesh.faces[:, 0]]).tolist(),
    }
    # Refit uses the corresponding per-vertex penalty on its local subset.
    return best, (chosen / size**2)[group], radius[group], details, group

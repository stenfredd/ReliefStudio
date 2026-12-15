"""Estimate subtriangle curvature and project its height back to the output mesh."""

import numpy as np

from .mesh import cross_faces, dot, norm


def edge_heights(points, probes, directions):
    """Estimate midpoint offsets from the difference in two residual slopes per edge.

    The three probes are at permutations of (2/3, 1/6, 1/6). Their separation
    along each edge is 1/2. For a quadratic height over a plane, the midpoint
    offset from the linear chord equals one quarter of this slope difference.
    """
    next_corner = [1, 2, 0]
    cosine = dot(probes, directions)
    # Reject targets facing away and taper grazing directions to avoid division spikes.
    confidence = np.clip((cosine - 0.2) / 0.4, 0, 1)
    slope = -probes / np.maximum(cosine, 0.2)[:, :, None]
    chord = points[:, next_corner] - points
    delta = 0.25 * dot(slope - slope[:, next_corner], chord)
    return delta * np.minimum(confidence, confidence[:, next_corner])


def project(faces, area, heights, fixed):
    """L2 projection of quadratic edge bubbles, using the linear triangle mass matrix."""
    count = len(fixed)

    def scatter(values):
        return np.bincount(faces.ravel(), weights=values.ravel(), minlength=count)

    # Integral of each 4*b_i*b_j bubble against corner k, divided by area/3:
    # 2/5 if k is incident, 1/5 otherwise.
    rhs = scatter(
        area[:, None]
        * (0.4 * heights.sum(axis=1, keepdims=True) - 0.2 * heights[:, [1, 2, 0]])
    )
    mass = scatter(np.broadcast_to(area[:, None], faces.shape))
    correction = np.zeros(count)
    # Three lumped-mass Richardson steps approximate the inverse. The normalized
    # local mass matrix has diagonal 1/2 and off-diagonal entries 1/4.
    for _ in range(3):
        values = correction[faces]
        product = scatter(
            0.25 * area[:, None] * (values + values.sum(axis=1, keepdims=True))
        )
        correction += (rhs - product) / mass
        correction[fixed] = 0
    return correction


def detail(mesh, d, fixed, batches, strength):
    """Retain the H2 solution as the coarse level, fitting only within-face variation."""
    faces = mesh.faces
    positions = mesh.p + d[:, None] * mesh.n
    area = norm(cross_faces(mesh.p, faces)) / 2
    heights = np.full(faces.shape, np.nan)
    for sl, m, n in batches:
        if m.shape != n.shape or m.shape != (len(faces[sl]), 3, 3):
            raise ValueError("Expected three normal probes for every face")
        heights[sl] = edge_heights(positions[faces[sl]], m, n)
    if not np.isfinite(heights).all():
        raise ValueError("Missing or non-finite face probes")
    correction = project(faces, area, heights, fixed)
    correction *= strength
    return d + correction, {
        "strength": strength,
        "rms_correction": float(np.sqrt(np.mean(correction**2))),
        "max_correction": float(np.max(np.abs(correction))),
    }

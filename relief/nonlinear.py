"""Area-weighted normal fitting on shared geometric vertices."""

import numpy as np

from .mesh import cross_faces, dot, norm


class NormalFit:
    def __init__(self, mesh, target, length, lam, subset=None):
        if subset is None:
            self.p = mesh.p
            self.n = mesh.n
            self.faces = mesh.faces
            self.target = target
        else:
            self.vertices, self.faces = np.unique(
                mesh.faces[subset], return_inverse=True
            )
            self.p = mesh.p[self.vertices]
            self.n = mesh.n[self.vertices]
            self.target = target[subset]
            if np.ndim(lam):
                lam = lam[self.vertices]
        self.base = cross_faces(self.p, self.faces)
        self.area = norm(self.base) / 2
        self.penalty = (
            np.bincount(
                self.faces.ravel(),
                weights=np.repeat(self.area / 3, 3),
                minlength=len(self.p),
            )
            * lam
            / length**2
        )

    def geometry(self, d):
        points = self.p + d[:, None] * self.n
        return points, cross_faces(points, self.faces)

    def unsafe(self, vectors):
        # Same signed projected-area threshold as the final geometry guard.
        return dot(vectors, self.base) < 0.05 * dot(self.base, self.base)

    def loss(self, d, vectors):
        lengths = norm(vectors)
        cos = np.divide(
            dot(vectors, self.target),
            lengths,
            out=np.zeros_like(lengths),
            where=lengths > 0,
        )
        squared = d * d if d.ndim == 1 else dot(d, d)
        return float(self.area @ (1 - np.clip(cos, -1, 1)) + self.penalty @ squared)

    def derivatives(self, d, points, vectors):
        """Exact gradient and diagonal of the Gauss-Newton approximation."""
        lengths = norm(vectors)
        lengths[lengths == 0] = np.inf
        normal = vectors / lengths[:, None]
        # d(normal)/d(d_i) = -(normal . N_i) * grad(barycentric_i).
        # grad(barycentric_i) = normal x (p_k - p_j) / |cross|.
        tangent = np.cross(self.target, normal)
        gradient = 2 * self.penalty * d
        diagonal = 2 * self.penalty
        for i in range(3):
            idx = self.faces[:, i]
            opposite = (
                points[self.faces[:, (i + 2) % 3]] - points[self.faces[:, (i + 1) % 3]]
            )
            scale = dot(normal, self.n[idx]) / lengths
            gradient += np.bincount(
                idx,
                weights=self.area * scale * dot(tangent, opposite),
                minlength=len(d),
            )
            diagonal += np.bincount(
                idx,
                weights=self.area * scale**2 * dot(opposite, opposite),
                minlength=len(d),
            )
        return gradient, diagonal

    def optimize(self, initial, fixed, steps, bounded=False, project=None):
        d = initial.copy()
        if bounded:
            lower, upper = np.minimum(initial, 0), np.maximum(initial, 0)
        p, vectors = self.geometry(d)
        # Leave pre-existing invalid faces from the linear solve to the selected guard.
        unsafe = self.unsafe(vectors)
        locked = fixed.copy()
        locked[self.faces[unsafe]] = True
        history = [self.loss(d, vectors)]
        reason = "step_limit"
        rejected = 0
        for _ in range(steps):
            gradient, diagonal = self.derivatives(d, p, vectors)
            direction = -gradient / diagonal
            direction[locked] = 0
            if not np.any(direction):
                reason = "stationary"
                break
            for trial in range(10):
                delta = direction * (0.6 * 2 ** (-trial))
                proposal = d + delta
                if bounded:
                    proposal = np.clip(proposal, lower, upper)
                if project is not None:
                    proposal = project(proposal)
                if bounded or project is not None:
                    delta = proposal - d
                    if not np.any(delta):
                        continue
                points, cross = self.geometry(proposal)
                # Revert only offending corners, then check their neighbours too.
                for _ in range(6):
                    bad = self.unsafe(cross) & ~unsafe
                    if not bad.any():
                        break
                    rejected += int(bad.sum())
                    blocked = self.faces[bad]
                    delta[blocked] = 0
                    proposal[blocked] = d[blocked]
                    points, cross = self.geometry(proposal)
                else:
                    continue
                value = self.loss(proposal, cross)
                if value < history[-1] and value <= history[-1] + 1e-4 * (
                    gradient.ravel() @ delta.ravel()
                ):
                    d, p, vectors = proposal, points, cross
                    history.append(value)
                    break
            else:
                reason = "no_descent"
                break
            if history[-2] - history[-1] <= 1e-6 * history[-2]:
                reason = "relative_tolerance"
                break
        return d, {
            "steps": len(history) - 1,
            "loss": history,
            "reason": reason,
            "unsafe_start": int(unsafe.sum()),
            "reverted_faces_total": rejected,
        }


def refit(mesh, target, original, limited, length, lam):
    """Reduce angular error near backed-off vertices without restoring rejected offsets."""
    faces = mesh.faces
    active = original != limited
    if not active.any():
        return limited, {"reason": "unmodified", "changed_vertices": 0}
    for _ in range(3):
        active[faces[active[faces].any(axis=1)]] = True
    # Include incident faces across the active boundary in the objective,
    # holding the outer ring fixed. Zero displacements remain zero by projection.
    subset = active[faces].any(axis=1)
    fit = NormalFit(mesh, target, length, lam, subset)
    indices = fit.vertices
    result = limited.copy()
    result[indices], stats = fit.optimize(
        limited[indices], ~active[indices], 50, bounded=True
    )
    stats.update(
        active_vertices=int(active.sum()),
        changed_vertices=int(np.count_nonzero(result != limited)),
        triangles=int(subset.sum()),
    )
    return result, stats

"""Bounded object-space corrections to an already guarded reconstruction."""

import numpy as np

from .mesh import cross_faces, dot, edges, norm
from .nonlinear import NormalFit


class XYZFit(NormalFit):
    def __init__(self, mesh, target, origin, slide_limit):
        if not 0 <= slide_limit <= 0.5:
            raise ValueError("Slide limit must be between 0 and 0.5")
        super().__init__(mesh, target, length=1.0, lam=0.05)
        # Limit motion in physical units, independently of mesh resolution.
        i, j = edges(self.faces)
        lengths = norm(mesh.p[i] - mesh.p[j])
        self.radius = np.full(len(mesh.p), np.inf)
        np.minimum.at(self.radius, i, lengths)
        np.minimum.at(self.radius, j, lengths)
        self.penalty /= self.radius**2
        self.origin = origin
        self.slide_limit = slide_limit

    def geometry(self, d):
        points = self.origin + d
        return points, cross_faces(points, self.faces)

    def project(self, d):
        normal = dot(d, self.n)
        tangent = d - normal[:, None] * self.n
        limit = self.slide_limit * self.radius
        scale = np.minimum(1, limit / np.maximum(norm(tangent), 1e-30))
        axial = np.clip(normal, -0.25 * self.radius, 0.25 * self.radius)
        return axial[:, None] * self.n + scale[:, None] * tangent

    def derivatives(self, d, points, vectors):
        """Exact XYZ gradient, preconditioned by the trace of each 3x3 normal block."""
        lengths = norm(vectors)
        lengths[lengths == 0] = np.inf
        normal = vectors / lengths[:, None]
        tangent = np.cross(self.target, normal)
        gradient = 2 * self.penalty[:, None] * d
        diagonal = 2 * self.penalty
        for i in range(3):
            idx = self.faces[:, i]
            opposite = (
                points[self.faces[:, (i + 2) % 3]] - points[self.faces[:, (i + 1) % 3]]
            )
            scale = self.area * dot(tangent, opposite) / lengths
            for k in range(3):
                gradient[:, k] += np.bincount(
                    idx, scale * normal[:, k], minlength=len(d)
                )
            diagonal += np.bincount(
                idx, self.area * dot(opposite, opposite) / lengths**2, minlength=len(d)
            )
        return gradient, diagonal[:, None]

    def solve(self, fixed, steps):
        return self.optimize(
            np.zeros_like(self.origin), fixed, steps, project=self.project
        )

    def metrics(self, correction, length):
        tangent = correction - dot(correction, self.n)[:, None] * self.n
        slide = norm(tangent)
        distance = norm(correction)
        return {
            "slide_limit": self.slide_limit,
            "max_slide_fraction": float(np.max(slide / self.radius)),
            "rms_slide_relative": float(np.sqrt(np.mean(slide**2)) / length),
            "rms_correction_relative": float(np.sqrt(np.mean(distance**2)) / length),
            "max_correction_relative": float(np.max(distance) / length),
        }

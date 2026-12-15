"""Use an inexpensive preview to guide the final conforming subdivision."""

import csv
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .guard import limit
from .maps import face_targets
from .mesh import cross_faces, norm, unit
from .solve import integrate


def probe_errors(flat, corners, targets):
    """Chord distances to flat and smoothly shaded normals at the same three probes."""
    # The probes are halfway from the barycenter to the respective corner.
    smooth = unit(corners + corners.mean(axis=1, keepdims=True))
    return norm(targets - flat[:, None, :]), norm(targets - smooth)


def multipliers(flat_error, smooth_error):
    # Clip each residual to reduce the influence of unresolvable folds. The
    # chord 0.5 corresponds to approximately 29 degrees for unit normals.
    residual = np.minimum(flat_error, 0.5) + np.minimum(smooth_error, 0.5)
    return 1 + 1.5 * (residual + residual[:, [1, 2, 0]])


@dataclass
class Allocation:
    preview_counts: np.ndarray
    rms_deg: np.ndarray
    baseline: np.ndarray

    def write(self, path, ids, parent):
        counts = np.bincount(parent, minlength=len(ids))
        with path.open("w", newline="") as stream:
            out = csv.writer(stream, lineterminator="\n")
            out.writerow(
                [
                    "source_face",
                    "preview_triangles",
                    "preview_rms_deg",
                    "added_triangles",
                    "final_triangles",
                    "baseline_triangles",
                    "delta_vs_baseline",
                ]
            )
            for face, initial, rms, final, baseline in zip(
                ids,
                self.preview_counts,
                self.rms_deg,
                counts,
                self.baseline,
                strict=True,
            ):
                out.writerow(
                    [
                        face,
                        initial,
                        f"{rms:.6f}",
                        final - initial,
                        final,
                        baseline,
                        final - baseline,
                    ]
                )


@dataclass
class Preview:
    """H2 preview in object space. Its displacements never change the unloaded base."""

    length: float
    lam: float
    pin: bool = False
    pin_folds: bool = False
    allocation: Allocation | None = None

    def prepare(self, mesh, part, sampler):
        start = perf_counter()
        m, n = face_targets(sampler, part.parent, part, None, 1)
        d, solver, _ = integrate(
            mesh,
            m,
            n,
            "h2",
            self.length,
            self.lam,
            pin=self.pin,
            pin_folds=self.pin_folds,
            rtol=1e-5,
        )
        faces = mesh.faces
        d, guard = limit(mesh.p, faces, d, d[:, None] * mesh.n, part.parent)
        points = mesh.p + d[:, None] * mesh.n
        self.flat = unit(cross_faces(points, faces))
        self.corners = mesh.export(points).normal[mesh.f]
        self.area = norm(cross_faces(mesh.p, faces)) / 2
        self.factors = np.empty((len(faces), 3))
        self.squared = np.empty(len(faces))
        self.stats = {
            "triangles": len(faces),
            "solver": solver,
            "limited_vertices": guard["limited_vertices"],
            "seconds": perf_counter() - start,
        }

    def observe(self, sl, targets):
        flat, smooth = probe_errors(self.flat[sl], self.corners[sl], targets)

        # Keep the unclipped errors for the area-weighted per-source-face report.
        def square_deg(chord):
            return np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1))) ** 2

        self.squared[sl] = 0.5 * (square_deg(flat) + square_deg(smooth)).mean(axis=1)
        self.factors[sl] = multipliers(flat, smooth)

    def finish(self, parent, baseline, selected):
        area = np.bincount(parent, weights=self.area)
        rms = np.sqrt(np.bincount(parent, weights=self.area * self.squared) / area)
        initial = np.bincount(parent)

        # Each chosen edge adds exactly one child per incident triangle.
        def added(mask):
            return np.bincount(parent, weights=mask.sum(axis=1)).astype(int)

        ordinary = added(baseline)
        delta = added(selected) - ordinary
        self.allocation = Allocation(initial, rms, initial + ordinary)
        del self.area, self.squared, self.factors, self.flat, self.corners
        return dict(
            self.stats,
            gained_triangles=int(delta[delta > 0].sum()),
            lost_triangles=int(-delta[delta < 0].sum()),
            gained_faces=int((delta > 0).sum()),
            lost_faces=int((delta < 0).sum()),
        )

"""Linear (H1, H2) and nonlinear (H3) integration of target normals."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, lsqr

from .maps import mean_copies
from .mesh import components, cross_faces, dot, edges, norm
from .multiscale import detail
from .nonlinear import NormalFit


class ConvergenceError(ValueError):
    """The iterative solver did not return a usable displacement field."""


def boundary(faces, n):
    i, j = edges(faces)
    key = np.minimum(i, j) * n + np.maximum(i, j)
    _, at, count = np.unique(key, return_index=True, return_counts=True)
    at = at[count == 1]
    mask = np.zeros(n, bool)
    mask[i[at]] = mask[j[at]] = True
    return mask


def align(values, mesh, fixed):
    """Fit one additive constant per free chart using all pairs of seam copies."""
    i, j = edges(mesh.f)
    count, labels = components(len(values), i, j)
    pinned = np.bincount(labels[fixed], minlength=count) > 0
    order = np.argsort(mesh.link)
    match = np.flatnonzero(np.diff(mesh.link[order]) == 0)
    a, b = order[match], order[match + 1]
    # Adjacent copies form a spanning chain at multi-chart junctions.
    rows = np.arange(len(a))
    matrix = sparse.coo_matrix(
        (
            np.r_[np.ones(len(a)), -np.ones(len(a))],
            (np.r_[rows, rows], labels[np.r_[a, b]]),
        ),
        shape=(len(a), count),
    ).tocsr()
    offsets = np.zeros(count)
    if len(a) and not pinned.all():
        result = lsqr(
            matrix[:, ~pinned],
            values[b] - values[a],
            atol=1e-10,
            btol=1e-10,
            iter_lim=4 * count,
        )
        if result[1] not in (0, 1, 2, 4, 5):
            raise ValueError("Island offset solve failed")
        offsets[~pinned] = result[0]
    aligned = values + offsets[labels]
    if not pinned.any():
        aligned -= aligned.mean()
    return aligned


def integrate(
    mesh,
    m,
    n,
    method,
    length,
    lam=1000.0,
    pin=False,
    rtol=1e-8,
    maxiter=3000,
    pin_folds=False,
    steps=8,
    probes=None,
    strength=1.0,
    edge_normals=None,
):
    """Release the sparse system before any refinement of H2."""
    if method == "multiscale" and (
        probes is None or not np.isfinite(strength) or strength < 0
    ):
        raise ValueError(
            "Multiscale needs three probes per face and a nonnegative strength"
        )
    if method == "h3" and (steps is None or steps < 1):
        raise ValueError("H3 requires at least one step")
    if edge_normals is not None and (
        method != "h2" or edge_normals.shape != (len(mesh.f), 3, 3)
    ):
        raise ValueError("Edge targets require H2 and three normals per triangle")
    d, stats, fields, fixed = _linear(
        mesh,
        m,
        n,
        "h2" if method in ("h3", "multiscale") else method,
        length,
        lam,
        pin,
        rtol,
        maxiter,
        pin_folds,
        edge_normals,
    )
    if method == "multiscale":
        started = perf_counter()
        d, stats["detail"] = detail(mesh, d, fixed, probes, strength)
        stats["detail"]["seconds"] = perf_counter() - started
    if method == "h3":
        started = perf_counter()
        fit = NormalFit(mesh, m, length, lam)
        d, stats["refinement"] = fit.optimize(d, fixed, steps)
        stats["refinement"]["seconds"] = perf_counter() - started
    return d, stats, fields


def constraints(mesh, geo, face_vectors, pin, pin_folds):
    fixed = boundary(geo, len(mesh.p)) if pin else np.zeros(len(mesh.p), bool)
    stats = {}
    if mesh.locked is not None:
        fixed |= mesh.locked
        stats["locked_vertices"] = int(mesh.locked.sum())
    if pin_folds:
        # A reversed interpolated normal would send adjacent faces in opposite directions.
        conflict = np.einsum("ij,ikj->ik", face_vectors, mesh.n[geo]) <= 0
        pinned = np.unique(geo[conflict])
        stats["fold_vertices"] = len(pinned)
        fixed[pinned] = True
    return fixed, stats


def _linear(
    mesh, m, n, method, length, lam, pin, rtol, maxiter, pin_folds, edge_normals
):
    """Solve weighted two-variable edge equations a*d_i+b*d_j=c by preconditioned CG."""
    geo = mesh.faces
    faces = mesh.f if method == "h1" else geo
    count = len(mesh.uv) if method == "h1" else len(mesh.p)
    face_vectors = cross_faces(mesh.p, geo)
    fixed, stats = constraints(mesh, geo, face_vectors, pin, pin_folds)
    if method == "h1":
        fixed = fixed[mesh.link]
    area = norm(face_vectors) / 2
    i, j = edges(faces)
    gi, gj = edges(geo)
    delta = mesh.p[gj] - mesh.p[gi]
    weight = np.repeat(area, 3) / dot(delta, delta)

    def project(v):
        if edge_normals is not None:
            return dot(edge_normals.reshape(-1, 3), v)
        return np.einsum("fi,fji->fj", m, v.reshape(-1, 3, 3)).ravel()

    c = -project(delta)
    if method == "h1":
        # The difference in heights is the projected tangent slope times the physical step.
        nz = dot(m, n)
        c += (
            np.repeat(nz, 3)
            * np.einsum("fi,fji->fj", n, delta.reshape(-1, 3, 3)).ravel()
        )
        c /= np.repeat(nz.clip(min=0.10), 3)
        weight *= np.repeat(nz.clip(0.1, 1) ** 2, 3)
        stats["grazing_faces"] = int((nz < 0.1).sum())
        a, b = -np.ones_like(c), np.ones_like(c)
    else:
        a, b = -project(mesh.n[gi]), project(mesh.n[gj])
        if method == "relative":
            c += np.einsum("fi,fji->fj", n, delta.reshape(-1, 3, 3)).ravel()
        elif method != "h2":
            raise ValueError("Unknown integration method")

    def accum(x, y):
        return np.bincount(i, weights=x, minlength=count) + np.bincount(
            j, weights=y, minlength=count
        )

    penalty = (
        np.bincount(i, weights=np.repeat(area / 3, 3), minlength=count)
        * lam
        / length**2
    )
    diag = accum(weight * a * a, weight * b * b) + penalty
    rhs = accum(weight * a * c, weight * b * c)
    off = sparse.coo_matrix((weight * a * b, (i, j)), shape=(count, count)).tocsr()
    matrix = off + off.T + sparse.diags(diag)
    free = ~fixed
    if fixed.any():
        matrix = matrix[free][:, free]
    iterations = 0

    def step(_):
        nonlocal iterations
        iterations += 1

    d = np.zeros(count)
    d[free], status = cg(
        matrix,
        rhs[free],
        M=sparse.diags(1 / diag[free]),
        maxiter=maxiter,
        rtol=rtol,
        callback=step,
    )
    residual = norm(matrix @ d[free] - rhs[free]) / max(norm(rhs[free]), 1e-30)
    stats.update(
        iterations=iterations,
        status=int(status),
        relative_residual=float(residual),
        fixed=int(sum(fixed)),
    )
    if status or not np.isfinite(d).all():
        raise ConvergenceError(f"CG did not converge: {stats}")
    fields = {}
    if method == "h1":
        aligned = align(d, mesh, fixed)
        fields = {"before": d, "after": aligned, "uv": mesh.uv, "link": mesh.link}
        stats["gap_before"] = mean_copies(d, mesh.link)[1]
        d, stats["gap_aligned"] = mean_copies(aligned, mesh.link)
    return d, stats, fields, fixed


def periodic_height(dx, dy, width=1.0, height=1.0):
    """Spectral reference for a rectangular periodic plane with analytic slopes."""
    rows, cols = dx.shape
    kx = 2 * np.pi * np.fft.fftfreq(cols, d=width / cols)
    ky = 2 * np.pi * np.fft.fftfreq(rows, d=height / rows)[:, None]
    denom = kx**2 + ky**2
    denom[0, 0] = 1.0
    spectrum = -1j * (kx * np.fft.fft2(dx) + ky * np.fft.fft2(dy)) / denom
    return np.fft.ifft2(spectrum).real

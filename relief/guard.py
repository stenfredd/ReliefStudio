"""Local displacement backtracking. Also runs standalone in Blender for BVH checks."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def crosses(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def intersections(points, faces):
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    return {
        (i, j)
        for i, j in tree.overlap(tree)
        if i < j and not set(faces[i]).intersection(faces[j])
    }


def edge_lengths(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.column_stack(
        [np.linalg.norm(edge, axis=1) for edge in (a - b, b - c, c - a)]
    )


def limit(
    p,
    faces,
    d,
    displacement,
    parent,
    check_bvh=False,
    origin=None,
    edge_limit=None,
    fixed_points=None,
    fixed_faces=None,
):
    # Roll back only the proposed correction. Keep orientation and BVH
    # comparisons relative to the original, undisplaced subdivision.
    if origin is None:
        origin = p
    base = crosses(p, faces)
    area2 = np.einsum("ij,ij->i", base, base)

    def collisions(points):
        if fixed_points is None:
            return intersections(points, faces)
        all_points = np.concatenate((points, fixed_points))
        all_faces = np.concatenate((faces, fixed_faces + len(points)))
        return {
            (i, j) for i, j in intersections(all_points, all_faces) if i < len(faces)
        }

    existing = collisions(p.astype("f4")) if check_bvh else set()
    factor = np.ones(len(p))
    summary = {
        "bvh": check_bvh,
        "base_intersections": len(existing) if check_bvh else None,
    }
    if edge_limit is not None:
        # Compare lengths at export precision, including the zero-step fallback.
        original_lengths = edge_lengths(origin.astype("f4").astype(float), faces)
        if np.any(original_lengths == 0):
            raise ValueError("Degenerate edge before XYZ refinement")
        summary["edge_limit"] = float(edge_limit)
    affected = set()
    for step in range(40):
        points = (origin + factor[:, None] * displacement).astype("f4").astype(float)
        proj = np.einsum("ij,ij->i", base, crosses(points, faces))
        bad = proj < 0.05 * area2
        if not step:
            summary["initial_inverted"] = int((proj < 0).sum())
        if edge_limit is not None:
            change = np.abs(edge_lengths(points, faces) / original_lengths - 1)
            distorted = (change > edge_limit).any(axis=1)
            if not step:
                summary["initial_distorted_faces"] = int(distorted.sum())
            summary["max_edge_change"] = float(change.max())
            bad |= distorted
        if check_bvh:
            hits = collisions(points) - existing
            if not step:
                summary["initial_new_intersections"] = len(hits)
            for i, j in hits:
                bad[i] = True
                if j < len(faces):
                    bad[j] = True
        if not bad.any():
            if check_bvh:
                summary["new_intersections"] = 0
            summary.update(
                iterations=step,
                limited_vertices=int((factor < 1).sum()),
                local_faces=sorted(affected),
            )
            return factor * d, summary
        affected.update(np.unique(parent[bad]).tolist())
        # Reduce all three displacements together, feathering over one extra ring.
        local = np.ones(len(p))
        local[faces[bad]] = 0.5 if step < 8 else 0
        ring = (local[faces] < 1).any(axis=1)
        np.minimum.at(local, faces[ring].ravel(), 0.8)
        factor *= local
    raise ValueError(
        "Local backtracking failed. Try a finer mesh or stronger regularization."
    )


def guard(mesh, d, parent, ids, blender, origin=None, edge_limit=None, obstacles=None):
    vector = d.ndim == 2
    delta = d if vector else d[:, None] * mesh.n
    values = np.ones(len(d)) if vector else d
    options = {} if origin is None else {"origin": origin}
    if obstacles is not None and blender:
        options["fixed_points"], options["fixed_faces"] = obstacles
    if edge_limit is not None:
        options["edge_limit"] = edge_limit
    if blender:
        # This file is also run directly by Blender, outside the package.
        from .runtime import NO_WINDOW, require_blender

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(
                path / "in.npz",
                p=mesh.p,
                faces=mesh.faces,
                d=values,
                displacement=delta,
                parent=parent,
                **options,
            )
            cmd = [
                require_blender(),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                __file__,
                "--",
                folder,
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                creationflags=NO_WINDOW,
            )
            if proc.returncode:
                raise ValueError(proc.stdout + proc.stderr)
            limited = np.load(path / "d.npy")
            report = json.loads((path / "stats.json").read_text())
    else:
        limited, report = limit(mesh.p, mesh.faces, values, delta, parent, **options)
    report["source_faces"] = ids[report.pop("local_faces")].tolist()
    return (limited[:, None] * delta if vector else limited), report


if __name__ == "__main__":
    folder = Path(sys.argv[-1])
    with np.load(folder / "in.npz") as data:
        limited, summary = limit(**data, check_bvh=True)
    np.save(folder / "d.npy", limited)
    (folder / "stats.json").write_text(json.dumps(summary))

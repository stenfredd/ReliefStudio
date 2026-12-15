"""Measure recovered heights and crease normals on analytic triangular patches."""

import argparse
import csv
from pathlib import Path

import numpy as np

from relief.adaptive import Partition
from relief.creases import align
from relief.maps import face_targets
from relief.measure import angle
from relief.mesh import Mesh, cross_faces, unit
from relief.snap import snap
from relief.solve import integrate


def triangle(level):
    mesh = Mesh(
        np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]]),
        np.tile([0.0, 0.0, 1.0], (3, 1)),
        np.eye(3)[:, 1:],
        None,
        np.array([[0, 1, 2]]),
        np.arange(3),
    )
    for _ in range(level):
        mesh = mesh.split()
    return mesh, Partition.uniform(1, level)


def experiment(level=5, slope=1.0, offset=0.0, height=0.6, *, relocate=False):
    mesh, part = triangle(level)
    axis = np.array([1.0, -slope]) / np.hypot(1.0, slope)

    def distance(bary):
        return bary[:, 1:] @ axis - offset

    def sampler(ids, bary):
        grad = height * np.sign(distance(bary))[:, None] * axis
        return unit(np.column_stack([-grad, np.ones(len(ids))])), np.tile(
            [0.0, 0.0, 1.0], (len(ids), 1)
        )

    rng = np.random.default_rng(42)
    bary = rng.dirichlet(np.ones(3), 40000)
    ids = np.zeros(len(bary), int)
    truth, _ = sampler(ids, bary)
    exact = height * np.abs(distance(bary))
    near = np.abs(distance(bary)) < 2 ** (-level)
    for mode in ["base", "align", "snap"] if relocate else ["base", "align"]:
        degrees = None if mode == "base" else 25
        moved = 0
        if mode == "align":
            mesh, part, stats = align(mesh, part, sampler, degrees)
        elif mode == "snap":
            mesh, part, info = snap(triangle(0)[0], mesh, part, sampler, degrees)
            moved = info["moved"]
        else:
            stats = {"flipped": 0}
        m, n = face_targets(sampler, part.parent, part, None, 3)
        d, _, _ = integrate(mesh, m, n, "h2", np.sqrt(2), lam=0.001)
        points = mesh.p + d[:, None] * mesh.n
        face, local = part.coordinates(ids, bary)
        h = np.einsum("ij,ij->i", d[mesh.faces[face]], local)
        error = angle(unit(cross_faces(points, mesh.faces[face])), truth)
        yield {
            "triangles": len(mesh.f),
            "slope": slope,
            "offset": offset,
            "height": height,
            "angle": degrees,
            "flipped": stats["flipped"],
            **({"mode": mode, "moved": moved} if relocate else {}),
            "rmse_relative": np.std(h - exact) / np.ptp(exact),
            "crease_count": int(near.sum()),
            "crease_median": np.median(error[near]),
            "crease_p95": np.percentile(error[near], 95),
            "all_ge20": int((error >= 20).sum()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--snap", action="store_true", help="Also test vertex relocation"
    )
    parser.add_argument(
        "--sweep", action="store_true", help="Test 35 oblique and offset folds"
    )
    args = parser.parse_args()
    rows = []
    cases = [
        {},
        {"offset": 0.007},
        {"slope": 0.68},
        {"slope": -1.0, "offset": 0.375 / np.sqrt(2)},
        {"height": 0.1},
    ]
    if args.sweep:
        cases = [
            {"slope": slope, "offset": offset}
            for slope in (0.4, 0.55, 0.8, 1.0, 1.25, 1.8, 2.5)
            for offset in (-0.014, -0.005, 0, 0.005, 0.014)
        ]
    for params in cases:
        rows.extend(experiment(**params, relocate=args.snap))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

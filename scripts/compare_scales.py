"""Measure both height bands at independent points on a plane of known relief."""

import argparse
import csv
from pathlib import Path

import numpy as np

from relief.maps import face_probes, face_targets
from relief.measure import coordinates
from relief.mesh import Mesh, unit
from relief.solve import integrate


def square(level):
    uv = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])
    mesh = Mesh(
        np.c_[uv, np.zeros(4)],
        np.tile([0.0, 0.0, 1.0], (4, 1)),
        uv,
        None,
        np.array([[0, 1, 2], [0, 2, 3]]),
        np.arange(4),
    )
    for _ in range(level):
        mesh = mesh.split()
    return mesh


def surface(p, frequency):
    x, y = 2 * np.pi * p[:, :2].T
    phase = frequency * x + 5 * y + 0.7
    low = 0.035 * np.cos(x) * np.cos(y)
    high = 0.0025 * np.sin(phase)
    dx = -0.035 * np.sin(x) * np.cos(y) + frequency * 0.0025 * np.cos(phase)
    dy = -0.035 * np.cos(x) * np.sin(y) + 5 * 0.0025 * np.cos(phase)
    return low, high, unit(np.c_[-2 * np.pi * dx, -2 * np.pi * dy, np.ones(len(x))])


def experiment(frequency, level=6, noisy=False):
    base = square(0)
    mesh = square(level)
    parent = np.repeat([0, 1], 4**level)

    def sampler(ids, bary):
        p = np.einsum("ij,ijk->ik", bary, base.p[base.faces[ids]])
        m = surface(p, frequency)[2]
        if noisy:
            # One deterministic quantized normal texture in position space.
            m = image[(p[:, 1] * 512).astype(int), (p[:, 0] * 512).astype(int)]
        return m, np.tile([0.0, 0.0, 1.0], (len(ids), 1))

    if noisy:
        v = (np.arange(512) + 0.5) / 512
        xy = np.stack(np.meshgrid(v, v), axis=-1).reshape(-1, 2)
        rgb = 127.5 * (1 + surface(xy, frequency)[2])
        rgb = np.round(rgb + np.random.default_rng(42).normal(0, 2, rgb.shape)).clip(
            0, 255
        )
        image = unit(rgb / 127.5 - 1).reshape(512, 512, 3)
    rng = np.random.default_rng(2026)
    which = rng.integers(2, size=40000)
    bary = rng.dirichlet(np.ones(3), len(which))
    faces, weights = coordinates(which, bary, level)
    points = np.einsum("ij,ijk->ik", bary, base.p[base.faces[which]])
    low, high, _ = surface(points, frequency)
    basis = np.c_[low, high, np.ones_like(low)]
    for samples in (1, 3):
        m, n = face_targets(sampler, parent, None, level, samples)
        for strength in (0, 0.25, 0.5, 1.0):
            d, _, _ = integrate(
                mesh,
                m,
                n,
                "multiscale" if strength else "h2",
                np.sqrt(2),
                lam=0.01,
                probes=face_probes(sampler, parent, None, level, 3),
                strength=strength,
            )
            h = np.einsum("ij,ij->i", d[mesh.faces[faces]], weights)
            a, b, _ = np.linalg.lstsq(basis, h, rcond=None)[0]
            yield {
                "frequency": frequency,
                "noisy": noisy,
                "samples": samples,
                "strength": strength,
                "coarse_gain": float(a),
                "fine_gain": float(b),
                "rmse": float(np.std(h - low - high)),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    rows = [
        row
        for freq in (8, 13, 20)
        for noisy in (False, True)
        for row in experiment(freq, noisy=noisy)
    ]
    with args.scores.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

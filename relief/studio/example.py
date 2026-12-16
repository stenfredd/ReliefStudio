"""Procedural glazed vessel and a separate embossed normal map."""

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from .. import glb
from ..mesh import unit
from .assets import tangents


def example(folder):
    # A closed radial profile with a rounded lip, a foot and an inner wall.
    profile = np.array(
        [
            [0.06, -1],
            [0.41, -1],
            [0.46, -0.992],
            [0.49, -0.968],
            [0.49, -0.932],
            [0.47, -0.91],
            [0.49, -0.865],
            [0.69, -0.69],
            [0.855, -0.45],
            [0.939, -0.18],
            [0.936, 0.06],
            [0.861, 0.29],
            [0.685, 0.47],
            [0.465, 0.61],
            [0.37, 0.742],
            [0.36, 0.855],
            [0.407, 0.952],
            [0.424, 0.981],
            [0.415, 1.005],
            [0.39, 1.013],
            [0.365, 0.999],
            [0.326, 0.93],
            [0.293, 0.81],
            [0.32, 0.68],
            [0.501, 0.464],
            [0.691, 0.227],
            [0.753, 0.013],
            [0.723, -0.304],
            [0.524, -0.63],
            [0.28, -0.799],
            [0.06, -0.81],
            [0.03, -0.83],
            [0.03, -0.977],
            [0.06, -1],
        ]
    )
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    curve = CubicSpline(arc, profile, bc_type="periodic")
    nx, ny = 144, 96
    u, v = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))

    def point(u, v):
        r, y = curve(v * arc[-1]).T
        a = 2 * np.pi * u
        weight = np.sin(np.pi * np.clip((y + 0.92) / 1.84, 0, 1)) ** 0.72
        twist = 16 * (a - 0.98 * y + 0.13 * np.sin(3 * y))
        ribs = 0.041 * np.cos(twist) - 0.009 * np.cos(twist * 2)
        r = r + weight * ribs * (v < arc[17] / arc[-1])
        return np.stack((r * np.sin(a), y, r * np.cos(a)), axis=-1)

    a, b = u.ravel(), v.ravel()
    eps = 1e-5
    pos = point(a, b)
    normal = unit(
        np.cross(
            point(a + eps, b) - point(a - eps, b), point(a, b + eps) - point(a, b - eps)
        )
    )
    for values in (pos, normal):
        grid = values.reshape(ny + 1, nx + 1, 3)
        grid[:, -1] = grid[:, 0]
        grid[-1] = grid[0]
    start = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    faces = (start[:, None] + [0, 1, nx + 2, 0, nx + 2, nx + 1]).reshape(-1, 3)
    mesh = tangents(glb.Source(pos, normal, np.c_[a, 1 - b], faces))
    glb.save(folder / "source.glb", mesh)
    y, x = (np.indices((1024, 1024)) + 0.5) / 1024
    h = curve((1 - y) * arc[-1])[:, :, 1]
    mask = np.sin(np.pi * np.clip((h + 0.90) / 1.8, 0, 1)) ** 0.6 * (
        (1 - y) < arc[17] / arc[-1]
    )
    phase = 16 * (2 * np.pi * x - 0.98 * h + 0.13 * np.sin(3 * h))
    # Small diagonal ridges on each flute, fading smoothly near the rim.
    relief = mask * (
        0.009 * np.cos(phase * 3) + 0.008 * np.sin(56 * h + 3 * np.cos(phase))
    )
    dy, dx = np.gradient(relief)
    rgb = unit(np.stack([-dx * 190, -dy * 155, np.ones_like(h)], axis=-1))
    Image.fromarray(np.rint(127.5 * (1 + rgb)).astype(np.uint8)).save(
        folder / "external.png"
    )
    return {
        "slots": [{"name": "Ваза", "uv": True}],
        "maps": 0,
        "skipped": 0,
        "triangles": len(faces),
        "vertices": len(mesh.pos),
    }

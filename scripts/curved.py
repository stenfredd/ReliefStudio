"""Reconstruct thin features on a cylindrical patch from exact or RGB normals."""

import argparse
import base64
import csv
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pygltflib as gl
from PIL import Image

from relief import glb
from relief.adaptive import refine
from relief.creases import align
from relief.maps import edge_targets, face_targets, normal_image, target
from relief.measure import angle
from relief.mesh import Mesh, cross_faces, dot, norm, unit
from relief.sampling import MODES, auto_targets
from relief.snap import snap
from relief.solve import integrate

RADIUS = 0.8
CASES = ("groove", "ridge", "crossing")


def cylinder(uv):
    theta = (uv[:, 0] - 0.5) / RADIUS
    z = np.zeros_like(theta)
    n = np.column_stack([np.sin(theta), z, np.cos(theta)])
    t = np.column_stack([np.cos(theta), z, -np.sin(theta)])
    p = RADIUS * n
    p[:, 1] = uv[:, 1]
    return p, n, t


def surface(uv, case, sigma):
    """Height and derivatives in arc length x and axial distance y."""
    x, y = uv.T
    h = np.zeros(len(x))
    gradient = np.zeros_like(uv, dtype=float)
    distance = np.full(len(x), np.inf)
    if case not in CASES or sigma <= 0:
        raise ValueError("Invalid feature or width")
    # Keep peak slope comparable as width changes.
    for feature in ("groove", "ridge") if case == "crossing" else (case,):
        if feature == "groove":
            phase = 2 * np.pi * y + 0.35
            d = x - 0.48 - 0.105 * np.sin(phase)
            deriv = np.column_stack([np.ones(len(x)), -0.21 * np.pi * np.cos(phase)])
            amplitude = -1.4 * sigma
        else:
            phase = 2 * np.pi * x - 0.4
            d = y - 0.52 - 0.075 * np.sin(phase)
            deriv = np.column_stack([-0.15 * np.pi * np.cos(phase), np.ones(len(x))])
            amplitude = 1.4 * sigma
        value = amplitude * np.exp(-0.5 * (d / sigma) ** 2)
        h += value
        gradient -= (d * value / sigma**2)[:, None] * deriv
        distance = np.minimum(distance, abs(d))
    # A radial offset h stretches the circumferential tangent by 1 + h/R.
    local = unit(
        np.column_stack(
            [-gradient[:, 0] / (1 + h / RADIUS), -gradient[:, 1], np.ones(len(x))]
        )
    )
    return h, local, distance


def world(uv, local):
    _, n, t = cylinder(uv)
    return (
        local[:, 0, None] * t
        + local[:, 1, None] * np.array([0, 1, 0])
        + local[:, 2, None] * n
    )


def grid(axis):
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def patch(count):
    uv = grid(np.linspace(0, 1, count + 1))
    p, n, t = cylinder(uv)
    start = np.arange(len(uv)).reshape(count + 1, count + 1)[:-1, :-1].ravel()
    f = start[:, None] + np.array([0, 1, count + 2, 0, count + 2, count + 1])
    return Mesh(
        p,
        n,
        uv,
        np.column_stack([t, np.ones(len(t))]),
        f.reshape(-1, 3),
        np.arange(len(p)),
    )


def coordinates(uv, count):
    cell = np.floor(uv * count).astype(int).clip(0, count - 1)
    x, y = (uv * count - cell).T
    ids = 2 * (cell[:, 0] + count * cell[:, 1]) + (y > x)
    bary = np.where(
        (y > x)[:, None],
        np.column_stack([1 - y, x, y - x]),
        np.column_stack([1 - x, x - y, y]),
    )
    return ids, bary


def texture(case, sigma, resolution):
    uv = grid((np.arange(resolution) + 0.5) / resolution)
    local = surface(uv, case, sigma)[1]
    return (
        np.rint(127.5 * (1 + local)).astype(np.uint8).reshape(resolution, resolution, 3)
    )


def save_input(path, case, sigma):
    """Make the quantized test case available as a standalone GLB input."""
    base = patch(8)
    glb.save(path, glb.Source(base.p, base.n, base.uv, base.f, base.t))
    doc = gl.GLTF2.load_binary(str(path))
    png = BytesIO()
    Image.fromarray(texture(case, sigma, 256)).save(png, format="PNG")
    blob = doc.binary_blob()
    doc.images = [gl.Image(bufferView=len(doc.bufferViews), mimeType="image/png")]
    doc.bufferViews.append(
        gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=png.tell())
    )
    doc.samplers = [gl.Sampler(wrapS=33071, wrapT=33071)]
    doc.textures = [gl.Texture(source=0, sampler=0)]
    doc.materials[0].normalTexture = gl.NormalMaterialTexture(index=0)
    doc.set_binary_blob(blob + png.getvalue())
    doc.buffers[0].byteLength = len(doc.binary_blob())
    doc.save_binary(str(path))


def field(base, case, sigma, resolution, neutral=False):
    if resolution:
        image, _ = normal_image(texture(case, sigma, resolution), neutral)

    def sampler(ids, bary):
        if resolution:
            return target(base, ids, bary, image, wrap=(33071, 33071))
        uv = np.einsum("ij,ijk->ik", bary, base.uv[base.f[ids]])
        return world(uv, surface(uv, case, sigma)[1]), cylinder(uv)[1]

    return sampler


def experiment(
    case, sigma, resolution, budget=8192, size=192, neutral=False, *, sweep=()
):
    count = 8
    base = patch(count)
    sampler = field(base, case, sigma, resolution)
    mesh, part, _ = refine(base, budget, sampler)
    mesh, part, flips = align(mesh, part, sampler, 12)
    mesh, part, shifts = snap(base, mesh, part, sampler, 12)
    if neutral:
        sampler = field(base, case, sigma, resolution, True)
    # Independent evaluation points, staggered to avoid the subdivision diagonals.
    uv = grid(np.arange(size) / size) + np.array([0.37, 0.61]) / size
    ids, bary = coordinates(uv, count)
    faces, weights = part.coordinates(ids, bary)
    exact, local, dist = surface(uv, case, sigma)
    truth = world(uv, local)
    near = dist <= 2.5 * sigma
    length = norm(np.ptp(base.p, axis=0))
    central, n = face_targets(sampler, part.parent, part, None, 1)
    modes = ("face1", "face3", "edge2", "edge4", "edge8", "face12", "auto")
    for mode in sweep or modes:
        m = central
        edges = None
        counts = {}
        limit = None
        if mode == "auto" or sweep:
            kwargs = {"closure_limit": mode} if sweep else {}
            m, _, edges, _, stats = auto_targets(mesh, part, sampler, **kwargs)
            counts = stats["counts"]
            limit = stats["closure_limit"]
            mode = "auto"
        elif mode in ("face3", "face12"):
            m, _ = face_targets(sampler, part.parent, part, None, int(mode[4:]))
        elif mode.startswith("edge"):
            edges, _ = edge_targets(sampler, part, central, int(mode[-1]))
        d, _, _ = integrate(mesh, m, n, "h2", length, lam=0.01, edge_normals=edges)
        positions = (mesh.p + d[:, None] * mesh.n).astype("<f4").astype(float)
        points = np.einsum("ij,ijk->ik", weights, positions[mesh.faces[faces]])
        heights = np.hypot(points[:, 0], points[:, 2]) - RADIUS
        heights -= np.mean(heights - exact)
        diff = heights - exact
        span = np.ptp(exact)
        vectors = cross_faces(positions, mesh.faces)
        bad = dot(vectors, cross_faces(mesh.p, mesh.faces)) <= 0
        err = angle(unit(vectors)[faces], truth)
        yield (
            {
                "case": case,
                "sigma": sigma,
                "texture": resolution,
                "neutral": neutral,
                "mode": mode,
                "closure_limit": limit,
                **{f"auto_{key}": counts.get(key) for key in MODES},
                "triangles": len(mesh.f),
                "flipped": flips["flipped"],
                "moved": shifts["moved"],
                "points": len(uv),
                "detail_points": int(near.sum()),
                "rmse": np.sqrt(np.mean(diff**2)),
                "rmse_relative": np.sqrt(np.mean(diff**2)) / span,
                "detail_rmse_relative": np.sqrt(np.mean(diff[near] ** 2)) / span,
                "background_rmse_relative": np.sqrt(np.mean(diff[~near] ** 2)) / span,
                "detail_median": np.median(err[near]),
                "detail_p95": np.percentile(err[near], 95),
                "all_ge20": int((err >= 20).sum()),
                "inverted_or_collapsed": int(bad.sum()),
            },
            exact.reshape(size, size),
            heights.reshape(size, size),
        )


def pack(heights):
    """Only the interactive preview uses quantization. Metrics use full precision."""
    scale = abs(heights).max() / 32767
    data = np.rint(heights / scale).astype("<i2")
    return {"scale": scale, "data": base64.b64encode(data).decode("ascii")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    scenes = {}
    for case in CASES:
        for sigma in (0.006, 0.012, 0.024):
            name = f"{case}-{sigma}"
            save_input(args.out / f"{name}.glb", case, sigma)
            scenes[name] = results = {}
            for resolution, neutral in ((0, False), (256, False), (256, True)):
                group = "exact" if not resolution else "neutral" if neutral else "rgb"
                for row, truth, heights in experiment(
                    case, sigma, resolution, neutral=neutral
                ):
                    if "truth" not in results:
                        results["truth"] = pack(truth)
                    results[group + "-" + row["mode"]] = {
                        **pack(heights),
                        "rmse": row["rmse_relative"],
                        "angle": row["detail_p95"],
                    }
                    rows.append(row)
    with (args.out / "results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_suffix(".html").read_text()
    (args.out / "compare.html").write_text(
        template.replace("/*scenes*/", json.dumps(scenes, allow_nan=False))
    )


if __name__ == "__main__":
    main()

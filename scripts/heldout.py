"""Measure height against analytic surfaces through a complete two-map GLB export."""

import argparse
import csv
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pygltflib as gl
from PIL import Image

from relief import glb
from relief.mesh import unit

CASES = ("neutral", "oblique", "dipole", "rings")
CONFIGS = {
    "default": [],
    "xyz": ["--xyz-steps", "24"],
    "weak": ["--regularization", "0.01"],
    "weak-neutral": ["--regularization", "0.01", "--neutral-xy"],
}
REG_CASES = ("chirp", "vortex", "tilt")
REG_CONFIGS = {
    "auto": ["--auto-regularization"],
    "auto-neutral": ["--auto-regularization", "--neutral-xy"],
    "auto-wide": [
        "--auto-regularization",
        "--neutral-xy",
        "--max-displacement",
        "0.08",
    ],
}


def surface(case, x, y):
    """Return analytic height, dh/dx and dh/dy at physical coordinates."""
    if case == "neutral":
        return (np.zeros_like(x),) * 3
    if case == "tilt":
        # Deliberately exceeds the conservative 5% component limit.
        return 0.18 * (x - 0.5), np.full_like(x, 0.18), np.zeros_like(x)
    if case in ("chirp", "vortex"):
        k = 2 * np.pi
        phase = k * (x + 3 * x**2 + 1.5 * y)
        slope = 0.012 * k * np.cos(phase)
        return 0.012 * np.sin(phase), slope * (1 + 6 * x), slope * 1.5
    if case == "oblique":
        k = 2 * np.pi
        a, b = k * (1.3 * x - 0.7 * y) + 0.2, k * (4 * x + 5 * y)
        u, v = 0.034 * k * np.cos(a), -0.003 * k * np.sin(b)
        return 0.034 * np.sin(a) + 0.003 * np.cos(b), 1.3 * u + 4 * v, -0.7 * u + 5 * v
    if case == "dipole":
        totals = np.zeros((3, *x.shape))
        for amplitude, cx, cy, sx, sy in (
            (0.04, 0.49, 0.56, 0.09, 0.135),
            (-0.028, 0.57, 0.34, 0.052, 0.084),
        ):
            h = amplitude * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
            totals += np.stack([h, -h * (x - cx) / sx**2, -h * (y - cy) / sy**2])
        return totals
    if case == "rings":
        u, v = x - 0.44, y - 0.51
        r2 = u * u + v * v
        envelope = 0.014 * np.exp(-8 * r2)
        slope = envelope * (-8 * np.cos(110 * r2) - 110 * np.sin(110 * r2))
        return envelope * np.cos(110 * r2), 2 * u * slope, 2 * v * slope
    raise ValueError(case)


def patch(right):
    uv = np.array([[0.0, 0], [1.0, 0], [1.0, 1], [0.0, 1]])
    pos = np.c_[(uv[:, 0] + right) * 0.5, uv[:, 1], np.zeros(4)]
    return glb.Source(
        pos,
        np.tile([0.0, 0, 1], (4, 1)),
        uv[:, ::-1] if right else uv,
        np.array([[0, 1, 2], [0, 2, 3]]),
        np.tile([0, 1, 0, -1] if right else [1, 0, 0, 1], (4, 1)),
    )


def save_input(path, case):
    glb.save_parts(path, [("left", patch(0)), ("right", patch(1))])
    doc = glb.document(path)
    blob = bytearray(doc.binary_blob())
    doc.samplers = [gl.Sampler(wrapS=33071, wrapT=33071)]
    doc.materials = []
    for right in range(2):
        size = (128, 256) if right else (256, 128)
        v, u = (np.indices(size) + 0.5) / np.array(size)[:, None, None]
        x, y = (0.5 + 0.5 * v, u) if right else (0.5 * u, v)
        _, dx, dy = surface(case, x, y)
        if case == "vortex":
            # A rotational slope field has non-zero curl. It is intentionally
            # absent from the reference height to test inconsistent normals.
            dx = dx - 0.16 * (y - 0.5)
            dy = dy + 0.16 * (x - 0.5)
        a, b = (dy, dx) if right else (dx, dy)
        normal = unit(np.stack([-a, -b, np.ones_like(a)], axis=-1))
        png = BytesIO()
        Image.fromarray(np.rint(127.5 * (1 + normal)).astype(np.uint8)).save(
            png, format="PNG"
        )
        doc.images.append(
            gl.Image(bufferView=len(doc.bufferViews), mimeType="image/png")
        )
        doc.bufferViews.append(
            gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=png.tell())
        )
        blob.extend(png.getvalue())
        blob.extend(bytes(-len(blob) % 4))
        doc.textures.append(gl.Texture(source=right, sampler=0))
        doc.materials.append(
            gl.Material(normalTexture=gl.NormalMaterialTexture(index=right))
        )
        doc.meshes[right].primitives[0].material = right
    doc.buffers[0].byteLength = len(blob)
    doc.set_binary_blob(bytes(blob))
    doc.save_binary(str(path))


def measure(folder, case, config, points):
    truth = surface(case, *points.T)[0]
    heights = np.load(folder / "heights.npy")
    if heights.shape != truth.shape or not np.isfinite(heights).all():
        raise ValueError(f"Incomplete ray coverage: {folder}")
    delta = heights - truth
    delta -= delta.mean()
    rmse = np.sqrt(np.mean(delta**2))
    report = json.loads((folder / "report.json").read_text())
    return {
        "case": case,
        "config": config,
        "triangles": report["triangles"],
        "rays": len(points),
        "rmse": rmse,
        "rmse_percent": 100 * rmse / np.ptp(truth) if np.ptp(truth) else None,
        "max_error": np.max(np.abs(delta)),
        "seam_gap": report["seam_check"]["max_gap"],
        "median_deg": report["angles"]["all"]["result_deg"][0],
        "p95_deg": report["angles"]["all"]["result_deg"][1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--regularization",
        action="store_true",
        help="Include automatic regularization, inconsistent slopes and a steep plane",
    )
    args = parser.parse_args()
    folder = args.out
    cases = CASES + REG_CASES if args.regularization else CASES
    configs = {**CONFIGS, **REG_CONFIGS} if args.regularization else CONFIGS
    folder.mkdir(parents=True, exist_ok=False)
    points = np.random.default_rng(20261216).uniform(0.01, 0.99, (32768, 2))
    np.save(folder / "points.npy", points)
    runs = {}
    for case in cases:
        path = folder / f"{case}.glb"
        save_input(path, case)
        for config, options in configs.items():
            dest = folder / f"{case}-{config}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "relief",
                    "scene",
                    path,
                    "--budget",
                    "16384",
                    *options,
                    "--out",
                    dest,
                ],
                check=True,
            )
            runs[dest] = (case, config)
    subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            Path(__file__).with_name("height_rays.py"),
            "--",
            folder / "points.npy",
            *runs,
        ],
        check=True,
    )
    rows = [measure(dest, *info, points) for dest, info in runs.items()]
    if args.regularization:
        for dest, row in zip(runs, rows, strict=True):
            report = json.loads((dest / "report.json").read_text())
            auto = report.get("auto_regularization")
            row["lambda"] = (
                auto["selected"][0] if auto else report["parameters"]["regularization"]
            )
            row["max_relative"] = report["displacement"]["max_relative"]
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

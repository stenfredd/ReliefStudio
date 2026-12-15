"""Measure density, direction, boundary and guard effects at fixed UV texels."""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from relief import glb
from relief.adaptive import refine
from relief.bake import coordinates, rasterize
from relief.guard import guard
from relief.maps import face_targets, target
from relief.measure import angle
from relief.mesh import Mesh, analyze, cross_faces, dot, norm, prepare, unit
from relief.solve import integrate


def geometric_normals(mesh):
    """Angle-weighted normals of the undisplaced, subdivided surface."""
    faces = mesh.faces
    normals = unit(cross_faces(mesh.p, faces))
    result = np.zeros_like(mesh.p)
    for k in range(3):
        v = mesh.p[faces[:, k]]
        a = unit(mesh.p[faces[:, (k + 1) % 3]] - v)
        b = unit(mesh.p[faces[:, (k + 2) % 3]] - v)
        weights = np.arccos(np.clip(dot(a, b), -1, 1))
        np.add.at(result, faces[:, k], weights[:, None] * normals)
    return unit(result)


def isolated(mesh, subset):
    # Detach one original triangle, retaining exactly the same child ordering.
    v, f = np.unique(mesh.faces[subset], return_inverse=True)
    return Mesh(mesh.p[v], mesh.n[v], None, None, f, np.arange(len(v)))


def load_run(folder, digest, refit):
    report = json.loads((folder / "report.json").read_text())
    params = report["parameters"]
    if not (
        report["input_sha256"] == digest
        and params["method"] == "h2"
        and params["seed"] is None
        and params["guard"] == "blender"
        and params["pin_folds"]
        and not params.get("auto_focus")
        and params.get("focus_face") is None
        and params.get("refit", False) == refit
        and params["budget"] is not None
        and not params["flip_green"]
        and params["face_samples"] == 1
        and params["mesh"] == params["primitive"] == 0
        and params["regularization"] == 1000
    ):
        raise ValueError(
            f"Expected whole-model H2 with --pin-folds --guard blender, refit={refit}: {folder}"
        )
    return params["budget"], glb.load(folder / "result.glb")[0]


def diagnose(path, control, refitted, seeds):
    src, info, image = glb.load(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    budget, before = load_run(control, digest, False)
    final_budget, after = load_run(refitted, digest, True)
    if budget != final_budget:
        raise ValueError("Mismatched budgets")
    top = analyze(src)
    ids = np.arange(len(src.faces))
    if min(seeds) < 0 or max(seeds) >= len(ids) or top.mixed[seeds].any():
        raise ValueError("Expected source faces with consistent tangent handedness")
    base = prepare(src, top, ids, 0)
    length = norm(np.ptp(src.pos, axis=0))
    data = np.asarray(image.convert("RGB"), dtype=np.float32) / 255

    def sampler(which, bary):
        return target(base, which, bary, data, info["scale"], info["wrap"])

    mesh, part, _ = refine(base, budget, sampler)
    for output in (before, after):
        if not (
            np.array_equal(output.faces, mesh.f)
            and np.array_equal(output.uv, mesh.uv.astype("f4"))
        ):
            raise ValueError("Unexpected subdivision in exported GLB")
    m, n = face_targets(sampler, part.parent, part, None, 1)
    owners = rasterize(src, image.size)
    pixels = np.flatnonzero(np.isin(owners, seeds))
    y, x = np.divmod(pixels, image.width)
    source = owners[pixels]
    _, bary = coordinates(src, source, (np.c_[x, y] + 0.5) / image.size)
    truth, _ = sampler(source, bary)
    children = part.locate(source, bary)
    faces = mesh.faces
    observed = faces[children]

    def solve(a, pin=False, selection=slice(None)):
        return integrate(a, m[selection], n[selection], "h2", length, pin_folds=pin)[0]

    d = solve(mesh, True)
    local, _ = guard(mesh, d, part.parent, ids, False)
    raw = mesh.p + d[:, None] * mesh.n
    unpinned = mesh.p + solve(mesh)[:, None] * mesh.n
    geo = replace(mesh, n=geometric_normals(mesh))
    alternate = geo.p + solve(geo)[:, None] * geo.n

    def scores(label, p, f):
        errors = angle(unit(cross_faces(p, f)), truth)
        for seed in seeds:
            at = source == seed
            if not at.any():
                raise ValueError(f"No unambiguous pixels on source face {seed}")
            yield row(seed, label, errors[at])

    def row(seed, label, values):
        return {
            "budget": budget,
            "source_face": seed,
            "variant": label,
            "triangles": int(counts[seed]),
            "pixels": len(values),
            "median_deg": float(np.median(values)),
            "p95_deg": float(np.percentile(values, 95)),
            "ge20": int((values >= 20).sum()),
        }

    counts = np.bincount(part.parent)
    for label, points in [
        ("base", mesh.p),
        ("geometric_free", alternate),
        ("source_free", unpinned),
        ("source_pinned", raw),
        ("local", mesh.p + local[:, None] * mesh.n),
    ]:
        yield from scores(label, points, observed)
    for label, out in [("blender", before), ("refit", after)]:
        yield from scores(label, out.pos, out.faces[children])

    # The detached cases are diagnostic fits. Their boundaries can move freely.
    for seed in seeds:
        selection = np.flatnonzero(part.parent == seed)
        patch = isolated(mesh, selection)
        constant = unit(cross_faces(src.pos, src.faces[[seed]]))[0]
        at = source == seed
        local_faces = patch.faces[np.searchsorted(selection, children[at])]
        for label, a in [
            ("detached", patch),
            (
                "detached_axis",
                replace(patch, n=np.broadcast_to(constant, patch.n.shape)),
            ),
        ]:
            p = a.p + solve(a, selection=selection)[:, None] * a.n
            errors = angle(unit(cross_faces(p, local_faces)), truth[at])
            yield row(seed, label, errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("refitted", type=Path)
    parser.add_argument(
        "--faces",
        nargs="+",
        type=int,
        default=[5780, 2500, 2517, 5777, 1664, 15577, 16513, 2434, 7429, 6377],
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    rows = list(diagnose(args.input, args.control, args.refitted, args.faces))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

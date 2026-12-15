"""Compare guarded runs at matching topology, texels and orthographic views."""

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from relief import glb
from relief.bake import rasterize, tangent_frame
from relief.measure import angle
from relief.mesh import cross_faces, edges, norm, unit


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def silhouettes(mesh, center, span, resolution=1024):
    """Union of all projected triangles, including overlapping layers."""
    normalized = (mesh.pos - center) / span + 0.5
    vectors = cross_faces(normalized, mesh.faces)
    for axis in range(3):
        uv = np.delete(normalized, axis, axis=1)
        projected = replace(mesh, uv=uv, faces=mesh.faces[vectors[:, axis] != 0])
        yield rasterize(projected, (resolution, resolution)) != -1


def shape(control, result, center, span, reference):
    if not (
        np.array_equal(control.faces, result.faces)
        and np.array_equal(control.uv, result.uv)
    ):
        raise ValueError("Runs must use identical triangle indices and UV coordinates")
    i, j = edges(control.faces)

    def lengths(s):
        return norm(s.pos[i] - s.pos[j])

    ratio = lengths(result) / lengths(control)
    row = {
        "edge_change_p95": float(np.percentile(abs(ratio - 1), 95)),
        "edge_ratio_min": float(ratio.min()),
        "edge_ratio_max": float(ratio.max()),
    }
    for axis, a, b in zip(
        "xyz", reference, silhouettes(result, center, span), strict=True
    ):
        row[f"silhouette_{axis}_xor_over_union"] = np.count_nonzero(a ^ b) / max(
            1, np.count_nonzero(a | b)
        )
    return row


def probes(src, image, scale, seeds):
    if min(seeds) < 0 or max(seeds) >= len(src.faces):
        raise ValueError("Invalid source face")
    if np.any(np.ptp(src.tangent[src.faces[seeds], 3], axis=1)):
        raise ValueError("Expected faces with consistent tangent handedness")
    owners = rasterize(src, image.size)
    idx = np.flatnonzero(np.isin(owners, seeds))
    source = owners[idx]
    y, x = np.divmod(idx, image.width)
    uv = (np.c_[x, y] + 0.5) / image.size
    frame = tangent_frame(src, source, uv)
    goal = np.asarray(image.convert("RGB"))[y, x] / 127.5 - 1
    goal[:, :2] *= scale
    target = np.einsum("ijk,ij->ik", frame, unit(goal))

    def measure(result):
        faces = rasterize(result, image.size)[idx]
        if (faces < 0).any():
            raise ValueError("Selected face contains missing or ambiguous texels")
        errors = angle(unit(cross_faces(result.pos, result.faces[faces])), target)
        row = {}
        for seed in seeds:
            subset = errors[source == seed]
            if not len(subset):
                raise ValueError(f"No texels for face {seed}")
            row[f"face_{seed}_median"], row[f"face_{seed}_p95"] = np.percentile(
                subset, [50, 95]
            )
            row[f"face_{seed}_ge20"] = int((subset >= 20).sum())
        return row

    return measure


def compare(path, runs, seeds):
    src, info, image = glb.load(path)
    center = (src.pos.max(axis=0) + src.pos.min(axis=0)) / 2
    span = 1.1 * norm(np.ptp(src.pos, axis=0))
    measure = probes(src, image, info["scale"], seeds)
    source_hash = digest(path)
    target_hash = digest(runs[0][1] / "target.png")
    for index, (model, bake) in enumerate(runs):
        output = model / "result.glb"
        r = json.loads((model / "report.json").read_text())
        b = json.loads((bake / "report.json").read_text())
        if not (
            source_hash == r["input_sha256"] == b["input_sha256"]
            and b["result_sha256"] == digest(output)
            and target_hash == digest(bake / "target.png")
        ):
            raise ValueError("Mismatched GLB or target map")
        for params in (r["parameters"], b["parameters"]):
            if params["flip_green"] or params["mesh"] or params["primitive"]:
                raise ValueError(
                    "Expected default mesh, primitive and green convention"
                )
        result = glb.load(output)[0]
        if index == 0:
            control = result
            reference = list(silhouettes(control, center, span))
        params = r["parameters"]
        row = {
            "triangles": r["triangles"],
            "auto_focus": int(params.get("auto_focus", False)),
            "refit": int(params["refit"]),
            "steps": r.get("xyz", {}).get("steps", 0),
            "slide_limit": params.get("slide_limit"),
            "edge_limit": params.get("edge_limit"),
            "sha256": b["result_sha256"],
            "seconds": sum(r["seconds"].values()),
            "peak_rss_kib": r["peak_rss_kib"],
            "max_correction_relative": r.get("xyz", {}).get(
                "max_correction_relative", 0
            ),
            "final_new_intersections": r["guard"]["new_intersections"],
            "inverted": r["integrity"]["inverted"],
            "collapsed": r["integrity"]["collapsed"],
            "max_gap": r["seam_check"]["max_gap"],
        }
        if any(
            row[k] != 0
            for k in ("final_new_intersections", "inverted", "collapsed", "max_gap")
        ):
            raise ValueError("Expected clean Blender guard and seam checks")
        row.update(shape(control, result, center, span, reference))
        row.update(measure(result))
        for key in ("all", "seam_faces", "steep"):
            for name in ("result", "smooth"):
                row[f"{key}_{name}_median"], row[f"{key}_{name}_p95"] = r["angles"][
                    key
                ][name + "_deg"]
        for name in ("flat", "smooth"):
            row[f"bake_{name}_median"], row[f"bake_{name}_p95"] = b["angles"]["all"][
                name + "_deg"
            ]
            row[f"bake_{name}_ge20"] = b["angles"]["all"][name + "_ge20"]
        yield {
            key: round(value, 8) if isinstance(value, float) else value
            for key, value in row.items()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        nargs=2,
        required=True,
        metavar=("MODEL", "BAKE"),
    )
    parser.add_argument("--faces", type=int, nargs="+", default=[5780, 2500])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    rows = list(compare(args.input, args.run, args.faces))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

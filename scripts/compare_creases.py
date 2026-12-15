"""Compare triangulation, vertex relocation or normal sampling using rebakes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from relief import glb
from relief.creases import quality
from relief.mesh import analyze, norm
from relief.snap import uv_area
from scripts.compare_xyz import digest, silhouettes


def compare(path, runs, *, snap=False, sampling=False):
    src = glb.load(path)[0]
    center = (src.pos.max(axis=0) + src.pos.min(axis=0)) / 2
    span = 1.1 * norm(np.ptp(src.pos, axis=0))
    source_hash = digest(path)
    target_hash = digest(runs[0][1] / "target.png")
    parameter = "snap_angle" if snap else "crease_angle"
    varied = (
        {"edge_samples", "face_samples", "neutral_xy", "auto_sample"}
        if sampling
        else {parameter}
    )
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
        # Older reports predate the optional RGB correction.
        params = {
            k: v
            for k, v in {
                "auto_sample": False,
                "neutral_xy": False,
                **r["parameters"],
            }.items()
            if v is not None and k not in ("input", "out") and k not in varied
        }
        result = glb.load(output)[0]
        topology = analyze(result).report
        counts = tuple(
            b["angles"].get(group, {}).get("count", 0) for group in ("all", "sharp")
        )
        if index == 0:
            baseline = params
            baseline_counts = counts
            control = result
            reference = list(silhouettes(result, center, span))
            original = topology["geometric"]
            p = r["parameters"]
            if sampling and (
                p["face_samples"] != 1 or p.get("edge_samples") or p.get("neutral_xy")
            ):
                raise ValueError(
                    "First run must use one face sample without corrections"
                )
            if not sampling and p.get(parameter) is not None:
                raise ValueError("First run must be the control")
        if counts != baseline_counts:
            raise ValueError(f"Inconsistent pixel groups, repeat both bakes: {bake}")
        settings = r.get("creases", {})
        flipped = settings.get("flipped", 0)
        if baseline != params or topology["geometric"] != original:
            raise ValueError(f"Inconsistent topology or settings: {model}")
        extra = {}
        if sampling:
            if not np.array_equal(result.faces, control.faces) or not np.array_equal(
                result.uv, control.uv
            ):
                raise ValueError(
                    "Sampling requires identical face indices and UV coordinates"
                )
            extra = {
                "face_samples": r["parameters"]["face_samples"],
                "edge_samples": r["parameters"].get("edge_samples"),
                "fallback": r.get("edge_sampling", {}).get("fallback"),
                "neutral_pixels": r.get("neutral_pixels", 0),
                "auto_sample": bool(r.get("auto_sampling")),
                **{
                    f"auto_{key}": r.get("auto_sampling", {}).get("counts", {}).get(key)
                    for key in ("face1", "face3", "edge2", "face12")
                },
            }
        elif snap:
            if (
                not np.array_equal(result.faces, control.faces)
                or result.uv.shape != control.uv.shape
            ):
                raise ValueError("Vertex relocation requires identical face indices")
            before = uv_area(control.uv[control.faces])
            after = uv_area(result.uv[result.faces])
            if (before * after <= 0).any():
                raise ValueError("Collapsed or flipped UV triangle")
            movement = norm((result.uv - control.uv) * b["size"])
            info = r.get("snap", {})
            extra = {
                "snap_angle": info.get("angle_deg"),
                "moved": info.get("moved", 0),
                "moved_uv": np.count_nonzero(movement),
                "max_shift_pixels": movement.max(),
                "min_uv_area_ratio": (after / before).min(),
                "max_uv_area_ratio": (after / before).max(),
            }
        elif not (
            np.array_equal(result.uv, control.uv)
            and result.faces.shape == control.faces.shape
            and (result.faces != control.faces).any(axis=1).sum() == 2 * flipped
        ):
            raise ValueError(f"Inconsistent UV or edge changes: {model}")
        q = quality(*result.pos[result.faces].transpose(1, 0, 2))
        row = {
            "triangles": len(result.faces),
            "angle": settings.get("angle_deg"),
            "flipped": flipped,
            "source_faces": settings.get("source_faces", 0),
            **extra,
            "sha256": b["result_sha256"],
            "seconds": sum(r["seconds"].values()),
            "peak_rss_kib": r["peak_rss_kib"],
            "quality_p01": np.percentile(q, 1),
            "quality_median": np.median(q),
            "new_intersections": r["guard"]["new_intersections"],
            "inverted": r["integrity"]["inverted"],
            "collapsed": r["integrity"]["collapsed"],
            "max_gap": r["seam_check"]["max_gap"],
            "boundary": original["boundary"],
            "nonmanifold": original["nonmanifold"],
            "wrong_winding": original["wrong_winding"],
        }
        for axis, a, z in zip(
            "xyz",
            reference,
            silhouettes(result, center, span) if index else reference,
            strict=True,
        ):
            row[f"silhouette_{axis}_xor_over_union"] = np.count_nonzero(a ^ z) / max(
                1, np.count_nonzero(a | z)
            )
        for group in ("all", "seam_faces", "steep"):
            row[group + "_median"], row[group + "_p95"] = r["angles"][group][
                "result_deg"
            ]
        for group in ("all", "sharp"):
            stats = b["angles"].get(group, {})
            row[group + "_pixels"] = stats.get("count", 0)
            for name in ("flat", "smooth"):
                key = f"bake_{group}_{name}"
                row[key + "_median"], row[key + "_p95"] = stats.get(
                    name + "_deg", [None, None]
                )
                row[key + "_ge20"] = stats.get(name + "_ge20")
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sampling",
        action="store_true",
        help="Compare normal sampling on fixed UV triangles",
    )
    mode.add_argument(
        "--snap",
        action="store_true",
        help="Compare relocated vertices with fixed triangle indices",
    )
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        nargs=2,
        required=True,
        metavar=("MODEL", "BAKE"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    rows = list(compare(args.input, args.run, snap=args.snap, sampling=args.sampling))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

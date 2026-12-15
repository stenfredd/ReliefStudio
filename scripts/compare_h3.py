"""Reproduce the H2/H3 comparison on the five fixed patches of the example model."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def p95(angles, group):
    return angles[group]["result_deg"][1] if group in angles else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    with (args.destination / "scores.csv").open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "triangles",
                "face_samples",
                "method",
                "steps",
                "median",
                "p95",
                "seam_p95",
                "steep_count",
                "steep_p95",
                "inverted",
                "max_gap",
            ]
        )
        # Keep the same density (16 triangles per original face on average, including padding).
        for seed, faces in [
            (21088, 100),
            (17475, 112),
            (2770, 151),
            (22256, 50),
            (6377, 97),
        ]:
            for samples in (1, 3):
                for steps in (0, 2, 8, 24):
                    method = "h3" if steps else "h2"
                    dest = args.destination / f"{seed}-{samples}-{steps}"
                    cmd = [
                        sys.executable,
                        "-m",
                        "relief",
                        "normals",
                        "models/cacodemon.glb",
                        "--seed",
                        str(seed),
                        "--budget",
                        str(faces * 16),
                        "--guard",
                        "blender",
                        "--pin-folds",
                        "--method",
                        method,
                        "--face-samples",
                        str(samples),
                        "--out",
                        str(dest),
                    ]
                    if steps:
                        cmd += ["--steps", str(steps)]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                    r = json.loads((dest / "report.json").read_text())
                    a = r["angles"]

                    out.writerow(
                        [
                            seed,
                            r["triangles"],
                            samples,
                            method,
                            r["solver"].get("refinement", {}).get("steps", 0),
                            *a["all"]["result_deg"],
                            p95(a, "seam_faces"),
                            a.get("steep", {}).get("count", 0),
                            p95(a, "steep"),
                            r["integrity"]["inverted"],
                            r["seam_check"].get("max_gap"),
                        ]
                    )
                    stream.flush()


if __name__ == "__main__":
    main()

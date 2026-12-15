"""Reproducible sweep on the four training patches. Each trial has a fresh process."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--input", type=Path, default=Path("models/cacodemon.glb"))
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    with (args.destination / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "seed",
                "method",
                "level",
                "lambda",
                "base",
                "median",
                "p95",
                "seam_p95",
                "flipped",
                "max_relative",
                "solve_s",
            ]
        )
        for seed in [21088, 17475, 2770, 22256]:
            for method in ["h1", "h2", "relative"]:
                for level, lam in [
                    (2, 1000),
                    (3, 1000),
                    (4, 1000),
                    (3, 100),
                    (3, 10000),
                ]:
                    dest = args.destination / f"{seed}-{method}-{level}-{lam}"
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "relief",
                            "normals",
                            str(args.input),
                            "--seed",
                            str(seed),
                            "--guard",
                            "off",
                            "--level",
                            str(level),
                            "--regularization",
                            str(lam),
                            "--method",
                            method,
                            "--out",
                            str(dest),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                    r = json.loads((dest / "report.json").read_text())
                    a = r["angles"]
                    writer.writerow(
                        [
                            seed,
                            method,
                            level,
                            lam,
                            a["all"]["base_deg"][0],
                            *a["all"]["result_deg"],
                            a.get("seam_faces", {}).get("result_deg", [None, None])[1],
                            r["integrity"]["inverted"],
                            r["max_relative"],
                            r["seconds"]["solve"],
                        ]
                    )
                    stream.flush()


if __name__ == "__main__":
    main()

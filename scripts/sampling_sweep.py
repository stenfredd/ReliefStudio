"""Calibrate closure on cylinder scenes and evaluate on unseen widths and resolutions."""

import argparse
import csv
from pathlib import Path

from scripts.curved import CASES, experiment


def trials():
    for case in CASES:
        for sigma in (0.006, 0.012, 0.024):
            for row, *_ in experiment(
                case, sigma, 256, neutral=True, sweep=(0, 0.001, 0.003, 0.01, 0.03, 0.1)
            ):
                yield {"set": "calibration", **row}
    for case in CASES:
        for sigma in (0.008, 0.018):
            for size in (128, 512):
                for row, *_ in experiment(case, sigma, size, neutral=True):
                    yield {"set": "test", **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("x", newline="") as stream:
        for index, row in enumerate(trials()):
            if index == 0:
                writer = csv.DictWriter(stream, row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()

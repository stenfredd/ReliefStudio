"""Measure single-thread solver CPU time with identical precomputed H2/H3 inputs."""

import json
import os
from time import process_time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from relief.adaptive import refine
from relief.glb import load
from relief.maps import face_targets, target
from relief.mesh import analyze, norm, prepare
from relief.solve import integrate


def main():
    src, info, image = load("models/cacodemon.glb")
    base = prepare(src, analyze(src, info["size"]), np.arange(len(src.faces)), 0)
    data = np.asarray(image.convert("RGB"), dtype=np.float32) / 255

    def sampler(ids, bary):
        return target(base, ids, bary, data, info["scale"], info["wrap"])

    mesh, part, _ = refine(base, 414368, sampler)
    m, n = face_targets(sampler, part.parent, part, None, 3)
    length = norm(np.ptp(src.pos, axis=0))
    times = {"h2": [], "h3": []}
    previous = {}
    for order in [("h2", "h3"), ("h3", "h2"), ("h2", "h3")]:
        for method in order:
            start = process_time()
            d, stats, _ = integrate(mesh, m, n, method, length, pin_folds=True)
            times[method].append(process_time() - start)
            if method in previous:
                np.testing.assert_array_equal(previous[method], d)
            previous[method] = d
            assert stats["status"] == 0
    print(
        json.dumps(
            {
                "triangles": len(mesh.f),
                "face_samples": 3,
                "steps": 8,
                "solver_cpu_seconds": times,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

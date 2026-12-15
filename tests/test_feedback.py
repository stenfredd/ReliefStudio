import csv
import json

import numpy as np
import pytest

from relief.adaptive import refine
from relief.feedback import Preview, multipliers, probe_errors
from relief.mesh import unit
from scripts.compare_scales import square


def flat(ids, bary):
    n = np.tile([0.0, 0.0, 1.0], (len(ids), 1))
    return n, n


def test_probe_location_and_edge_weights():
    corners = np.eye(3)[None]
    target = unit(np.array([[[4.0, 1, 1], [1, 4, 1], [1, 1, 4]]]))
    geometric, smooth = probe_errors(target[:, 0], corners, target)
    np.testing.assert_allclose(smooth, 0, atol=1e-14)
    assert geometric[0, 0] == 0
    np.testing.assert_allclose(multipliers(geometric, smooth), [[1.75, 2.5, 1.75]])
    # Opposite normals reach the cap on both channels.
    np.testing.assert_array_equal(multipliers(2 * np.ones((1, 3)), np.ones((1, 3))), 4)


def test_preview_preserves_flat_subdivision():
    base = square(0)
    preview = Preview(1, 1)
    control, part, _ = refine(base, 298, flat)
    mesh, guided, stats = refine(base, 298, flat, preview=preview)
    np.testing.assert_array_equal(mesh.f, control.f)
    np.testing.assert_array_equal(mesh.p, control.p)
    np.testing.assert_array_equal(guided.corners, part.corners)
    np.testing.assert_array_equal(preview.allocation.rms_deg, 0)
    assert stats["auto_focus"]["gained_triangles"] == 0
    _, _, stats = refine(base, 2, flat, preview=preview)
    assert stats["auto_focus"]["status"] == "no_budget_to_split"
    assert preview.allocation is None
    with pytest.raises(ValueError, match="manual focus"):
        refine(base, 298, flat, focus=np.array([True, False]), preview=preview)


def test_error_drives_allocation_without_displacing_base(tmp_path):
    def sampler(ids, bary):
        # Both regions have zero within-face variation. Only the second
        # disagrees with a plane when the boundary is held fixed.
        m, n = flat(ids, bary)
        m = m.copy()
        m[ids == 1, 0] = 0.4
        return unit(m), n

    base = square(0)
    preview = Preview(1, 1000, pin=True)
    _, ordinary, _ = refine(base, 120, sampler)
    mesh, guided, stats = refine(base, 120, sampler, preview=preview)
    json.dumps(stats)
    assert len(mesh.f) == len(ordinary.parent) == 120
    np.testing.assert_array_equal(mesh.p[:, 2], 0)
    alloc = preview.allocation
    np.testing.assert_array_equal(alloc.baseline, np.bincount(ordinary.parent))
    assert alloc.rms_deg[1] > alloc.rms_deg[0]
    gain = (guided.parent == 1).sum() - alloc.baseline[1]
    result = stats["auto_focus"]
    assert gain == result["gained_triangles"] == result["lost_triangles"] > 0
    path = tmp_path / "allocation.csv"
    alloc.write(path, [52, 904], guided.parent)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["source_face"]) for r in rows] == [52, 904]
    assert [int(r["delta_vs_baseline"]) for r in rows] == [-gain, gain]
    assert sum(int(r["added_triangles"]) for r in rows) == 120 - result["triangles"]

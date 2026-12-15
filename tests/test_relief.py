import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from relief.glb import Source, load, save
from relief.maps import height_image, mean_copies, sample, target
from relief.measure import centroids, locate
from relief.mesh import analyze, cross_faces, prepare, unit
from relief.solve import integrate


def plane():
    uv = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])
    return Source(
        np.c_[uv, np.zeros(4)],
        np.tile([0.0, 0.0, 1.0], (4, 1)),
        uv,
        np.array([[0, 1, 2], [0, 2, 3]]),
        np.tile([1.0, 0.0, 0.0, 1.0], (4, 1)),
    )


def build(src, level):
    return prepare(src, analyze(src), np.arange(len(src.faces)), level)


def test_sampling():
    image = np.array([[0.0, 1.0], [2.0, 3.0]])
    uv = np.array([[0.25, 0.25], [0.5, 0.5], [1.0, 1.0], [-0.25, 0.25]])
    np.testing.assert_allclose(sample(image, uv), [0, 1.5, 1.5, 1])
    np.testing.assert_allclose(sample(image, uv, (33071, 33071)), [0, 1.5, 3, 0])
    np.testing.assert_allclose(sample(image, uv, (33648, 33648)), [0, 1.5, 3, 0])


def test_height_cli(tmp_path):
    src = plane()
    src.uv = src.uv * 0.8 + 0.1
    save(tmp_path / "base.glb", src)
    ramp = np.add.outer(np.arange(5) * 10000, np.arange(5) * 1000).astype("uint16")
    Image.fromarray(ramp).save(tmp_path / "height.png")
    assert height_image(tmp_path / "height.png")[4, 4] == 44000 / 65535
    args = [
        sys.executable,
        "-m",
        "relief",
        "height",
        str(tmp_path / "base.glb"),
        "--map",
        str(tmp_path / "height.png"),
        "--midlevel",
        "0.25",
        "--scale",
        "-2",
        "--out",
        str(tmp_path / "out"),
    ]
    subprocess.run(args, check=True)
    s, _, _ = load(tmp_path / "out/result.glb")
    assert len(s.faces) == 32 and len(s.pos) == 25
    x, y, z = s.pos.T
    np.testing.assert_allclose(
        z, -2 * ((x * 4000 + y * 40000) / 65535 - 0.25), atol=1e-6
    )
    assert (
        json.loads((tmp_path / "out/report.json").read_text())["integrity"]["inverted"]
        == 0
    )
    assert subprocess.run(args, capture_output=True, check=False).returncode != 0


def test_children():
    for level in range(5):
        b = centroids(level)
        np.testing.assert_array_equal(
            locate(np.zeros(len(b), int), b, level), np.arange(4**level)
        )
        mesh = build(plane(), level)
        np.testing.assert_allclose(
            mesh.p[mesh.faces[: len(b)]].mean(axis=1), b @ plane().pos[:3]
        )


@pytest.mark.parametrize("method", ["h1", "h2", "relative"])
@pytest.mark.parametrize("freq", [0, 1, 3])
def test_known_slopes(method, freq):
    mesh = build(plane(), 6)
    x, y, _ = mesh.p[mesh.faces].mean(axis=1).T
    k = freq * np.pi * 2

    def surface(x, y):
        if not k:
            return 0.2 * x - 0.35 * y
        return 0.02 * np.sin(k * x) * np.cos(k * y)

    dx = 0.02 * k * np.cos(k * x) * np.cos(k * y) if k else np.full_like(x, 0.2)
    dy = -0.02 * k * np.sin(k * x) * np.sin(k * y) if k else np.full_like(y, -0.35)
    n = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    m = unit(np.c_[-dx, -dy, np.ones_like(x)])
    d, stats, _ = integrate(mesh, m, n, method, np.sqrt(2), lam=0.01)
    truth = surface(*mesh.p[:, :2].T)
    error = np.std(truth - d) / np.ptp(truth)
    print(method, freq, error)
    assert stats["status"] == 0 and error < 0.05


@pytest.mark.parametrize("mirror", [False, True])
def test_channels(mirror):
    src = plane()
    if mirror:
        src.uv[:, 0] = 1 - src.uv[:, 0]
        src.tangent[:, [0, 3]] = -1
    mesh = build(src, 0)
    image = np.array([[[0.6, 0.7, 0.9]]])
    for flip in (False, True):
        m, _ = target(mesh, [0], np.full((1, 3), 1 / 3), image, 0.5, flip_green=flip)
        np.testing.assert_allclose(
            m, unit(np.array([[-0.1 if mirror else 0.1, -0.2 if flip else 0.2, 0.8]]))
        )


def cylinder():
    count = 32
    u = np.linspace(0, 1, count + 1)
    theta = 2 * np.pi * u
    n = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(u)]
    n[-1] = n[0]
    pos = np.vstack([n, n + [0, 0, 1]])
    uv = np.vstack([np.c_[u, u * 0], np.c_[u, u * 0 + 1]])
    i = np.arange(count)
    j = i + count + 1
    return Source(
        pos,
        np.vstack([n, n]),
        uv,
        np.vstack([np.c_[i, i + 1, j], np.c_[j, i + 1, j + 1]]),
    )


def test_cylinder_seam(tmp_path):
    src = cylinder()
    assert analyze(src).report["seam_edges"] == 1
    mesh = build(src, 3)
    h = 0.05 * np.cos(2 * np.pi * (mesh.uv[:, 0] - 0.02)) + 0.01 * mesh.uv[:, 1]
    d, gap = mean_copies(h, mesh.link)
    assert gap < 1e-12
    save(tmp_path / "cylinder.glb", mesh.export(mesh.p + d[:, None] * mesh.n))
    result, _, _ = load(tmp_path / "cylinder.glb")
    report = analyze(result).report
    assert report["seam_edges"] == 8 and report["geometric"]["boundary"] == 512
    assert report["positions"] == len(mesh.p)
    assert not report["incompatible_vertices"]
    np.testing.assert_allclose(
        result.pos, mesh.p[mesh.link] + h[:, None] * mesh.n[mesh.link], atol=1e-6
    )


def test_neutral_sphere():
    # Project an octahedron's subdivided vertices onto a sphere.
    p = np.vstack([np.eye(3), -np.eye(3)])
    f = np.array(
        [
            [2, 0, 1],
            [2, 1, 3],
            [2, 3, 4],
            [2, 4, 0],
            [5, 1, 0],
            [5, 3, 1],
            [5, 4, 3],
            [5, 0, 4],
        ]
    )
    src = Source(p, p, p[:, :2], f)
    coarse = build(src, 2)
    pos = unit(coarse.p)
    mesh = build(Source(pos, pos, pos[:, :2], coarse.faces), 2)
    n = unit(mesh.n[mesh.faces].mean(axis=1))
    assert np.all(np.sum(cross_faces(mesh.p, mesh.faces) * n, axis=1) > 0)
    for method in ("h1", "relative", "h2"):
        d, _, _ = integrate(mesh, n, n, method, np.sqrt(12))
        print(method, "neutral sphere max", abs(d).max())
        if method != "h2":
            assert abs(d).max() < 1e-10
        else:
            assert abs(d).max() < 0.05


def test_incompatible_seam_rejected():
    src = cylinder()
    src.normal[0] *= -1
    with pytest.raises(ValueError, match="incompatible"):
        build(src, 1)


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
def test_real_model():
    src, info, image = load("models/cacodemon.glb")
    assert image.size == (2048, 2048)
    top = analyze(src, info["size"])
    r = top.report
    assert (r["triangles"], r["positions"], r["seam_edges"], len(r["mixed_faces"])) == (
        25898,
        12951,
        2265,
        52,
    )
    used = set()
    for seed, n, seams in [
        (21088, 59, 0),
        (17475, 64, 0),
        (2770, 83, 28),
        (22256, 36, 16),
        (6377, 56, 20),
    ]:
        ids, core = top.region(seed)
        assert not used.intersection(ids)
        used.update(ids)
        assert (core.sum(), top.seam[ids[core]].sum()) == (n, seams)


def test_guard():
    from relief.guard import limit

    src = plane()
    displacement = np.zeros_like(src.pos)
    displacement[1, 0] = -2
    d, stats = limit(src.pos, src.faces, np.ones(4), displacement, np.arange(2))
    assert stats["initial_inverted"] == 1 and stats["local_faces"] == [0]
    assert (
        cross_faces(src.pos + d[:, None] * displacement, src.faces)[:, 2] > 0.05
    ).all()


def test_align_mirrored_island():
    from relief.solve import align

    src = plane()
    copies = src.faces.ravel()
    uv = src.uv[copies].copy()
    uv[3:] = uv[3:, ::-1] * [0.5, 0.75] + 0.1
    mesh = build(
        Source(src.pos[copies], src.normal[copies], uv, np.arange(6).reshape(2, 3)), 2
    )
    truth = mesh.p[mesh.link, 0] * 0.2 + mesh.p[mesh.link, 1] * 0.4
    h = truth.copy()
    h[mesh.f[:16]] += 3.0
    fitted = align(h, mesh, np.zeros(len(h), bool))
    np.testing.assert_allclose(fitted, truth - truth.mean(), atol=1e-10)


def test_normal_texture_roundtrip():
    # A rotated, stretched wave, 8-bit encoding and deterministic noise.
    mesh = build(plane(), 6)
    y, x = (np.indices((256, 256)) + 0.5) / 256
    k = 2 * np.pi
    phase = k * (2 * x + y)
    dy = 0.015 * k * np.cos(phase)
    m = unit(np.stack([-2 * dy, -dy, np.ones_like(dy)], axis=-1))
    rng = np.random.default_rng(42)
    rgb = np.round((m + 1) * 127.5 + rng.normal(0, 1, m.shape)).clip(0, 255) / 255
    rgb[50:54, 100:104] = [0.99, 0.1, 0.6]
    normals, base = target(
        mesh, np.arange(len(mesh.f)), np.full((len(mesh.f), 3), 1 / 3), rgb
    )
    d, _, _ = integrate(mesh, normals, base, "h2", np.sqrt(2), lam=0.01)
    truth = 0.015 * np.sin(k * (2 * mesh.p[:, 0] + mesh.p[:, 1]))
    assert np.std(d - truth) / np.ptp(truth) < 0.05


def test_mixed_sign_fallback():
    src = plane()
    src.tangent[0, 3] = -1
    mesh = build(src, 0)
    m, _ = target(mesh, [0], np.full((1, 3), 1 / 3), np.array([[[0.5, 0.75, 1.0]]]))
    np.testing.assert_allclose(m, unit(np.array([[0.0, 0.5, 1.0]])))


def test_periodic_reference():
    from relief.solve import periodic_height

    y, x = np.indices((128, 64)) / 64
    k = 2 * np.pi
    phi = k * (3 * x - y)
    exact = np.sin(phi)
    h = periodic_height(3 * k * np.cos(phi), -k * np.cos(phi), height=2.0)
    np.testing.assert_allclose(h, exact, atol=1e-12)


def test_seam_wave_with_analytic_normals():
    mesh = build(cylinder(), 3)

    # Radius varies across the seam, independently of the UV parameterization.
    def radius(theta, z):
        return 0.05 * np.cos(2 * theta + 0.2) + 0.02 * np.sin(theta + 3 * z)

    def coords(p):
        return np.arctan2(p[:, 1], p[:, 0]), p[:, 2]

    theta, z = coords(mesh.p[mesh.faces].mean(axis=1))
    dr_dt = -0.10 * np.sin(2 * theta + 0.2) + 0.02 * np.cos(theta + 3 * z)
    dr_dz = 0.06 * np.cos(theta + 3 * z)
    n = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(z)]
    tangent = np.c_[-np.sin(theta), np.cos(theta), np.zeros_like(z)]
    m = unit(
        n
        - (dr_dt / (1 + radius(theta, z)))[:, None] * tangent
        - dr_dz[:, None] * [0, 0, 1]
    )
    truth = radius(*coords(mesh.p))
    for method in ("h1", "h2", "relative"):
        d, _, _ = integrate(mesh, m, n, method, 3.0, lam=0.1)
        error = np.std(d - truth) / np.ptp(truth)
        print(method, "cylinder", error)
        assert error < 0.05


def test_split_templates():
    from relief.adaptive import COORDS, COUNT, SLOTS, Step

    for code in np.flatnonzero(COUNT):
        triangles = COORDS[SLOTS[code, : COUNT[code]]]
        det = np.linalg.det(triangles)
        assert np.all(det > 0)
        np.testing.assert_allclose(det.sum(), 1)
        route = Step(np.array([code]), np.array([0]))
        bary = np.random.default_rng(42).dirichlet(np.ones(3), 1000)
        ids, local = route.locate(np.zeros(len(bary), int), bary)
        np.testing.assert_allclose(
            np.einsum("ni,nij->nj", local, triangles[ids]), bary, atol=1e-14
        )
        assert len(np.unique(ids)) == COUNT[code]


def test_adaptive_plane():
    from relief.adaptive import refine

    base = build(plane(), 0)

    def sampler(ids, bary):
        x, y, _ = np.einsum("ij,ijk->ik", bary, base.p[base.faces[ids]]).T
        return unit(
            np.c_[0.5 * np.sin(x * 20) * (ids == 0), y * 0, np.ones_like(x)]
        ), None

    mesh, part, stats = refine(base, 220, sampler)
    assert stats["passes"][-1] == len(mesh.f) == 220
    assert (part.parent == 0).sum() > (part.parent == 1).sum()
    assert np.all(cross_faces(mesh.p, mesh.faces)[:, 2] > 0)
    np.testing.assert_allclose(
        mesh.p[mesh.faces], part.corners @ base.p[base.faces[part.parent]]
    )
    np.testing.assert_array_equal(
        part.locate(part.parent, part.corners.mean(axis=1)), np.arange(len(mesh.f))
    )
    assert not analyze(mesh.export(mesh.p)).report["geometric"]["wrong_winding"]
    with pytest.raises(ValueError, match="budget"):
        refine(base, 1, sampler)


def test_adaptive_cylinder_seam():
    from relief.adaptive import refine

    base = build(cylinder(), 0)

    def sampler(ids, bary):
        n = unit(np.einsum("ij,ijk->ik", bary, base.n[base.faces[ids]]))
        return n, n

    mesh, part, _ = refine(base, 767, sampler)
    assert len(mesh.f) == 767
    np.testing.assert_allclose(
        mesh.uv[mesh.f], part.corners @ base.uv[base.f[part.parent]]
    )
    from relief.mesh import edges

    i, j = edges(mesh.faces)
    key = np.minimum(i, j) * len(mesh.p) + np.maximum(i, j)
    _, at, counts = np.unique(key, return_index=True, return_counts=True)
    boundary = at[counts == 1]
    assert np.all(counts <= 2)
    assert np.all(mesh.p[i[boundary], 2] == mesh.p[j[boundary], 2])
    assert np.isin(mesh.p[i[boundary], 2], [0.0, 1.0]).all()
    report = analyze(mesh.export(mesh.p)).report
    assert report["seam_edges"] > 1
    assert report["geometric"]["components"] == 1
    assert report["geometric"]["wrong_winding"] == 0


def test_closed_budget_and_provenance():
    from relief.adaptive import refine
    from relief.measure import integrity

    p = np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    base = build(Source(p, unit(p), p[:, :2], f), 0)

    def sampler(ids, bary):
        n = unit(np.einsum("ij,ijk->ik", bary, base.n[base.faces[ids]]))
        return n, n

    for limit in [4, 5, 6, 9, 65, 123]:
        mesh, part, _ = refine(base, limit, sampler)
        assert len(mesh.f) == limit - limit % 2
        report = analyze(mesh.export(mesh.p)).report
        assert report["geometric"]["boundary"] == 0
        assert report["geometric"]["wrong_winding"] == 0
        assert report["geometric"]["nonmanifold"] == 0
        damaged = mesh.p.copy()
        damaged[mesh.faces[-1, 0]] = damaged[mesh.faces[-1, 1]]
        origin = np.array([100, 200, 300, 400])
        result = integrity(mesh, damaged, origin, part.parent)
        assert origin[part.parent[-1]] in result["problem_faces"]


@pytest.mark.parametrize("method", ["h1", "h2", "relative"])
def test_fold_constraint(method):
    mesh = build(plane(), 0)
    mesh.n[mesh.link[0]] *= -1
    n = np.tile([0.0, 0.0, 1.0], (2, 1))
    m = unit(n + [0.4, 0.1, 0])
    d, stats, _ = integrate(mesh, m, n, method, np.sqrt(2), pin_folds=True)
    assert stats["fold_vertices"] == stats["fixed"] == 1
    assert d[mesh.link[0]] == 0 and abs(d).max() > 0


@pytest.mark.parametrize("adaptive", [True, False])
def test_exported_seams(adaptive):
    from relief.adaptive import refine
    from relief.measure import paired_seams

    src = cylinder()
    top = analyze(src)
    ids = np.arange(len(src.faces))
    core = np.ones(len(ids), bool)

    def sampler(ids, bary):
        return np.tile([0, 0, 1.0], (len(ids), 1)), None

    if adaptive:
        mesh, part, _ = refine(build(src, 0), 750, sampler)
    else:
        mesh, part = build(src, 2), None
    out = mesh.export(mesh.p)
    assert paired_seams(out, top, ids, core, 2, part)["max_gap"] < 1e-12
    out.pos[out.uv[:, 0] == 1, 0] += 0.01
    report = paired_seams(out, top, ids, core, 2, part)
    assert report["samples"] == 4 and report["max_gap"] == pytest.approx(0.01)


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
@pytest.mark.parametrize("auto_focus", [False, True])
def test_budget_cli(tmp_path, auto_focus):
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "models/cacodemon.glb",
        "--seed",
        "2770",
        "--samples",
        "500",
        "--budget",
        "2416",
        "--pin-folds",
        "--out",
        str(tmp_path / "test"),
    ]
    if auto_focus:
        cmd.append("--auto-focus")
    subprocess.run(cmd, check=True)
    report = json.loads((tmp_path / "test/report.json").read_text())
    allocation = tmp_path / "test/allocation.csv"
    assert allocation.exists() == auto_focus
    if auto_focus:
        rows = np.genfromtxt(allocation, names=True, delimiter=",")
        region = report["region"]
        assert set(rows["source_face"]) == set(
            region["core_ids"] + region["padding_ids"]
        )
        assert rows["final_triangles"].sum() == report["triangles"]
        assert report["adaptive"]["auto_focus"]["solver"]["status"] == 0
    assert report["adaptive"]["passes"][-1] == report["triangles"] == 2416
    assert report["integrity"]["inverted"] == 0
    assert report["seam_check"]["pairs"] > 0 and report["seam_check"]["max_gap"] < 1e-7
    conflict = subprocess.run(
        cmd + ["--level", "2"], check=False, capture_output=True, text=True
    )
    assert (
        conflict.returncode == 2
        and "--budget" in conflict.stderr
        and "--level" in conflict.stderr
    )


def test_localized_wave_at_equal_budget():
    """Compare recovered height on common control points independent of mesh density."""
    from relief.adaptive import refine
    from relief.measure import coordinates

    base = build(plane(), 2)

    def wave(points):
        x, y, _ = points.T
        u, v = x - 0.35, y - 0.4
        envelope = 0.012 * np.exp(-30 * (u**2 + v**2))
        h = envelope * np.sin(32 * u + 15 * v)
        c = envelope * np.cos(32 * u + 15 * v)
        return h, unit(np.c_[60 * u * h - 32 * c, 60 * v * h - 15 * c, np.ones_like(h)])

    def sampler(ids, bary):
        points = np.einsum("ij,ijk->ik", bary, base.p[base.faces[ids]])
        return wave(points)[1], np.tile([0.0, 0.0, 1.0], (len(ids), 1))

    rng = np.random.default_rng(42)
    ids = rng.integers(len(base.f), size=20000)
    bary = rng.dirichlet(np.ones(3), len(ids))
    truth = wave(np.einsum("ij,ijk->ik", bary, base.p[base.faces[ids]]))[0]

    def error(mesh, locate_points):
        centers = mesh.p[mesh.faces].mean(axis=1)
        m = wave(centers)[1]
        d, _, _ = integrate(
            mesh, m, np.tile([0.0, 0.0, 1.0], (len(m), 1)), "h2", np.sqrt(2), lam=0.01
        )
        faces, local = locate_points(ids, bary)
        h = np.einsum("ij,ij->i", d[mesh.faces[faces]], local)
        return np.std(h - truth) / np.ptp(truth)

    uniform = build(plane(), 5)
    adaptive, part, _ = refine(base, len(uniform.f), sampler)
    a = error(adaptive, part.coordinates)
    u = error(uniform, lambda ids, bary: coordinates(ids, bary, 3))
    from relief.feedback import Preview

    guided, division, _ = refine(
        base, len(uniform.f), sampler, preview=Preview(np.sqrt(2), 0.01)
    )
    g = error(guided, division.coordinates)
    print("Wave RMSE guided, adaptive, uniform", g, a, u)
    assert g < a
    assert a < u and a < 0.05

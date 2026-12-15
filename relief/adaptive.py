"""Conforming edge splits with a fixed triangle budget and original-face provenance."""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from .mesh import cross_faces, edges, norm, unit


def templates():
    # Corner slots A,B,C followed by the midpoints AB,BC,CA.
    rows = {0: [[0, 1, 2]], 7: [[0, 3, 5], [3, 1, 4], [5, 4, 2], [4, 5, 3]]}
    for i in range(3):
        a, b, c = i, (i + 1) % 3, (i + 2) % 3
        ab, bc = 3 + a, 3 + b
        rows[1 << a] = [[a, ab, c], [ab, b, c]]
        both = (1 << a) | (1 << b)
        rows[both] = [[ab, b, bc], [a, ab, c], [ab, bc, c]]
        rows[8 + both] = [[ab, b, bc], [a, ab, bc], [a, bc, c]]
    slots = np.zeros((16, 4, 3), dtype=int)
    count = np.zeros(16, dtype=int)
    inv = np.zeros((16, 4, 3, 3))
    eye = np.eye(3)
    coords = np.concatenate([eye, (eye + eye[[1, 2, 0]]) / 2])
    for key, children in rows.items():
        count[key] = len(children)
        slots[key, : len(children)] = children
        inv[key, : len(children)] = np.linalg.inv(coords[children])
    return slots, count, coords, inv


SLOTS, COUNT, COORDS, INVERSE = templates()


class CoordinateStep(Protocol):
    def locate(self, ids, bary) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class Step:
    rule: np.ndarray
    start: np.ndarray

    def locate(self, ids, bary):
        """Map parent-local barycentric coordinates into exactly one child."""
        codes = self.rule[ids]
        candidates = np.einsum("ij,ikjl->ikl", bary, INVERSE[codes])
        inside = (candidates.min(axis=2) >= -1e-10) & (
            np.arange(4) < COUNT[codes, None]
        )
        if not inside.any(axis=1).all():
            raise ValueError("Control point outside child triangles")
        child = inside.argmax(axis=1)
        return self.start[ids] + child, candidates[np.arange(len(ids)), child]


@dataclass
class Partition:
    parent: np.ndarray
    corners: np.ndarray
    steps: list[CoordinateStep]

    @classmethod
    def initial(cls, count):
        return cls(np.arange(count), np.broadcast_to(np.eye(3), (count, 3, 3)), [])

    @classmethod
    def uniform(cls, count, level):
        """Recover the original-face coordinates in Mesh.split() order."""
        steps: list[CoordinateStep] = []
        corners = np.eye(3)[None]
        for _ in range(level):
            size = len(corners) * count
            steps.append(Step(np.full(size, 7, np.uint8), 4 * np.arange(size)))
            corners = (COORDS[SLOTS[7]] @ corners[:, None]).reshape(-1, 3, 3)
        return cls(
            np.repeat(np.arange(count), len(corners)),
            np.tile(corners, (count, 1, 1)),
            steps,
        )

    def locate(self, ids, bary):
        return self.coordinates(ids, bary)[0]

    def coordinates(self, ids, bary):
        for step in self.steps:
            ids, bary = step.locate(ids, bary)
        return ids, bary

    def split(self, mesh, selected):
        """Apply one of the oriented triangle templates, preserving source coordinates."""
        rule = (selected @ np.array([1, 2, 4], dtype=np.uint8)).astype(np.uint8)
        # When two edges split, take the shorter diagonal in the remaining quad.
        double = np.flatnonzero(selected.sum(axis=1) == 2)
        if len(double):
            a = (selected[double].argmin(axis=1) + 1) % 3
            f = mesh.faces[double]
            row = np.arange(len(double))
            start = mesh.p[f[row, a]]
            middle = mesh.p[f[row, (a + 1) % 3]]
            end = mesh.p[f[row, (a + 2) % 3]]
            rule[double[norm(end - middle) > norm(start - middle)]] += 8
        out, mid = mesh.midpoints(selected)
        sizes = COUNT[rule]
        offset = sizes.cumsum() - sizes
        source = np.repeat(np.arange(len(rule)), sizes)
        child = np.arange(len(source)) - offset[source]
        slots = SLOTS[rule[source], child]
        pool = np.column_stack([mesh.f, mid])
        out.f = pool[source[:, None], slots]
        # All weights are dyadic. Keep them exact even across mirrored charts.
        corners = COORDS[slots] @ self.corners[source]
        return out, Partition(
            self.parent[source], corners, self.steps + [Step(rule, offset)]
        )


def priority(mesh, part, sampler, subset=None, feedback=None):
    """Estimate variation of the target over each triangle using three interior probes."""
    faces = mesh.faces
    if subset is not None:
        faces = faces[subset]
    area = norm(cross_faces(mesh.p, faces)) / 2
    importance = np.empty((len(faces), 3))
    for start in range(0, len(faces), 32768):
        sl = slice(start, start + 32768)
        rows = sl if subset is None else subset[sl]
        corners = part.corners[rows]
        probes = (corners + corners.mean(axis=1, keepdims=True)) / 2
        m, _ = sampler(np.repeat(part.parent[rows], 3), probes.reshape(-1, 3))
        m = m.reshape(-1, 3, 3)
        variation = norm(m - m[:, [1, 2, 0]])
        p = mesh.p[faces[sl]]
        length = norm(p - p[:, [1, 2, 0]])
        # Prefer long edges to avoid slivers. The floor keeps smooth areas covered.
        importance[sl] = (
            area[sl, None]
            * (0.04 + variation.mean(axis=1, keepdims=True) + variation)
            * (length / length.max(axis=1, keepdims=True)) ** 1.5
        )
        if feedback is not None:
            feedback.observe(sl, m)
    return importance


def select(mesh, scores, extra):
    """A split costs one triangle per incident side, including both sides of UV seams."""
    i, j = edges(mesh.faces)
    key = np.minimum(i, j) * len(mesh.p) + np.maximum(i, j)
    _, group, cost = np.unique(key, return_inverse=True, return_counts=True)
    benefit = np.bincount(group, weights=scores.ravel()) / cost
    candidates = np.flatnonzero(benefit > 0)
    order = candidates[np.argsort(-benefit[candidates], kind="stable")]
    total = np.cumsum(cost[order])
    count = np.searchsorted(total, extra, side="right")
    chosen = np.zeros(len(cost), bool)
    chosen[order[:count]] = True
    if count < len(order) and extra > 0 and (count == 0 or total[count - 1] < extra):
        # A boundary edge can consume the last odd triangle of an open patch.
        singles = order[count:][cost[order[count:]] == 1]
        chosen[singles[:1]] = True
    return chosen[group].reshape(-1, 3)


def refine(base, budget, sampler, focus=None, share=0.0, preview=None):
    if not len(base.f) <= budget <= 8_000_000:
        raise ValueError(f"Triangle budget must be between {len(base.f)} and 8000000")
    if not 0 <= share <= 1 or (share and (focus is None or not np.any(focus))):
        raise ValueError("Invalid focus region or share")
    if preview is not None and focus is not None:
        raise ValueError("Choose automatic or manual focus")
    final_budget = budget
    budget -= round((budget - len(base.f)) * share)
    mesh = base
    part = Partition.initial(len(mesh.f))
    history = [len(mesh.f)]
    # Uniform coarse passes, then at most three rounds of local allocation.
    while len(mesh.f) * 32 <= budget:
        mesh, part = part.split(mesh, np.ones_like(mesh.f, dtype=bool))
        history.append(len(mesh.f))
    start = len(mesh.f)
    rounds = min(3, int(np.ceil(np.log2(budget / start))))
    stats = {}
    if preview is not None:
        preview.allocation = None
        stats["auto_focus"] = {"status": "no_budget_to_split"}
    for step in range(1, rounds + 1):
        goal = (
            budget
            if step == rounds
            else round(start * (budget / start) ** (step / rounds))
        )
        if goal <= len(mesh.f):
            continue
        feedback = None
        if preview is not None and step == rounds:
            # Subdivision still needs the original unnormalized corner normals.
            feedback = preview
            feedback.prepare(replace(mesh, n=unit(mesh.n)), part, sampler)
        scores = priority(mesh, part, sampler, feedback=feedback)
        selected = select(mesh, scores, goal - len(mesh.f))
        if feedback is not None:
            baseline = selected
            selected = select(mesh, scores * feedback.factors, goal - len(mesh.f))
            stats["auto_focus"] = feedback.finish(part.parent, baseline, selected)
            del baseline
        if selected.any():
            mesh, part = part.split(mesh, selected)
            history.append(len(mesh.f))
    if focus is not None:
        # A selected edge may also split an adjacent triangle outside the focus.
        stats["focus_before"] = int(focus[part.parent].sum())
        while len(mesh.f) < final_budget and share:
            subset = np.flatnonzero(focus[part.parent])
            scores = np.zeros(mesh.f.shape)
            scores[subset] = priority(mesh, part, sampler, subset)
            selected = select(mesh, scores, final_budget - len(mesh.f))
            if not selected.any():
                break
            mesh, part = part.split(mesh, selected)
            history.append(len(mesh.f))
        stats["focus_after"] = int(focus[part.parent].sum())
    if mesh.n is not None:
        mesh.n = unit(mesh.n)
    counts = np.bincount(part.parent)
    stats.update(
        {
            "passes": history,
            "children_percentiles": np.percentile(
                counts, [0, 25, 50, 75, 95, 100]
            ).tolist(),
        }
    )
    return mesh, part, stats

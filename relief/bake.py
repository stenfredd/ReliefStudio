"""Rebake normals by common UV coordinates using only the two decoded primitives."""

from dataclasses import replace

import numpy as np
from PIL import Image

from .mesh import analyze, cross_faces, dot, unit


def determinant(u, v):
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def rasterize(src, size):
    """Return one face index per texel, -1 outside and -2 for UV overlaps."""
    width, height = size
    if np.any((src.uv < 0) | (src.uv > 1)):
        raise ValueError("Baking requires a single UV tile in [0, 1]")
    uv = src.uv * size
    owner = np.full(width * height, -1, dtype=np.int32)
    hits = np.zeros(len(owner), dtype=np.int32)
    for begin in range(0, len(src.faces), 65536):
        tri = uv[src.faces[begin : begin + 65536]]
        a, b, c = tri.transpose(1, 0, 2)
        area = determinant(b - a, c - a)
        if np.any(area == 0):
            raise ValueError("Degenerate UV triangle")
        lower = np.ceil(tri.min(axis=1) - 0.5).astype(int)
        extent = np.floor(tri.max(axis=1) - 0.5).astype(int) + 1 - lower
        # Chunk the flattened bounding boxes, even for one atlas-sized face.
        end = np.cumsum(extent.prod(axis=1))
        for start in range(0, end[-1], 131072):
            index = np.arange(start, min(start + 131072, end[-1]))
            face = np.searchsorted(end, index, side="right")
            local = index - np.r_[0, end[:-1]][face]
            dy, dx = np.divmod(local, extent[face, 0])
            x = lower[face, 0] + dx
            y = lower[face, 1] + dy
            p = np.column_stack((x, y)) + 0.5
            inside = np.ones(len(face), bool)
            positive = area[face] > 0
            for i in range(3):
                # Orient both mirrored and ordinary charts consistently. The
                # top-left rule assigns a shared edge to just one triangle.
                u = tri[face, np.where(positive, i, (i + 1) % 3)]
                v = tri[face, np.where(positive, (i + 1) % 3, i)]
                edge = v - u
                d = determinant(edge, p - u)
                left = (edge[:, 1] < 0) | ((edge[:, 1] == 0) & (edge[:, 0] > 0))
                inside &= (d > 0) | ((d == 0) & left)
            pixels = y[inside] * width + x[inside]
            np.add.at(hits, pixels, 1)
            owner[pixels] = begin + face[inside]
    owner[hits > 1] = -2
    return owner


def coordinates(src, ids, uv):
    faces = src.faces[ids]
    a, b, c = src.uv[faces].transpose(1, 0, 2)
    area = determinant(b - a, c - a)
    v = determinant(uv - a, c - a) / area
    w = determinant(b - a, uv - a) / area
    return faces, np.column_stack((1 - v - w, v, w))


def interpolate(values, faces, bary):
    return np.einsum("ij,ijk->ik", bary, values[faces])


def tangent_frame(src, ids, uv):
    faces, bary = coordinates(src, ids, uv)
    n = unit(interpolate(src.normal, faces, bary))
    raw = interpolate(src.tangent[:, :3], faces, bary)
    t = unit(raw - n * dot(raw, n)[:, None])
    b = np.cross(n, t) * src.tangent[faces[:, 0], 3, None]
    return np.stack((t, b, n), axis=1)


def encode(direction):
    return np.rint((direction + 1) * 127.5).clip(0, 255).astype(np.uint8)


def error(a, b):
    return np.degrees(np.arccos(np.clip(dot(a, b), -1, 1)))


def hotspots(ids, pixels, width, angles):
    """Rank original faces by affected texels and locate their worst sample."""
    bad = angles >= 20
    counts = np.bincount(ids[bad])
    if not len(counts):
        return []
    peaks = np.zeros(len(counts), angles.dtype)
    np.maximum.at(peaks, ids[bad], angles[bad])
    peak = angles[bad] == peaks[ids[bad]]
    locations = np.full(len(counts), pixels[-1], int)
    np.minimum.at(locations, ids[bad][peak], pixels[bad][peak])
    return [
        {
            "source_face": int(i),
            "count_ge20": int(counts[i]),
            "max_deg": float(peaks[i]),
            "pixel": [int(locations[i] % width), int(locations[i] // width)],
        }
        for i in np.argsort(-counts, kind="stable")[:10]
        if counts[i]
    ]


def sharp_texels(owners, normals):
    """Mark both sides of 25° jumps between immediate neighbours on one source face."""
    mask = np.zeros(owners.shape, bool)
    for axis in (0, 1):
        ids = owners.swapaxes(0, axis)
        directions = normals.swapaxes(0, axis)
        valid = (ids[1:] >= 0) & (ids[1:] == ids[:-1])
        jump = valid & (dot(directions[1:], directions[:-1]) <= np.cos(np.radians(25)))
        view = mask.swapaxes(0, axis)
        view[1:] |= jump
        view[:-1] |= jump
    return mask


def raster_layer(src, size, side):
    """Keep global face IDs even when selecting a single mirrored UV layer."""
    if side == "both":
        return rasterize(src, size)
    if side not in ("positive", "negative"):
        raise ValueError("Invalid UV side")

    a, b, c = src.uv[src.faces].transpose(1, 0, 2)
    area = determinant(b - a, c - a)
    selected = np.flatnonzero(area > 0 if side == "positive" else area < 0)
    owner = rasterize(replace(src, faces=src.faces[selected]), size)
    valid = owner >= 0
    owner[valid] = selected[owner[valid]]
    return owner


def bake(src, result, image, scale=1.0, flip_green=False, uv_side="both"):
    """Reconstruct effective tangent normals at unit scale, green up."""
    if src.tangent is None or not np.isin(src.tangent[:, 3], [-1, 1]).all():
        raise ValueError("Expected source TANGENT with handedness +1 or -1")
    if not np.isfinite(scale):
        raise ValueError("Invalid normal scale")
    size = image.size
    top = analyze(src)
    original = raster_layer(src, size, uv_side)
    refined = raster_layer(result, size, uv_side)
    covered = original >= 0
    mixed = covered & top.mixed[original.clip(min=0)]
    usable = covered & ~mixed
    pixels = np.flatnonzero(usable & (refined >= 0))
    if not len(pixels):
        raise ValueError(
            "No unambiguous common UV texels. For mirrored layers try --uv-side positive or negative."
        )
    coverage = {
        "total": len(original),
        "outside": int((original == -1).sum()),
        "source_overlap": int((original == -2).sum()),
        "mixed_handedness": int(mixed.sum()),
        "result_missing": int((usable & (refined == -1)).sum()),
        "result_overlap": int((usable & (refined == -2)).sum()),
        "valid": len(pixels),
    }
    reference = np.asarray(image.convert("RGB")).reshape(-1, 3)
    directions = np.zeros((len(original), 3), np.float32)
    maps = {
        key: np.zeros((len(original), 4), np.uint8)
        for key in ("target", "flat", "smooth")
    }
    errors = {
        key: np.empty(len(pixels), np.float32)
        for key in ("neutral", "flat", "smooth", "flat_png", "smooth_png")
    }
    for start in range(0, len(pixels), 65536):
        sl = slice(start, start + 65536)
        idx = pixels[sl]
        y, x = np.divmod(idx, size[0])
        uv = (np.column_stack((x, y)) + 0.5) / size
        frame = tangent_frame(src, original[idx], uv)
        faces, bary = coordinates(result, refined[idx], uv)
        flat = unit(cross_faces(result.pos, faces))
        smooth = unit(interpolate(result.normal, faces, bary))
        goal = reference[idx] / 127.5 - 1
        goal[:, :2] *= [scale, -scale if flip_green else scale]
        goal = unit(goal)
        directions[idx] = np.einsum("ijk,ij->ik", frame, goal)
        errors["neutral"][sl] = np.degrees(np.arccos(goal[:, 2].clip(-1, 1)))
        maps["target"][idx, :3] = encode(goal)
        for key, normals in (("flat", flat), ("smooth", smooth)):
            direction = np.einsum("ijk,ik->ij", frame, normals)
            rgb = encode(direction)
            maps[key][idx, :3] = rgb
            errors[key][sl] = error(direction, goal)
            errors[key + "_png"][sl] = error(unit(rgb / 127.5 - 1), goal)

    ids = original[pixels]
    original[~usable | (refined < 0)] = -1
    sharp = sharp_texels(
        original.reshape(size[::-1]), directions.reshape(*size[::-1], 3)
    )
    del directions
    groups = {
        "all": slice(None),
        "seam_faces": top.seam[ids],
        "steep": errors["neutral"] > 45,
        "sharp": sharp.ravel()[pixels],
    }
    angles = {}
    for key, mask in groups.items():
        count = len(errors["neutral"][mask])
        if count:
            angles[key] = {"count": count}
            for name, values in errors.items():
                selected = values[mask]
                angles[key][name + "_deg"] = np.percentile(selected, [50, 95]).tolist()
                if name in ("flat", "smooth"):
                    angles[key][name + "_ge20"] = int((selected >= 20).sum())

    # Bins in degrees, shared by both views.
    palette = np.array(
        [[35, 63, 105], [45, 154, 174], [247, 210, 105], [235, 113, 62], [210, 45, 99]],
        np.uint8,
    )
    for name in ("flat", "smooth"):
        data = np.zeros((len(original), 4), np.uint8)
        data[pixels, :3] = palette[
            np.searchsorted([5, 10, 20, 45], errors[name], side="right")
        ]
        maps[name + "-error"] = data
    for name, values in maps.items():
        values[pixels, 3] = 255
        maps[name] = Image.fromarray(values.reshape(size[1], size[0], 4))
    report = {
        "size": list(size),
        "coverage": coverage,
        "angles": angles,
        "hotspots": {
            name: hotspots(ids, pixels, size[0], errors[name])
            for name in ("flat", "smooth")
        },
    }
    return report, maps

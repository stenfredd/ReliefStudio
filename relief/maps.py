import numpy as np
from PIL import Image

from .measure import centroids
from .mesh import dot, unit


def height_image(path):
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as im:
            if im.mode not in ("L", "I;16", "I;16B", "I;16L", "F"):
                raise ValueError("Expected grayscale 8/16-bit or float height map")
            data = np.asarray(im)
    if (
        data.ndim != 2
        or not data.size
        or data.dtype.kind not in "uf"
        or not np.isfinite(data).all()
    ):
        raise ValueError("Invalid height array")
    if data.dtype.kind == "u":
        return data.astype(float) / np.iinfo(data.dtype).max
    return data.astype(float)


def sample(image, uv, wrap=(10497, 10497)):
    """Linear data, glTF origin at the top left. Integer pixels denote texel centers."""
    h, w = image.shape[:2]

    def axis(q, n, mode):
        x = q * n - 0.5
        a = np.floor(x).astype(np.int64)

        def address(k):
            if mode == 10497:
                return k % n
            if mode == 33071:
                return k.clip(0, n - 1)
            if mode == 33648:
                i = k % (2 * n)
                return np.minimum(i, 2 * n - 1 - i)
            raise ValueError("Unknown wrap mode")

        weight = x - a
        return (
            address(a),
            address(a + 1),
            weight[:, None] if image.ndim == 3 else weight,
        )

    l, r, x = axis(uv[:, 0], w, wrap[0])
    t, b, y = axis(uv[:, 1], h, wrap[1])
    return ((1 - x) * image[t, l] + x * image[t, r]) * (1 - y) + (
        (1 - x) * image[b, l] + x * image[b, r]
    ) * y


def normal_image(rgb, neutral_xy=False):
    """Decode 8-bit RGB, optionally treating the four nearest +Z codes as neutral."""
    data = rgb.astype(np.float32) / 255
    count = 0
    if neutral_xy:
        flat = (rgb[..., 2] == 255) & (
            (rgb[..., :2] == 127) | (rgb[..., :2] == 128)
        ).all(axis=2)
        data[flat, :2] = 0.5
        count = int(flat.sum())
    return data, count


def target(
    mesh, face_ids, bary, image, scale=1.0, wrap=(10497, 10497), flip_green=False
):
    """Sample tangent-space normals at arbitrary barycentric points."""
    f = mesh.f[face_ids]
    g = mesh.link[f]

    def interp(data, ids):
        return np.einsum("ij,ijk->ik", bary, data[ids])

    uv = interp(mesh.uv, f)
    n = unit(interp(mesh.n, g))
    if mesh.t is None:
        raise ValueError("Embedded normal maps require TANGENT")
    t = interp(mesh.t[:, :3], f)
    t = unit(t - dot(t, n)[:, None] * n)
    signs = mesh.t[f, 3]
    w = signs[:, 0].copy()
    mixed = np.ptp(signs, axis=1) > 0
    if mixed.any():
        # Sign of dot(cross(dP/du,dP/dv), N) on the original triangle.
        a, b, c = mesh.uv[f[mixed]].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        a, b, c = mesh.p[g[mixed]].transpose(1, 0, 2)
        w[mixed] = np.sign(det * dot(np.cross(b - a, c - a), n[mixed]))
    if (abs(w) != 1).any():
        raise ValueError("Invalid tangent handedness")
    bitangent = w[:, None] * np.cross(n, t)
    rgb = sample(image, uv, wrap) * 2 - 1
    rgb[:, :2] *= [scale, -scale if flip_green else scale]
    x, y, z = unit(rgb).T
    return x[:, None] * t + y[:, None] * bitangent + z[:, None] * n, n


def mean_copies(values, link):
    avg = np.bincount(link, weights=values) / np.bincount(link)
    low = np.full(len(avg), np.inf)
    high = -low
    np.minimum.at(low, link, values)
    np.maximum.at(high, link, values)
    return avg, float(np.max(high - low))


def face_probes(sampler, parent, partition, level, samples):
    """Sample inside each triangle, keeping each probe in the original UV chart."""
    if samples not in (1, 3, 12):
        raise ValueError("Expected 1, 3 or 12 face samples")
    if partition is None:
        rule = centroids(level, samples).reshape(-1, samples, 3)
    batch = min(32768, 98304 // samples)
    for start in range(0, len(parent), batch):
        end = min(start + batch, len(parent))
        sl = slice(start, end)
        if partition is None:
            probes = rule[np.arange(start, end) % len(rule)]
        elif samples == 12:
            probes = centroids(0, 12) @ partition.corners[sl]
        else:
            corners = partition.corners[sl]
            center = corners.mean(axis=1, keepdims=True)
            probes = center if samples == 1 else (corners + center) / 2
        m, n = sampler(np.repeat(parent[sl], samples), probes.reshape(-1, 3))
        yield sl, m.reshape(-1, samples, 3), n.reshape(-1, samples, 3)


def face_targets(sampler, parent, partition, level, samples):
    target_normals = np.empty((len(parent), 3))
    base_normals = np.empty_like(target_normals)
    for sl, m, n in face_probes(sampler, parent, partition, level, samples):
        target_normals[sl] = unit(m.mean(axis=1)) if samples > 1 else m[:, 0]
        base_normals[sl] = unit(n.mean(axis=1)) if samples > 1 else n[:, 0]
    return target_normals, base_normals


def edge_rule(samples):
    if samples not in (2, 4, 8):
        raise ValueError("Expected 2, 4 or 8 samples per edge")
    # Each half-edge uses its own source chart, including at a UV seam.
    # Midpoints of equal intervals avoid ambiguous corner texels.
    t = ((np.arange(samples) + 0.5) / samples)[:, None]
    eye = np.eye(3)[:, None]
    return ((1 - t) * eye + t * eye[[1, 2, 0]]).reshape(-1, 3)


def edge_means(sampler, parent, corners, rule):
    probes = rule @ corners
    m, n = sampler(np.repeat(parent, len(rule)), probes.reshape(-1, 3))
    samples = len(rule) // 3
    cosine = dot(m, n).reshape(-1, 3, samples)
    # On a plane, m/(m.n) is the base normal minus the height gradient.
    # Near grazing incidence use the original face constraint instead.
    valid = (cosine >= 0.2).all(axis=2)
    avg = (m.reshape(-1, 3, samples, 3) / cosine.clip(min=0.2)[..., None]).mean(axis=2)
    valid &= dot(avg, avg) > 1e-20
    return avg, valid


def edge_targets(sampler, partition, face_normals, samples):
    """Integrate slope along the three oriented sides of each child triangle."""
    rule = edge_rule(samples)
    count = len(partition.parent)
    out = np.empty((count, 3, 3))
    fallback = 0
    batch = 65536 // len(rule)
    for start in range(0, count, batch):
        sl = slice(start, start + batch)
        avg, valid = edge_means(
            sampler, partition.parent[sl], partition.corners[sl], rule
        )
        out[sl] = face_normals[sl, None]
        out[sl][valid] = unit(avg[valid])
        fallback += int((~valid).sum())
    return out, {"samples": samples, "half_edges": count * 3, "fallback": fallback}

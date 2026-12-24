"""server/wedit/motion/collision.py `_fill` for a fixed region, as a precomputed linear operator (numpy only).

Each region vertex is the mean of its neighbours and the rest is unchanged, so the filled positions are
weights @ vertices[border], and the weights depend on the mesh and the region only, not on the body or the pose.
"""
import numpy as np


def fill_operator(faces, region, count: int):
    """(inner IDs, border IDs, weights (inner, border)): filled[inner] = weights @ vertices[border].

    faces: (T, 3) vertex IDs below `count`; region: vertex IDs to fill. ValueError if a part of the region has no
    border to hang from, or the input is not of that form.
    """
    faces, region = np.asarray(faces), np.asarray(region)
    for name, ids in (("faces", faces), ("region", region)):
        if not ids.size or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0 or ids.max() >= count:
            raise ValueError(f"{name} must be vertex IDs in [0, {count})")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must be (T, 3), got {faces.shape}")
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    inside = np.zeros(count, dtype=bool)
    inside[region] = True
    both = np.concatenate((edges, edges[:, ::-1]))
    both = both[inside[both[:, 0]]]
    inner = np.flatnonzero(inside)
    border = np.unique(both[~inside[both[:, 1]], 1])
    row = np.full(count, -1)
    row[inner] = np.arange(len(inner))
    column = np.full(count, -1)
    column[border] = np.arange(len(border))
    a, b = np.zeros((len(inner), len(inner))), np.zeros((len(inner), len(border)))
    np.add.at(a, (row[both[:, 0]], row[both[:, 0]]), 1.0)
    within = inside[both[:, 1]]
    np.add.at(a, (row[both[within, 0]], row[both[within, 1]]), -1.0)
    np.add.at(b, (row[both[~within, 0]], column[both[~within, 1]]), 1.0)
    try:
        weights = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        weights = None
    # every row of a harmonic fill sums to 1; a part with no border (or a vertex in no face) does not
    if weights is None or not np.allclose(weights.sum(1), 1.0, atol=1e-6):
        raise ValueError("a part of the region has no border")
    return inner, border, weights

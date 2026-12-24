# usage: from openings import openings, fan_caps  (calculators/live on sys.path)
"""The open edges of a cloth mesh (waist, hems) and the triangle fans that close them. numpy only: the NeDO env has
no warp."""
from pathlib import Path

import numpy as np


def boundary(faces):
    """Directed edges (E, 2) that only one face has, in that face's winding."""
    faces = np.asarray(faces)
    half = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    key = np.sort(half, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("pants mesh is not manifold: an edge has more than two faces")
    return half[counts[inverse] == 1]


def openings(faces):
    """The boundary edges of each opening (waist, hems), one array per loop."""
    edges = boundary(faces)
    nodes, ids = np.unique(edges, return_inverse=True)
    ids = ids.reshape(-1, 2)
    label = np.arange(len(nodes))
    while True:
        before = label.copy()
        np.minimum.at(label, ids[:, 0], label[ids[:, 1]])
        np.minimum.at(label, ids[:, 1], label[ids[:, 0]])
        label = label[label]
        if np.array_equal(label, before):
            break
    return [edges[label[ids[:, 0]] == key] for key in np.unique(label)]


def fan_caps(faces, count):
    """Cap triangles for every opening; cap k's centre is vertex count + k. Winding matches the pants faces."""
    loops = openings(faces)
    caps = [np.c_[e[:, 1], e[:, 0], np.full(len(e), count + k)] for k, e in enumerate(loops)]
    return (np.concatenate(caps) if caps else np.empty((0, 3), int)), [np.unique(e) for e in loops]


def sleeves(mesh_path):
    """(F,) which faces of a registered garment belong to its sleeves and cuffs. Under an outer garment, whose sleeves are
    long, they are neither met nor drawn: nothing here presses a loose sleeve flat, and it came out through the jacket's."""
    mesh_path = Path(mesh_path)
    with np.load(mesh_path) as m:
        faces, weld, panel = m["faces"], m["weld"], m["panel"]
    labels = np.array((mesh_path.parent / "garment_segmentation.txt").read_text().splitlines())
    if len(labels) != weld.max() + 1:
        raise ValueError(f"{mesh_path}: {len(labels)} labels for {weld.max() + 1} vertices")
    of_sleeve = np.char.find(labels, "sleeve") >= 0
    of_sleeve |= np.char.find(labels, "cuff") >= 0  # a seam's vertices are labelled stitch_N: a panel goes by its other ones
    panels = [p for p in np.unique(panel) if of_sleeve[weld[panel == p]].any()]
    return np.isin(panel[faces[:, 0]], panels)


def neckline(vertices, faces):
    """Vertex ids of a top's neck opening: its highest one, if that lies round the neck (its plane faces up). A worn hood's
    faces forward: None. vertices (N, 3) cm, y up, as draped."""
    loops = openings(faces)
    if not loops:
        return None
    loop = max(loops, key=lambda e: vertices[np.unique(e), 1].mean())
    a, b = vertices[loop[:, 0]], vertices[loop[:, 1]]
    normal = np.cross(a - a.mean(0), b - a.mean(0)).sum(0)
    return np.unique(loop) if abs(normal[1]) > 0.5 * np.linalg.norm(normal) else None

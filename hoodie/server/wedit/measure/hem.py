"""Hem of a garment mesh: its lowest open boundary ring."""
import numpy as np


def hem_ring(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vertex ids of the boundary loop of a welded mesh whose mean height (Y) is lowest."""
    edges = np.sort(np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    open_edges = unique[count == 1]
    if not len(open_edges):
        raise ValueError("the mesh has no open boundary, so no hem")
    label = np.arange(len(positions))
    while True:  # every vertex of a loop ends with the loop's lowest id
        before = label.copy()
        np.minimum.at(label, open_edges[:, 0], label[open_edges[:, 1]])
        np.minimum.at(label, open_edges[:, 1], label[open_edges[:, 0]])
        if np.array_equal(label, before):
            break
    ids = np.unique(open_edges)
    loops = [ids[label[ids] == root] for root in np.unique(label[ids])]
    return min(loops, key=lambda loop: positions[loop, 1].mean())

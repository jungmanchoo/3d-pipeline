"""Horizontal sections of a body mesh (plan v3 Principle 4: every reported cm comes from wedit/measure).

Mesh coordinates are cm; `height_cm` is a coordinate on `axis` (Y-up, floor at 0, for Anny bodies).
A section can have several loops (torso, arms); only the loop with the longest hull is measured.
"""
import math

import numpy as np
import trimesh

Y = 1
# Segment ends closer than this belong to one loop: UV-split seams (0 cm) and unsewn panels (NeDO, ~0.1 cm gaps).
WELD_CM = 0.2


def _hull_perimeter(points: np.ndarray) -> float:
    """Perimeter of the 2D convex hull (Andrew's monotone chain): the path a taut tape takes."""
    pts = sorted(map(tuple, points.tolist()))

    def half(seq):
        out = []
        for p in seq:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    hull = half(pts) + half(pts[::-1])
    return sum(math.dist(a, b) for a, b in zip(hull, hull[1:] + hull[:1]))


def _section(mesh: trimesh.Trimesh, height_cm: float, axis: int, main_loop: bool = True) -> np.ndarray:
    """(n, 2) points of the main loop (main_loop False: of every loop), columns = the two other axes in ascending order."""
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("mesh is empty")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("mesh has non-finite vertices")
    low, high = mesh.bounds[:, axis]
    if not math.isfinite(height_cm) or not low < height_cm < high:
        raise ValueError(f"height_cm {height_cm} is outside the mesh ({low:.2f} to {high:.2f} cm)")

    normal, origin = np.zeros(3), np.zeros(3)
    normal[axis], origin[axis] = 1.0, height_cm
    lines = trimesh.intersections.mesh_plane(mesh, normal, origin)
    if len(lines) == 0:
        raise ValueError(f"no section at height_cm {height_cm}")

    keep = [i for i in range(3) if i != axis]
    lines = lines[:, :, keep]  # (segments, 2 ends, 2 coordinates)
    if not main_loop:
        return lines.reshape(-1, 2)
    return max((lines[loop].reshape(-1, 2) for loop in loops(lines)), key=_hull_perimeter)


def section_points(mesh: trimesh.Trimesh, height_cm: float) -> np.ndarray:
    """(n, 3) segment ends of every loop of the horizontal section at height_cm (Y-up)."""
    points = _section(mesh, height_cm, Y, main_loop=False)
    return np.insert(points, Y, height_cm, axis=1)


def loops(lines: np.ndarray) -> list[list[int]]:
    """(n, 2 ends, 2) segments -> segment indices of each connected loop; ends within WELD_CM join."""
    ends = lines.reshape(-1, 2)
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Joined by position, not vertex ID, so meshes with duplicated seam vertices still give one loop.
    # shortcut: all-pairs O(n^2) in segment ends; use a spatial grid if sections reach ~10k segments.
    near = ((ends[:, None] - ends[None]) ** 2).sum(-1) <= WELD_CM**2
    for a, b in np.argwhere(np.triu(near, 1)) // 2:
        parent[find(b)] = find(a)
    groups: dict[int, list[int]] = {}
    for i in range(len(lines)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def slice_circumference(mesh: trimesh.Trimesh, height_cm: float, axis: int = Y, main_loop: bool = True) -> float:
    """Hull perimeter of the main loop; main_loop False: of all loops together (a body with its arms removed, where
    the torso outline can be open at the armpits)."""
    return _hull_perimeter(_section(mesh, height_cm, axis, main_loop))


def slice_width(mesh: trimesh.Trimesh, height_cm: float, axis: int = Y) -> float:
    """Extent along the first of the other two axes (X for axis=Y)."""
    return float(np.ptp(_section(mesh, height_cm, axis)[:, 0]))


def slice_depth(mesh: trimesh.Trimesh, height_cm: float, axis: int = Y) -> float:
    """Extent along the second of the other two axes (Z for axis=Y)."""
    return float(np.ptp(_section(mesh, height_cm, axis)[:, 1]))

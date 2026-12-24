"""Checks on a draped garment (plan 3d, docs/specs/drape.md). Lengths in cm, Y-up."""
import math
import statistics

import numpy as np
import trimesh
import warp as wp

from ..measure import ANNY_LANDMARKS, Landmarks, chest_circumference_at, section_points, slice_circumference
from ..measure.garment_landmarks import panel_names  # used as checks.panel_names by run.py and the batch

DEPTH_LIMIT_CM = 0.2  # D-06: 0 garment vertices deeper than 2 mm
MAX_EDGE_RATIO = 1.5
MAX_OVERSHOOT_CM = 20.0
WORN_CM = 5.0  # highest garment vertex may sit at most this far below the shoulder line
DRAPE_LIMIT_S = 30.0  # AC-13
TIMED_REPEATS = 3  # contracts.md: Metrics.drape_times_s holds at most 3 warm times
O4_TOLERANCE_CM = 1.5
UNDERARM_CLEARANCE_CM = 2.5  # D-15
AC11_REPEATS = 5  # D-18: AC-11 is the median of this many drapes


@wp.kernel
def _signed_distance(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), distance: wp.array(dtype=wp.float32),
                     nearest: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, points[i], 1.0e6)
    closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    distance[i] = q.sign * wp.length(points[i] - closest)
    nearest[i] = closest


def signed_distances(body_v, body_f, points):
    """Distance to the body surface, negative inside; same unit as the inputs."""
    return closest_points(body_v, body_f, points)[0]


def closest_points(body_v, body_f, points):
    """(signed_distances, (N, 3) nearest surface point of each point)."""
    wp.config.quiet = True
    wp.init()
    mesh = wp.Mesh(points=wp.array(body_v, dtype=wp.vec3, device="cpu"),
                   indices=wp.array(np.asarray(body_f).ravel(), dtype=wp.int32, device="cpu"),
                   support_winding_number=True)
    out = wp.zeros(len(points), dtype=wp.float32, device="cpu")
    nearest = wp.zeros(len(points), dtype=wp.vec3, device="cpu")
    wp.launch(_signed_distance, dim=len(points), inputs=[mesh.id, wp.array(points, dtype=wp.vec3, device="cpu")],
              outputs=[out, nearest], device="cpu")
    return out.numpy(), nearest.numpy()


@wp.kernel
def _edge_crossings(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), triangles: wp.array(dtype=wp.int32),
                    edges: wp.array(dtype=wp.vec2i), count: wp.array(dtype=wp.int32)):
    e = wp.tid()
    a, b = edges[e][0], edges[e][1]
    p, q = points[a], points[b]
    found = wp.mesh_query_aabb(mesh, wp.min(p, q), wp.max(p, q))
    t = int(0)
    n = int(0)
    while wp.mesh_query_aabb_next(found, t):
        i, j, k = triangles[3 * t], triangles[3 * t + 1], triangles[3 * t + 2]
        if i == a or i == b or j == a or j == b or k == a or k == b:
            continue  # the edge's own or a neighbouring triangle
        v0, v1, v2 = points[i], points[j], points[k]
        normal = wp.cross(v1 - v0, v2 - v0)
        dp, dq = wp.dot(p - v0, normal), wp.dot(q - v0, normal)
        if dp * dq >= 0.0:
            continue
        s = p + (q - p) * (dp / (dp - dq))
        c0 = wp.dot(wp.cross(v1 - v0, s - v0), normal)
        c1 = wp.dot(wp.cross(v2 - v1, s - v1), normal)
        c2 = wp.dot(wp.cross(v0 - v2, s - v2), normal)
        if (c0 >= 0.0 and c1 >= 0.0 and c2 >= 0.0) or (c0 <= 0.0 and c1 <= 0.0 and c2 <= 0.0):
            n += 1
    count[e] = n


def self_crossings(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Cloth self-intersection: (edge, triangle) pairs where a mesh edge passes through a triangle that shares no
    vertex with it. Use the welded mesh (vertices (V, 3), faces (F, 3)); seams of an unwelded one never cross."""
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError(f"need (V, 3) vertices and (F, 3) faces, got {vertices.shape} and {faces.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices are not finite")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("faces index outside the vertices")
    edges = np.unique(np.sort(np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1), axis=0)
    wp.config.quiet = True
    wp.init()
    points = wp.array(vertices, dtype=wp.vec3, device="cpu")
    triangles = wp.array(faces.astype(np.int32).ravel(), dtype=wp.int32, device="cpu")
    mesh = wp.Mesh(points=points, indices=triangles)
    count = wp.zeros(len(edges), dtype=wp.int32, device="cpu")
    wp.launch(_edge_crossings, dim=len(edges),
              inputs=[mesh.id, points, triangles, wp.array(edges.astype(np.int32), dtype=wp.vec2i, device="cpu")],
              outputs=[count], device="cpu")
    return int(count.numpy().sum())


def depths(body_v, body_f, points):
    """Depth inside the body (0 when outside)."""
    return np.maximum(-signed_distances(body_v, body_f, points), 0.0)


def max_edge_ratio(positions: np.ndarray, rest_2d: np.ndarray, faces: np.ndarray) -> float:
    """Largest draped / flat edge length over the unwelded panel mesh."""
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    rest = np.linalg.norm(rest_2d[edges[:, 0]] - rest_2d[edges[:, 1]], axis=1)
    if not (rest > 0).all():
        raise ValueError("panel mesh has a zero-length flat edge")
    return float((np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1) / rest).max())


def bbox_overshoot_cm(body_v: np.ndarray, garment_v: np.ndarray) -> float:
    """How far the garment bbox reaches past the body bbox (<= 0 inside)."""
    return float(max((body_v.min(0) - garment_v.min(0)).max(), (garment_v.max(0) - body_v.max(0)).max()))


def waist_level_cm(preset: dict) -> float:
    """Waist height of a GarmentCode measurement preset's `body`: where pants are put on."""
    return preset["height"] - preset["head_l"] - preset["waist_line"]


def shoulder_line_cm(body_v: np.ndarray) -> float:
    return float(body_v[np.abs(np.abs(body_v[:, 0]) - 12) < 0.75, 1].max())


def _torso_mesh(positions: np.ndarray, faces: np.ndarray, panel: np.ndarray, names: list[str]) -> trimesh.Trimesh:
    torso = np.array([name.endswith("torso") for name in names])[panel]
    used = faces[torso[faces].all(1)]
    if not len(used):
        raise ValueError(f"no torso panels among {names}")
    mesh = trimesh.Trimesh(positions, used, process=False)
    mesh.remove_unreferenced_vertices()  # otherwise the mesh bounds include the sleeves
    return mesh


def garment_chest_cm(positions: np.ndarray, faces: np.ndarray, panel: np.ndarray, names: list[str],
                     level_cm: float) -> float:
    """Tape around the torso panels at the given height; sleeves are left out."""
    return slice_circumference(_torso_mesh(positions, faces, panel, names), level_cm, main_loop=False)


def contact_gap_cm(positions: np.ndarray, faces: np.ndarray, panel: np.ndarray, names: list[str],
                   body_v: np.ndarray, body_f: np.ndarray, level_cm: float) -> float:
    """D-14: how far touching cloth sits off the skin, p10 of the distances from the torso section to the body."""
    torso = _torso_mesh(positions, faces, panel, names)
    points = section_points(torso, level_cm)
    return float(np.percentile(np.abs(signed_distances(body_v, body_f, points)), 10))


def underarm_cm(positions: np.ndarray, weld: np.ndarray, panel: np.ndarray, names: list[str]) -> float:
    """Height of the lowest welded vertex shared by a front torso, a back torso and a sleeve panel."""
    armpit = np.ones(len(weld), dtype=bool)
    for kind in ("ftorso", "btorso", "sleeve"):
        armpit &= np.isin(weld, weld[np.array([kind in name for name in names])[panel]])
    if not armpit.any():
        raise ValueError(f"no underarm vertex shared by torso and sleeve panels among {names}")
    return float(positions[armpit, 1].min())


def ac11_level_cm(body_level_cm: float, underarm: float) -> float:
    """D-15: the body chest level, but at least 2.5 cm under the garment's armholes."""
    return min(body_level_cm, underarm - UNDERARM_CLEARANCE_CM)


def ac11_ease(positions: np.ndarray, faces: np.ndarray, weld: np.ndarray, panel: np.ndarray, names: list[str],
              body_mesh: trimesh.Trimesh, body_level_cm: float) -> dict[str, float]:
    """D-15: chest ease of one drape, garment and body both measured at ac11_level_cm."""
    underarm = underarm_cm(positions, weld, panel, names)
    level = ac11_level_cm(body_level_cm, underarm)
    body_chest = chest_circumference_at(body_mesh, level)
    return dict(ease=garment_chest_cm(positions, faces, panel, names, level) - body_chest, level=level,
                body_chest=body_chest, underarm=underarm)


def body_chest_line_cm(body_mesh: trimesh.Trimesh, positions: np.ndarray, weld: np.ndarray, panel: np.ndarray,
                       names: list[str], landmarks: Landmarks = ANNY_LANDMARKS) -> float:
    """D-17: body girth at the garment's chest line (the draped underarm, where a chart's flat chest is measured)."""
    return chest_circumference_at(body_mesh, underarm_cm(positions, weld, panel, names), landmarks)


def contact_floors(rows: list[dict], synthetic: str) -> dict[str, float]:
    """D-14: per calculator, the smallest ease a draped torso reaches against the body: 2*pi*(smallest contact gap)."""
    floors: dict[str, float] = {}
    for r in rows:
        if r["body"] == synthetic and "error" not in r:
            floor = 2 * math.pi * r["contact_gap_cm"]
            floors[r["calculator"]] = min(floors.get(r["calculator"], floor), floor)
    return floors


def timed(times: list[float]) -> list[float]:
    """The drape times AC-13 is judged on; the extra repeats of D-18 only feed AC-11."""
    return times[:TIMED_REPEATS]


def tight(row: dict) -> bool:
    """D-17: a size smaller than the body at its chest line must stretch; O4 only reports it."""
    return row["chart_chest_cm"] < row["body_chest_line_cm"]


def ac11(eases: list[float], chart_chest: list[float]) -> bool:
    """Ease grows S < M < L, each step at least half the chart's chest step."""
    return all(b - a >= 0.5 * (d - c) > 0 for a, b, c, d in zip(eases, eases[1:], chart_chest, chart_chest[1:]))


def failures(rows: list[dict], sizes: list[str], synthetic: str) -> list[str]:
    """One line per missed criterion of the A45 batch rows (drape_batch.py summary)."""
    out = []
    floors = contact_floors(rows, synthetic)
    groups: dict[tuple[str, str], dict[str, dict]] = {}
    for r in rows:
        name = f"{r['body']} {r['size']} {r['calculator']}"
        if "error" in r:
            out.append(f"{name}: {r['error']}")
            continue
        groups.setdefault((r["body"], r["calculator"]), {})[r["size"]] = r
        if r["penetration_count"]:
            out.append(f"AC-14 {name}: {r['penetration_count']} vertices deeper than 2 mm")
        if r["nan_count"] or not r["max_edge_ratio"] <= MAX_EDGE_RATIO or not r["overshoot_cm"] <= MAX_OVERSHOOT_CM:
            out.append(f"blow-up {name}: nan={r['nan_count']} edge_ratio={r['max_edge_ratio']:.2f} "
                       f"overshoot={r['overshoot_cm']:.1f}")
        if not r["worn"]:
            out.append(f"{name}: garment fell off")
        total = r["time_s"] + r["init_time_s"]  # NeDO needs the GarmentCode drape first
        if not total <= DRAPE_LIMIT_S:
            out.append(f"AC-13 {name}: {total:.1f} s > {DRAPE_LIMIT_S:.0f} s, pre-computed drapes needed")
        if r["body"] == synthetic and not tight(r):
            expected = max(r["chart_chest_cm"] - r["body_chest_cm"], floors[r["calculator"]])
            if not abs(r["ease_cm"] - expected) <= O4_TOLERANCE_CM:
                out.append(f"O4 {name}: ease {r['ease_cm']:.2f}, expected {expected:.2f}")
    for (body, calculator), by_size in groups.items():
        if set(by_size) == set(sizes):
            repeats = [by_size[s]["ac11_ease_repeats_cm"] for s in sizes]
            if any(len(values) != AC11_REPEATS for values in repeats):
                out.append(f"AC-11 {body} {calculator}: needs {AC11_REPEATS} drapes per size, "
                           f"got {[len(values) for values in repeats]}")
                continue
            eases = [statistics.median(values) for values in repeats]
            if not ac11(eases, [by_size[s]["chart_chest_cm"] for s in sizes]):
                out.append(f"AC-11 {body} {calculator}: median ease {[round(e, 2) for e in eases]} for {sizes}")
    return out

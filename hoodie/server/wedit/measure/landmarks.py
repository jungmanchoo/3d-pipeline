"""Body landmarks on Anny topology="anny" and the four body items (docs/specs/body-measurements.md).

Expects a Y-up mesh in cm in the A45 pose (arms clear of the torso, elbows straight).
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from .slices import Y, slice_circumference

Pair = tuple[int, int]  # (left, right) vertex IDs
WAIST_STEP_CM = 0.25


@dataclass(frozen=True)
class Landmarks:
    vertex_count: int
    bust_point: Pair
    lowest_rib: Pair
    iliac_crest: Pair
    acromion: Pair
    wrist: Pair
    # [start, end) vertex ID ranges of the arms and hands, left out of every horizontal body section: a taut tape
    # passes under the arms, and an arm touching the chest would otherwise join the torso loop
    arm_vertex_runs: tuple[Pair, ...]


ANNY_LANDMARKS = Landmarks(
    vertex_count=13718,
    bust_point=(8455, 1799),
    lowest_rib=(10636, 3993),
    iliac_crest=(10776, 4151),
    acromion=(8259, 1603),
    wrist=(10201, 3549),
    # anny_adapter.arm_vertices() (skin weight > 0.5 on arm and hand bones); a -m anny test keeps the two equal
    arm_vertex_runs=((1355, 1360), (1365, 1368), (1377, 1378), (1404, 1410), (1414, 1420), (1424, 1436), (1440, 1446),
                     (1450, 1453), (1455, 1460), (1556, 1559), (1602, 1609), (1615, 1619), (1625, 1633), (1635, 1665),
                     (1666, 1668), (1669, 1677), (1678, 1682), (1685, 1690), (1694, 1762), (1882, 3671), (3739, 3758),
                     (3766, 3770), (3772, 3821), (3829, 3833), (3834, 3855), (3856, 3907), (8031, 8036), (8041, 8044),
                     (8053, 8054), (8076, 8082), (8086, 8092), (8096, 8108), (8112, 8118), (8122, 8125), (8127, 8132),
                     (8218, 8221), (8258, 8265), (8271, 8275), (8281, 8289), (8291, 8321), (8322, 8324), (8325, 8333),
                     (8334, 8338), (8341, 8346), (8350, 8418), (8534, 10323), (10390, 10409), (10416, 10420),
                     (10422, 10471), (10478, 10482), (10483, 10504), (10505, 10556)),
)


def torso_faces(faces: np.ndarray, landmarks: Landmarks = ANNY_LANDMARKS) -> np.ndarray:
    """The faces with no arm or hand vertex."""
    arm = np.zeros(landmarks.vertex_count, dtype=bool)
    for start, end in landmarks.arm_vertex_runs:
        arm[start:end] = True
    return faces[~arm[faces].any(1)]


def _torso(mesh: trimesh.Trimesh, landmarks: Landmarks) -> trimesh.Trimesh:
    _points(mesh, landmarks, landmarks.bust_point)  # checks the vertex count
    return trimesh.Trimesh(mesh.vertices, torso_faces(np.asarray(mesh.faces), landmarks), process=False)


def _points(mesh: trimesh.Trimesh, landmarks: Landmarks, pair: Pair) -> np.ndarray:
    if len(mesh.vertices) != landmarks.vertex_count:
        raise ValueError(f"landmarks need a mesh with {landmarks.vertex_count} vertices, got {len(mesh.vertices)}")
    points = np.asarray(mesh.vertices)[list(pair)]
    if not np.isfinite(points).all():
        raise ValueError("landmark vertices are not finite")
    return points


def landmark_levels(mesh: trimesh.Trimesh, landmarks: Landmarks = ANNY_LANDMARKS) -> dict[str, float]:
    """Tape heights (cm on Y) of the two circumference items."""
    torso = _torso(mesh, landmarks)

    def level(pair):
        return float(_points(mesh, landmarks, pair)[:, Y].mean())

    low, high = level(landmarks.iliac_crest), level(landmarks.lowest_rib)
    if not low < high:
        raise ValueError(f"iliac crest level {low:.2f} is not below lowest rib level {high:.2f}; is the mesh Y-up?")
    heights = np.linspace(low, high, int((high - low) / WAIST_STEP_CM) + 2)
    return {
        "chest": level(landmarks.bust_point),
        "waist": float(min(heights, key=lambda h: slice_circumference(torso, h, main_loop=False))),
    }


def chest_circumference_at(mesh: trimesh.Trimesh, level_cm: float, landmarks: Landmarks = ANNY_LANDMARKS) -> float:
    """The chest tape at another height than the bust point (drape AC-11, D-15)."""
    return slice_circumference(_torso(mesh, landmarks), level_cm, main_loop=False)


def measure_body(mesh: trimesh.Trimesh, landmarks: Landmarks = ANNY_LANDMARKS) -> dict[str, float]:
    """cm values keyed like wedit.sizechart body items."""
    levels = landmark_levels(mesh, landmarks)
    torso = _torso(mesh, landmarks)
    acromion = _points(mesh, landmarks, landmarks.acromion)
    wrist = _points(mesh, landmarks, landmarks.wrist)
    return {
        "chest_circumference": slice_circumference(torso, levels["chest"], main_loop=False),
        "waist_circumference": slice_circumference(torso, levels["waist"], main_loop=False),
        "shoulder_width": float(np.linalg.norm(acromion[0] - acromion[1])),
        "arm_length": float(np.linalg.norm(acromion - wrist, axis=1).mean()),
    }

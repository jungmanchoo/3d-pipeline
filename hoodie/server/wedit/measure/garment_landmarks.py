"""Plan 4a: shoulder-seam offset and total length of a draped T-shirt (docs/specs/compare.md). cm, Y-up."""
from pathlib import Path

import numpy as np
import trimesh

from .landmarks import ANNY_LANDMARKS, Landmarks

FLAT_TOLERANCE_CM = 0.01


class GarmentLandmarkError(ValueError):
    pass


def panel_names(labels: list[str], weld: np.ndarray, panel: np.ndarray) -> list[str]:
    """Name of every flat panel id, from the GarmentCode labels of its non-seam vertices."""
    names = []
    for p in range(panel.max() + 1):
        found = {labels[w] for w in weld[panel == p] if not labels[w].startswith("stitch_")}
        if len(found) != 1:
            raise GarmentLandmarkError(f"panel {p}: expected one panel label, got {sorted(found)}")
        names.append(found.pop())
    return names


def garment_landmarks(positions: np.ndarray, rest_2d: np.ndarray, weld: np.ndarray, panel: np.ndarray,
                      names: list[str], body_mesh: trimesh.Trimesh,
                      landmarks: Landmarks = ANNY_LANDMARKS) -> dict[str, float]:
    """`positions`, `rest_2d`: the unwelded panel mesh; `weld`: welded vertex id; `panel`: index into `names`."""
    if len(body_mesh.vertices) != landmarks.vertex_count:
        raise GarmentLandmarkError(f"body mesh has {len(body_mesh.vertices)} vertices, not {landmarks.vertex_count}")
    body = np.asarray(body_mesh.vertices)
    if not (np.isfinite(positions).all() and np.isfinite(rest_2d).all() and np.isfinite(body).all()):
        raise GarmentLandmarkError("garment or body positions are not finite")
    if not len(positions) == len(rest_2d) == len(weld) == len(panel):
        raise GarmentLandmarkError("positions, rest_2d, weld and panel differ in length")

    def where(*wanted):
        found = [i for i, name in enumerate(names) if name in wanted]
        return np.flatnonzero(np.isin(panel, found))

    lengths, offsets, hems = [], [], []
    for side, (mine, other) in (("left", landmarks.acromion), ("right", landmarks.acromion[::-1])):
        for face in "fb":
            v = where(f"{side}_{face}torso")
            if not len(v):
                raise GarmentLandmarkError(f"no panel {side}_{face}torso")
            hps = positions[v[rest_2d[v, 1].argmax()]]
            band = where(f"{side}_hem_{face}")  # hoodie: the length runs to the lower edge of the hem band
            low = band if len(band) else v
            hem = positions[low[rest_2d[low, 1] <= rest_2d[low, 1].min() + FLAT_TOLERANCE_CM]]
            lengths.append(hps[1] - hem[np.abs(hem[:, 0] - hps[0]).argmin(), 1])
            hems.append(hem[:, 1])
        front = where(f"{side}_ftorso")
        joint = front[np.isin(weld[front], weld[where(f"{side}_btorso")])
                      & np.isin(weld[front], weld[where(f"{side}_sleeve_f", f"{side}_sleeve_b")])]
        if not len(joint):
            raise GarmentLandmarkError(f"{side}: no shoulder seam end shared by both torso panels and a sleeve")
        seam_end = positions[joint[positions[joint, 1].argmax()]]
        outward = body[mine] - body[other]
        offsets.append(np.dot(seam_end - body[mine], outward / np.linalg.norm(outward)))
    return {
        "shoulder_seam_offset": float(np.mean(offsets)),
        "total_length": float(np.mean(lengths)),
        "hem_height": float(np.concatenate(hems).mean() - body[:, 1].min()),
    }


def from_calc(calc: Path, body_mesh: trimesh.Trimesh) -> dict[str, float]:
    """garment_landmarks of one calculator output folder (artifacts/<job_hash>/calc)."""
    labels = (Path(calc) / "garment_segmentation.txt").read_text().splitlines()
    with np.load(Path(calc) / "mesh.npz") as m:
        missing = {"positions", "rest_2d", "weld", "panel"} - set(m.files)
        if missing:
            raise GarmentLandmarkError(f"mesh.npz lacks {sorted(missing)}")
        positions, rest_2d, weld, panel = (m[k] for k in ("positions", "rest_2d", "weld", "panel"))
    if not len(weld) or weld.min() < 0 or weld.max() >= len(labels) or panel.min() < 0:
        raise GarmentLandmarkError("mesh.npz weld/panel ids do not match garment_segmentation.txt")
    return garment_landmarks(positions, rest_2d, weld, panel, panel_names(labels, weld, panel), body_mesh)

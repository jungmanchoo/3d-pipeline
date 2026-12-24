"""Waist and hip girth, total length and waist height of draped pants (docs/specs/pants.md), and the waist height of
anything with their waistband (shorts, skirt). cm, Y-up."""
import numpy as np
import trimesh

from .slices import slice_circumference


def _girth(positions: np.ndarray, faces: np.ndarray, keep: np.ndarray, height_cm: float) -> float:
    """Tape around the panels in `keep` (per vertex) at height_cm: both legs are one loop."""
    mesh = trimesh.Trimesh(positions, faces[keep[faces].all(1)], process=False)
    mesh.remove_unreferenced_vertices()
    return slice_circumference(mesh, height_cm, main_loop=False)


def band_top_height(positions: np.ndarray, rest_2d: np.ndarray, panel: np.ndarray, names: list[str]) -> float:
    """Height of the draped waistband's top edge, at the front."""
    tops = []
    for side in ("left", "right"):
        found = [i for i, name in enumerate(names) if f"{side}_band_f" in name]
        if not found:
            raise ValueError(f"no {side}_band_f panel among {names}")
        strip = np.flatnonzero(np.isin(panel, found))
        # the upper long edge of the front band strip (it is cut level, so rest y is its height)
        top = strip[rest_2d[strip, 1] >= rest_2d[strip, 1].max() - 0.01]
        tops.append(positions[top, 1].mean())
    return float(np.mean(tops))


def pants_draped(positions: np.ndarray, rest_2d: np.ndarray, faces: np.ndarray, panel: np.ndarray,
                 names: list[str], hip_level_cm: float) -> dict[str, float]:
    """`positions`, `rest_2d`: the unwelded panel mesh; `panel`: index into `names`; `hip_level_cm`: the body's."""
    if not (np.isfinite(positions).all() and np.isfinite(rest_2d).all()):
        raise ValueError("garment positions are not finite")

    def where(part):
        found = np.isin(panel, [i for i, name in enumerate(names) if part in name])
        if not found.any():
            raise ValueError(f"no {part} panel among {names}")
        return found

    band = where("_band_")
    band_level = float(positions[band, 1].mean())
    top, hems = band_top_height(positions, rest_2d, panel, names), []
    for side in ("left", "right"):
        for face in "fb":
            leg = np.flatnonzero(where(f"{side}_pant_{face}"))
            hems.append(positions[leg[rest_2d[leg, 1] <= rest_2d[leg, 1].min() + 0.01], 1].mean())
    return {
        "waist_girth": _girth(positions, faces, band, band_level),
        "hip_girth": _girth(positions, faces, np.ones(len(positions), dtype=bool), hip_level_cm),
        "total_length": float(top - np.mean(hems)),
        "band_top_height": top,
        "hem_height": float(np.mean(hems)),
    }

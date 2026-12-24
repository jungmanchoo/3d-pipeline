"""cm from a binary body silhouette: (rows, cols) bool mask of one upright body (docs/specs/body-fit.md).

Scale: the body's head-to-sole rows span the given height. A known pinhole camera gives the scale itself,
because there the toes, nearer than the body plane, push the sole row down.

shortcut: every True pixel counts, so a speckle above the head or below the soles skews the scale; keep
only the largest component (as body/segment.py does) if BodyM errors trace back to it.
"""
import numpy as np

from wedit.body.raster import Camera, Pinhole, project
from wedit.sizechart.items import validate_body_value

HIP_BAND = (0.50, 0.55)  # stature fractions above the crotch, used to find the torso's column
HEAD_TOLERANCE = 0.05
MERGE_TOP = 0.78  # stature fraction: below the acromion row (~0.81), above the chest rows the fit uses (<= ~0.74) [I]
MIN_GAP_CM = 1.0  # arm_merged: narrower gaps between runs are folds or straps in the mask, not arm-torso space [I]


def _check(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError(f"mask must be a 2D bool array, got {mask.dtype} {mask.shape}")
    if not mask.any():
        raise ValueError("mask has no foreground")
    return mask


def row_runs(mask: np.ndarray, row: int) -> list[tuple[int, int]]:
    """[start, end) column ranges of the True runs in one row."""
    mask = _check(mask)
    if not 0 <= row < len(mask):
        raise ValueError(f"row {row} is outside the mask (0 to {len(mask) - 1})")
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask[row], [False]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _fractions(fractions) -> np.ndarray:
    fractions = np.asarray(fractions, dtype=float)
    if not ((fractions >= 0) & (fractions <= 1)).all():
        raise ValueError(f"stature fractions must be in [0, 1], got {fractions}")
    return fractions


def body_rows(mask: np.ndarray) -> tuple[int, int]:
    """Top (head) and bottom (sole) rows."""
    rows = np.flatnonzero(_check(mask).any(axis=1))
    return int(rows[0]), int(rows[-1])


def px_per_cm(mask: np.ndarray, height_cm: float, camera: Camera | None) -> float:
    """Pixels per cm in the body plane. camera None or orthographic: from the body's rows."""
    mask = _check(mask)
    height_cm = validate_body_value("height", height_cm)
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("mask touches the image edge: the body is cut off")
    top, bottom = body_rows(mask)
    if not isinstance(camera, Pinhole):
        return (bottom - top + 1) / height_cm
    if mask.shape != camera.size[::-1]:
        raise ValueError(f"mask is {mask.shape[1]}x{mask.shape[0]}, the camera {camera.size[0]}x{camera.size[1]}")
    floor, one_metre = project([[0, 0, 0], [0, 100, 0]], camera)[:, 1]
    scale = float(floor - one_metre) / 100
    # The head is near the body plane, so its top row checks that the camera and height fit this mask.
    stature = float(floor - top) / scale
    if abs(stature - height_cm) > HEAD_TOLERANCE * height_cm:
        raise ValueError(f"the head top is at {stature:.1f} cm for this camera, but height_cm is {height_cm}")
    return scale


def _row(mask: np.ndarray, fraction: float, height_cm: float, camera: Camera | None) -> int:
    """Row at this fraction of the stature above the floor."""
    if isinstance(camera, Pinhole):
        return int(project([[0, fraction * float(height_cm), 0]], camera)[0, 1])
    top, bottom = body_rows(mask)
    return max(top, min(bottom, int(bottom + 1 - fraction * (bottom + 1 - top))))


def torso_profile_cm(mask: np.ndarray, fractions: np.ndarray, height_cm: float, camera: Camera | None) -> np.ndarray:
    """Torso width (side view: depth) at each stature fraction; NaN where the torso column is background."""
    scale = px_per_cm(mask, height_cm, camera)
    fractions = _fractions(fractions)

    def runs_at(fraction):
        row = _row(mask, fraction, height_cm, camera)
        return row_runs(mask, row) if 0 <= row < len(mask) else []

    hips = [run for fraction in np.linspace(*HIP_BAND, 11) for run in runs_at(fraction)]
    if not hips:
        raise ValueError("mask has no body at hip height")
    start, end = max(hips, key=lambda run: run[1] - run[0])  # the hips are wider than any hand beside them
    column = (start + end) // 2
    return np.array([next(((b - a) / scale for a, b in runs_at(f) if a <= column < b), np.nan) for f in fractions])


def torso_width_cm(mask: np.ndarray, fraction: float, height_cm: float, camera: Camera | None) -> float:
    width = float(torso_profile_cm(mask, [fraction], height_cm, camera)[0])
    if np.isnan(width):
        raise ValueError(f"no torso at stature fraction {fraction}: the row is outside the body")
    return width


def row_extent_cm(mask: np.ndarray, fractions: np.ndarray, height_cm: float, camera: Camera | None) -> np.ndarray:
    """Leftmost to rightmost pixel (arms included) at each stature fraction; NaN where the row is empty."""
    scale = px_per_cm(mask, height_cm, camera)
    fractions = _fractions(fractions)

    def extent(fraction):
        row = _row(mask, fraction, height_cm, camera)
        columns = np.flatnonzero(mask[row]) if 0 <= row < len(mask) else []
        return (columns[-1] - columns[0] + 1) / scale if len(columns) else np.nan

    return np.array([extent(f) for f in fractions])


def arm_tip_cm(mask: np.ndarray, height_cm: float, camera: Camera | None) -> float:
    """Height above the floor of the silhouette's outermost columns (the hands in A45), mean of both sides."""
    scale = px_per_cm(mask, height_cm, camera)
    if isinstance(camera, Pinhole):
        floor = float(project([[0, 0, 0]], camera)[0, 1])
    else:
        floor = body_rows(mask)[1] + 1.0
    columns = np.flatnonzero(mask.any(axis=0))
    rows = [np.flatnonzero(mask[:, c]).mean() + 0.5 for c in (columns[0], columns[-1])]
    return (floor - float(np.mean(rows))) / scale


def arm_merged(mask: np.ndarray, fractions: np.ndarray, height_cm: float, camera: Camera | None) -> np.ndarray:
    """Front view: True at the stature fractions between the hand tips and MERGE_TOP where an arm touches the torso,
    so the torso run would hold it: fewer runs than the arms-apart count, which is 3 (2 when no row there shows more
    than 2: one arm only, or one arm touching all the way, not told apart; 2 also when no row shows more than 1).
    Runs closer than MIN_GAP_CM count as one.
    """
    tip = arm_tip_cm(mask, height_cm, camera) / height_cm
    fractions = _fractions(fractions)
    min_gap = MIN_GAP_CM * px_per_cm(mask, height_cm, camera)

    def runs(fraction):
        row = _row(mask, fraction, height_cm, camera)
        found = row_runs(mask, row) if 0 <= row < len(mask) else []
        return sum(1 for i, (a, _) in enumerate(found) if i == 0 or a - found[i - 1][1] >= min_gap)

    inside = (fractions > tip) & (fractions < MERGE_TOP)
    count = np.array([runs(f) if keep else 0 for f, keep in zip(fractions, inside)])
    apart = min(max(count.max(initial=0), 2), 3)  # more than 3: split fingers or hair, not more arms
    return inside & (count < apart)


def span_cm(mask: np.ndarray, height_cm: float, camera: Camera | None) -> float:
    """Full horizontal extent of the silhouette."""
    scale = px_per_cm(mask, height_cm, camera)
    columns = np.flatnonzero(mask.any(axis=0))
    return float(columns[-1] - columns[0] + 1) / scale

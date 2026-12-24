"""Pelvis-to-seat gap of a sitting body (motion-fit plan, AC-1). Y-up, cm."""
import numpy as np

from .slices import Y


def pelvis_to_seat(pelvis: np.ndarray, seat: np.ndarray) -> float:
    """Height of the lowest pelvis-region vertex above the seat top; negative means it is inside the seat."""
    for name, points in (("pelvis", pelvis), ("seat", seat)):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError(f"{name} vertices must be a non-empty finite (N, 3) array, got shape {points.shape}")
    return float(np.asarray(pelvis)[:, Y].min() - np.asarray(seat)[:, Y].max())

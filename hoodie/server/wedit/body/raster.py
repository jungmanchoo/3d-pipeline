"""CPU silhouette rasterizer (plan-midterm.md 2d/2e), numpy only.

World: cm, Y-up, floor at y=0, body facing +Z (anny_adapter), so the body's left is +X.
Views: "front" = camera on +Z looking -Z (image right = +X, the body's left);
"side" = camera on +X, the body's LEFT, looking -X (image right = -Z, the body faces image left).
Both cameras are level and aim at the world's vertical axis x=z=0, which is where their distance is
measured from. Pixel (row, col) covers [col, col+1] x [row, row+1]; it is set if its centre is inside.

Pinhole: focal_mm (35 mm-equivalent) on a 36 x 24 mm sensor held portrait, so the image HEIGHT is the
36 mm side (f_px = focal_mm / 36 * height). Default 26 mm = a phone main camera: at 2.5 m it frames
346 cm vertically around the camera, so a full body fits from chest height. The plan's 50 mm frames only
180 cm there and clips the feet (US-206 amendment). `project` shows what falls outside.
"""
import math
from dataclasses import dataclass

import numpy as np

SIZE = (1080, 1620)  # (width, height) px, the sensor's 2:3


@dataclass(frozen=True)
class Orthographic:
    px_per_cm: float
    view: str = "front"
    size: tuple[int, int] = SIZE
    center_height_cm: float = 100.0  # world height at the image's middle row


@dataclass(frozen=True)
class Pinhole:
    chest_height_cm: float  # camera height
    view: str = "front"
    size: tuple[int, int] = SIZE
    distance_cm: float = 250.0
    focal_mm: float = 26.0  # 35 mm-equivalent


Camera = Orthographic | Pinhole


def _positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive number, got {value!r}")


def project(points_cm: np.ndarray, camera: Orthographic | Pinhole) -> np.ndarray:
    """(n, 3) world points -> (n, 2) continuous pixel coordinates (col, row).

    The row of a body height h on the body's axis is project([[0, h, 0]], camera)[0, 1].
    """
    points = np.asarray(points_cm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"points must be a non-empty (n, 3) array, got shape {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("points have non-finite values")
    width, height = camera.size
    if not all(isinstance(n, (int, np.integer)) and n > 0 for n in (width, height)):
        raise ValueError(f"image size must be two positive integers, got {camera.size!r}")
    x, y, z = points.T
    if camera.view == "front":
        right, toward = x, z
    elif camera.view == "side":
        right, toward = -z, x
    else:
        raise ValueError(f"view must be 'front' or 'side', got {camera.view!r}")

    if isinstance(camera, Orthographic):
        _positive("px_per_cm", camera.px_per_cm)
        scale, eye = camera.px_per_cm, camera.center_height_cm
    else:
        _positive("distance_cm", camera.distance_cm)
        _positive("focal_mm", camera.focal_mm)
        depth = camera.distance_cm - toward
        if (depth <= 0).any():
            raise ValueError("points reach behind the pinhole camera; increase distance_cm")
        scale, eye = camera.focal_mm / 36 * height / depth, camera.chest_height_cm
    if not math.isfinite(eye):
        raise ValueError(f"camera height must be finite, got {eye!r}")
    return np.stack([width / 2 + scale * right, height / 2 - scale * (y - eye)], axis=1)


def render_silhouette(vertices_cm: np.ndarray, faces: np.ndarray, camera: Orthographic | Pinhole) -> np.ndarray:
    """(height, width) bool mask of the triangle mesh; both face windings count."""
    pixels = project(vertices_cm, camera)
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError(f"faces must be a non-empty (m, 3) integer array, got {faces.dtype} {faces.shape}")
    if faces.min() < 0 or faces.max() >= len(pixels):
        raise ValueError(f"face indices must be in [0, {len(pixels)}), got {faces.min()} to {faces.max()}")

    width, height = camera.size
    mask = np.zeros((height, width), dtype=bool)
    tris = pixels[faces] - 0.5  # pixel centres now sit on integer coordinates
    low = np.maximum(np.ceil(tris.min(axis=1)), 0).astype(int)
    high = np.minimum(np.floor(tris.max(axis=1)), [width - 1, height - 1]).astype(int)
    for (a, b, c), (x0, y0), (x1, y1) in zip(tris.tolist(), low.tolist(), high.tolist()):
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if x0 > x1 or y0 > y1 or area == 0:
            continue
        col = np.arange(x0, x1 + 1)
        row = np.arange(y0, y1 + 1)[:, None]
        inside = True
        for p, q in ((a, b), (b, c), (c, a)):
            edge = (q[0] - p[0]) * (row - p[1]) - (q[1] - p[1]) * (col - p[0])
            # The tolerance keeps a centre lying on a shared edge from being missed by both triangles.
            inside = inside & (edge * math.copysign(1, area) >= -1e-7)
        mask[y0:y1 + 1, x0:x1 + 1] |= inside
    return mask

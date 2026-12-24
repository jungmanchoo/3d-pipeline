"""Differentiable (torch) mirrors of wedit/measure for the fit loop: the only surrogate file (P-2).

Discrete choices (cut edges, torso loop, hull order, waist level) are made on detached copies, so each value
equals the canonical one up to float error and its gradient flows through the chosen points. Never report these:
reported cm come from wedit/measure (docs/specs/body-fit.md "Tape surrogates").
"""
import numpy as np
import torch
from torch import Tensor

from ..measure.landmarks import ANNY_LANDMARKS, torso_faces
from ..measure.mass import BODY_DENSITY_KG_PER_L
from ..measure.slices import Y, loops
from .raster import Camera, Orthographic


def _hull(points: np.ndarray) -> list[int]:
    """Indices of the 2D convex hull in order (Andrew's monotone chain)."""
    pts = points.tolist()
    order = sorted(range(len(pts)), key=pts.__getitem__)

    def half(indices):
        out: list[int] = []
        for i in indices:
            while len(out) > 1:
                (ax, ay), (bx, by), (cx, cy) = pts[out[-2]], pts[out[-1]], pts[i]
                if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) > 0:
                    break
                out.pop()
            out.append(i)
        return out[:-1]

    return half(order) + half(order[::-1])


def section_perimeter(verts: Tensor, faces: np.ndarray, level: Tensor, main_loop: bool = True) -> Tensor:
    """slice_circumference of (V, 3) cm Y-up vertices at height `level`, differentiable in both."""
    d = verts[:, Y] - level
    above = d.detach().cpu().numpy() >= 0
    side = above[faces]
    cut = faces[side.any(1) & ~side.all(1)]
    if len(cut) == 0:
        raise ValueError(f"no section at level {float(level):.2f}")
    edges = np.stack([cut, np.roll(cut, -1, axis=1)], axis=2)  # (n, 3, 2)
    crossing = edges[above[edges[..., 0]] != above[edges[..., 1]]]  # two per face, in face order
    edges, segments = np.unique(np.sort(crossing, axis=1), axis=0, return_inverse=True)
    segments = segments.reshape(-1, 2)
    i, j = torch.from_numpy(edges).to(verts.device).T
    t = (d[i] / (d[i] - d[j]))[:, None]
    points = (verts[i] + t * (verts[j] - verts[i]))[:, [0, 2]]
    xz = points.detach().cpu().numpy()

    def length(hull):
        return float(np.linalg.norm(xz[hull] - np.roll(xz[hull], -1, axis=0), axis=1).sum())

    hulls = []
    for loop in loops(xz[segments]) if main_loop else [np.arange(len(segments))]:
        ids = np.unique(segments[loop])
        hulls.append(ids[_hull(xz[ids])])
    ring = points[torch.from_numpy(max(hulls, key=length)).to(verts.device)]
    return torch.linalg.norm(ring - ring.roll(-1, 0), dim=1).sum()


def mass_kg(verts: Tensor, faces: np.ndarray) -> Tensor:
    """measure.body_mass_kg of a closed (V, 3) cm mesh: signed tetrahedra from the origin."""
    a, b, c = (verts[faces[:, i]] for i in range(3))
    return (a * torch.linalg.cross(b, c)).sum() / 6 / 1000 * BODY_DENSITY_KG_PER_L


def tape_items(verts: Tensor, faces: np.ndarray, waist_level: float) -> dict[str, Tensor]:
    """measure_body's four items; `waist_level` is the canonical argmin height (measure.landmark_levels)."""
    acromion, wrist = verts[list(ANNY_LANDMARKS.acromion)], verts[list(ANNY_LANDMARKS.wrist)]
    torso = torso_faces(faces)  # sections leave the arms out, as measure_body's do
    return {
        "chest_circumference": section_perimeter(verts, torso, verts[list(ANNY_LANDMARKS.bust_point), Y].mean(),
                                                 main_loop=False),
        "waist_circumference": section_perimeter(verts, torso, verts.new_tensor(waist_level), main_loop=False),
        "shoulder_width": torch.linalg.norm(acromion[0] - acromion[1]),
        "arm_length": torch.linalg.norm(acromion - wrist, dim=1).mean(),
    }


def project_points(points: Tensor, camera: Camera) -> Tensor:
    """raster.project in torch: (n, 3) world cm -> (n, 2) continuous (col, row)."""
    x, y, z = points.unbind(1)
    right, toward = (x, z) if camera.view == "front" else (-z, x)
    width, height = camera.size
    if isinstance(camera, Orthographic):
        scale, eye = camera.px_per_cm, camera.center_height_cm
    else:
        scale, eye = camera.focal_mm / 36 * height / (camera.distance_cm - toward), camera.chest_height_cm
    return torch.stack((width / 2 + scale * right, height / 2 - scale * (y - eye)), dim=1)


def body_plane_scale(camera: Camera) -> float:
    """px per cm at the camera's aim plane, the scale photo2d divides mask widths by."""
    if isinstance(camera, Orthographic):
        return camera.px_per_cm
    return camera.focal_mm / 36 * camera.size[1] / camera.distance_cm


def projected_widths(verts: Tensor, faces: np.ndarray, camera: Camera, levels: dict[str, float],
                     exclude: np.ndarray | None = None) -> dict[str, Tensor]:
    """Silhouette extent in cm of the image row each level (cm above the floor, on the body axis) falls on.

    The row's centre line is cut with every mesh edge, as the rasterizer does; faces touching an `exclude`
    vertex (the arms) are left out. Differentiable in verts.
    """
    pixels = project_points(verts, camera)
    if exclude is not None:
        faces = faces[~exclude[faces].any(1)]
    edges = torch.from_numpy(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])).to(verts.device)
    widths = {}
    for name, level in levels.items():
        row = project_points(verts.new_tensor([[0.0, float(level), 0.0]]), camera)[0, 1].floor() + 0.5
        d = pixels[:, 1] - row
        above = d.detach() >= 0
        i, j = edges[above[edges[:, 0]] != above[edges[:, 1]]].T
        if len(i) == 0:
            raise ValueError(f"no silhouette at level {name} = {float(level):.2f} cm")
        col = pixels[i, 0] + d[i] / (d[i] - d[j]) * (pixels[j, 0] - pixels[i, 0])
        widths[name] = (col.max() - col.min()) / body_plane_scale(camera)
    return widths

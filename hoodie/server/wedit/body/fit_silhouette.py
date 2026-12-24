"""Photo fits: Levenberg-Marquardt on height, tape and silhouette residuals (docs/specs/body-fit.md "Silhouette fit").

Model features come from projected vertices, no renderer. The vertex Jacobian is a batched finite difference of
Anny (one forward for all 13 directions); each residual's vertex gradient is autograd through the projection only.
"""
import math

import numpy as np
import torch
import trimesh
from torch import Tensor

from ..measure import ANNY_LANDMARKS, landmark_levels
from . import anny_adapter as adapter
from .fit_losses import body_plane_scale, mass_kg, project_points, projected_widths, tape_items
from .raster import Orthographic
from .silhouette import FRACTIONS, SilhouetteTarget

ROWS = np.round(np.arange(0.50, 0.85, 0.02), 2)  # stature fractions, above the crotch to the shoulders
ARM_ROWS = np.round(np.arange(0.52, 0.79, 0.02), 2)  # front rows measured with the arms, above the hands
HAND_MARGIN_CM = 6.0  # rows this close to the hand tips jump with finger pose
FD_STEP = 1e-5
MAX_ITERATIONS = 40
MIN_GAIN = 1e-3  # stop when an iteration lowers the loss by less than this fraction
MAX_DAMPING = 1e6
ARM_RANGE = (10.0, 60.0)  # front arm angle from vertical, deg, fitted inside this box
ARM_FD_DEG = 1e-3
LOCAL_PRIOR_WEIGHT = 100.0  # per unit^2 of a local change, photo fits only (US-209b step 1)
OVERHANG_MAX_CM = 20.0  # camera None: the mask's lowest row (near toes) at most this far below the floor [I]
UNKNOWN_CAMERA_PX_PER_CM = 100.0  # model camera when none is given: cuts snap to pixel rows, so keep them fine


def _rows(front: Tensor) -> tuple[float, list[float]]:
    """(acromion, front rows) as stature fractions: front rows stop at the chest, above it the arms merge."""
    stature = float(front[:, 1].max())
    chest, acromion = (float(front[list(pair), 1].mean()) / stature
                       for pair in (ANNY_LANDMARKS.bust_point, ANNY_LANDMARKS.acromion))
    return acromion, [float(f) for f in ROWS if f <= chest]


def _wanted(values: np.ndarray, fraction: float, overhang: Tensor, height_cm: float) -> Tensor | None:
    """A target array (cm at FRACTIONS, read with the mask's head-to-lowest rows = height_cm) at a stature fraction
    of the real body, when the mask's lowest row lies `overhang` cm below the floor (near toes under an unknown
    camera): the true scale is (height_cm + overhang) / height_cm times the read one. None where the mask has no value.
    """
    k = (height_cm + overhang) / height_cm
    position = (fraction * height_cm + overhang) / (height_cm + overhang) * (len(FRACTIONS) - 1)
    i = min(max(int(position.detach().floor()), 0), len(FRACTIONS) - 2)
    a, b = values[i], values[i + 1]
    if math.isnan(a) or math.isnan(b):
        return None
    return k * (a + (position - i) * (b - a))


def silhouette_errors(front_target: SilhouetteTarget, side_target: SilhouetteTarget, front: Tensor, side: Tensor,
                      faces: np.ndarray, rows: tuple[float, list[float]], height_cm: float,
                      overhang: tuple[Tensor, Tensor] | None = None) -> Tensor:
    """model - target in cm: torso widths and side depths per row, front width with arms, span, hand-tip height.

    `overhang` (front, side) in cm: how far each mask's lowest row lies below the floor (camera None only; 0 else).
    """
    acromion, front_fractions = rows  # held over one iteration; the stature is the evaluated body's own
    stature = float(front[:, 1].detach().max())
    overhang = overhang or (front.new_zeros(()), front.new_zeros(()))
    errors = []
    for target, verts, below in ((front_target, front, overhang[0]), (side_target, side, overhang[1])):
        camera = target.camera or Orthographic(UNKNOWN_CAMERA_PX_PER_CM, target.view)  # scale from height, no perspective
        is_front = target.view == "front"
        fractions = front_fractions if is_front else [float(f) for f in ROWS]
        torso = projected_widths(verts, faces, camera, {f: f * stature for f in fractions},
                                 exclude=adapter.arm_vertices() if is_front else None)
        shoulders = projected_widths(verts, faces, camera, {acromion: acromion * stature})
        for fraction, width in [*torso.items(), *shoulders.items()]:
            wanted = _wanted(target.profile_cm, fraction, below, height_cm)
            if wanted is not None:  # no torso in the mask at that row
                errors.append(width - wanted)
    if not errors:
        raise ValueError("the silhouettes have no torso at any fitted row")
    camera = front_target.camera or Orthographic(UNKNOWN_CAMERA_PX_PER_CM)
    k = (height_cm + overhang[0]) / height_cm
    tip = k * front_target.tip_cm - overhang[0]
    arm_fractions = [float(f) for f in ARM_ROWS if f * height_cm > float(tip.detach()) + HAND_MARGIN_CM]
    for fraction, width in projected_widths(front, faces, camera, {f: f * stature for f in arm_fractions}).items():
        wanted = _wanted(front_target.extent_cm, fraction, overhang[0], height_cm)
        if wanted is not None:
            errors.append(width - wanted)
    pixels, scale = project_points(front, camera), body_plane_scale(camera)
    ends = [int(pixels[:, 0].detach().argmax()), int(pixels[:, 0].detach().argmin())]
    floor = project_points(front.new_zeros((1, 3)), camera)[0, 1]
    errors.append((pixels[ends[0], 0] - pixels[ends[1], 0]) / scale - k * front_target.span_cm)
    errors.append((floor - pixels[ends, 1].mean()) / scale - tip)
    return torch.stack(errors)


def fd_steps(x: Tensor, high: Tensor, kinks: Tensor) -> Tensor:
    """+-FD_STEP per parameter: backwards where a forward step would leave the range or cross a kink (NaN: none)."""
    return torch.where((x + FD_STEP > high) | ((x < kinks) & (x + FD_STEP > kinks)), -FD_STEP, FD_STEP)


def bounded_step(gram: Tensor, gradient: Tensor, damping: float, low: Tensor, high: Tensor) -> Tensor:
    """Damped Gauss-Newton step inside [low, high] (bounds relative to x). A parameter that would cross a bound is
    put on it and the others are solved again: clipping the step afterwards would spoil the descent direction.
    """
    # the clamp keeps the system regular when no residual depends on a variable (its gram row is all 0)
    system = gram + damping * torch.diag(gram.diagonal().clamp(min=1e-6))
    step = torch.zeros_like(gradient)
    # free: not fixed (low == high) and not pinned on a bound while pushing out
    free = (low < high) & ~(((low >= 0) & (gradient > 0)) | ((high <= 0) & (gradient < 0)))
    while free.any():
        rhs = -gradient[free] - system[free][:, ~free] @ step[~free]
        solved = torch.linalg.solve(system[free][:, free], rhs)
        crossed = (solved < low[free]) | (solved > high[free])
        step[free] = torch.minimum(torch.maximum(solved, low[free]), high[free])
        if not crossed.any():
            break
        free[free.nonzero()[:, 0][crossed]] = False
    return step


def optimise_photos(front_target: SilhouetteTarget, side_target: SilhouetteTarget, goal: dict[str, float],
                    target_weight: dict[str, float], silhouette_weight: float, prior_weight: float,
                    gender: str | None = None, local_prior_weight: float = LOCAL_PRIOR_WEIGHT) -> tuple[dict[str, float], int, float, tuple[float, float], int]:
    """(13 parameters, iterations, front arm angle in degrees, (front, side) mask overhang in cm, iterations of
    those spent in stage 2). `goal` is the
    height plus any tape values (cm) and weight_kg (kg); `target_weight` weighs each goal key.

    The front view's arm angle is fitted with the body (its own LM variable, no prior): real front photos hold the
    arms at 20-35 deg, not the A45 of protocol 2e. Local changes get `local_prior_weight`, phenotypes `prior_weight`.
    """
    names, start, low, high = adapter.parameter_space(gender)
    n = len(names)
    # extra variables: front arm angle (deg), then the front and side mask overhangs (cm; fixed 0 with a known camera)
    overhang_max = [0.0 if target.camera else OVERHANG_MAX_CM for target in (front_target, side_target)]
    start = torch.cat((start, start.new_tensor([adapter.ARM_DEG, 0.0, 0.0])))
    low = torch.cat((low, low.new_tensor([ARM_RANGE[0], 0.0, 0.0])))
    high = torch.cat((high, high.new_tensor([ARM_RANGE[1], *overhang_max])))
    faces = adapter.faces()
    target_scale = torch.tensor([math.sqrt(target_weight[key]) for key in goal], dtype=start.dtype)
    tape = len(goal) > 1  # tape values or weight_kg: evaluated on an A45 mesh
    # tape values are checked at A45 (fit.fit_body), so they are fitted on an A45 mesh, not the front arm angle
    canonical = (adapter.ARM_DEG,) if tape else ()
    identity = torch.eye(n + 1, len(start), dtype=start.dtype)  # finite-difference rows: parameters and arm angle
    local = torch.tensor([name in adapter.FIT_LOCAL_CHANGES for name in names] + [False] * 3)
    weights = torch.where(local, local_prior_weight, prior_weight)
    weights[n:] = 0.0  # arm angle and overhangs: no prior

    def posed(values):
        """front, side and (with tape values) A45 vertices of one body (values: 13 parameters + front arm angle)."""
        arms = (float(values[n]), adapter.ARMS_DOWN_DEG, *canonical)
        return [batch[0] for batch in adapter.posed_batch(values[None, :n], arms)]

    def data_residuals(meshes, rows, waist, overhang):
        front, side, *a45 = meshes
        model = {"height": front[:, 1].max()}
        if tape:
            model |= tape_items(a45[0], faces, waist)
        if "weight_kg" in goal:
            model["weight_kg"] = mass_kg(a45[0], faces)
        targets = torch.stack([model[key] - value for key, value in goal.items()])
        widths = silhouette_errors(front_target, side_target, front, side, faces, rows, goal["height"], overhang)
        return torch.cat((target_scale * targets, math.sqrt(silhouette_weight) * widths))

    def total(data, x):
        return float(data.square().sum() + (weights * (x - start).square()).sum())

    kinks = torch.cat((adapter.parameter_kinks(), start.new_tensor([math.nan] * 3)))
    x, damping, iterations, stage1_iterations = start.clone(), 1e-2, 0, None
    full_low, full_high, stage = low, high, 1
    low, high = torch.where(local, 0.0, low), torch.where(local, 0.0, high)  # stage 1: phenotypes (and arm) only
    while iterations < MAX_ITERATIONS:
        iterations += 1
        on_kink = (x - kinks).abs() < 1e-9  # NaN (no kink) compares False
        x = torch.where(on_kink, kinks, x)
        steps = fd_steps(x[:n + 1], high[:n + 1], kinks[:n + 1])
        steps[n] = -ARM_FD_DEG if x[n] + ARM_FD_DEG > high[n] else ARM_FD_DEG
        down = on_kink.nonzero()[:, 0]  # a parameter on a kink has another slope below it: difference both sides
        steps = torch.cat((steps, steps.new_full((len(down),), -FD_STEP)))
        directions = torch.cat((identity, identity[down])) * steps[:, None]
        # the arm-angle row moves no parameter here; its front slope comes from a second pose below
        batches = adapter.posed_batch(torch.cat((x[None, :n], x[:n] + directions[:, :n])),
                                      (float(x[n]), adapter.ARMS_DOWN_DEG, *canonical))
        turned = adapter.posed_batch(x[None, :n], (float(x[n] + steps[n]),))[0][0]
        batches[0][1 + n] = turned
        meshes = [batch[0].clone().requires_grad_() for batch in batches]
        overhang = tuple(x[n + 1:].clone().requires_grad_())
        rows = _rows(meshes[0].detach())
        waist = 0.0
        if tape:
            waist = landmark_levels(trimesh.Trimesh(meshes[2].detach().numpy(), faces, process=False))["waist"]
        data = data_residuals(meshes, rows, waist, overhang)
        slopes = [(batch[1:] - batch[0]) / steps[:, None, None] for batch in batches]  # d vertices / d parameter
        columns = []  # per residual: d/d(parameters, arm angle), d/d(parameters on a kink, from below), d/d(overhangs)
        for value in data:
            *gradients, d_front, d_side = torch.autograd.grad(value, (*meshes, *overhang), retain_graph=True,
                                                               materialize_grads=True)
            columns.append(torch.cat((sum(torch.tensordot(s, g, dims=2) for s, g in zip(slopes, gradients)),
                                      torch.stack((d_front, d_side)))))
        columns = torch.stack(columns)
        residual = torch.cat((data.detach(), weights.sqrt() * (x - start)))
        loss = float(residual @ residual)

        jacobian = torch.cat((columns[:, :n + 1], columns[:, -2:]), dim=1)
        # this iteration's box: the parameter's range, cut at its kink so one slope holds inside
        box_low = torch.where(x >= kinks, kinks, low).maximum(low)
        box_high = torch.where(x <= kinks, kinks, high).minimum(high)
        for extra, k in enumerate(down.tolist()):
            prior = weights[k] * (x[k] - start[k])
            up = float(jacobian[:, k] @ data.detach() + prior)
            below = float(columns[:, n + 1 + extra] @ data.detach() + prior)
            if below > 0 and below > -up:  # steepest way down is below the kink
                jacobian[:, k] = columns[:, n + 1 + extra]
                box_low[k] = low[k]
            elif up < 0:
                box_high[k] = high[k]  # above the kink; neither way: the box is the kink itself
        jacobian = torch.cat((jacobian, torch.diag(weights.sqrt())))
        gradient, gram = jacobian.T @ residual, jacobian.T @ jacobian

        gain, rejected = 0.0, 0
        while damping <= MAX_DAMPING:
            trial = (x + bounded_step(gram, gradient, damping, box_low - x, box_high - x)).clamp(low, high)
            gain = loss - total(data_residuals(posed(trial), rows, waist, tuple(trial[n + 1:])), trial)
            if gain > 0:
                x, damping = trial, max(damping / 4, 1e-4)
                break
            damping, rejected = damping * 8, rejected + 1
        # a small gain after rejected steps only means the damping is high: go on while it comes down
        if gain <= 0 or (rejected == 0 and gain <= MIN_GAIN * loss):
            if stage == 2:
                break
            low, high, stage, damping = full_low, full_high, 2, 1e-2  # phenotypes settled: release the local changes
            stage1_iterations = iterations
    stage2 = 0 if stage1_iterations is None else iterations - stage1_iterations
    return dict(zip(names, x[:n].tolist())), iterations, float(x[n]), (float(x[n + 1]), float(x[n + 2])), stage2

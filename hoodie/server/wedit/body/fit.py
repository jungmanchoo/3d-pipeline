"""Anny params fitted to height + tape values and/or silhouettes (docs/specs/body-fit.md).

CPU, float64, deterministic. Without photos: projected Adam here; with photos: fit_silhouette. Reported cm come
from wedit/measure.
"""
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import trimesh

from ..measure import body_mass_kg, landmark_levels, measure_body
from ..sizechart.items import validate_body_value, validate_weight_kg
from . import anny_adapter as adapter
from .fit_losses import mass_kg, tape_items
from .fit_silhouette import optimise_photos
from .silhouette import SilhouetteTarget

TAPE_ITEMS = ("chest_circumference", "waist_circumference", "shoulder_width", "arm_length")
LEARNING_RATE = 0.02
MAX_STEPS = 400
STOP_CM = 0.2  # every target this close ends the loop
PASS_CM = 1.0  # canonical residual above this is a failed fit (kg for weight_kg)
WAIST_EVERY = 10  # steps between canonical waist-level searches
TARGET_WEIGHT = 100.0  # height and tape, per cm^2
MASS_WEIGHT = 100.0  # body weight per kg^2 without tape (research/body-fit-bodym.md "Weight input (D-20)")
MASS_WEIGHT_WITH_TAPE = 1.0  # tape wins over weight (D-03): weight is soft and not checked then
PRIOR_WEIGHT = 0.01
FRONT_ONLY_PRIOR_WEIGHT = 30.0  # both priors without a side photo: nothing else holds the depth (live-fit/07-body.md)
SILHOUETTE_WEIGHTS = (1.0, 0.1, 0.01)  # per cm^2; the lower ones only when height or a tape value was missed (D-03)


class FitError(ValueError):
    pass


@dataclass(frozen=True)
class FitTargets:
    height_cm: float
    tape_cm: dict[str, float] = field(default_factory=dict)  # subset of TAPE_ITEMS
    front: SilhouetteTarget | None = None  # both or neither
    side: SilhouetteTarget | None = None
    gender: str | None = None  # "female" | "male" pins Anny's gender (D-16); None: fitted
    weight_kg: float | None = None  # body weight (D-20): mesh volume x density is fitted to it

    def __post_init__(self):
        if self.gender not in (None, *adapter.GENDER_VALUE):
            raise ValueError(f"gender must be one of {', '.join(adapter.GENDER_VALUE)}, got {self.gender!r}")
        unknown = set(self.tape_cm) - set(TAPE_ITEMS)
        if unknown:
            raise ValueError(f"unknown tape items {sorted(map(str, unknown))}; known: {', '.join(TAPE_ITEMS)}")
        object.__setattr__(self, "height_cm", validate_body_value("height", self.height_cm))
        tape = {key: validate_body_value(key, value) for key, value in self.tape_cm.items()}
        object.__setattr__(self, "tape_cm", tape)
        if self.weight_kg is not None:
            object.__setattr__(self, "weight_kg", validate_weight_kg(self.weight_kg))
        if (self.front is None) != (self.side is None):
            raise ValueError("give both a front and a side silhouette, or neither")
        for view, target in (("front", self.front), ("side", self.side)):
            if target is not None and target.view != view:
                raise ValueError(f"the {view} silhouette is a {target.view!r} view")


@dataclass(frozen=True)
class FitResult:
    params: dict[str, float]  # 13 keys
    measurements_cm: dict[str, float]  # measure_body on build_body(params) + "height"
    item_source: dict[str, Literal["tape", "photo", "weight", "prior"]]
    steps: int
    fit_time_s: float
    residual_cm: dict[str, float]  # measurements_cm - target, per target
    # photo fits: stage-2 (local changes) iterations of the last attempt; 0 = stage 1 used the whole budget
    stage2_steps: int = 0


def _goal_weights(goal: dict[str, float]) -> dict[str, float]:
    """Per goal key, the weight of its squared residual (per cm^2; per kg^2 for weight_kg)."""
    mass = MASS_WEIGHT_WITH_TAPE if set(goal) & set(TAPE_ITEMS) else MASS_WEIGHT
    return {key: mass if key == "weight_kg" else TARGET_WEIGHT for key in goal}


def _optimise_tape(goal: dict[str, float], gender: str | None) -> tuple[dict[str, float], int]:
    names, start, low, high = adapter.parameter_space(gender)
    x = start.clone().requires_grad_()
    optimiser = torch.optim.Adam([x], lr=LEARNING_RATE)
    faces = adapter.faces()

    def waist_level(verts):
        return landmark_levels(trimesh.Trimesh(verts.detach().numpy(), faces, process=False))["waist"]

    def residuals(verts, level):
        model = {"height": verts[:, 1].max(), **tape_items(verts, faces, level)}
        if "weight_kg" in goal:
            model["weight_kg"] = mass_kg(verts, faces)
        return torch.stack([model[key] - value for key, value in goal.items()])

    weights = torch.tensor(list(_goal_weights(goal).values()), dtype=start.dtype)

    steps, level = 0, 0.0
    while steps < MAX_STEPS:
        verts = adapter.body_tensors(dict(zip(names, x)))
        if steps % WAIST_EVERY == 0:
            level = waist_level(verts)
        residual = residuals(verts, level)
        if residual.abs().max() < STOP_CM:
            level = waist_level(verts)  # the held level may be stale: confirm before stopping
            residual = residuals(verts, level)
            if residual.abs().max() < STOP_CM:
                break
        loss = (weights * residual.square()).sum() + PRIOR_WEIGHT * (x - start).square().sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            x.copy_(x.clamp(low, high))
        steps += 1

    return dict(zip(names, x.detach().tolist())), steps


def fit_body(targets: FitTargets) -> FitResult:
    """Raises FitError when Anny cannot reach height and every tape value within PASS_CM."""
    started = time.perf_counter()
    stage2 = 0
    goal = {"height": targets.height_cm, **targets.tape_cm}
    if targets.weight_kg is not None:
        goal["weight_kg"] = targets.weight_kg
    checked = [key for key in goal if key != "weight_kg" or not targets.tape_cm]
    photos = targets.front is not None
    # (phenotype prior, gender[, local change prior])
    priors = (PRIOR_WEIGHT, targets.gender)
    if photos and np.isnan(targets.side.profile_cm).all():
        priors = (FRONT_ONLY_PRIOR_WEIGHT, targets.gender, FRONT_ONLY_PRIOR_WEIGHT)
    total = 0
    for weight in SILHOUETTE_WEIGHTS if photos else SILHOUETTE_WEIGHTS[:1]:
        if photos:
            params, steps, *_, stage2 = optimise_photos(targets.front, targets.side, goal, _goal_weights(goal), weight,
                                                        *priors)
        else:
            params, steps = _optimise_tape(goal, targets.gender)
        total += steps
        mesh = adapter.build_body(params)
        measured = {**measure_body(mesh), "height": float(mesh.bounds[1][1])}
        if "weight_kg" in goal:
            measured["weight_kg"] = body_mass_kg(mesh)
        residual_cm = {key: measured[key] - value for key, value in goal.items()}
        misses = [f"{k}: fitted {measured[k]:.1f}, target {goal[k]:.1f} {'kg' if k == 'weight_kg' else 'cm'}"
                  for k, r in residual_cm.items() if k in checked and not abs(r) <= PASS_CM]
        if not misses:
            break
    else:
        raise FitError("no Anny body reaches the targets; " + "; ".join(misses))
    other = "photo" if photos else "weight" if targets.weight_kg is not None else "prior"
    source = {key: "tape" if key in targets.tape_cm else other for key in TAPE_ITEMS}
    return FitResult(params, measured, source, total, time.perf_counter() - started, residual_cm, stage2)

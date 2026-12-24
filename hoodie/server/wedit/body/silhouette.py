"""Target side of the silhouette fit: one view's mask -> widths in cm, all computed by wedit/measure."""
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from wedit.body.raster import Camera
from wedit.measure.photo2d import arm_merged, arm_tip_cm, row_extent_cm, span_cm, torso_profile_cm

FRACTIONS = np.linspace(0, 1, 201)  # stature fractions of profile_cm, floor = 0


@dataclass(frozen=True)
class SilhouetteTarget:
    view: Literal["front", "side"]  # front = A45, side = arms down
    camera: Camera | None  # None = unknown camera (BodyM): scale from height
    profile_cm: np.ndarray  # torso width (side: depth) at FRACTIONS; NaN where there is no torso or an arm touches it
    span_cm: float  # front only: full horizontal extent (arm-length cue); side: NaN
    tip_cm: float  # front only: hand-tip height above the floor (splits shoulder width from arm length); side: NaN
    extent_cm: np.ndarray  # front only: leftmost to rightmost pixel at FRACTIONS (the arm line); side: all NaN


# D-20 clothing/pose check: the BodyM rows 0-59 maxima, rounded up (body-fit.md "Weight input, clothing check ...")
LOW = (0.48, 0.64)  # stature fractions: hips to lower chest
CHEST = (0.66, 0.74)
WARN_LIMITS = {"side_depth_ratio": 1.28, "front_width_pct": 26.3, "side_depth_pct": 21.1}


def _band(profile: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    values = profile[(FRACTIONS >= band[0]) & (FRACTIONS <= band[1])]
    return values[~np.isnan(values)]


def clothing_features(front: SilhouetteTarget, side: SilhouetteTarget, height_cm: float) -> dict[str, float]:
    """WARN_LIMITS' features; NaN where the band has no torso. Side ratio: max low depth / median chest depth."""
    side_low, side_chest, front_low = _band(side.profile_cm, LOW), _band(side.profile_cm, CHEST), _band(front.profile_cm, LOW)
    return {
        "side_depth_ratio": side_low.max() / np.median(side_chest) if len(side_low) and len(side_chest) else math.nan,
        "front_width_pct": 100 * front_low.max() / height_cm if len(front_low) else math.nan,
        "side_depth_pct": 100 * side_low.max() / height_cm if len(side_low) else math.nan,
    }


def clothing_warnings(front: SilhouetteTarget, side: SilhouetteTarget, height_cm: float) -> list[str]:
    """Features above WARN_LIMITS (loose clothes or arms away from the body); the fit itself does not change."""
    features = clothing_features(front, side, height_cm)
    return [key for key, limit in WARN_LIMITS.items() if features[key] > limit]


def no_side() -> SilhouetteTarget:
    """A side view that says nothing, for a fit from the front photo alone (the depth then comes from the prior)."""
    return SilhouetteTarget("side", None, np.full(len(FRACTIONS), math.nan), math.nan, math.nan,
                            np.full(len(FRACTIONS), math.nan))


def silhouette_target(mask: np.ndarray, view: str, height_cm: float, camera: Camera | None) -> SilhouetteTarget:
    if view not in ("front", "side"):
        raise ValueError(f"view must be 'front' or 'side', got {view!r}")
    if camera is not None and camera.view != view:
        raise ValueError(f"a {view} mask needs a {view} camera, got {camera.view!r}")
    profile = torso_profile_cm(mask, FRACTIONS, height_cm, camera)
    if view == "side":
        return SilhouetteTarget(view, camera, profile, math.nan, math.nan, np.full(len(FRACTIONS), math.nan))
    profile[arm_merged(mask, FRACTIONS, height_cm, camera)] = math.nan  # the torso run would hold an arm
    return SilhouetteTarget(view, camera, profile, span_cm(mask, height_cm, camera), arm_tip_cm(mask, height_cm, camera),
                            row_extent_cm(mask, FRACTIONS, height_cm, camera))

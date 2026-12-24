"""Standard garment items, shop-label conversion rules and value checks (plan v3 step 1c, AC-1/2/4)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum


class SizeChartError(ValueError):
    """Raised for a size-chart or body value the pipeline cannot use."""


class LengthReference(str, Enum):
    HPS = "hps"  # high point shoulder (옆목점)
    BACK_NECK = "back_neck"  # back neck point (뒷목점)


@dataclass(frozen=True)
class Item:
    key: str
    ks_term: str  # KS K 0050 term
    definition: str
    min_cm: float
    max_cm: float


STANDARD_ITEMS: dict[str, Item] = {
    i.key: i
    for i in (
        Item("shoulder_width", "어깨너비", "straight line between the two shoulder points (어깨끝점) of the garment", 30, 65),
        Item("chest_circumference", "가슴둘레", "full circumference of the garment at the armpit line", 60, 180),
        Item("waist_circumference", "허리둘레", "full circumference of the garment at the waist line", 60, 180),
        Item("total_length", "총장", "vertical length from the length reference point to the hem", 50, 100),
        Item("sleeve_length", "소매길이", "from the shoulder point along the sleeve to the cuff", 10, 90),
    )
}

# Items only pants have (docs/specs/pants.md); waist and total length are shared with the tops above.
PANTS_ONLY_ITEMS: dict[str, Item] = {
    i.key: i
    for i in (
        Item("hip_circumference", "엉덩이둘레", "full circumference of the garment 5 cm above the crotch", 70, 180),
        Item("front_rise", "앞밑위", "centre front seam from the waistband top to the crotch point", 20, 50),
        Item("back_rise", "뒷밑위", "centre back seam from the waistband top to the crotch point", 25, 65),
        Item("thigh_circumference", "허벅지둘레", "full circumference of one leg at the crotch", 40, 110),
        Item("hem_circumference", "밑단둘레", "full circumference of one leg opening", 25, 90),
    )
}

# Per-garment upper bounds that replace STANDARD_ITEMS' max_cm: drop-shoulder hoodies put the
# shoulder point at the side seam, so B equals the chest half width (user chart: 66-70 cm, D-22).
GARMENT_MAX_CM: dict[str, dict[str, float]] = {
    "tshirt": {},
    "hoodie": {"shoulder_width": 90},
    **{top: {"shoulder_width": 90} for top in ("sweatshirt", "zipup", "shirt", "jacket")},  # drop shoulders too
    "pants": {"waist_circumference": 130, "total_length": 130},
}

# Shorts have the pants' items with a shorter leg; a skirt's hem goes all the way round (more-garments.md "Bottoms").
GARMENT_MAX_CM["shorts"] = {"waist_circumference": 130, "total_length": 75}
GARMENT_MAX_CM["dress"] = {"shoulder_width": 90, "total_length": 150, "hem_circumference": 300}
GARMENT_MAX_CM["skirt"] = {"waist_circumference": 130, "total_length": 120, "hem_circumference": 300}
# Per-garment lower bounds that replace the items' min_cm
GARMENT_MIN_CM: dict[str, dict[str, float]] = {
    "shorts": {"total_length": 30},
    "dress": {"total_length": 75, "hem_circumference": 80},
    "skirt": {"total_length": 30, "hem_circumference": 60},
}

# Body values the user enters (AC-4). Circumferences reuse the garment ranges.
BODY_RANGES_CM: dict[str, tuple[float, float]] = {
    "height": (120, 220),
    "shoulder_width": (30, 65),
    "chest_circumference": (60, 180),
    "waist_circumference": (60, 180),
    "arm_length": (40, 90),
    "hps_to_hip": (20, 90),
}

# shop label (spaces removed) -> (standard key, factor). Half widths ("단면") double to circumferences.
_LABELS: dict[str, tuple[str, float]] = {
    "어깨너비": ("shoulder_width", 1.0),
    "어깨": ("shoulder_width", 1.0),
    "가슴단면": ("chest_circumference", 2.0),
    "가슴너비": ("chest_circumference", 2.0),
    "가슴둘레": ("chest_circumference", 1.0),
    "허리단면": ("waist_circumference", 2.0),
    "허리둘레": ("waist_circumference", 1.0),
    "총장": ("total_length", 1.0),
    "총기장": ("total_length", 1.0),
    "기장": ("total_length", 1.0),
    "소매길이": ("sleeve_length", 1.0),
    "소매기장": ("sleeve_length", 1.0),
    "팔길이": ("sleeve_length", 1.0),
}

# Garments with their own labels. Pants shops print half widths under the bare word (docs/specs/pants.md).
_GARMENT_LABELS: dict[str, dict[str, tuple[str, float]]] = {
    "pants": {
        **{label + suffix: (key, factor)
           for label, key in (("허리", "waist_circumference"), ("엉덩이", "hip_circumference"),
                              ("힙", "hip_circumference"), ("허벅지", "thigh_circumference"),
                              ("밑단", "hem_circumference"))
           for suffix, factor in (("", 2.0), ("단면", 2.0), ("둘레", 1.0))},
        "앞밑위": ("front_rise", 1.0),
        "뒷밑위": ("back_rise", 1.0),
        "총장": ("total_length", 1.0),
        "총기장": ("total_length", 1.0),
        "기장": ("total_length", 1.0),
    },
}

_GARMENT_LABELS["shorts"] = _GARMENT_LABELS["pants"]
_GARMENT_LABELS["skirt"] = {label: rule for label, rule in _GARMENT_LABELS["pants"].items()
                            if rule[0] in ("waist_circumference", "hip_circumference", "hem_circumference", "total_length")}

_GARMENT_LABELS["dress"] = _LABELS | {"밑단": ("hem_circumference", 2.0), "밑단단면": ("hem_circumference", 2.0),
                                       "밑단둘레": ("hem_circumference", 1.0)}

_NUMBER = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:cm)?\s*$", re.IGNORECASE)


def parse_cm(value: object, what: str) -> float:
    """Accept a number or a numeric string like '55', '55.5', '55cm'; reject everything else."""
    if value is None or (isinstance(value, str) and not value.strip()):
        raise SizeChartError(f"{what}: missing value")
    if isinstance(value, bool):
        raise SizeChartError(f"{what}: not a number: {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        match = _NUMBER.match(value)
        if not match:
            raise SizeChartError(f"{what}: not a number: {value!r}")
        number = float(match.group(1))
    else:
        raise SizeChartError(f"{what}: not a number: {value!r}")
    if not math.isfinite(number):
        raise SizeChartError(f"{what}: not finite: {value!r}")
    if number <= 0:
        raise SizeChartError(f"{what}: must be positive, got {number}")
    return number


def check_range(number: float, low: float, high: float, what: str) -> float:
    if not low <= number <= high:
        raise SizeChartError(f"{what}: {number} cm outside accepted range {low}-{high} cm")
    return number


def validate_body_value(key: str, value: object) -> float:
    if key not in BODY_RANGES_CM:
        raise SizeChartError(f"unknown body measurement: {key!r}")
    low, high = BODY_RANGES_CM[key]
    return check_range(parse_cm(value, key), low, high, key)


WEIGHT_RANGE_KG = (30.0, 250.0)


def validate_weight_kg(value: object) -> float:
    """Body weight in kg (D-20): a number or numeric string; NaN/inf, <= 0 and outside WEIGHT_RANGE_KG are refused."""
    if isinstance(value, str) and value.strip().lower().endswith("cm"):
        raise SizeChartError(f"weight_kg: not a weight in kg: {value!r}")
    number = parse_cm(value, "weight_kg")
    low, high = WEIGHT_RANGE_KG
    if not low <= number <= high:
        raise SizeChartError(f"weight_kg: {number} kg outside accepted range {low:g}-{high:g} kg")
    return number


def parse_length_reference(value: object) -> LengthReference:
    try:
        return LengthReference(value.lower() if isinstance(value, str) else value)
    except ValueError:
        raise SizeChartError(f"unknown length reference: {value!r} (expected 'hps' or 'back_neck')") from None


@dataclass
class NormalizedChart:
    length_reference: LengthReference
    sizes: dict[str, dict[str, float]] = field(default_factory=dict)  # size -> standard key -> cm
    unmapped_labels: list[str] = field(default_factory=list)  # shop labels with no rule; user must confirm


def normalize_chart(
    raw: dict[str, dict[str, object]],
    length_reference: LengthReference | str = LengthReference.HPS,
    garment: str = "tshirt",
) -> NormalizedChart:
    """raw: size label -> shop label -> value. Returns standard items in cm per size."""
    if garment not in GARMENT_MAX_CM:
        raise SizeChartError(f"unknown garment {garment!r}; expected one of {sorted(GARMENT_MAX_CM)}")
    max_cm = GARMENT_MAX_CM[garment]
    if not raw:
        raise SizeChartError("size chart has no sizes")
    chart = NormalizedChart(parse_length_reference(length_reference))
    for size, row in raw.items():
        if not str(size).strip():
            raise SizeChartError("size label is empty")
        if not row:
            raise SizeChartError(f"size {size}: no measurements")
        out: dict[str, float] = {}
        for label, value in row.items():
            rule = _GARMENT_LABELS.get(garment, _LABELS).get(re.sub(r"\s+", "", str(label)))
            if rule is None:
                if label not in chart.unmapped_labels:
                    chart.unmapped_labels.append(label)
                continue
            key, factor = rule
            if key in out:
                raise SizeChartError(f"size {size}: two labels map to {key}")
            item = (STANDARD_ITEMS | PANTS_ONLY_ITEMS)[key]
            what = f"size {size} {label}"
            low, high = GARMENT_MIN_CM.get(garment, {}).get(key, item.min_cm), max_cm.get(key, item.max_cm)
            out[key] = check_range(round(parse_cm(value, what) * factor, 2), low, high, what)
        if not out:
            raise SizeChartError(f"size {size}: no recognised measurements (labels: {list(row)})")
        chart.sizes[str(size)] = out
    return chart

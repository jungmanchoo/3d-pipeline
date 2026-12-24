"""Per-part ease = garment − body, signed and labelled (plan v3 step 1e, AC-3)."""
from __future__ import annotations

from dataclasses import dataclass

from .items import LengthReference, SizeChartError, parse_length_reference, validate_body_value

# (garment key, body key, fit band in cm): within [0, band] is "fit", below 0 "tight", above "loose".
_PAIRS = (
    ("shoulder_width", "shoulder_width", 1.5),
    ("chest_circumference", "chest_circumference", 6.0),
    ("waist_circumference", "waist_circumference", 6.0),
)


@dataclass(frozen=True)
class Ease:
    item: str
    garment_cm: float
    body_cm: float
    ease_cm: float  # garment − body; negative = garment smaller than body
    label: str  # "tight" | "fit" | "loose"


def _label(ease: float, band: float) -> str:
    if ease < 0:
        return "tight"
    return "fit" if ease <= band else "loose"


def ease_for_size(
    garment: dict[str, float], body: dict[str, object], length_reference: LengthReference | str = LengthReference.HPS
) -> list[Ease]:
    """garment: one size of a NormalizedChart; body: user body values in cm (validated here).

    A back_neck total_length is not comparable with hps_to_hip, so that row is left out.
    """
    back_neck = parse_length_reference(length_reference) is LengthReference.BACK_NECK
    out = []
    for g_key, b_key, band in _PAIRS:
        if g_key not in garment or b_key not in body:
            continue
        g = garment[g_key]
        b = validate_body_value(b_key, body[b_key])
        e = round(g - b, 1)
        out.append(Ease(g_key, g, b, e, _label(e, band)))
    length = "total_length" in garment and "hps_to_hip" in body
    if length and not back_neck:
        # length relative to the hip line: positive = hem below the hip by that many cm
        h = validate_body_value("hps_to_hip", body["hps_to_hip"])
        e = round(garment["total_length"] - h, 1)
        out.append(Ease("total_length", garment["total_length"], h, e, "below_hip" if e >= 0 else "above_hip"))
    if not out and not (length and back_neck):
        raise SizeChartError("no garment item has a matching body measurement")
    return out

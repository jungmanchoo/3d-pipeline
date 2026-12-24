"""Product photos -> GarmentDesign, info page -> Fabric (docs/specs/product-reader.md). Never sets a cm.

The model says what the garment is and where its prints are; the colour is measured here. Photos are a garment
on a white background, one image per view; `bbox_px` refers to the pixels of the view named by `photo`.
"""
from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from ..schema import Fabric, GarmentDesign, GarmentFeatures
from .reader import ClaudeChartModel

WHITE = 250  # background: every channel at least this

PROMPT = (
    "Two product photos of one garment on a white background: image 1 is the front view ({front} px), image 2 is "
    "the back view ({back} px). Return JSON with its category, its features (drop_shoulder, hood, kangaroo or "
    "patch pocket, rib_cuff, rib_hem) and `prints`: each printed or embroidered text or graphic block on the "
    "garment (not neck labels or hang tags). For each print give `panel` (the side of the garment it is on), "
    "`photo` (the image it is in) and `bbox_px` [x0, y0, x1, y1], tight around it, in pixels of that image "
    "from its top left corner."
)

_SIDE = {"type": "string", "enum": ["front", "back"]}
_FLAGS = [name for name, field in GarmentFeatures.model_fields.items() if field.is_required()]  # the top features
PRODUCT_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["tshirt", "hoodie"]},
        "features": {"type": "object", "properties": {k: {"type": "boolean"} for k in _FLAGS},
                     "required": _FLAGS, "additionalProperties": False},
        "prints": {"type": "array", "items": {
            "type": "object",
            "properties": {"panel": _SIDE, "photo": _SIDE, "bbox_px": {"type": "array", "items": {"type": "integer"}}},
            "required": ["panel", "photo", "bbox_px"], "additionalProperties": False}},
    },
    "required": ["category", "features", "prints"],
    "additionalProperties": False,
}


INFO_PROMPT = (
    "This is a shop's product information page (it may also hold a size chart; ignore the cm table). Return from "
    "its text only: thickness (두께) and stretch (신축성) as the enum value, null when the page does not "
    "say; composition with lower-case English fibre names; colours as printed; size_by_height (height -> recommended "
    "size) with max_cm null for an open upper end, empty when there is none."
)
PANTS_PROMPT = (
    "{count} product photo(s) of one pair of pants worn by a model, one per colour: image 1 is {size} px. Judge only "
    "the pants, not the top or shoes. Return category `pants`, features (elastic_waist; pleats_per_side: front pleats "
    "on each side of the centre; leg: wide or straight) and `swatch_px` [x0, y0, x1, y1]: a box lying wholly inside "
    "the pants fabric of image 1, evenly lit, in pixels of that image from its top left corner."
)
PANTS_EDGE_PX = 1092  # long edge sent to the model: the API does not shrink it again, so its pixels are ours


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def _list(items: dict) -> dict:
    return {"type": "array", "items": items}


_TEXT, _NUMBER = {"type": "string"}, {"type": "number"}
FABRIC_SCHEMA = _object({
    "thickness": _nullable({"type": "string", "enum": ["thin", "medium", "thick"]}),
    "stretch": _nullable({"type": "string", "enum": ["none", "slight", "medium", "high"]}),
    "composition": _list(_object({"fibre": _TEXT, "percent": _NUMBER})),
    "colours": _list(_TEXT),
    "size_by_height": _list(_object({"size": _TEXT, "min_cm": _NUMBER, "max_cm": _nullable(_NUMBER)})),
})
PANTS_SCHEMA = _object({
    "category": {"type": "string", "enum": ["pants"]},
    "features": _object({"elastic_waist": {"type": "boolean"}, "pleats_per_side": {"type": "integer"},
                         "leg": {"type": "string", "enum": ["wide", "straight"]}}),
    "swatch_px": _list({"type": "integer"}),
})


class ProductError(ValueError):
    pass


def load_rgb(photo: bytes) -> np.ndarray:
    """(H, W, 3) uint8; transparency becomes the white background."""
    try:
        image = Image.open(io.BytesIO(photo)).convert("RGBA")
    except (UnidentifiedImageError, OSError) as exc:
        raise ProductError(f"cannot read the product photo: {exc}") from None
    return np.asarray(Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB"))


def foreground(rgb: np.ndarray) -> np.ndarray:
    mask = rgb.min(axis=2) < WHITE
    if not 0.02 < mask.mean() < 0.98:
        raise ProductError(f"photo must show a garment on a white background ({mask.mean():.0%} is not white)")
    return mask


def garment_colour(rgb: np.ndarray) -> list[int]:
    return [int(round(float(x))) for x in np.median(rgb[foreground(rgb)], axis=0)]


def split_front_back(photo: bytes) -> tuple[bytes, bytes]:
    """One image with the front view above the back view -> two PNGs, cut in the widest blank band of its middle third."""
    rgb = load_rgb(photo)
    used = np.flatnonzero((rgb.min(axis=2) < WHITE).any(axis=1))
    gaps = np.flatnonzero(np.diff(used) > 1)
    if not len(gaps):
        raise ProductError("no blank band between a front and a back view")
    middles = (used[gaps] + used[gaps + 1]) // 2
    central = np.abs(middles - len(rgb) / 2) < len(rgb) / 6
    if not central.any():
        raise ProductError("no blank band between a front and a back view")
    cut = int(middles[central][np.argmax((used[gaps + 1] - used[gaps])[central])])
    halves = []
    for half in (rgb[:cut], rgb[cut:]):
        out = io.BytesIO()
        Image.fromarray(half).save(out, "PNG")
        halves.append(out.getvalue())
    return halves[0], halves[1]


def read_product(front: bytes, back: bytes, model=None) -> GarmentDesign:
    """`model`: anything with `ask(images, prompt, schema) -> str` (default: a live, billed Claude call)."""
    photos = {"front": load_rgb(front), "back": load_rgb(back)}
    colour = garment_colour(photos["front"])
    sizes = {k: f"{v.shape[1]}x{v.shape[0]}" for k, v in photos.items()}
    text = (model or ClaudeChartModel()).ask([front, back], PROMPT.format(**sizes), PRODUCT_SCHEMA)
    try:
        design = GarmentDesign.model_validate({**json.loads(text), "colour_rgb": colour})
    except (json.JSONDecodeError, TypeError, ValidationError) as exc:
        raise ProductError(f"model response is not a garment design: {exc}") from None
    for region in design.prints:
        height, width = photos[region.photo].shape[:2]
        if region.bbox_px[2] > width or region.bbox_px[3] > height:
            raise ProductError(f"print box {region.bbox_px} is outside the {width}x{height} {region.photo} photo")
    return design


def read_fabric(info: bytes, model=None) -> Fabric:
    """The product information page in its own call (with the photos in the same call it moved a print box)."""
    load_rgb(info)  # an unreadable page must not cost a call
    text = (model or ClaudeChartModel()).ask([info], INFO_PROMPT, FABRIC_SCHEMA)
    try:
        return Fabric.model_validate_json(text)
    except ValidationError as exc:
        raise ProductError(f"model response is not a fabric description: {exc}") from None


def shrink(photo: bytes) -> tuple[bytes, np.ndarray]:
    """The photo as a PNG with a long edge of at most PANTS_EDGE_PX, and its pixels."""
    image = Image.fromarray(load_rgb(photo))
    image.thumbnail((PANTS_EDGE_PX, PANTS_EDGE_PX))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue(), np.asarray(image)


def read_pants(photos: list[bytes], model=None) -> GarmentDesign:
    """Product shots of pants worn by a model (not on white), one per colourway; the colour is photo 1's."""
    if not photos:
        raise ProductError("no pants photo")
    shrunk = [shrink(photo) for photo in photos]
    rgb = shrunk[0][1]
    height, width = rgb.shape[:2]
    images = [png for png, _ in shrunk]
    prompt, schema = PANTS_PROMPT.format(count=len(images), size=f"{width}x{height}"), PANTS_SCHEMA
    text = (model or ClaudeChartModel()).ask(images, prompt, schema)
    try:
        data = json.loads(text)
        x0, y0, x1, y1 = box = data.pop("swatch_px")
        if not all(type(v) is int for v in box):
            raise ValueError(f"swatch_px must be integers, got {box}")
        if not (0 <= x0 <= x1 - 8 and x1 <= width and 0 <= y0 <= y1 - 8 and y1 <= height):
            raise ValueError(f"swatch_px {box} is not a box of 8 px or more inside the {width}x{height} photo")
        colour = [int(round(float(c))) for c in np.median(rgb[y0:y1, x0:x1].reshape(-1, 3), axis=0)]
        # the top features do not apply to pants
        features = {**dict.fromkeys(_FLAGS, False), **data["features"]}
        design = GarmentDesign.model_validate({**data, "features": features, "colour_rgb": colour})
        if design.category != "pants":
            raise ValueError(f"category {design.category!r} is not pants")
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError, ValueError) as exc:  # ValidationError included
        raise ProductError(f"model response is not a pants design: {exc}") from None
    return design

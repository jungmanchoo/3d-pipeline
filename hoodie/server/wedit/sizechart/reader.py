"""Read a size-chart image into raw cells with confidence (plan v3 step 1d, AC-3).

The model call is behind `ChartModel`: `ClaudeChartModel` is the live client, `ReplayModel` replays a
stored response (docs/specs/sizechart-reader.md).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .items import LengthReference, NormalizedChart, SizeChartError, normalize_chart, parse_length_reference

CONFIDENCE_THRESHOLD = 0.8

PROMPT = (
    "Read this clothing size chart. Return JSON: {\"length_reference\": \"hps\"|\"back_neck\"|null, "
    "\"cells\": [{\"size\": str, \"label\": str, \"value\": number, \"confidence\": 0..1}]}. "
    "Copy labels exactly as printed; values in cm; one cell per size and label."
)


class ChartModel(Protocol):
    def read(self, image: bytes, prompt: str) -> str: ...


@dataclass(frozen=True)
class Cell:
    size: str
    label: str
    value: float
    confidence: float


@dataclass
class ReadResult:
    chart: NormalizedChart
    flagged: list[Cell]  # confidence below threshold: the user confirms these
    length_reference_known: bool


class ReplayModel:
    """Returns a recorded model response (tests, and demos without a key)."""

    def __init__(self, path: Path):
        self.text = Path(path).read_text(encoding="utf-8")

    def read(self, image: bytes, prompt: str) -> str:
        return self.text

    def ask(self, images: list[bytes], prompt: str, schema: dict) -> str:
        return self.text


CLAUDE_MODEL = "claude-opus-5-5"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        # The API rejects a null inside a string enum; anyOf is the accepted nullable-enum form.
        "length_reference": {"anyOf": [{"type": "string", "enum": ["hps", "back_neck"]}, {"type": "null"}]},
        "cells": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "size": {"type": "string"},
                    "label": {"type": "string"},
                    "value": {"type": "number"},
                    "confidence": {"type": "number"},
                },
                "required": ["size", "label", "value", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["length_reference", "cells"],
    "additionalProperties": False,
}


def image_media_type(image: bytes) -> str:
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    raise SizeChartError("image must be PNG, JPEG or WebP")


class ClaudeChartModel:
    """Reads the chart with Claude. Credentials come from the SDK's default chain
    (ANTHROPIC_API_KEY, or an `ant auth login` profile under ~/.config/anthropic)."""

    def __init__(self, client=None, model: str = CLAUDE_MODEL):
        import anthropic  # imported here so tests and replay demos need no SDK credentials

        self.client = client or anthropic.Anthropic()
        self.model = model

    def read(self, image: bytes, prompt: str) -> str:
        return self.ask([image], prompt, RESPONSE_SCHEMA)

    def ask(self, images: list[bytes], prompt: str, schema: dict) -> str:
        """One message with the images in order, answered as JSON held to `schema`."""
        import base64

        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # on a safety decline the API re-runs on a fallback model
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            messages=[{
                "role": "user",
                "content": [
                    *({"type": "image", "source": {
                        "type": "base64",
                        "media_type": image_media_type(image),
                        "data": base64.standard_b64encode(image).decode("ascii"),
                    }} for image in images),
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        self.last_response = response  # usage and serving model, for the recording script
        if response.stop_reason == "refusal":
            raise SizeChartError("the model declined to read this image (refusal); type the values in instead")
        if response.stop_reason != "end_turn":
            raise SizeChartError(f"model stopped with {response.stop_reason}")
        return next(b.text for b in response.content if b.type == "text")


def parse_response(text: str) -> tuple[list[Cell], LengthReference | None]:
    try:
        data = json.loads(text)
        raw_cells = data["cells"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SizeChartError(f"model response is not the expected JSON: {exc}") from exc
    if not isinstance(raw_cells, list) or not raw_cells:
        raise SizeChartError("model response has no cells")
    cells = []
    for c in raw_cells:
        try:
            # sizes may be numbers ("95"); null, bool and empty are not names
            size, label = c["size"], c["label"]
            for name in (size, label):
                if isinstance(name, bool) or not isinstance(name, (str, int)) or not str(name).strip():
                    raise ValueError("size and label must be non-empty")
            if isinstance(c["confidence"], bool):
                raise ValueError("confidence must be a number")
            conf = float(c["confidence"])
            cell = Cell(str(size), str(label), c["value"], conf)
        except (KeyError, TypeError, ValueError) as exc:
            raise SizeChartError(f"bad cell {c!r}: {exc}") from exc
        if not 0.0 <= conf <= 1.0:
            raise SizeChartError(f"confidence out of 0..1: {c!r}")
        cells.append(cell)
    ref = data.get("length_reference")
    return cells, (None if ref is None else parse_length_reference(ref))


def read_chart_image(image: bytes, model: ChartModel) -> ReadResult:
    if not image:
        raise SizeChartError("empty image")
    cells, ref = parse_response(model.read(image, PROMPT))
    raw: dict[str, dict[str, object]] = {}
    for c in cells:
        row = raw.setdefault(c.size, {})
        if c.label in row:
            raise SizeChartError(f"duplicate cell: size {c.size} label {c.label}")
        row[c.label] = c.value
    chart = normalize_chart(raw, ref or LengthReference.HPS)
    flagged = [c for c in cells if c.confidence < CONFIDENCE_THRESHOLD]
    return ReadResult(chart, flagged, ref is not None)

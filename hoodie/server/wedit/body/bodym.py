"""BodyM (Amazon, CC BY-NC 4.0) loader: validated subjects with front/side silhouette mask paths.

Layout, units and definitions: docs/research/bodym-data.md. Download: scripts/fetch_bodym.py.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from wedit.sizechart.items import BODY_RANGES_CM, SizeChartError, check_range, parse_cm

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "local" / "bodym" / "testA"
DEFAULT_SUBJECTS = 60
MASK_DIRS = ("mask", "mask_left")  # front, side
WEIGHT_KG = (30.0, 250.0)

# BodyM column -> our body key (wedit.sizechart.items.BODY_RANGES_CM)
COLUMNS = {
    "chest": "chest_circumference",
    "waist": "waist_circumference",
    "shoulder-breadth": "shoulder_width",
    "arm-length": "arm_length",
    "height": "height",
}

_PHOTO_ID = re.compile(r"[0-9a-f]{32}")  # also keeps CSV text from escaping the data folder


class BodymError(ValueError):
    """A BodyM file is missing or holds a value we cannot use."""


@dataclass(frozen=True)
class Subject:
    id: str
    gender: str
    height_cm: float  # hwg_metadata.csv (the pipeline's height input)
    weight_kg: float
    measurements_cm: dict[str, float]  # our body key -> cm, scan-derived (measurements.csv)
    photos: tuple[tuple[Path, Path], ...]  # (front mask, side mask) per photo_id


def _read_csv(path: Path, columns: tuple[str, ...]) -> list[tuple[str, dict[str, str]]]:
    """Rows as (location for error messages, values)."""
    if not path.is_file():
        raise BodymError(f"{path}: missing (run scripts/fetch_bodym.py)")
    try:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            absent = [c for c in columns if c not in (reader.fieldnames or [])]
            if absent:
                raise BodymError(f"{path}: missing column(s) {', '.join(absent)}")
            rows = [(f"{path} row {reader.line_num}", row) for row in reader]
    except (UnicodeDecodeError, csv.Error) as e:
        raise BodymError(f"{path}: not a UTF-8 CSV file: {e}") from None
    if not rows:
        raise BodymError(f"{path}: no rows")
    return rows


def _by_subject(path: Path, columns: tuple[str, ...]) -> dict[str, tuple[str, dict[str, str]]]:
    out: dict[str, tuple[str, dict[str, str]]] = {}
    for where, row in _read_csv(path, ("subject_id", *columns)):
        subject = row["subject_id"]
        if not subject:
            raise BodymError(f"{where} subject_id: missing value")
        if subject in out:
            raise BodymError(f"{where} subject_id: duplicate {subject!r}")
        out[subject] = (where, row)
    return out


def photo_ids(root: Path, limit: int) -> dict[str, list[str]]:
    """The first `limit` subjects of hwg_metadata.csv -> their photo ids (also the download list)."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise BodymError(f"subject limit must be positive (a positive integer), got {limit!r}")
    subjects = list(_by_subject(root / "hwg_metadata.csv", ()))[:limit]
    out: dict[str, list[str]] = {s: [] for s in subjects}
    for where, row in _read_csv(root / "subject_to_photo_map.csv", ("subject_id", "photo_id")):
        photo = row["photo_id"] or ""
        if not _PHOTO_ID.fullmatch(photo):
            raise BodymError(f"{where} photo_id: not a 32-digit hex id: {photo!r}")
        if row["subject_id"] in out:
            out[row["subject_id"]].append(photo)
    for subject, photos in out.items():
        if not photos:
            raise BodymError(f"{root / 'subject_to_photo_map.csv'} subject_id {subject!r}: no photos")
    return out


def _number(where: str, row: dict[str, str], field: str, low: float, high: float) -> float:
    what = f"{where} {field}"
    try:
        return check_range(parse_cm(row[field], what), low, high, what)
    except SizeChartError as e:
        raise BodymError(str(e).replace(" cm", " kg") if field == "weight_kg" else str(e)) from None


def _check_mask(path: Path) -> Path:
    if not path.is_file():
        raise BodymError(f"{path}: mask missing (run scripts/fetch_bodym.py)")
    try:
        with Image.open(path) as image:
            colors = image.convert("L").getcolors(2)  # None when there are more than 2 grey levels
    except OSError as e:
        raise BodymError(f"{path}: not a readable image: {e}") from None
    if colors is None or len(colors) != 2 or min(level for _, level in colors) != 0:
        raise BodymError(f"{path}: not a binary mask (black background and one foreground level)")
    return path


def first_uncut_pair(subject: Subject) -> tuple[np.ndarray, np.ndarray]:
    """(front, side) bool masks of the subject's first photo id whose two masks touch no image edge."""
    for pair in subject.photos:
        masks = [np.asarray(Image.open(path).convert("L")) > 0 for path in pair]
        if not any(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() for m in masks):
            return masks[0], masks[1]
    raise BodymError(f"subject {subject.id}: every mask pair touches the image edge")


def load_bodym(root: Path = DATA_DIR, limit: int = DEFAULT_SUBJECTS) -> list[Subject]:
    photos = photo_ids(root, limit)
    hwg = _by_subject(root / "hwg_metadata.csv", ("gender", "height_cm", "weight_kg"))
    measured = _by_subject(root / "measurements.csv", tuple(COLUMNS))
    out = []
    for subject, ids in photos.items():
        where, row = hwg[subject]
        if row["gender"] not in ("male", "female"):
            raise BodymError(f"{where} gender: expected 'male' or 'female', got {row['gender']!r}")
        height = _number(where, row, "height_cm", *BODY_RANGES_CM["height"])
        weight = _number(where, row, "weight_kg", *WEIGHT_KG)
        if subject not in measured:
            raise BodymError(f"{root / 'measurements.csv'} subject_id {subject!r}: no row")
        where_m, row_m = measured[subject]
        cm = {key: _number(where_m, row_m, column, *BODY_RANGES_CM[key]) for column, key in COLUMNS.items()}
        pairs = tuple(tuple(_check_mask(root / d / f"{i}.png") for d in MASK_DIRS) for i in ids)
        out.append(Subject(subject, row["gender"], height, weight, cm, pairs))
    return out

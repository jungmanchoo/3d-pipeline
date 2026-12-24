"""Versioned data contracts shared by server, calculator CLIs and web (docs/specs/contracts.md).

All lengths are cm, meshes are Y-up right-handed; adapters convert native units at their boundary.
"""

import hashlib
import json
import math
import statistics
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

from .sizechart.items import PANTS_ONLY_ITEMS, STANDARD_ITEMS

SCHEMA_VERSION = 1
PENETRATION_DEPTH_MM = 2.0  # U-3 / D-06: a garment vertex deeper than this inside the body counts


def _finite_json(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("non-finite number in JSON value")
    if isinstance(v, dict):
        for x in v.values():
            _finite_json(x)
    elif isinstance(v, list):
        for x in v:
            _finite_json(x)
    return v


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# Repo-relative POSIX so jobs and artifacts survive rsync between hosts. Every segment is non-empty and not "." or
# "..", no backslash, and no ":" in the first one (Windows drive). No lookaheads: pydantic's regex engine has none.
_FIRST = r"([^./\\:][^/\\:]*|\.[^./\\:][^/\\:]*|\.\.[^/\\:]+)"
_SEGMENT = r"([^./\\][^/\\]*|\.[^./\\][^/\\]*|\.\.[^/\\]+)"
RelPath = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=f"^{_FIRST}(/{_SEGMENT})*$")
]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{7,64}$")]
# strict: int is still accepted for float fields, bool and str are not
Num = Annotated[float, Field(strict=True)]
Count = Annotated[int, Field(strict=True, ge=0)]
Cm = Annotated[float, Field(strict=True, gt=0)]
ItemName = Literal[tuple(STANDARD_ITEMS | PANTS_ONLY_ITEMS)]  # size-chart item keys (wedit.sizechart)
FiniteJson = Annotated[dict[str, JsonValue], AfterValidator(_finite_json)]


class Pose(StrEnum):
    A45 = "A45"  # arms 45 deg from vertical in the frontal plane, ankles below hip joints


class Calculator(StrEnum):
    garmentcode = "garmentcode"
    nedo = "nedo"
    newton = "newton"  # Newton VBD, motion-fit engine spike (D-29)


class BodySource(StrEnum):
    auto = "auto"  # estimated from height + photos
    tape = "tape"  # tape-measure override


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class FileRef(_Model):
    path: RelPath
    sha256: Sha256


class GarmentCodePlacement(_Model):
    """Body inputs GarmentCode needs to place panels when draping. Never feeds PatternSpec."""

    measurement_preset: FileRef
    segmentation: FileRef


class MaterialBundle(_Model):
    name: NonEmptyStr
    params: dict[NonEmptyStr, Num]


class BodyArtifact(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    body_id: NonEmptyStr
    source: BodySource
    params: dict[NonEmptyStr, Num]  # Anny phenotype / local-change values
    pose: Pose = Pose.A45
    pose_ref: FileRef | None = None  # pose parameters file, for poses the enum cannot name
    units: Literal["cm"] = "cm"
    up_axis: Literal["Y"] = "Y"
    mesh: FileRef  # the exact mesh calculators drape on
    skinned_glb: FileRef
    landmark_vertex_ids: dict[NonEmptyStr, Annotated[list[Count], Field(min_length=1)]]
    garmentcode_placement: GarmentCodePlacement | None = None  # set once produced (S0.5)


GarmentKind = Literal["tshirt", "hoodie", "sweatshirt", "zipup", "shirt", "jacket", "dress", "pants", "shorts", "skirt"]
# The live mirror's places, by their folder and config names, and what can be worn there (docs/specs/more-garments.md);
# outer: over the other two (docs/specs/outerwear.md)
SLOTS: dict[str, tuple[str, ...]] = {
    "hoodie": ("hoodie", "tshirt", "sweatshirt", "zipup", "shirt", "jacket", "dress"),
    "pants": ("pants", "shorts", "skirt"),
    "outer": ("zipup", "shirt", "jacket"),
}


class PatternSpec(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    pattern_id: NonEmptyStr
    garment: GarmentKind = "tshirt"
    size: NonEmptyStr
    chart_items_cm: dict[ItemName, Cm]
    reference_body: FileRef  # fixed reference body; never the user's body
    design_params: FiniteJson
    resolution_cm: Cm  # target mesh edge length of the generated panels
    material: MaterialBundle  # default bundle for this pattern


class GarmentFeatures(_Model):
    drop_shoulder: bool
    hood: bool
    pocket: bool  # kangaroo/patch pocket; texture only in milestone 1 (D-28)
    rib_cuff: bool
    rib_hem: bool
    elastic_waist: bool = False  # pants
    pleats_per_side: Annotated[int, Field(strict=True, ge=0, le=4)] = 0  # front pleats on each side
    leg: Literal["wide", "straight"] | None = None


class PrintRegion(_Model):
    panel: Literal["front", "back"]
    photo: Literal["front", "back"]  # which product photo the box is in
    bbox_px: Annotated[list[Count], Field(min_length=4, max_length=4)]  # x0, y0, x1, y1 in that photo

    @model_validator(mode="after")
    def _ordered(self) -> "PrintRegion":
        x0, y0, x1, y1 = self.bbox_px
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"bbox_px must be x0 < x1 and y0 < y1, got {self.bbox_px}")
        return self


class Fibre(_Model):
    fibre: NonEmptyStr  # lower-case English name: cotton, polyester, ...
    percent: Annotated[Num, Field(gt=0, le=100)]


HeightCm = Annotated[float, Field(strict=True, ge=100, le=250)]


class HeightSize(_Model):
    size: NonEmptyStr
    min_cm: HeightCm
    max_cm: HeightCm | None = None  # None: no upper end

    @model_validator(mode="after")
    def _ordered(self) -> "HeightSize":
        if self.max_cm is not None and self.max_cm < self.min_cm:
            raise ValueError(f"max_cm {self.max_cm} is below min_cm {self.min_cm}")
        return self


class Fabric(_Model):
    """What the product info page says (docs/specs/product-reader.md "Fabric and info page")."""

    thickness: Literal["thin", "medium", "thick"] | None = None
    stretch: Literal["none", "slight", "medium", "high"] | None = None
    composition: list[Fibre] = []
    colours: list[NonEmptyStr] = []
    size_by_height: list[HeightSize] = []

    @model_validator(mode="after")
    def _whole(self) -> "Fabric":
        total = sum(f.percent for f in self.composition)
        if self.composition and abs(total - 100) > 0.5:
            raise ValueError(f"composition must sum to 100, got {total}")
        return self


class GarmentDesign(_Model):
    """What the product photos say about a garment (docs/specs/motion-fit.md). Never sets a cm."""

    schema_version: Literal[1] = SCHEMA_VERSION
    category: GarmentKind
    features: GarmentFeatures
    colour_rgb: Annotated[list[Annotated[int, Field(strict=True, ge=0, le=255)]], Field(min_length=3, max_length=3)]
    prints: list[PrintRegion] = []
    fabric: Fabric | None = None  # None: no info page was read


class DrapeJob(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    body_ref: FileRef  # BodyArtifact JSON; its sha256 covers the mesh and placement FileRefs inside
    pattern_ref: FileRef  # PatternSpec JSON
    pose: Pose = Pose.A45
    pose_ref: FileRef | None = None
    calculator: Calculator
    resolution_cm: Cm  # simulation mesh edge length actually used
    material: MaterialBundle  # bundle actually used (full values, so they enter job_hash)
    host: NonEmptyStr


class BlowupChecks(_Model):
    nan_count: Count
    max_edge_ratio: Annotated[Num, Field(ge=0)]  # max draped / rest edge length
    max_bbox_overshoot_cm: Num  # how far the garment bbox reaches past the body bbox (<= 0 inside)


class Metrics(_Model):
    """Contents of artifacts/<job_hash>/metrics.json."""

    schema_version: Literal[1] = SCHEMA_VERSION
    calculator: Calculator
    host: NonEmptyStr
    gpu: NonEmptyStr
    env_name: NonEmptyStr
    env_sha: Sha256
    pinned_shas: dict[NonEmptyStr, GitSha]
    git_sha: GitSha
    body_mesh_hash: Sha256
    pattern_hash: Sha256
    drape_times_s: Annotated[list[Annotated[Num, Field(gt=0)]], Field(min_length=1, max_length=3)]
    drape_time_median_s: Annotated[Num, Field(gt=0)]
    penetration_count: Count  # vertices deeper than PENETRATION_DEPTH_MM
    blowup: BlowupChecks
    ease_cm: dict[ItemName, Num]  # signed garment - body per chart item
    seam_hem_cm: dict[NonEmptyStr, Num]  # e.g. shoulder seam offset, HPS-to-hem length

    @model_validator(mode="after")
    def _median(self):
        if not math.isclose(self.drape_time_median_s, statistics.median(self.drape_times_s), abs_tol=1e-9):
            raise ValueError("drape_time_median_s must be the median of drape_times_s")
        return self


def _glb_attr(name: str) -> str:
    if not name.startswith("_"):
        raise ValueError(f"glTF custom vertex attribute must start with '_': {name!r}")
    return name


GlbAttr = Annotated[NonEmptyStr, AfterValidator(_glb_attr)]


class DrapeResult(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    job_hash: Sha256
    mesh: FileRef  # draped garment GLB
    units: Literal["cm"] = "cm"
    up_axis: Literal["Y"] = "Y"
    pose: Pose = Pose.A45
    pose_ref: FileRef | None = None
    panel_label_attribute: GlbAttr = "_PANEL"
    panel_labels: Annotated[list[NonEmptyStr], Field(min_length=1)]  # attribute value i -> panel name
    edge_label_attribute: GlbAttr = "_EDGE"
    edge_labels: list[NonEmptyStr]  # attribute value i -> seam/hem name; value -1 = none
    metrics: Metrics


_sha = TypeAdapter(Sha256)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def job_hash(job: DrapeJob | dict, env_sha: str) -> str:
    """sha256 over canonical JSON of the job (which carries the input files' sha256) and the calculator env."""
    job = job if isinstance(job, DrapeJob) else DrapeJob.model_validate(job)
    payload = {"job": job.model_dump(mode="json"), "env_sha": _sha.validate_python(env_sha)}
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


MODELS = (BodyArtifact, PatternSpec, DrapeJob, DrapeResult, Metrics, GarmentDesign)

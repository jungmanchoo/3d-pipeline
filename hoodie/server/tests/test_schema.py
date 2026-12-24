import hashlib
import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from wedit.schema import (
    MODELS,
    BodyArtifact,
    DrapeJob,
    DrapeResult,
    GarmentDesign,
    Metrics,
    PatternSpec,
    job_hash,
)

H = {c: c * 64 for c in "abcdef"}  # valid sha256-shaped hex strings


def ref(path, h="a"):
    return {"path": path, "sha256": H[h]}


MATERIAL = {"name": "cotton", "params": {"stretch_k": 1.5, "bend_k": 0.02, "density": 0.15}}

BODY = {
    "body_id": "synthetic-01",
    "source": "tape",
    "params": {"age": 2 / 3, "height": 0.5},
    "mesh": ref("artifacts/bodies/s01/body.obj"),
    "skinned_glb": ref("artifacts/bodies/s01/body.glb", "b"),
    "landmark_vertex_ids": {"acromion_l": [101], "chest": [5, 6, 7]},
    "garmentcode_placement": {
        "measurement_preset": ref("artifacts/bodies/s01/gc_measurements.yaml", "c"),
        "segmentation": ref("artifacts/bodies/s01/gc_segmentation.json", "d"),
    },
}

PATTERN = {
    "pattern_id": "tee-M",
    "size": "M",
    "chart_items_cm": {"chest_circumference": 110.0, "total_length": 72.0},
    "reference_body": ref("data/reference/gc_default_body.obj", "e"),
    "design_params": {"meta": {"upper": "Shirt"}, "shirt": {"width": 1.05, "flare": [1, 2.5]}},
    "resolution_cm": 1.0,
    "material": MATERIAL,
}

JOB = {
    "body_ref": ref("artifacts/bodies/s01/body.json", "a"),
    "pattern_ref": ref("artifacts/patterns/tee-M.json", "b"),
    "calculator": "garmentcode",
    "resolution_cm": 1.0,
    "material": MATERIAL,
    "host": "rtx5070",
}

METRICS = {
    "calculator": "garmentcode",
    "host": "rtx5070",
    "gpu": "NVIDIA GeForce RTX 5070",
    "env_name": "garmentcode",
    "env_sha": H["f"],
    "pinned_shas": {"garmentcode": "abc1234", "warp": "0123456789abcdef0123456789abcdef01234567"},
    "git_sha": "793efe5",
    "body_mesh_hash": H["a"],
    "pattern_hash": H["b"],
    "drape_times_s": [3.2, 2.9, 3.0],
    "drape_time_median_s": 3.0,
    "penetration_count": 0,
    "blowup": {"nan_count": 0, "max_edge_ratio": 1.12, "max_bbox_overshoot_cm": -4.0},
    "ease_cm": {"chest_circumference": 12.5, "waist_circumference": -1.0},
    "seam_hem_cm": {"shoulder_seam_offset": 1.2, "total_length": 71.4},
}

RESULT = {
    "job_hash": H["c"],
    "mesh": ref("artifacts/" + H["c"] + "/garment.glb"),
    "panel_labels": ["front", "back", "sleeve_l", "sleeve_r"],
    "edge_labels": ["hem", "neck", "shoulder_l", "shoulder_r"],
    "metrics": METRICS,
}

DESIGN = {
    "category": "hoodie",
    "features": {"drop_shoulder": True, "hood": True, "pocket": True, "rib_cuff": True, "rib_hem": True},
    "colour_rgb": [214, 210, 202],
    "prints": [{"panel": "front", "photo": "front", "bbox_px": [500, 360, 580, 470]}],
}

CASES = [
    (BodyArtifact, BODY), (PatternSpec, PATTERN), (DrapeJob, JOB), (Metrics, METRICS), (DrapeResult, RESULT),
    (GarmentDesign, DESIGN),
]


@pytest.mark.parametrize(
    "change",
    [
        {"colour_rgb": [256, 0, 0]},
        {"colour_rgb": [1, 2]},
        {"category": "hat"},
        {"prints": [{"panel": "front", "photo": "front", "bbox_px": [10, 10, 5, 20]}]},
        {"prints": [{"panel": "sleeve", "photo": "front", "bbox_px": [0, 0, 5, 5]}]},
    ],
)
def test_garment_design_rejects_bad_values(change):
    with pytest.raises(ValidationError):
        GarmentDesign.model_validate({**DESIGN, **change})


def test_pattern_spec_accepts_hoodie():
    assert PatternSpec.model_validate({**PATTERN, "garment": "hoodie"}).garment == "hoodie"


@pytest.mark.parametrize("model,data", CASES, ids=lambda x: getattr(x, "__name__", ""))
def test_round_trip(model, data):
    m = model.model_validate(data)
    assert m.schema_version == 1
    again = model.model_validate_json(m.model_dump_json())
    assert again == m
    assert model.model_validate(json.loads(json.dumps(m.model_dump(mode="json")))) == m


def test_defaults_are_cm_y_up_a45():
    b = BodyArtifact.model_validate(BODY)
    r = DrapeResult.model_validate(RESULT)
    assert (b.units, b.up_axis, b.pose) == ("cm", "Y", "A45")
    assert (r.units, r.up_axis, r.pose) == ("cm", "Y", "A45")
    assert (r.panel_label_attribute, r.edge_label_attribute) == ("_PANEL", "_EDGE")


def reorder(d):
    return {k: reorder(v) if isinstance(v, dict) else v for k, v in reversed(list(d.items()))}


def test_job_hash_stable_under_key_reordering():
    a = job_hash(JOB, H["c"])
    b = job_hash(DrapeJob.model_validate(reorder(JOB)), H["c"])
    assert list(reorder(JOB)) != list(JOB)  # keys really reordered
    assert a == b
    assert len(a) == 64 and int(a, 16) >= 0
    assert job_hash({**JOB, "resolution_cm": 1}, H["c"]) == a  # int 1 == float 1.0


@pytest.mark.parametrize("which", ["body_ref", "pattern_ref"])
def test_job_hash_covers_referenced_json_content(which):
    # same path, rewritten file (e.g. new GarmentCode placement, same mesh) -> new artifact dir
    def job(doc):
        sha = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
        return {**JOB, which: {"path": JOB[which]["path"], "sha256": sha}}

    moved = {**BODY, "garmentcode_placement": {**BODY["garmentcode_placement"], "segmentation": ref("x.json", "f")}}
    assert job_hash(job(BODY), H["c"]) != job_hash(job(moved), H["c"])


@pytest.mark.parametrize(
    "change",
    [
        {"calculator": "nedo"},
        {"resolution_cm": 0.8},
        {"host": "rtx3070"},
        {"material": {**MATERIAL, "params": {**MATERIAL["params"], "density": 0.2}}},
        {"pose_ref": ref("artifacts/poses/p1.json")},
    ],
)
def test_job_hash_changes_with_job_fields(change):
    assert job_hash({**JOB, **change}, H["c"]) != job_hash(JOB, H["c"])


def test_job_hash_changes_with_env_sha():
    assert job_hash(JOB, H["c"]) != job_hash(JOB, H["d"])


def test_job_hash_rejects_bad_env_sha():
    with pytest.raises(ValidationError):
        job_hash(JOB, "not-a-hash")
    with pytest.raises(ValidationError):
        job_hash(JOB, H["a"].upper())


def bad(model, base, **change):
    with pytest.raises(ValidationError):
        model.model_validate({**base, **change})


@pytest.mark.parametrize(
    "path",
    ["", "   ", "/abs/body.obj", "artifacts/../etc/x", "a\\b.obj", "C:/x/body.json", "c:body.json",
     "./a.json", "a/./b", "a//b", "a/", ".", ".."],
)
def test_rejects_bad_paths(path):
    bad(DrapeJob, JOB, body_ref={"path": path, "sha256": H["a"]})
    bad(BodyArtifact, BODY, mesh={"path": path, "sha256": H["a"]})


@pytest.mark.parametrize("value", [0, -1.0, math.nan, math.inf, "abc", None])
def test_rejects_bad_resolution(value):
    bad(DrapeJob, JOB, resolution_cm=value)
    bad(PatternSpec, PATTERN, resolution_cm=value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_numbers(value):
    bad(BodyArtifact, BODY, params={"age": value})
    bad(DrapeJob, JOB, material={"name": "cotton", "params": {"density": value}})
    bad(PatternSpec, PATTERN, design_params={"shirt": {"width": value}})
    bad(PatternSpec, PATTERN, chart_items_cm={"chest_circumference": value})
    bad(Metrics, METRICS, ease_cm={"chest_circumference": value})


def test_rejects_other_bad_values():
    bad(PatternSpec, PATTERN, chart_items_cm={"chest_circumference": 0})
    bad(DrapeJob, JOB, pose="T")
    bad(DrapeJob, JOB, calculator="blender")
    bad(DrapeJob, JOB, unknown_field=1)
    bad(DrapeJob, JOB, schema_version=2)
    bad(DrapeJob, JOB, host="")
    bad(BodyArtifact, BODY, units="m")
    bad(BodyArtifact, BODY, up_axis="Z")
    bad(BodyArtifact, BODY, source="guess")
    bad(BodyArtifact, BODY, landmark_vertex_ids={"chest": []})
    bad(BodyArtifact, BODY, landmark_vertex_ids={"chest": [-1]})
    bad(Metrics, METRICS, drape_times_s=[])
    bad(Metrics, METRICS, drape_times_s=[3.0, 3.0, 3.0, 3.0])
    bad(Metrics, METRICS, drape_time_median_s=3.2)
    bad(Metrics, METRICS, penetration_count=-1)
    bad(Metrics, METRICS, git_sha="xyz")
    bad(DrapeResult, RESULT, panel_label_attribute="PANEL")
    bad(DrapeResult, RESULT, panel_labels=[])
    bad(DrapeResult, RESULT, mesh={"path": "x.glb", "sha256": "abc"})


def test_garmentcode_placement_is_optional():
    b = BodyArtifact.model_validate({k: v for k, v in BODY.items() if k != "garmentcode_placement"})
    assert b.garmentcode_placement is None


@pytest.mark.parametrize("path", [".omc/x.json", "..a/b", "data/a b.json", "a.b/c.d"])
def test_accepts_dotted_and_spaced_paths(path):
    assert DrapeJob.model_validate({**JOB, "body_ref": ref(path)}).body_ref.path == path


def test_relative_path_rule_is_in_the_exported_schema():
    assert "pattern" in DrapeJob.model_json_schema()["$defs"]["FileRef"]["properties"]["path"]


def test_unknown_chart_item_keys_rejected():
    bad(PatternSpec, PATTERN, chart_items_cm={"chest_circ": 110.0})
    bad(Metrics, METRICS, ease_cm={"chest_circ": 1.0})


@pytest.mark.parametrize(
    "model,base,change",
    [
        (DrapeJob, JOB, {"resolution_cm": True}),
        (DrapeJob, JOB, {"material": {"name": "cotton", "params": {"density": False}}}),
        (BodyArtifact, BODY, {"params": {"age": True}}),
        (BodyArtifact, BODY, {"landmark_vertex_ids": {"chest": [True]}}),
        (PatternSpec, PATTERN, {"chart_items_cm": {"total_length": True}}),
        (Metrics, METRICS, {"penetration_count": False}),
        (Metrics, METRICS, {"blowup": {"nan_count": 0, "max_edge_ratio": True, "max_bbox_overshoot_cm": 0.0}}),
        (Metrics, METRICS, {"seam_hem_cm": {"total_length": True}}),
        (Metrics, METRICS, {"drape_times_s": [True, 1.0, 1.0], "drape_time_median_s": 1.0}),
    ],
)
def test_numeric_fields_reject_bool(model, base, change):
    bad(model, base, **change)


def test_single_drape_time_and_pose_ref():
    m = Metrics.model_validate({**METRICS, "drape_times_s": [3.0]})
    assert m.drape_time_median_s == 3.0
    for model, data in ((BodyArtifact, BODY), (DrapeJob, JOB), (DrapeResult, RESULT)):
        assert model.model_validate(data).pose_ref is None
        assert model.model_validate({**data, "pose_ref": ref("p.json")}).pose_ref.path == "p.json"


def test_committed_json_schema_matches_models():
    schema_dir = Path(__file__).resolve().parents[1] / "schema"
    assert sorted(p.stem for p in schema_dir.glob("*.json")) == sorted(m.__name__ for m in MODELS)
    for model in MODELS:
        committed = json.loads((schema_dir / f"{model.__name__}.json").read_text(encoding="utf-8"))
        assert committed == model.model_json_schema(), f"{model.__name__}: run scripts/export_schema.py"

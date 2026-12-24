"""Drape checks and calculator job loading (docs/specs/drape.md); no GPU, no Anny."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from wedit.drape import checks, placement
from wedit.drape.placement import preset
from wedit.measure import Landmarks
from wedit.schema import BodyArtifact

ROOT = Path(__file__).resolve().parents[2]


def _jobfile():
    spec = importlib.util.spec_from_file_location("jobfile", ROOT / "calculators/garmentcode/jobfile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_max_edge_ratio():
    rest = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    draped = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
    # edges: 2/1, sqrt(5)/sqrt(2), 1/1
    assert checks.max_edge_ratio(draped, rest, np.array([[0, 1, 2]])) == 2.0
    with pytest.raises(ValueError, match="zero-length"):
        checks.max_edge_ratio(draped, rest * 0, np.array([[0, 1, 2]]))


QUAD = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
PIERCED = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [2, 2, -1], [2, 2, 1], [5, 5, 1]], float)


def test_self_crossings_counts_edges_through_cloth():
    two = np.array([[0, 1, 2], [0, 2, 3]])
    assert checks.self_crossings(QUAD, two) == 0
    layers = np.concatenate((QUAD, QUAD + [1, 1, 0.5]))  # a second layer 5 mm above: touching cloth, not crossing
    assert checks.self_crossings(layers, np.concatenate((two, two + 4))) == 0
    # (2,2,-1)-(2,2,1) and (5,5,1)-(2,2,-1) pass through the first triangle; none of its edges through the second
    assert checks.self_crossings(PIERCED, np.array([[0, 1, 2], [3, 4, 5]])) == 2
    with pytest.raises(ValueError, match="outside"):
        checks.self_crossings(QUAD, np.array([[0, 1, 4]]))
    with pytest.raises(ValueError, match="finite"):
        checks.self_crossings(QUAD * np.nan, two)


def test_bbox_overshoot():
    body = np.array([[-10, -10, -10], [10, 10, 10]], dtype=float)
    assert checks.bbox_overshoot_cm(body, np.array([[35.0, 0, 0], [0, 0, 0]])) == 25.0
    assert checks.bbox_overshoot_cm(body, body / 2) == -5.0


def test_garment_chest_leaves_out_sleeves():
    torso = trimesh.creation.cylinder(radius=20, height=40, sections=64)
    sleeve = trimesh.creation.cylinder(radius=5, height=40, sections=64)
    sleeve.apply_translation([40, 0, 0])
    both = trimesh.util.concatenate([torso, sleeve])
    positions = both.vertices[:, [0, 2, 1]] + [0, 100, 0]  # tube axis along Y
    panel = np.repeat([0, 1], [len(torso.vertices), len(sleeve.vertices)])
    names = checks.panel_names(["left_ftorso", "stitch_0", "left_sleeve_f"], np.where(panel == 0, 0, 2), panel)
    assert names == ["left_ftorso", "left_sleeve_f"]
    chest = checks.garment_chest_cm(positions, both.faces, panel, names, 100.0)
    assert chest == pytest.approx(64 * 40 * np.sin(np.pi / 64), abs=0.01)


def test_ac11_needs_half_the_chart_step():
    assert checks.ac11([2.0, 7.0, 12.0], [98.0, 103.0, 108.0])
    assert checks.ac11([2.0, 4.5, 7.0], [98.0, 103.0, 108.0])
    assert not checks.ac11([2.0, 4.0, 12.0], [98.0, 103.0, 108.0])


def _row(**changes):
    row = dict(body="synthetic-01", size="M", calculator="nedo", ease_cm=7.0, penetration_count=0, nan_count=0,
               max_edge_ratio=1.2, overshoot_cm=1.0, worn=True, time_s=10.0, init_time_s=0.0, chart_chest_cm=103.0, body_chest_cm=96.0,
               body_chest_line_cm=96.0, contact_gap_cm=0.1)
    return row | changes


def test_failures_names_each_missed_criterion():
    assert checks.failures([_row()], ["S", "M", "L"], "synthetic-01") == []
    bad = _row(ease_cm=9.0, penetration_count=3, max_edge_ratio=1.6, worn=False, time_s=20.0, init_time_s=11.0)
    lines = checks.failures([bad], ["S", "M", "L"], "synthetic-01")
    assert [line.split()[0] for line in lines] == ["AC-14", "blow-up", "synthetic-01", "AC-13", "O4"]


def test_ac11_level_stays_under_the_armhole():
    assert checks.ac11_level_cm(135.0, 136.0) == 133.5
    assert checks.ac11_level_cm(129.2, 134.0) == 129.2


def test_underarm_is_the_lower_armpit_vertex():
    # welded vertices 0 (y=130) and 1 (y=128) join front, back and sleeve; 2 joins front and back only
    weld = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    panel = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    positions = np.zeros((8, 3))
    positions[:, 1] = [130, 128, 90, 130, 128, 90, 130, 128]
    assert checks.underarm_cm(positions, weld, panel, ["left_ftorso", "left_btorso", "left_sleeve_f"]) == 128.0
    with pytest.raises(ValueError, match="underarm"):
        checks.underarm_cm(positions, weld, panel, ["left_ftorso", "left_btorso", "collar"])


def test_ac11_judges_the_median_of_five_drapes():
    def missed(repeats):
        rows = [_row(body="bodym-a", size=size, chart_chest_cm=chest, ease_cm=eases[-1], ac11_ease_repeats_cm=eases)
                for size, chest, eases in zip("SML", (98.0, 103.0, 108.0), repeats)]
        return [line for line in checks.failures(rows, ["S", "M", "L"], "synthetic-01") if line.startswith("AC-11")]

    assert missed([[2] * 5, [7] * 5, [12, 12, 12, 8.5, 8.5]]) == []
    assert len(missed([[2] * 5, [4, 4, 4, 7, 7], [12] * 5])) == 1
    assert len(missed([[2] * 3, [7] * 3, [12] * 3])) == 1


def test_o4_only_reports_sizes_smaller_than_the_body():
    def missed(chart):
        row = _row(chart_chest_cm=chart, body_chest_cm=96.0, body_chest_line_cm=99.0, ease_cm=9.0)
        return checks.failures([row], ["S", "M", "L"], "synthetic-01")

    assert missed(98.0) == []  # above the body chest, below the body girth at the chest line
    assert checks.tight(_row(chart_chest_cm=98.0, body_chest_line_cm=99.0))
    assert len(missed(99.0)) == 1  # not below the body: still judged
    assert not checks.tight(_row(chart_chest_cm=99.0, body_chest_line_cm=99.0))


def test_body_chest_line_is_the_body_girth_at_the_garment_underarm():
    def tube(radius, bottom, top):
        mesh = trimesh.creation.cylinder(radius=radius, height=top - bottom, sections=64)
        return trimesh.Trimesh(mesh.vertices[:, [0, 2, 1]] + [0, (top + bottom) / 2, 0], mesh.faces, process=False)

    body = trimesh.util.concatenate([tube(20, 80, 125), tube(25, 126, 150)])
    pair = (0, 1)
    landmarks = Landmarks(len(body.vertices), pair, pair, pair, pair, pair, arm_vertex_runs=())
    weld = np.array([0, 0, 0])  # one armpit vertex shared by front, back and sleeve
    positions = np.array([[0.0, 130.0, 0.0]] * 3)
    names = ["left_ftorso", "left_btorso", "left_sleeve_f"]
    girth = checks.body_chest_line_cm(body, positions, weld, np.array([0, 1, 2]), names, landmarks)
    assert girth == pytest.approx(64 * 50 * np.sin(np.pi / 64), abs=0.01)


def test_o4_expects_at_least_the_contact_floor():
    def missed(ease, gap):
        row = _row(chart_chest_cm=98.0, body_chest_cm=96.15, ease_cm=ease, contact_gap_cm=gap)
        return checks.failures([row], ["S", "M", "L"], "synthetic-01")

    assert missed(3.6, 0.34) == []  # floor 2 * pi * 0.34 = 2.14
    assert len(missed(3.7, 0.34)) == 1
    assert missed(3.3, 0.1) == []  # floor 0.63: expected stays 1.85
    assert len(missed(3.4, 0.1)) == 1


def test_contact_gap_is_the_distance_to_the_skin():
    def tube(radius, height):
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=256)
        return mesh.vertices[:, [0, 2, 1]] + [0, 100, 0], mesh.faces  # axis along Y

    (body_v, body_f), (cloth_v, cloth_f) = tube(20, 60), tube(20.5, 40)
    panel = np.zeros(len(cloth_v), dtype=int)
    gap = checks.contact_gap_cm(cloth_v, cloth_f, panel, ["left_ftorso"], body_v, body_f, 100.0)
    assert gap == pytest.approx(0.5, abs=0.01)


def test_preset_moves_neck_and_panels():
    reference = "body:\n  height: 172.0\n  head_l: 27.0\n  bust: 99.0\n"
    text = preset(reference, 180.0, dict(shoulder_y=10.0, torso_z=3.0, arm_y=12.0, arm_z=2.0))
    assert "  head_l: 25.0000\n" in text  # 180 - (172 - 27 + 10)
    assert "  bust: 99.0000\n" in text
    shift = _jobfile()
    line = next(s for s in text.splitlines() if s.startswith("panel_shift_cm:"))
    assert json.loads(line.split(":", 1)[1]) == {"body": [0.0, 10.0, 3.0], "arm": [0.0, 12.0, 2.0]}
    spec = {"pattern": {"panels": {"p": {"label": "arm", "translation": [1.0, 2.0, 3.0]}}}}
    assert shift.shift_panels(spec, {"arm": [0.0, 12.0, 2.0]})["pattern"]["panels"]["p"]["translation"] == [1, 14, 5]
    with pytest.raises(shift.JobError, match="label"):
        shift.shift_panels(spec, {"body": [0, 0, 0]})


def test_calculators_accept_the_ac11_repeat_count():
    assert _jobfile().MAX_REPEATS >= checks.AC11_REPEATS
    for cli in ("garmentcode", "nedo"):
        assert "1 <= args.repeats <= MAX_REPEATS" in (ROOT / "calculators" / cli / "cli.py").read_text()


def test_nedo_projection_pushes_shallow_dents_out():
    spec = importlib.util.spec_from_file_location("nedo_cli", ROOT / "calculators/nedo/cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    ball = trimesh.creation.icosphere(subdivisions=5, radius=10.0)
    points = np.array([[9.7, 0, 0], [0, 10.05, 0], [0, 0, 5.0]])  # 0.3 cm in, just outside, 5 cm in (failed drape)
    out = cli.push_out(points, ball.vertices, ball.faces)
    assert np.linalg.norm(out[0]) == pytest.approx(10.2, abs=0.01)
    assert np.array_equal(out[1:], points[1:])


def test_timing_uses_three_of_the_repeats():
    assert checks.timed([9.0, 8.0, 7.0, 6.0, 5.0]) == [9.0, 8.0, 7.0]  # Metrics takes 1 to 3 times
    assert checks.timed([9.0]) == [9.0]


def test_body_json_is_replaced_whole(tmp_path, monkeypatch):
    """POST /api/motion reads body.json while a job thread adds the placement to it."""
    (tmp_path / "ggg_body_segmentation.json").write_text("{}")
    (tmp_path / "mean_all.obj").write_text("v 0 0 0\n")
    monkeypatch.setattr(placement, "REFERENCE_BODIES", tmp_path)
    monkeypatch.setattr(placement, "segmentation", dict)
    monkeypatch.setattr(placement, "landmarks", lambda v, seg: {"shoulder_y": 0.0})
    monkeypatch.setattr(placement, "preset", lambda *a: "body:\n")
    ref = {"path": "m", "sha256": "0" * 64}
    artifact = BodyArtifact(body_id="b1", source="tape", params={"height": 0.5}, mesh=ref, skinned_glb=ref,
                            landmark_vertex_ids={"crown": [0]})
    body_json = tmp_path / "body.json"
    body_json.write_text("old")
    write = Path.write_text

    def dies_half_way(path, data, *args, **kwargs):
        if path.name.startswith("body.json"):
            write(path, data[: len(data) // 2])
            raise OSError("disk full")
        return write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", dies_half_way)
    with pytest.raises(OSError, match="disk full"):
        placement.add_placement(artifact, np.zeros((1, 3)), tmp_path)
    assert body_json.read_text() == "old"


def test_job_file_with_a_changed_input_is_refused(tmp_path):
    jobfile = _jobfile()
    (tmp_path / "a.json").write_text("{}")
    good = {"path": "a.json", "sha256": hashlib.sha256(b"{}").hexdigest()}
    assert jobfile.checked(good, tmp_path) == tmp_path / "a.json"
    with pytest.raises(jobfile.JobError, match="a.json: sha256"):
        jobfile.checked({**good, "sha256": "0" * 64}, tmp_path)
    with pytest.raises(jobfile.JobError, match="missing"):
        jobfile.checked({**good, "path": "b.json"}, tmp_path)

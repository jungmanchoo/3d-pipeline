"""Sweatshirt, zip-up, shirt, jacket and dress (calculators/garmentcode/tops.py, docs/specs/more-garments.md "Tops")."""
import importlib.util
import json
import shutil

import pytest

from wedit.drape import pattern
from wedit.measure.flat_pattern import measure_flat
from wedit.sizechart.items import SizeChartError, normalize_chart

spec_ = importlib.util.spec_from_file_location("tops", pattern.ROOT / "calculators/garmentcode/tops.py")
tops = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(tops)

FIXTURES = pattern.ROOT / "server/tests/fixtures/garments"
DRESS = {"total_length": 102, "shoulder_width": 40, "chest_circumference": 100, "sleeve_length": 21, "hem_circumference": 150}
ITEMS = {"total_length": 70, "shoulder_width": 50, "chest_circumference": 120, "sleeve_length": 60}


def _fixture(category):
    return json.loads((FIXTURES / f"{category}.json").read_text())


@pytest.mark.parametrize("category", [*pattern.TOPS, "dress"])
def test_made_up_charts_give_the_expected_items_and_fit_the_program(category):
    data = _fixture(category)
    assert data["source"] == "made up"
    chart = normalize_chart(data["raw"], data["length_reference"], garment=category)
    assert chart.sizes == data["expected"]
    pattern.check_chart(chart, category)
    for items in chart.sizes.values():
        tops.dimensions(category, items)


def test_dimensions_are_literal():
    d = tops.dimensions("sweatshirt", ITEMS)
    # 70 - 6 band; rib neck 20 wide: apex 64 + 10 tan 18; shoulder apex - 25 tan 18; underarm 0.4 * 60 below it
    assert (d["half_width"], d["shoulder_x"], d["band"], d["sleeve"]) == (30.0, 25.0, 6.0, 55)
    assert d["hps_y"] == 64
    assert d["apex_y"] == pytest.approx(67.249, abs=1e-3)
    assert d["shoulder_y"] == pytest.approx(59.126, abs=1e-3)
    assert d["underarm_y"] == pytest.approx(35.126, abs=1e-3)
    assert d["armhole"] == pytest.approx(24.515, abs=1e-3)
    shirt = tops.dimensions("shirt", ITEMS)  # no hem band: the torso has the whole length
    assert (shirt["band"], shirt["hps_y"]) == (0.0, 70)
    assert shirt["apex_y"] == pytest.approx(73.087, abs=1e-3)  # 19 cm neck
    assert tops.dimensions("zipup", ITEMS, True)["apex_y"] == pytest.approx(67.574, abs=1e-3)  # the hood's 22 cm


def test_a_dress_is_the_torso_flared_to_its_hem():
    d = tops.dimensions("dress", DRESS)
    # quarters of 100 and 150; the side seam is as long as the underarm is high: 78.749 - sqrt(78.749^2 - 12.5^2)
    assert (d["half_width"], d["hem"], d["cuff"], d["sleeve"]) == (25.0, 37.5, 0.0, 21)
    assert d["underarm_y"] == pytest.approx(78.751, abs=2e-3)
    assert d["hem_y"] == pytest.approx(0.998, abs=1e-3)
    assert d["end"] == pytest.approx(18.017, abs=2e-3)  # 0.874 of the 20.616 armhole
    straight = tops.dimensions("dress", DRESS | {"hem_circumference": 100})
    assert (straight["hem"], straight["hem_y"]) == (25.0, 0.0)


@pytest.mark.parametrize("change", [{"hem_circumference": 90}, {"hem_circumference": None}, {"hem_circumference": float("nan")},
                                    {"hem_circumference": 301}, {"total_length": 70}, {"total_length": 151}])
def test_a_dress_checks_its_own_items(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        tops.dimensions("dress", DRESS | change)


@pytest.mark.parametrize("item", list(ITEMS))
@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1, 0, 500, "60", True])
def test_a_value_the_program_cannot_use_is_refused(item, value):
    with pytest.raises(ValueError, match=item):
        tops.dimensions("shirt", ITEMS | {item: value})


@pytest.mark.parametrize("item", list(ITEMS))
def test_a_missing_item_is_refused(item):
    items = {k: v for k, v in ITEMS.items() if k != item}
    with pytest.raises(ValueError, match=item):
        tops.dimensions("jacket", items)
    with pytest.raises(SizeChartError, match=item):
        pattern.check_chart(normalize_chart({"M": _without(item)}, garment="jacket"), "jacket")


def _without(item):
    korean = dict(total_length="총장", shoulder_width="어깨너비", chest_circumference="가슴둘레",
                  sleeve_length="소매길이")
    return {korean[k]: v for k, v in ITEMS.items() if k != item}


@pytest.mark.parametrize("change, match", [
    ({"shoulder_width": 30, "chest_circumference": 60}, "too small for a sleeve"),
    ({"total_length": 50, "chest_circumference": 180}, "too short"),
    ({"sleeve_length": 12}, "too small for a sleeve"),
])
def test_dimensions_that_cannot_be_built_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        tops.dimensions("sweatshirt", ITEMS | change)


@pytest.mark.parametrize("category, hood", [("shirt", True), ("sweatshirt", True), ("zipup", "yes"), ("dress", False)])
def test_category_and_hood_are_checked(category, hood):
    with pytest.raises(ValueError):
        tops.dimensions(category, ITEMS, hood)


@pytest.mark.parametrize("category, asked, ok", [("zipup", True, True), ("shirt", True, True), ("jacket", False, True),
                                                 ("sweatshirt", True, False), ("dress", True, False), ("jacket", "yes", False), ("jacket", 1, False)])
def test_only_what_has_a_front_opening_can_be_open(tmp_path, category, asked, ok):
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"garment": category, "sizes": {"M": DRESS if category == "dress" else ITEMS}, "open": asked}))
    if ok:
        assert tops.read_request(path)[3] is asked
    else:
        with pytest.raises(ValueError, match="open"):
            tops.read_request(path)


def test_a_garment_of_another_program_cannot_be_open():
    chart = normalize_chart({"M": _without("none")}, garment="hoodie")
    with pytest.raises(pattern.PatternError, match="hoodie cannot be worn open"):
        pattern.make_patterns(chart, pattern.ROOT / "artifacts/test-pattern-open", "hoodie", open_front=True)


@pytest.mark.parametrize("request_", [[], {"garment": "shirt"}, {"garment": "shirt", "sizes": {"a/b": ITEMS}},
                                      {"garment": "shirt", "sizes": {"M": []}}])
def test_a_bad_request_is_refused(tmp_path, request_):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request_))
    with pytest.raises(ValueError):
        tops.read_request(path)


def _panel(vertices, translation=(0, 0, 0)):
    return {"vertices": vertices, "rotation": [0, 0, 0], "translation": list(translation),
            "edges": [{"endpoints": [i, (i + 1) % len(vertices)]} for i in range(len(vertices))]}


def _spec(band):
    """Right and left, front and back: HPS 66 above the torso hem, shoulder point (20, 60), underarm (25, 40)."""
    panels, stitches = {}, []

    def stitch(a, i, b, j):
        stitches.append([{"panel": a, "edge": i}, {"panel": b, "edge": j}])

    for side, x in (("right", -1), ("left", 1)):
        for f in "fb":
            panels[f"{side}_{f}torso"] = _panel([[0, 0], [x * 25, 0], [x * 25, 40], [x * 20, 60], [x * 8, 66], [0, 60]])
            panels[f"{side}_sleeve_{f}"] = _panel([[0, 0], [-50, 0], [-50, -18], [0, -24]])
            panels[f"{side}_cuff_{f}"] = _panel([[0, 0], [-5, 0], [-5, -14], [0, -14]])
            stitch(f"{side}_sleeve_{f}", 1, f"{side}_cuff_{f}", 3)
            if band:
                panels[f"{side}_hem_{f}"] = _panel([[0, -6], [x * 22, -6], [x * 22, 0], [0, 0]])
                stitch(f"{side}_ftorso" if f == "f" else f"{side}_btorso", 0, f"{side}_hem_{f}", 2)
        stitch(f"{side}_ftorso", 1, f"{side}_btorso", 1)  # side
        stitch(f"{side}_ftorso", 3, f"{side}_btorso", 3)  # shoulder
        for edge in (0, 2):  # sleeve top and under
            stitch(f"{side}_sleeve_f", edge, f"{side}_sleeve_b", edge)
        for edge in (0, 2):
            stitch(f"{side}_cuff_f", edge, f"{side}_cuff_b", edge)
    return {"properties": {"units_in_meter": 100}, "pattern": {"panels": panels, "stitches": stitches}}


@pytest.mark.parametrize("category, band", [("sweatshirt", True), ("zipup", True), ("shirt", False), ("jacket", False)])
def test_flat_measurement_of_a_hand_written_specification(category, band):
    flat = measure_flat(_spec(band), category)
    assert flat["total_length"] == pytest.approx([72.0 if band else 66.0] * 4)
    assert flat["shoulder_width"] == pytest.approx([40.0] * 2)
    assert flat["chest_circumference"] == pytest.approx([100.0])
    assert flat["sleeve_length"] == pytest.approx([55.0] * 4)


@pytest.fixture
def out():
    folder = pattern.ROOT / "artifacts/test-pattern-tops"
    shutil.rmtree(folder, ignore_errors=True)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.local  # needs the wedit-gc calculator env
@pytest.mark.parametrize("category, hood", [*((c, False) for c in (*pattern.TOPS, "dress")), ("zipup", True)])
def test_flat_panels_match_the_chart(out, category, hood):
    data = _fixture(category)
    specs = pattern.make_patterns(normalize_chart(data["raw"], "hps", garment=category), out, category, hood=hood)
    assert set(specs) == {"S", "M", "L"}
    for size, want in data["expected"].items():
        assert specs[size].pattern_id == f"{category}-{size}"
        spec = json.loads((pattern.ROOT / specs[size].design_params["specification"]["path"]).read_text())
        panels = spec["pattern"]["panels"]
        assert ("Hood_right" in panels) == hood
        assert ("right_hem_f" in panels) == (category in ("sweatshirt", "zipup"))
        assert ("right_neck_f" in panels) == (not hood)  # a rib band or a stand collar
        for item, values in measure_flat(spec, category).items():
            assert values == pytest.approx([want[item]] * len(values), abs=0.5), (size, item)


@pytest.mark.local
@pytest.mark.parametrize("category, front_seams", [("zipup", 3), ("shirt", 2)])  # torso, neck band or collar, and the hem band
def test_an_open_front_is_the_same_panels_without_the_front_seam(out, category, front_seams):
    data = _fixture(category)
    chart = normalize_chart({"M": data["raw"]["M"]}, "hps", garment=category)
    closed, opened = (json.loads((pattern.ROOT / pattern.make_patterns(chart, out / name, category, open_front=name == "open")["M"]
                                  .design_params["specification"]["path"]).read_text())["pattern"] for name in ("closed", "open"))
    assert opened["panels"] == closed["panels"]
    assert len(closed["stitches"]) - len(opened["stitches"]) == front_seams

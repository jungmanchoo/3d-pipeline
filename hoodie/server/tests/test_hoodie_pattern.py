"""US-M02: hoodie flat round trip through the real GarmentCode CLI (docs/specs/motion-fit.md)."""
import json
import math
import shutil

import pytest

from wedit.drape import pattern
from wedit.measure.flat_pattern import FlatPatternError, measure_flat
from wedit.sizechart.items import normalize_chart

# the user's size chart: A total length, B shoulder, C half chest, D sleeve (cm)
RAW = {
    "L": {"총장": 72, "어깨": 66, "가슴단면": 66, "소매길이": 60},
    "XL": {"총장": 75.5, "어깨": 68, "가슴단면": 68, "소매길이": 62},
    "XXL": {"총장": 79, "어깨": 70, "가슴단면": 70, "소매길이": 64},
}
EXPECTED = {"L": (72.0, 66.0, 66.0, 60.0), "XL": (75.5, 68.0, 68.0, 62.0), "XXL": (79.0, 70.0, 70.0, 64.0)}


def test_unknown_garment_is_refused():
    with pytest.raises(FlatPatternError, match="unknown garment"):
        measure_flat({}, "cape")


@pytest.mark.gpu  # needs the wedit-gc calculator env
def test_flat_dimensions_match_the_chart():
    out = pattern.ROOT / "artifacts/test-pattern-hoodie"
    shutil.rmtree(out, ignore_errors=True)
    specs = pattern.make_patterns(normalize_chart(RAW, "hps", garment="hoodie"), out, "hoodie")
    assert set(specs) == set(EXPECTED)
    for size, (a, b, c, d) in EXPECTED.items():
        assert (specs[size].pattern_id, specs[size].garment) == (f"hoodie-{size}", "hoodie")
        spec = json.loads((out / size / f"hoodie-{size}_specification.json").read_text())
        panels = spec["pattern"]["panels"]
        assert {n for n in panels if "Hood_" in n} == {"Hood_right", "Hood_left"}
        for name in ("Hood_right", "Hood_left"):  # hood up (D-31): spans the head from behind to the face
            hood = panels[name]
            turn = math.radians(hood["rotation"][1])  # the hood panel is rotated about y only
            z = [hood["translation"][2] - x * math.sin(turn) for x, _ in hood["vertices"]]
            assert min(z) == pytest.approx(-11.0, abs=0.5) and max(z) > 12, (size, name)  # set back 16 cm: max -2.8
        flat = measure_flat(spec, "hoodie")
        chest_half = [v / 2 for v in flat["chest_circumference"]]
        for values, want in ((flat["total_length"], a), (flat["shoulder_width"], b), (chest_half, c),
                             (flat["sleeve_length"], d)):
            for value in values:  # every front/back, left/right instance
                assert abs(value - want) <= 1.0, (size, want, value)
        # C read off the raw panel, independently of measure_flat
        xs = [x for x, _ in panels["right_ftorso"]["vertices"]]
        assert abs((max(xs) - min(xs)) * 2 - c) <= 1.0


@pytest.mark.gpu
def test_length_too_short_for_the_armhole_is_refused():
    raw = {"L": RAW["L"] | {"총장": 50, "가슴단면": 90}}  # both inside the accepted ranges
    with pytest.raises(pattern.PatternError, match="too short"):
        pattern.make_patterns(normalize_chart(raw, "hps", garment="hoodie"),
                              pattern.ROOT / "artifacts/test-pattern-hoodie-bad", "hoodie")

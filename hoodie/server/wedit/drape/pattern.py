"""Size chart -> PatternSpec per size, via the GarmentCode CLI in its own env (docs/specs/pattern-inversion.md).

    uv run python -m wedit.drape.pattern <chart.json>   # {"length_reference", "raw"[, "garment"]} as in tests/fixtures
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from ..measure.flat_pattern import measure_flat, worst
from ..schema import FileRef, MaterialBundle, PatternSpec
from ..sizechart.items import LengthReference, NormalizedChart, SizeChartError, normalize_chart

ROOT = Path(__file__).resolve().parents[3]
CLI = "calculators/garmentcode/pattern.py"
# garment -> the files of its pattern code, the CLI first. New garments get their own CLI: a changed pattern.py is a new
# registration of every hoodie and pants (live_register.registration_hash)
TOPS = ("sweatshirt", "zipup", "shirt", "jacket")  # calculators/garmentcode/tops.py
PROGRAM_FILES = {"tshirt": ("pattern.py",), "hoodie": ("pattern.py", "hoodie.py"), "pants": ("pattern.py", "pants.py"),
                 **{top: ("tops.py", "hoodie.py", "pattern.py") for top in TOPS}}
REFERENCE = "calculators/garmentcode/reference_body.yaml"
ITEMS = ("total_length", "shoulder_width", "chest_circumference", "sleeve_length")
PANTS_ITEMS = ("waist_circumference", "hip_circumference", "front_rise", "back_rise", "thigh_circumference",
               "hem_circumference", "total_length")
GARMENT_ITEMS = {"tshirt": ITEMS, "hoodie": ITEMS, "pants": PANTS_ITEMS, **{top: ITEMS for top in TOPS}}
# P-3; hoodie: docs/specs/motion-fit.md; pants.md
GATE_CM = {"tshirt": 0.5, "hoodie": 1.0, "pants": 0.1, **{top: 0.5 for top in TOPS}}
PREFIX = {"tshirt": "tee", "hoodie": "hoodie", "pants": "pants", **{top: top for top in TOPS}}  # <prefix>-<size>
# shorts and skirt (docs/specs/more-garments.md "Bottoms"): each its own CLI, which loads pattern.py and pants.py
SKIRT_ITEMS = ("waist_circumference", "hip_circumference", "hem_circumference", "total_length")
for _kind, _items in (("shorts", PANTS_ITEMS), ("skirt", SKIRT_ITEMS)):
    PROGRAM_FILES[_kind] = (f"{_kind}.py", "pattern.py", "pants.py")
    GARMENT_ITEMS[_kind], GATE_CM[_kind], PREFIX[_kind] = _items, 0.1, _kind
PROGRAM_FILES["dress"] = PROGRAM_FILES["shirt"]
GARMENT_ITEMS["dress"], GATE_CM["dress"], PREFIX["dress"] = (*ITEMS, "hem_circumference"), 0.5, "dress"
# 3e: the material block of GarmentCodeRC assets/Sim_props/default_sim_props.yaml (docs/specs/contracts.md)
COTTON = {
    "garment_tri_ka": 10000.0,
    "garment_edge_ke": 1.0,
    "garment_tri_ke": 10000.0,
    "spring_ke": 50000.0,
    "garment_edge_kd": 10.0,
    "garment_tri_kd": 1.0,
    "spring_kd": 10.0,
    "fabric_density": 1.0,
    "fabric_thickness": 0.1,
    "fabric_friction": 0.5,
}


class PatternError(RuntimeError):
    pass


def _run_cli(request: Path, out: Path) -> None:
    cli = (ROOT / CLI).with_name(PROGRAM_FILES[json.loads(request.read_text())["garment"]][0])
    python = os.environ.get("WEDIT_GC_PYTHON") or str(Path.home() / "anaconda3/envs/wedit-gc/bin/python")
    if not Path(python).is_file():
        raise PatternError(f"GarmentCode env python not found: {python} (set WEDIT_GC_PYTHON)")
    run = subprocess.run(
        [python, str(cli), "--request", str(request), "--out", str(out)],
        capture_output=True, text=True, timeout=600,
    )
    if run.returncode:
        raise PatternError(f"pattern CLI failed ({run.returncode}): {run.stderr.strip()[-1000:]}")


def _ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def check_chart(chart: NormalizedChart, garment: str) -> None:
    if chart.length_reference is not LengthReference.HPS:
        raise SizeChartError("patterns need total_length measured from the HPS; back_neck is not supported")
    for size, items in chart.sizes.items():
        missing = [k for k in GARMENT_ITEMS[garment] if k not in items]
        if missing:
            raise SizeChartError(f"size {size}: a {garment} pattern needs {missing}")


def make_patterns(chart: NormalizedChart, out: Path, garment: str = "tshirt",
                  pleats_per_side: int = 1, hood: bool = False, open_front: bool = False) -> dict[str, PatternSpec]:
    """Writes out/<size>/pattern_spec.json next to the GarmentCode specification; `out` must be in the repo."""
    if garment not in GATE_CM:
        raise PatternError(f"unknown garment {garment!r}")
    out = out.resolve()
    if not out.is_relative_to(ROOT):
        raise PatternError(f"output must be inside the repo: {out}")
    check_chart(chart, garment)

    out.mkdir(parents=True, exist_ok=True)
    for size in chart.sizes:
        (out / size / "pattern_spec.json").unlink(missing_ok=True)  # never leave a stale spec after a failure
    request = out / "request.json"
    items_of = GARMENT_ITEMS[garment]
    sizes = {s: {k: v[k] for k in items_of} for s, v in chart.sizes.items()}
    pleats = {"pleats_per_side": pleats_per_side} if garment in ("pants", "shorts") else {}
    hooded = {"hood": hood} if garment == "zipup" else {}
    opened = {"open": True} if open_front else {}  # only tops.py takes it, for what can be worn open
    if open_front and "tops.py" not in PROGRAM_FILES[garment]:
        raise PatternError(f"a {garment} cannot be worn open")
    request.write_text(json.dumps({"garment": garment, "sizes": sizes, **pleats, **hooded, **opened}))
    _run_cli(request, out)

    results = json.loads((out / "result.json").read_text())["sizes"]
    reference = FileRef(path=REFERENCE, sha256=hashlib.sha256((ROOT / REFERENCE).read_bytes()).hexdigest())
    specs = {}
    for size, items in chart.sizes.items():
        result = results[size]
        target = {k: items[k] for k in items_of}
        flat = worst(measure_flat(json.loads((out / result["specification"]).read_text()), garment), target)
        off = {k: round(flat[k] - target[k], 2) for k in items_of if abs(flat[k] - target[k]) > GATE_CM[garment]}
        if off:
            raise PatternError(f"size {size}: flat panels miss the chart by more than {GATE_CM[garment]} cm: {off}")
        specs[size] = PatternSpec(
            pattern_id=f"{PREFIX[garment]}-{size}",
            garment=garment,
            size=size,
            chart_items_cm=items,
            reference_body=reference,
            # the specification is what gets draped; its FileRef here puts it into the job hash
            design_params={"design": result["design"], "body_overrides": result["body_overrides"],
                           "specification": _ref(out / result["specification"]),
                           **{k: result[k] for k in ("suspect",) if k in result}},
            resolution_cm=1.0,
            material=MaterialBundle(name="cotton", params=COTTON),
        )
    for size, spec in specs.items():
        (out / size / "pattern_spec.json").write_text(spec.model_dump_json(indent=2))
    return specs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chart", type=Path)
    ap.add_argument("--out", type=Path, help="default artifacts/patterns/<chart stem>")
    args = ap.parse_args()
    data = json.loads(args.chart.read_text())
    garment = data.get("garment", "tshirt")
    chart = normalize_chart(data.get("raw"), data.get("length_reference", "hps"), garment=garment)
    out = args.out or ROOT / "artifacts/patterns" / args.chart.stem
    for size, spec in make_patterns(chart, out, garment).items():
        specification = ROOT / spec.design_params["specification"]["path"]
        flat = worst(measure_flat(json.loads(specification.read_text()), garment), spec.chart_items_cm)
        ignored = sorted(set(spec.chart_items_cm) - set(GARMENT_ITEMS[garment]))
        print(size, {k: f"{spec.chart_items_cm[k]} -> {flat[k]:.3f}" for k in GARMENT_ITEMS[garment]},
              *([f"ignored={ignored}"] if ignored else []))


if __name__ == "__main__":
    main()

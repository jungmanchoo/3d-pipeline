# usage: <wedit-gc python> calculators/garmentcode/pattern.py --request req.json --out DIR
"""Solve GarmentCode T-shirt parameters so the flat panels equal the chart (docs/specs/pattern-inversion.md);
a hoodie ({"garment": "hoodie"} in the request) takes its panel dimensions straight from the chart (hoodie.py),
as do pants ({"garment": "pants", "pleats_per_side": 1}; pants.py, docs/specs/pants.md).

Runs in the wedit-gc env. The body is the fixed reference file, never a user's body.
"""
import argparse
import copy
import importlib.util
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GC = ROOT / "third_party/GarmentCodeRC"
REFERENCE = Path(__file__).with_name("reference_body.yaml")
ITEMS = ("total_length", "shoulder_width", "chest_circumference", "sleeve_length")
TOLERANCE_CM = 0.05
PANTS_GATE_CM = 0.1
MAX_ROUNDS = 20
MIN_ARMHOLE_CM = 1.0
# The chart has no sleeve opening. The template value 0.5 gives a 9.5 cm flat opening (19 cm around), tighter than an
# upper arm; 1.0 gives about 19 cm flat, a usual tee (docs/specs/drape.md "Sleeve opening").
SLEEVE_END_WIDTH = 1.0


def load_measure():
    # by path: the wedit package (and its numpy/torch imports) is not installed in this env
    path = ROOT / "server/wedit/measure/flat_pattern.py"
    spec = importlib.util.spec_from_file_location("flat_pattern", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_request(path):
    request = json.loads(Path(path).read_text())
    garment = request.get("garment", "tshirt")
    if garment not in ("tshirt", "hoodie", "pants"):
        raise ValueError(f"unknown garment {garment!r}")
    sizes = request.get("sizes")
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("request has no sizes")
    for size, items in sizes.items():
        if not re.fullmatch(r"[\w+-]+", size):
            raise ValueError(f"size label {size!r} cannot be used as a file name")
        if garment == "pants":
            import pants

            pants.dimensions(items, request.get("pleats_per_side", 1))  # checks every value
            continue
        for item in ITEMS:
            v = items.get(item)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"size {size}: {item} must be a positive number, got {v!r}")
    return garment, sizes, request.get("pleats_per_side", 1)


def solve_pants(size, target, out, pleats):
    from assets.bodies.body_params import BodyParameters
    import pants

    garment = pants.Pants(f"pants-{size}", BodyParameters(str(REFERENCE)), target, pleats)
    pattern = garment.assembly()
    measure = load_measure()
    flat = measure.measure_flat(pattern.spec, "pants")
    off = {k: [round(v, 3) for v in values] for k, values in flat.items()
           if any(abs(v - target[k]) > PANTS_GATE_CM for v in values)}
    if off:
        raise ValueError(f"size {size}: flat panels miss the chart by more than {PANTS_GATE_CM} cm: {off}")
    if garment.is_self_intersecting():
        raise ValueError(f"size {size}: a panel is self-intersecting")
    return finish(size, "pants", pattern, out, {
        "design": {"pleats_per_side": pleats,
                   **{name: getattr(pants, name) for name in dir(pants) if name.endswith("_CM")}},
        "body_overrides": {},
        "flat_cm": {k: round(v, 3) for k, v in measure.worst(flat, target).items()},
        "suspect": pants.SUSPECT,
        "rounds": 0,
    })


def solve_hoodie(size, target, out):
    from assets.bodies.body_params import BodyParameters
    import hoodie

    garment = hoodie.Hoodie(f"hoodie-{size}", BodyParameters(str(REFERENCE)), target)
    pattern = garment.assembly()
    measure = load_measure()
    flat = measure.measure_flat(pattern.spec, "hoodie")
    if garment.is_self_intersecting():
        raise ValueError(f"size {size}: a panel is self-intersecting")
    return finish(size, "hoodie", pattern, out, {
        "design": {name: getattr(hoodie, name) for name in dir(hoodie) if name.isupper() and name != "R"},
        "body_overrides": {},
        "flat_cm": {k: round(v, 3) for k, v in measure.worst(flat, target).items()},
        "rounds": 0,
    })


def finish(size, prefix, pattern, out, result):
    folder = out / size
    folder.mkdir(parents=True, exist_ok=True)
    pattern.serialize(folder, to_subfolder=False, with_3d=False, with_text=False, view_ids=False)
    return {"specification": f"{size}/{prefix}-{size}_specification.json", **result}


def solve(size, target, out):
    import yaml
    from assets.bodies.body_params import BodyParameters
    from assets.garment_programs.meta_garment import MetaGarment

    measure = load_measure()
    design = yaml.safe_load((GC / "assets/design_params/t-shirt.yaml").read_text())["design"]
    design["shirt"]["flare"]["v"] = 1.0
    design["sleeve"]["end_width"]["v"] = SLEEVE_END_WIDTH
    body = BodyParameters(str(REFERENCE))
    shoulder_w = target["shoulder_width"] + 2
    design["shirt"]["width"]["v"] = target["chest_circumference"] / body["bust"]

    back_half = target["chest_circumference"] * body["back_width"] / 2 / body["bust"]
    if target["shoulder_width"] / 2 > back_half - MIN_ARMHOLE_CM:
        raise ValueError(
            f"size {size}: shoulder_width {target['shoulder_width']} leaves no armhole for chest "
            f"{target['chest_circumference']} (limit {2 * (back_half - MIN_ARMHOLE_CM):.1f} cm)"
        )

    for rounds in range(1, MAX_ROUNDS + 1):
        body["shoulder_w"] = shoulder_w
        garment = MetaGarment(f"tee-{size}", body, copy.deepcopy(design))
        pattern = garment.assembly()
        flat = measure.measure_flat(pattern.spec)
        error = {k: target[k] - sum(v) / len(v) for k, v in flat.items()}
        # Stop on the mean: front/back panels can differ by ~0.1 cm in length, which no param closes;
        # the per-instance 0.5 cm gate is re-checked by server/wedit/drape/pattern.py.
        if max(abs(e) for e in error.values()) <= TOLERANCE_CM:
            break
        design["shirt"]["width"]["v"] += error["chest_circumference"] / body["bust"]
        design["shirt"]["length"]["v"] += error["total_length"] / body["waist_line"]
        design["sleeve"]["length"]["v"] += error["sleeve_length"] / body["arm_length"]
        shoulder_w += error["shoulder_width"]
    else:
        raise ValueError(f"size {size}: not converged after {MAX_ROUNDS} rounds, errors {error}")
    if garment.is_self_intersecting():
        raise ValueError(f"size {size}: a panel is self-intersecting")

    return finish(size, "tee", pattern, out, {
        "design": design,
        "body_overrides": {"shoulder_w": shoulder_w},
        "flat_cm": {k: round(v, 3) for k, v in measure.worst(flat, target).items()},
        "rounds": rounds,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(GC))
    try:
        garment, sizes, pleats = read_request(args.request)
        out = args.out.resolve()
        with ProcessPoolExecutor(max_workers=min(len(sizes), 4)) as pool:  # sizes are independent
            make = {"tshirt": solve, "hoodie": solve_hoodie, "pants": partial(solve_pants, pleats=pleats)}[garment]
            results = dict(zip(sizes, pool.map(make, sizes, sizes.values(), [out] * len(sizes))))
    except ValueError as e:
        sys.exit(f"pattern: {e}")
    (out / "result.json").write_text(json.dumps({"sizes": results}, indent=1))
    for size, r in results.items():
        print(size, r["flat_cm"], f"rounds={r['rounds']}")


if __name__ == "__main__":
    main()

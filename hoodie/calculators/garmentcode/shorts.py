# usage: <wedit-gc python> calculators/garmentcode/shorts.py --request req.json --out DIR
"""Shorts at size-chart cm (docs/specs/more-garments.md "Bottoms"): the pants of pants.py with a shorter leg, so the
same items, panel names, waistband and pleats. The request and result.json are those of pattern.py.

`dimensions` is pure; a solve needs the wedit-gc env.
"""
import argparse
import importlib.util
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# a private copy of pants.py: its `dimensions`, which `Pants` calls, is replaced below. pants.py itself stays as it is
pants = _load("shorts_base", HERE / "pants.py")
_long = pants.dimensions

LENGTH_RANGE = (30, 75)  # band top to hem, cm
MIN_INSEAM_CM = 2.0  # the crotch point above the hem
EXTRA_CM = 40.0  # pants.py draws a leg this much longer (it refuses a short one), then the hem is moved up to the knee


def dimensions(items, pleats=1):
    """pants.dimensions for a short leg. The pants are built down from the waist, so a shorter pair is a longer one with
    cm taken out above the hem: every height but the hem's moves down by EXTRA_CM, and no width changes."""
    length = items.get("total_length")
    low, high = LENGTH_RANGE
    if isinstance(length, bool) or not isinstance(length, (int, float)) or not low <= length <= high:  # NaN and inf too
        raise ValueError(f"total_length must be a number in {low}-{high} cm, got {length!r}")
    d = _long(dict(items, total_length=length + EXTRA_CM), pleats)

    def down(point):
        return point[0], point[1] - EXTRA_CM

    for key in ("y_top", "y_crotch", "y_back"):
        d[key] -= EXTRA_CM
    for face in "fb":
        p = d[face]
        d[face] = dict(p, crotch=[down(q) for q in p["crotch"]], top_centre=down(p["top_centre"]),
                       top_side=down(p["top_side"]), side=[down(q) for q in p["side"]])
    if d["y_crotch"] < MIN_INSEAM_CM:
        raise ValueError(f"front_rise {items['front_rise']} and total_length {length} leave no leg")
    return d


pants.dimensions = dimensions


def read_request(path):
    request = json.loads(Path(path).read_text())
    if request.get("garment") != "shorts":
        raise ValueError(f"not a shorts request: garment {request.get('garment')!r}")
    sizes = request.get("sizes")
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("request has no sizes")
    pleats = request.get("pleats_per_side", 1)
    for size, items in sizes.items():
        if not re.fullmatch(r"[\w+-]+", size):
            raise ValueError(f"size label {size!r} cannot be used as a file name")
        if not isinstance(items, dict):
            raise ValueError(f"size {size}: items must be an object")
        dimensions(items, pleats)  # checks every value
    return sizes, pleats


def solve(size, target, out, pleats):
    pattern_cli = _load("pattern_cli", HERE / "pattern.py")
    from assets.bodies.body_params import BodyParameters

    garment = pants.Pants(f"shorts-{size}", BodyParameters(str(pattern_cli.REFERENCE)), target, pleats)
    pattern = garment.assembly()
    measure = pattern_cli.load_measure()
    flat = measure.measure_flat(pattern.spec, "shorts")
    off = {k: [round(v, 3) for v in values] for k, values in flat.items()
           if any(abs(v - target[k]) > pattern_cli.PANTS_GATE_CM for v in values)}
    if off:
        raise ValueError(f"size {size}: flat panels miss the chart by more than {pattern_cli.PANTS_GATE_CM} cm: {off}")
    if garment.is_self_intersecting():
        raise ValueError(f"size {size}: a panel is self-intersecting")
    return pattern_cli.finish(size, "shorts", pattern, out, {
        "design": {"pleats_per_side": pleats,
                   **{name: getattr(pants, name) for name in dir(pants) if name.endswith("_CM")}},
        "body_overrides": {},
        "flat_cm": {k: round(v, 3) for k, v in measure.worst(flat, target).items()},
        "rounds": 0,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(HERE.parents[1] / "third_party/GarmentCodeRC"))
    try:
        sizes, pleats = read_request(args.request)
        out = args.out.resolve()
        with ProcessPoolExecutor(max_workers=min(len(sizes), 4)) as pool:  # sizes are independent
            results = dict(zip(sizes, pool.map(partial(solve, out=out, pleats=pleats), sizes, sizes.values())))
    except ValueError as e:
        sys.exit(f"pattern: {e}")
    (out / "result.json").write_text(json.dumps({"sizes": results}, indent=1))
    for size, r in results.items():
        print(size, r["flat_cm"])


if __name__ == "__main__":
    main()

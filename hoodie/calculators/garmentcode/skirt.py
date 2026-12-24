# usage: <wedit-gc python> calculators/garmentcode/skirt.py --request req.json --out DIR
"""Skirt with an elastic waistband at size-chart cm (docs/specs/more-garments.md "Bottoms"): a front and a back panel
per side, sewn at the centre and the sides, under the four band panels of pants.py. The request and result.json are
those of pattern.py.

`dimensions` is pure; `Skirt` needs GarmentCodeRC on sys.path. Items are full circumferences and lengths in cm.
"""
import argparse
import importlib.util
import json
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


pants = _load("skirt_base", HERE / "pants.py")  # the waistband, placement and panel construction of the pants

# item -> accepted range (cm)
RANGES = {
    "waist_circumference": (50, 130),
    "hip_circumference": (70, 180),
    "hem_circumference": (60, 300),
    "total_length": (30, 120),  # band top to hem
}
HIP_BELOW_TOP_CM = 20.0  # fixed design choice: where the hip width is defined, under the band top (measure_flat too)


def dimensions(items):
    """Panel points of the right half (centre x = 0, hem y = 0); front and back are the same."""
    for key, (low, high) in RANGES.items():
        v = items.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:  # NaN and inf fail too
            raise ValueError(f"{key} must be a number in {low}-{high} cm, got {v!r}")
    waist, hip, hem, length = (float(items[key]) for key in RANGES)
    if hip < waist:  # the elastic only gathers
        raise ValueError(f"hip_circumference {hip} is smaller than waist_circumference {waist}")
    y_top = length - pants.BAND_CM
    y_hip = length - HIP_BELOW_TOP_CM
    centre = -pants.CENTRE_GAP_CM
    side = centre - hip / 4
    return {"quarter_waist": waist / 4, "y_top": y_top, "y_hip": y_hip,
            # the outline: hem (outside, inside), centre seam up, the top edge, the side seam down
            "points": [(centre - hem / 4, 0.0), (centre, 0.0), (centre, y_top), (side, y_top), (side, y_hip)]}


def Skirt(name, body, items):
    """The garment as a pygarment Component; `body` is the fixed reference body (only its waist level is used)."""
    import pygarment as pyg

    d = dimensions(items)
    lift = body["height"] - body["head_l"] - body["waist_line"] - (d["y_top"] + pants.BAND_CM)

    def half(side):
        comp = pyg.Component(side)
        parts = {}
        for face, z in (("f", pants.FRONT_Z_CM), ("b", pants.BACK_Z_CM)):
            panel, edges = pants._panel(f"{side}_skirt_{face}", d["points"])
            band, band_seams = pants._band(f"{side}_band_{face}", d["points"][3], d["points"][2], [d["quarter_waist"]])
            panel.set_panel_label("leg")
            band.set_panel_label("body")
            for one, attr in ((panel, f"skirt_{face}"), (band, f"band_{face}")):
                one.translate_by([0, lift, z])
                setattr(comp, attr, one)
            parts[face] = panel, edges, band, band_seams
        (front, f, band_f, bf), (back, b, band_b, bb) = parts["f"], parts["b"]
        rules = [(pyg.Interface(panel, edges[2]), pyg.Interface(band, seams["bottom"][0]))
                 for panel, edges, band, seams in parts.values()]
        rules += [(pyg.Interface(front, f[i]), pyg.Interface(back, b[i])) for i in (3, 4)]  # the side seam
        rules.append((pyg.Interface(band_f, bf["side"]), pyg.Interface(band_b, bb["side"])))
        comp.stitching_rules = pyg.Stitches(*rules)
        return comp, {face: [(panel, edges[1]), (band, seams["centre"])]
                      for face, (panel, edges, band, seams) in parts.items()}

    garment = pyg.Component(name)
    garment.right, right = half("right")
    garment.left, left = half("left")
    garment.left.mirror()
    garment.stitching_rules = pyg.Stitches(*(
        (pyg.Interface(pa, a), pyg.Interface(pb, b)) for face in "fb" for (pa, a), (pb, b) in zip(right[face], left[face])))
    return garment


def read_request(path):
    request = json.loads(Path(path).read_text())
    if request.get("garment") != "skirt":
        raise ValueError(f"not a skirt request: garment {request.get('garment')!r}")
    sizes = request.get("sizes")
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("request has no sizes")
    for size, items in sizes.items():
        if not re.fullmatch(r"[\w+-]+", size):
            raise ValueError(f"size label {size!r} cannot be used as a file name")
        if not isinstance(items, dict):
            raise ValueError(f"size {size}: items must be an object")
        dimensions(items)  # checks every value
    return sizes


def solve(size, target, out):
    pattern_cli = _load("pattern_cli", HERE / "pattern.py")
    from assets.bodies.body_params import BodyParameters

    garment = Skirt(f"skirt-{size}", BodyParameters(str(pattern_cli.REFERENCE)), target)
    pattern = garment.assembly()
    measure = pattern_cli.load_measure()
    flat = measure.measure_flat(pattern.spec, "skirt")
    off = {k: [round(v, 3) for v in values] for k, values in flat.items()
           if any(abs(v - target[k]) > pattern_cli.PANTS_GATE_CM for v in values)}
    if off:
        raise ValueError(f"size {size}: flat panels miss the chart by more than {pattern_cli.PANTS_GATE_CM} cm: {off}")
    if garment.is_self_intersecting():
        raise ValueError(f"size {size}: a panel is self-intersecting")
    return pattern_cli.finish(size, "skirt", pattern, out, {
        "design": {"HIP_BELOW_TOP_CM": HIP_BELOW_TOP_CM, "BAND_CM": pants.BAND_CM},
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
        sizes = read_request(args.request)
        out = args.out.resolve()
        with ProcessPoolExecutor(max_workers=min(len(sizes), 4)) as pool:  # sizes are independent
            results = dict(zip(sizes, pool.map(partial(solve, out=out), sizes, sizes.values())))
    except ValueError as e:
        sys.exit(f"pattern: {e}")
    (out / "result.json").write_text(json.dumps({"sizes": results}, indent=1))
    for size, r in results.items():
        print(size, r["flat_cm"])


if __name__ == "__main__":
    main()

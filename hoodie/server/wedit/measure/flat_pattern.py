"""Flat-panel dimensions of a GarmentCode top, pants, shorts or skirt specification (docs/specs/pattern-inversion.md,
motion-fit.md, pants.md).

Stdlib only and Python 3.9 compatible: calculators/garmentcode/pattern.py loads this file by path.
"""
from __future__ import annotations

import math

SIDES = ("left", "right")
FACES = ("f", "b")
HIP_ABOVE_CROTCH_CM = 5.0  # pants hip line (docs/specs/pants.md); calculators/garmentcode/pants.py draws to it
HIP_BELOW_TOP_CM = 20.0  # skirt hip line, under the waistband top; calculators/garmentcode/skirt.py draws to it


class FlatPatternError(ValueError):
    pass


def _world(panel: dict) -> list:
    if any(abs(r) > 1e-6 for r in panel["rotation"]):
        raise FlatPatternError("torso panel is rotated; x widths would be wrong")
    tx = panel["translation"][0]
    return [(x + tx, y) for x, y in panel["vertices"]]


def _seams(pattern: dict, first: str, second: str, count: int | None = 2) -> list:
    """Vertex-index pairs, on panel `first`, of the edges stitched to panel `second`."""
    out = []
    for stitch in pattern["stitches"]:
        a, b = stitch[0], stitch[1]
        for mine, other in ((a, b), (b, a)):
            if mine["panel"] == first and other["panel"] == second:
                out.append(pattern["panels"][first]["edges"][mine["edge"]]["endpoints"])
    if not out or count is not None and len(out) != count:
        raise FlatPatternError(f"expected {count or 'some'} seams between {first} and {second}, found {len(out)}")
    return out


def measure_flat(spec: dict, garment: str = "tshirt") -> dict:
    """item -> every flat instance in cm (front/back, left/right); chest is one summed value."""
    if garment not in ("tshirt", "hoodie", "pants", "sweatshirt", "zipup", "shirt", "jacket", "dress", "shorts", "skirt"):
        raise FlatPatternError(f"unknown garment {garment!r}")
    if spec.get("properties", {}).get("units_in_meter") != 100:
        raise FlatPatternError("specification is not in cm (units_in_meter != 100)")
    pattern = spec["pattern"]
    panels = pattern["panels"]
    if garment in ("pants", "shorts"):  # shorts are the pants with a shorter leg
        return _measure_pants(pattern)
    if garment == "skirt":
        return _measure_skirt(pattern)
    cuffed = garment not in ("tshirt", "dress")
    banded = garment in ("hoodie", "sweatshirt", "zipup")  # a hem band below the torso panels
    kinds = ["{s}_{f}torso", "{s}_sleeve_{f}"]
    kinds += (["{s}_hem_{f}"] if banded else []) + (["{s}_cuff_{f}"] if cuffed else [])
    names = [kind.format(s=s, f=f) for kind in kinds for s in SIDES for f in FACES]
    missing = [n for n in names if n not in panels]
    if missing:
        raise FlatPatternError(f"missing panels: {missing}")

    lengths, shoulders, sleeves, chest, hem = [], [], [], 0.0, 0.0
    for face in FACES:
        points = []
        for side in SIDES:
            name, other = f"{side}_{face}torso", f"{side}_{'b' if face == 'f' else 'f'}torso"
            v = _world(panels[name])
            hps = max(range(len(v)), key=lambda i: v[i][1])
            band = 0.0
            if banded:  # A is measured to the lower edge of the hem band
                _seams(pattern, name, f"{side}_hem_{face}", count=1)
                ys = [y for _, y in panels[f"{side}_hem_{face}"]["vertices"]]
                band = max(ys) - min(ys)
            lengths.append(v[hps][1] - min(y for _, y in v) + band)
            seams = _seams(pattern, name, other)
            shoulder = [e for e in seams if hps in e]
            if len(shoulder) != 1:
                raise FlatPatternError(f"{name}: cannot tell the shoulder seam from the side seam")
            points.append(v[shoulder[0][0] if shoulder[0][1] == hps else shoulder[0][1]])
            flank = next(e for e in seams if hps not in e)
            underarm = max((v[i] for i in flank), key=lambda p: p[1])
            if not any(abs(x) < 0.01 for x, _ in v):
                raise FlatPatternError(f"{name}: no centre line at x = 0")
            chest += abs(underarm[0])
            hem += abs(min((v[i] for i in flank), key=lambda p: p[1])[0])
        shoulders.append(math.dist(points[0], points[1]))

    for side in SIDES:
        for face in FACES:
            name, other = f"{side}_sleeve_{face}", f"{side}_sleeve_{'b' if face == 'f' else 'f'}"
            v = panels[name]["vertices"]
            seams = _seams(pattern, name, other)
            if garment == "tshirt":
                sleeves.append(max(math.dist(v[i], v[j]) for i, j in seams))
                continue
            # D: along the top seam (the higher one, from the shoulder point) plus the cuff band
            top = max(seams, key=lambda e: v[e[0]][1] + v[e[1]][1])
            if not cuffed:
                sleeves.append(math.dist(v[top[0]], v[top[1]]))
                continue
            cuff, far = f"{side}_cuff_{face}", f"{side}_cuff_{'b' if face == 'f' else 'f'}"
            _seams(pattern, name, cuff, count=1)
            c = panels[cuff]["vertices"]
            band = max(math.dist(c[i], c[j]) for i, j in _seams(pattern, cuff, far))
            sleeves.append(math.dist(v[top[0]], v[top[1]]) + band)

    return {
        "total_length": lengths,
        "shoulder_width": shoulders,
        "chest_circumference": [chest],
        "sleeve_length": sleeves,
        **({"hem_circumference": [hem]} if garment == "dress" else {}),
    }


def _width(vertices: list, y: float) -> float:
    """Extent of the panel outline on the horizontal line at height y."""
    xs = []
    for (x0, y0), (x1, y1) in zip(vertices, vertices[1:] + vertices[:1]):
        if min(y0, y1) - 1e-6 <= y <= max(y0, y1) + 1e-6:
            xs += [x0, x1] if abs(y1 - y0) < 1e-6 else [x0 + (x1 - x0) * (y - y0) / (y1 - y0)]
    if not xs:
        raise FlatPatternError(f"no panel width at height {y:.2f}")
    return max(xs) - min(xs)


def _measure_pants(pattern: dict) -> dict:
    panels = pattern["panels"]
    names = [f"{s}_{kind}_{f}" for kind in ("pant", "band") for s in SIDES for f in FACES]
    missing = [n for n in names if n not in panels]
    if missing:
        raise FlatPatternError(f"missing panels: {missing}")
    if any("curvature" in e for n in names for e in panels[n]["edges"]):
        raise FlatPatternError("pants panels must have straight edges")

    def lengths(name, other, count=None):
        v = panels[name]["vertices"]
        return [math.dist(v[i], v[j]) for i, j in _seams(pattern, name, other, count)]

    waist = hip = 0.0
    rises = {"f": [], "b": []}
    thighs, hems, totals = [], [], []
    for side, opposite in zip(SIDES, SIDES[::-1]):
        thigh = hem = 0.0
        for face in FACES:
            leg, band = f"{side}_pant_{face}", f"{side}_band_{face}"
            v = panels[leg]["vertices"]
            waist += sum(lengths(band, leg))
            height = lengths(band, f"{side}_band_{'b' if face == 'f' else 'f'}", 1)[0]
            centre = _seams(pattern, leg, f"{opposite}_pant_{face}", count=None)
            rises[face].append(lengths(band, f"{opposite}_band_{face}", 1)[0]
                               + sum(math.dist(v[i], v[j]) for i, j in centre))
            crotch = min(v[i][1] for e in centre for i in e)
            hip += _width(v, crotch + HIP_ABOVE_CROTCH_CM)
            thigh += _width(v, crotch)
            low = min(y for _, y in v)
            hem += _width(v, low)
            side_seam = _seams(pattern, leg, f"{side}_pant_{'b' if face == 'f' else 'f'}", count=None)
            totals.append(height + max(v[i][1] for e in side_seam for i in e) - low)
        thighs.append(thigh)
        hems.append(hem)

    return {
        "waist_circumference": [waist],
        "hip_circumference": [hip],
        "front_rise": rises["f"],
        "back_rise": rises["b"],
        "thigh_circumference": thighs,
        "hem_circumference": hems,
        "total_length": totals,
    }


def _measure_skirt(pattern: dict) -> dict:
    panels = pattern["panels"]
    names = [f"{s}_{kind}_{f}" for kind in ("skirt", "band") for s in SIDES for f in FACES]
    missing = [n for n in names if n not in panels]
    if missing:
        raise FlatPatternError(f"missing panels: {missing}")
    if any("curvature" in e for n in names for e in panels[n]["edges"]):
        raise FlatPatternError("skirt panels must have straight edges")

    def lengths(name, other, count=None):
        v = panels[name]["vertices"]
        return [math.dist(v[i], v[j]) for i, j in _seams(pattern, name, other, count)]

    waist = hip = hem = 0.0
    totals = []
    for side in SIDES:
        for face in FACES:
            skirt, band, far = f"{side}_skirt_{face}", f"{side}_band_{face}", "b" if face == "f" else "f"
            v = panels[skirt]["vertices"]
            waist += sum(lengths(band, skirt))
            height = lengths(band, f"{side}_band_{far}", 1)[0]
            top, low = max(y for _, y in v), min(y for _, y in v)
            hip += _width(v, top + height - HIP_BELOW_TOP_CM)
            hem += _width(v, low)
            side_seam = _seams(pattern, skirt, f"{side}_skirt_{far}", count=None)
            totals.append(height + max(v[i][1] for e in side_seam for i in e) - low)

    return {"waist_circumference": [waist], "hip_circumference": [hip], "hem_circumference": [hem], "total_length": totals}


def worst(flat: dict, target: dict) -> dict:
    """item -> the flat instance farthest from the target."""
    return {item: max(values, key=lambda v: abs(v - target[item])) for item, values in flat.items()}

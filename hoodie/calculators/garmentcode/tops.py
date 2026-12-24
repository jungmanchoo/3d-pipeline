# usage: <wedit-gc python> calculators/garmentcode/tops.py --request req.json --out DIR
"""Sweatshirt, zip-up, shirt, jacket and dress, panel dimensions straight from the size chart (docs/specs/more-garments.md).

Same contract as pattern.py: {"garment", "sizes"[, "hood": bool, zip-up only]} in, <size>/ and result.json out. One
program: the hoodie's torso and sleeves, with a hem band or a straight hem, and a hood, a rib neck band or a stand
collar. A dress is the same torso flared from the underarm to its hem, with short or long sleeves without cuffs. The
centre front is sewn (worn closed, D-84). `dimensions` is pure; the rest needs GarmentCodeRC.
"""
import argparse
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CATEGORIES = ("sweatshirt", "zipup", "shirt", "jacket", "dress")
OPENING = ("zipup", "shirt", "jacket")  # may be worn open: the centre front is then not sewn
BANDED = ("sweatshirt", "zipup")  # rib hem band; the others end in a straight hem
# item -> accepted range (cm), as server/wedit/sizechart/items.py
RANGES = {
    "total_length": (50, 100),
    "shoulder_width": (30, 90),
    "chest_circumference": (60, 180),
    "sleeve_length": (10, 90),
}
DRESS_RANGES = RANGES | {"total_length": (75, 150), "hem_circumference": (80, 300)}

# The chart gives total length (HPS -> lowest edge), shoulder, chest and sleeve (incl. cuff) only.
# Everything below is a fixed design choice, not a measured value of a garment.
SHOULDER_SLOPE_DEG = 18.0  # as hoodie.py
ARMHOLE_PER_HALF_CHEST = 0.4  # as hoodie.py
HEM_BAND_CM = 6.0  # as hoodie.py
CUFF_CM = 5.0  # as hoodie.py
SLEEVE_END_CM = 18.0  # flat sleeve width gathered into the cuff; narrower than the hoodie's 20 for fitted shoulders
DRESS_SLEEVE_TAPER = 0.006  # of the armhole, per cm of a dress sleeve: 12 % at 20 cm, a loose long sleeve at 60
SLEEVE_PLACED_AT_CM = 33.0  # initial placement only: the half shoulder that hoodie.SLEEVE_DROP_CM was tuned on
# neck opening: width, front and back drop below the HPS
NECKS = {
    "hood": (22.0, 10.0, 2.5),  # hoodie.py's
    "rib": (20.0, 9.0, 2.5),  # crew neck
    "collar": (19.0, 8.0, 2.0),
}
NECK_BAND_CM = 2.5  # visible height of the rib neck band
NECK_BAND_RATIO = 0.9  # flat band length / neckline (rib)
STAND_CM = 3.5  # stand collar of the shirt and jacket
STAND_RATIO = 0.95  # flat collar length / neckline
NECK_Z_CM = 12.0  # initial placement only


def neck_of(category, hood):
    return "hood" if hood else "collar" if category in ("shirt", "jacket") else "rib"


def dimensions(category, items, hood=False):
    """Flat dimensions of the right half (cm); ValueError for a value the program cannot use."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown garment {category!r}")
    if not isinstance(hood, bool) or (hood and category != "zipup"):
        raise ValueError(f"hood must be true or false, and true for a zipup only, got {hood!r} for a {category}")
    if not isinstance(items, dict):
        raise ValueError(f"items must be an object, got {items!r}")
    for item, (low, high) in (DRESS_RANGES if category == "dress" else RANGES).items():
        v = items.get(item)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:  # NaN fails the comparison
            raise ValueError(f"{item} must be a number in {low}-{high} cm, got {v!r}")
    neck_width = NECKS[neck_of(category, hood)][0]
    half_chest = items["chest_circumference"] / 2
    half_width, shoulder_x = half_chest / 2, items["shoulder_width"] / 2
    slope = math.tan(math.radians(SHOULDER_SLOPE_DEG))
    band = HEM_BAND_CM if category in BANDED else 0.0
    hps_y = items["total_length"] - band
    apex_y = hps_y + neck_width / 2 * slope
    shoulder_y = apex_y - shoulder_x * slope
    underarm_y = shoulder_y - ARMHOLE_PER_HALF_CHEST * half_chest
    cuff = 0.0 if category == "dress" else CUFF_CM
    sleeve = items["sleeve_length"] - cuff
    if shoulder_x < neck_width / 2 + 2:
        raise ValueError(f"shoulder_width {items['shoulder_width']} is too narrow for a {neck_width} cm neck")
    if underarm_y < 5:
        raise ValueError(f"total_length {items['total_length']} is too short for chest {2 * half_chest}")
    armhole = math.hypot(half_width - shoulder_x, shoulder_y - underarm_y)
    end = armhole * (1 - DRESS_SLEEVE_TAPER * sleeve) if category == "dress" else SLEEVE_END_CM
    if sleeve < 10 or armhole <= end:
        raise ValueError(f"sleeve_length {items['sleeve_length']} or chest {2 * half_chest} is too small for a sleeve")
    hem, hem_y = half_width, 0.0
    if category == "dress":  # an A line: the side seam is as long as the centre is high, so its corner sits higher
        hem = items["hem_circumference"] / 4
        if not half_width <= hem < half_width + underarm_y:
            raise ValueError(f"hem_circumference {items['hem_circumference']} must be at least the chest and leave a side seam")
        hem_y = underarm_y - math.sqrt(underarm_y**2 - (hem - half_width) ** 2)
    return dict(hem=hem, hem_y=hem_y, cuff=cuff, end=end, half_width=half_width, shoulder_x=shoulder_x, underarm_y=underarm_y, shoulder_y=shoulder_y,
                apex_y=apex_y, hps_y=hps_y, armhole=armhole, sleeve=sleeve, band=band)


def half(side, body, category, d, hood):
    """One side of the body (x < 0 as built; the left side is mirrored) and its centre interfaces (front, back)."""
    import pygarment as pyg
    from assets.garment_programs.collars import CircleNeckHalf, Hood2Panels
    from scipy.spatial.transform import Rotation as R

    import hoodie

    part = pyg.Component(side)  # pygarment finds the panels among its attributes
    neck = neck_of(category, hood)
    neck_width, front_drop, back_drop = NECKS[neck]
    lift = body["height"] - body["head_l"] - d["apex_y"]
    gap = hoodie.SEAM_GAP_CM
    torso = [hoodie.Torso(f"{side}_{f}torso", d["half_width"], d["shoulder_x"], d["underarm_y"], d["shoulder_y"],
                          d["apex_y"]) for f in "fb"]
    for panel in torso:  # the corner is shared by the hem and the side edge
        panel.edges[0].end[:] = [-d["hem"], d["hem_y"]]
    part.ftorso, part.btorso = torso
    part.ftorso.translate_by([0, lift, 30])
    part.btorso.translate_by([0, lift, -25])
    for panel in torso:
        panel.set_panel_label("body")

    if neck == "hood":
        part.hood = Hood2Panels(side, body, {"collar": {
            "width": {"v": neck_width}, "fc_depth": {"v": front_drop}, "bc_depth": {"v": back_drop},
            "component": {"hood_length": {"v": hoodie.HOOD_LENGTH}, "hood_depth": {"v": hoodie.HOOD_DEPTH}}}})
        part.hood.panel.name = f"Hood_{side}"
        part.hood.panel.translate_by([0, 0, -hoodie.HOOD_BACK_CM])
        part.hood.panel.set_panel_label("body")
        shapes = [part.hood.interfaces[k].edges for k in ("front_proj", "back_proj")]
    else:
        shapes = [CircleNeckHalf(drop, neck_width) for drop in (front_drop, back_drop)]
    necklines = []
    for panel, shape in zip(torso, shapes):
        _, cut = pyg.ops.cut_corner(shape, panel.interfaces["collar_corner"])
        cut.edges.propagate_label(f"{side}_collar")  # GarmentCode pins these to the neck while draping
        necklines.append(cut)

    rules = [
        (part.ftorso.interfaces["shoulder"], part.btorso.interfaces["shoulder"]),
        (part.ftorso.interfaces["outside"], part.btorso.interfaces["outside"]),
    ]
    front_in = [part.ftorso.interfaces["inside"]]
    back_in = [part.btorso.interfaces["inside"]]

    def placed(panel, label, z):
        panel.translate_by([0, 0, z])
        panel.set_panel_label(label)
        return panel

    if d["band"]:
        width = d["half_width"] * hoodie.HEM_BAND_RATIO
        hems = [placed(hoodie.Quad(f"{side}_hem_{f}", [(0, lift - d["band"] - gap), (-width, lift - d["band"] - gap),
                                                       (-width, lift - gap), (0, lift - gap)],
                                   ("low", "outside", "top", "inside")), "body", z)
                for f, z in (("f", 30), ("b", -25))]
        part.hem_f, part.hem_b = hems
        rules += [(torso[0].interfaces["bottom"], part.hem_f.interfaces["top"]),
                  (torso[1].interfaces["bottom"], part.hem_b.interfaces["top"]),
                  (part.hem_f.interfaces["outside"], part.hem_b.interfaces["outside"])]

    if neck == "hood":
        rules.append((pyg.Interface.from_multiple(*necklines), part.hood.interfaces["bottom"]))
        back_in.append(part.hood.interfaces["back"])
    else:
        # A strip around the neck: the rib band, or the stand collar of a shirt or jacket. A turned-down collar (a
        # folded stand and fall, or one flat layer) crumpled in every warm start (more-garments.md "Tops").
        height, ratio = (NECK_BAND_CM, NECK_BAND_RATIO) if neck == "rib" else (STAND_CM, STAND_RATIO)
        for f, z, cut in (("f", NECK_Z_CM, necklines[0]), ("b", -NECK_Z_CM, necklines[1])):
            low, length = lift + d["hps_y"] + gap, cut.edges.length() * ratio
            strip = placed(hoodie.Quad(f"{side}_neck_{f}", [(0, low), (-length, low), (-length, low + height),
                                                            (0, low + height)],
                                       ("bottom", "outside", "top", "inside")), "body", z)
            setattr(part, f"strip_{f}", strip)
            rules.append((cut, strip.interfaces["bottom"]))
            (front_in if f == "f" else back_in).append(strip.interfaces["inside"])
        rules.append((part.strip_f.interfaces["outside"], part.strip_b.interfaces["outside"]))

    length, end = d["sleeve"], d["end"]
    cuff0 = -length - gap
    angle = R.from_euler("XYZ", [0, 0, body["arm_pose_angle"]], degrees=True)
    # Initial placement only: hoodie.py's drop is for a 33 cm half shoulder. A narrower one starts nearer the neck,
    # where the A-pose arm is higher than the shoulder slope, so the sleeve must drop less to go around the arm.
    fall_per_cm = math.tan(math.radians(body["arm_pose_angle"])) - math.tan(math.radians(SHOULDER_SLOPE_DEG))
    drop = max(0.0, hoodie.SLEEVE_DROP_CM - (SLEEVE_PLACED_AT_CM - d["shoulder_x"]) * fall_per_cm)
    shoulder = [-d["shoulder_x"] - gap, lift + d["shoulder_y"] - drop]
    for f, z in (("f", hoodie.SLEEVE_Z_CM), ("b", -hoodie.SLEEVE_Z_CM)):
        sleeve = hoodie.Quad(f"{side}_sleeve_{f}", [(0, 0), (-length, 0), (-length, -end), (0, -d["armhole"])],
                             ("top", "end", "under", "armhole"))
        arm = {f"sleeve_{f}": sleeve}
        if d["cuff"]:
            arm[f"cuff_{f}"] = hoodie.Quad(f"{side}_cuff_{f}", [
                (cuff0, 0), (cuff0 - CUFF_CM, 0), (cuff0 - CUFF_CM, -hoodie.CUFF_WIDTH_CM),
                (cuff0, -hoodie.CUFF_WIDTH_CM)], ("top", "far", "under", "near"))
        for name, panel in arm.items():
            panel.rotate_by(angle)
            panel.translate_by([*shoulder, z])
            panel.set_panel_label("arm")
            setattr(part, name, panel)

    rules += [
        (part.ftorso.interfaces["armhole"], part.sleeve_f.interfaces["armhole"]),
        (part.btorso.interfaces["armhole"], part.sleeve_b.interfaces["armhole"]),
        (part.sleeve_f.interfaces["top"], part.sleeve_b.interfaces["top"]),
        (part.sleeve_f.interfaces["under"], part.sleeve_b.interfaces["under"]),
    ]
    if d["cuff"]:
        rules += [
            (part.sleeve_f.interfaces["end"], part.cuff_f.interfaces["near"]),
            (part.sleeve_b.interfaces["end"], part.cuff_b.interfaces["near"]),
            (part.cuff_f.interfaces["top"], part.cuff_b.interfaces["top"]),
            (part.cuff_f.interfaces["under"], part.cuff_b.interfaces["under"]),
        ]
    if d["band"]:
        front_in.append(part.hem_f.interfaces["inside"])
        back_in.append(part.hem_b.interfaces["inside"])
    part.stitching_rules = pyg.Stitches(*rules)
    part.front_in = pyg.Interface.from_multiple(*front_in)
    part.back_in = pyg.Interface.from_multiple(*back_in)
    return part


def garment(name, body, category, items, hood, open_front=False):
    import pygarment as pyg

    d = dimensions(category, items, hood)
    top = pyg.Component(name)
    top.right = half("right", body, category, d, hood)
    top.left = half("left", body, category, d, hood).mirror()
    middle = [(top.right.back_in, top.left.back_in)]
    if not open_front:
        middle.insert(0, (top.right.front_in, top.left.front_in))
    top.stitching_rules = pyg.Stitches(*middle)
    return top


def solve(size, category, target, out, hood, open_front):
    from assets.bodies.body_params import BodyParameters

    import pattern as base

    made = garment(f"{category}-{size}", BodyParameters(str(base.REFERENCE)), category, target, hood, open_front)
    assembled = made.assembly()
    measure = base.load_measure()
    flat = measure.measure_flat(assembled.spec, category)
    if made.is_self_intersecting():
        raise ValueError(f"size {size}: a panel is self-intersecting")
    constants = {k: v for k, v in globals().items() if k.isupper() and k not in ("CATEGORIES", "OPENING", "BANDED", "RANGES", "DRESS_RANGES")}
    return base.finish(size, category, assembled, out, {
        "design": {**constants, "neck": neck_of(category, hood), **({"open": True} if open_front else {})},
        "body_overrides": {},
        "flat_cm": {k: round(v, 3) for k, v in measure.worst(flat, target).items()},
        "rounds": 0,
    })


def read_request(path):
    request = json.loads(Path(path).read_text())
    if not isinstance(request, dict):
        raise ValueError("the request is not an object")
    category, sizes, hood = request.get("garment"), request.get("sizes"), request.get("hood", False)
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("request has no sizes")
    for size, items in sizes.items():
        if not re.fullmatch(r"[\w+-]+", size):
            raise ValueError(f"size label {size!r} cannot be used as a file name")
        try:
            dimensions(category, items, hood)  # checks every value
        except ValueError as e:
            raise ValueError(f"size {size}: {e}") from None
    open_front = request.get("open", False)
    if not isinstance(open_front, bool) or (open_front and category not in OPENING):
        raise ValueError(f"open must be true or false, and true for one of {OPENING} only, got {open_front!r} for a {category}")
    return category, sizes, hood, open_front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    try:
        category, sizes, hood, open_front = read_request(args.request)
        import pattern as base

        sys.path.insert(0, str(base.GC))
        out = args.out.resolve()
        n = len(sizes)
        with ProcessPoolExecutor(max_workers=min(n, 4)) as pool:  # sizes are independent
            made = pool.map(solve, sizes, [category] * n, sizes.values(), [out] * n, [hood] * n, [open_front] * n)
            results = dict(zip(sizes, made))
    except ValueError as e:
        sys.exit(f"tops: {e}")
    (out / "result.json").write_text(json.dumps({"sizes": results}, indent=1))
    for size, r in results.items():
        print(size, r["flat_cm"], f"neck={r['design']['neck']}")


if __name__ == "__main__":
    main()

"""Wide pants with an elastic waistband and front pleats, at size-chart cm (docs/specs/pants.md).

`dimensions` is pure; `Pants` needs GarmentCodeRC on sys.path. Items are full circumferences and lengths in cm.
"""
import math

# item -> accepted range (cm)
RANGES = {
    "waist_circumference": (50, 130),
    "hip_circumference": (70, 180),
    "front_rise": (20, 50),
    "back_rise": (25, 65),
    "thigh_circumference": (40, 110),
    "hem_circumference": (25, 90),
    "total_length": (60, 130),
}
SUSPECT = ["hip_circumference"]  # FITOJIM chart: large against the waist, used as given
MAX_PLEATS = 2

# Fixed design choices, not chart values.
BAND_CM = 4.0
BACK_HIP_EXTRA_CM = 3.0  # back panel hip width minus front
HIP_ABOVE_CROTCH_CM = 5.0  # where the hip width is defined (measure_flat uses the same number)
CROTCH_SEGMENTS = 4
CENTRE_GAP_CM = 0.5  # initial distance of each crotch point from the centre
PLEAT_CM = {0: 0.0, 1: 8.0, 2: 6.0}  # panel top edge per pleat, gathered into PLEAT_SEAM_CM of band
PLEAT_SEAM_CM = 4.0  # at 1 cm (8:1) GarmentCode could not build the triangles there (invalid edge lengths)
PLEAT_AT = {0: (), 1: (0.5,), 2: (0.3, 0.7)}  # fraction of the top edge from the side
SEAM_GAP_CM = 2.0
FRONT_Z_CM, BACK_Z_CM = 25.0, -20.0


def check_items(items):
    out = {}
    for key, (low, high) in RANGES.items():
        v = items.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:  # NaN and inf fail too
            raise ValueError(f"{key} must be a number in {low}-{high} cm, got {v!r}")
        out[key] = float(v)
    return out


def _crotch_points(cf, drop_to, ext):
    """Quadratic from (cf, drop_to + HIP_ABOVE_CROTCH_CM) to the crotch point (cf + ext, drop_to), as a polyline."""
    top = (cf, drop_to + HIP_ABOVE_CROTCH_CM)
    ctrl, end = (cf, drop_to), (cf + ext, drop_to)
    return [tuple((1 - t) ** 2 * a + 2 * (1 - t) * t * b + t ** 2 * c for a, b, c in zip(top, ctrl, end))
            for t in (i / CROTCH_SEGMENTS for i in range(CROTCH_SEGMENTS + 1))]


def _length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def dimensions(items, pleats=1):
    """Panel points of the right half (centre x = 0, hem y = 0)."""
    items = check_items(items)
    if type(pleats) is not int or pleats not in PLEAT_AT:
        raise ValueError(f"pleats_per_side must be 0..{MAX_PLEATS}, got {pleats!r}")
    hip = items["hip_circumference"] / 2  # one leg
    ext = items["thigh_circumference"] - hip
    if ext <= 2:
        raise ValueError(f"thigh_circumference {items['thigh_circumference']} leaves no crotch for hip {2 * hip}")
    front_hip, back_hip = (hip - BACK_HIP_EXTRA_CM) / 2, (hip + BACK_HIP_EXTRA_CM) / 2
    front_ext, back_ext = ext / 3, 2 * ext / 3
    cf, cb = -CENTRE_GAP_CM - front_ext, -CENTRE_GAP_CM - back_ext

    y_top = items["total_length"] - BAND_CM  # band bottom at the side
    front_straight = items["front_rise"] - BAND_CM - _length(_crotch_points(cf, 0, front_ext))
    y_crotch = y_top - front_straight - HIP_ABOVE_CROTCH_CM
    back_line = items["back_rise"] - BAND_CM - _length(_crotch_points(cb, 0, back_ext))
    if front_straight < 1 or y_crotch < 10:
        raise ValueError(f"front_rise {items['front_rise']}, back_rise {items['back_rise']} and total_length "
                         f"{items['total_length']} do not make a pant leg")
    if back_line < front_straight:
        raise ValueError(f"back_rise {items['back_rise']} is too short for front_rise {items['front_rise']}")
    y_hip = y_crotch + HIP_ABOVE_CROTCH_CM
    quarter = items["waist_circumference"] / 4

    # The outseam is straight from waist to thigh, so the whole hip excess is gathered into the band (the drapes pin
    # the waist); the back centre seam leans until the back has as much to gather as the front beside its pleats.
    depth = PLEAT_CM[pleats]
    back_width = front_hip - pleats * (depth - PLEAT_SEAM_CM)
    low, high = 0.0, math.sqrt(back_line ** 2 - front_straight ** 2)  # at `high` the back top is level
    for _ in range(50):
        lean = (low + high) / 2
        rise = math.sqrt(back_line ** 2 - lean ** 2) - front_straight
        low, high = (lean, high) if math.hypot(back_hip - lean, rise) > back_width else (low, lean)
    y_back = y_hip + math.sqrt(back_line ** 2 - lean ** 2)

    hem_half = items["hem_circumference"] / 2
    # half of the taper on each seam, so the leg hangs straight; nearly all on the outseam draped as a peg leg
    taper = max(0.0, (items["thigh_circumference"] - items["hem_circumference"]) / 4)
    out = {"quarter_waist": quarter, "y_top": y_top, "y_crotch": y_crotch, "y_back": y_back, "back_lean": lean,
           "front_hip": front_hip, "back_hip": back_hip, "front_ext": front_ext, "back_ext": back_ext}
    for face, width, extension, centre, top_end, hem_w in (
            ("f", front_hip, front_ext, cf, (cf, y_top), hem_half - 1),
            ("b", back_hip, back_ext, cb, (cb - lean, y_back), hem_half + 1)):
        side = centre - width
        hem_in = -CENTRE_GAP_CM - taper
        crotch = _crotch_points(centre, y_crotch, extension)
        out[face] = {"hem": [(hem_in - hem_w, 0), (hem_in, 0)],
                     "crotch": crotch[::-1],  # from the crotch point up to the hip line
                     "top_centre": top_end,
                     "top_side": (side, y_top),
                     "side": [(side, y_crotch)]}

    # Front top edge, side -> centre: plain, pleat, plain, ...; the band carries each pleat in PLEAT_SEAM_CM.
    top = out["f"]["top_centre"][0] - out["f"]["top_side"][0]
    at = PLEAT_AT[pleats]
    marks = [0.0, *(c * top + s * depth / 2 for c in at for s in (-1, 1)), top]
    panel_parts = [b - a for a, b in zip(marks, marks[1:])]
    plain_band = quarter - pleats * PLEAT_SEAM_CM
    plain_panel = top - pleats * depth
    if min(panel_parts) < 0.5 or plain_panel < plain_band - 1e-6:
        raise ValueError(f"waist {items['waist_circumference']} and hip {items['hip_circumference']} leave no room "
                         f"for {pleats} pleats")
    out["front_top_parts"] = panel_parts
    out["front_band_parts"] = [PLEAT_SEAM_CM if i % 2 else p * plain_band / plain_panel
                               for i, p in enumerate(panel_parts)]
    back_top = math.dist(out["b"]["top_side"], out["b"]["top_centre"])
    if back_top < quarter - 1e-6:
        raise ValueError(f"waist {items['waist_circumference']} is larger than the back panel top {back_top:.1f}")
    out["back_band_parts"] = [quarter]
    return out


def _panel(name, points):
    import pygarment as pyg

    panel = pyg.Panel(name)
    panel.edges = pyg.EdgeSeqFactory.from_verts(*[list(p) for p in points], loop=True)
    return panel, [panel.edges[i] for i in range(len(points))]  # held before any placement reorders the loop


def _leg(name, d, face):
    """(panel, seam edges); the front top edge is split at the pleats."""
    p = d[face]
    top = [p["top_side"]]
    if face == "f":
        for part in d["front_top_parts"]:
            top.append((top[-1][0] + part, d["y_top"]))
    else:
        top.append(p["top_centre"])
    points = [*p["hem"], *p["crotch"], *top[::-1], *p["side"]]
    panel, edges = _panel(name, points)
    n_crotch, n_top = len(p["crotch"]) - 1, len(top) - 1
    after_crotch = 2 + n_crotch  # the straight centre seam
    after_centre = after_crotch + 1
    seams = {"inside": edges[1], "centre": edges[2:after_centre],
             "top": edges[after_centre:after_centre + n_top][::-1],  # side -> centre
             "side": edges[after_centre + n_top:]}
    assert len(seams["side"]) == 2
    return panel, seams


def _band(name, start, end, parts):
    """A straight waistband strip above the leg panel's top chord, ending over its centre end."""
    ux, uy = (e - s for s, e in zip(start, end))
    ux, uy = ux / math.hypot(ux, uy), uy / math.hypot(ux, uy)
    nx, ny = -uy, ux  # up
    bottom = [(end[0] - ux * sum(parts) + nx * SEAM_GAP_CM, end[1] - uy * sum(parts) + ny * SEAM_GAP_CM)]
    for part in parts:
        bottom.append((bottom[-1][0] + ux * part, bottom[-1][1] + uy * part))
    points = [*bottom, *((x + nx * BAND_CM, y + ny * BAND_CM) for x, y in (bottom[-1], bottom[0]))]
    panel, edges = _panel(name, points)
    n = len(parts)
    edges[n + 1].label = "lower_interface"  # GarmentCode holds these vertices at the waist while draping
    return panel, {"bottom": edges[:n], "centre": edges[n], "side": edges[n + 2]}


def Pants(name, body, items, pleats=1):
    """The garment as a pygarment Component; `body` is the fixed reference body (only its waist level is used)."""
    import pygarment as pyg

    d = dimensions(items, pleats)
    lift = body["height"] - body["head_l"] - body["waist_line"] - (d["y_top"] + BAND_CM)

    def joined(panel_a, a, panel_b, b):
        return pyg.Interface(panel_a, a), pyg.Interface(panel_b, b)

    def half(side):
        comp = pyg.Component(side)
        rules, centre = [], {}
        for face, z in (("f", FRONT_Z_CM), ("b", BACK_Z_CM)):
            leg, seams = _leg(f"{side}_pant_{face}", d, face)
            band, band_seams = _band(f"{side}_band_{face}", d[face]["top_side"], d[face]["top_centre"],
                                     d["front_band_parts" if face == "f" else "back_band_parts"])
            leg.set_panel_label("leg")
            band.set_panel_label("body")
            for panel, attr in ((leg, f"leg_{face}"), (band, f"band_{face}")):
                panel.translate_by([0, lift, z])
                setattr(comp, attr, panel)
            rules += [joined(leg, edge, band, b) for edge, b in zip(seams["top"], band_seams["bottom"])]
            centre[face] = [(leg, e) for e in seams["centre"]] + [(band, band_seams["centre"])]
            comp_seams[face] = (leg, seams, band, band_seams)
        (leg_f, f, band_f, bf), (leg_b, b, band_b, bb) = comp_seams["f"], comp_seams["b"]
        rules.append(joined(leg_f, f["inside"], leg_b, b["inside"]))
        rules += [joined(leg_f, x, leg_b, y) for x, y in zip(f["side"], b["side"])]
        rules.append(joined(band_f, bf["side"], band_b, bb["side"]))
        comp.stitching_rules = pyg.Stitches(*rules)
        return comp, centre

    comp_seams = {}
    garment = pyg.Component(name)
    garment.right, right = half("right")
    garment.left, left = half("left")
    garment.left.mirror()
    garment.stitching_rules = pyg.Stitches(*(
        joined(pa, a, pb, b) for face in "fb" for (pa, a), (pb, b) in zip(right[face], left[face])))
    return garment

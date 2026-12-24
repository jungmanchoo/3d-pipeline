"""Boxy drop-shoulder hoodie written with pygarment primitives (docs/specs/motion-fit.md).

Panel dimensions come straight from the size chart; there is no inversion loop. Needs GarmentCodeRC on sys.path.
"""
import math

import pygarment as pyg
from scipy.spatial.transform import Rotation as R

from assets.garment_programs.collars import Hood2Panels

# The chart gives A (HPS -> hem incl. band), B (shoulder), C (half chest) and D (sleeve incl. cuff) only.
# Everything below is a fixed design choice, not a measured value of the user's garment.
# shortcut: cuff, sleeve end and initial placement were tuned on the default Anny only; retune if another body snags.
SHOULDER_SLOPE_DEG = 18.0
ARMHOLE_PER_HALF_CHEST = 0.4
NECK_WIDTH_CM = 22.0
FRONT_NECK_DROP_CM = 10.0  # below the HPS
BACK_NECK_DROP_CM = 2.5
HEM_BAND_CM = 6.0
HEM_BAND_RATIO = 0.9  # flat band width / torso width (rib)
CUFF_CM = 5.0
CUFF_WIDTH_CM = 14.0  # flat; narrower rib snags on the Anny thumb (edge ratio > 1.5)
SLEEVE_END_CM = 20.0  # flat sleeve width where it is gathered into the cuff
HOOD_LENGTH = 1.0  # x head_l of the reference body
HOOD_DEPTH = 1.0
# Initial placement only. 0 = hood up, worn on the head (D-31): every hood-down setback tried (14-20 cm, lower, flipped)
# drapes self-intersected and locks the cloth in motion (docs/research/motion-sim-spike.md "Hoodie sit cause").
HOOD_BACK_CM = 0.0
SEAM_GAP_CM = 2.0  # initial distance between panels that are sewn together
SLEEVE_Z_CM = 18.0
# Initial placement only: puts the arm inside the sleeve's narrow end, so the underarm seam does not close through it.
SLEEVE_DROP_CM = 9.0


class Quad(pyg.Panel):
    """Four corners; edges[i] runs from corner i to corner i+1. Placement may reverse the edge list,
    so the interfaces are taken here, before any translation."""

    def __init__(self, name, corners, edge_names):
        super().__init__(name)
        self.edges = pyg.EdgeSeqFactory.from_verts(*[list(c) for c in corners], loop=True)
        for i, edge_name in enumerate(edge_names):
            self.interfaces[edge_name] = pyg.Interface(self, self.edges[i])


class Torso(pyg.Panel):
    """Right half of a rectangular torso: HPS shoulder slope, then a straight armhole down to the underarm."""

    def __init__(self, name, half_width, shoulder_x, underarm_y, shoulder_y, apex_y):
        super().__init__(name)
        self.edges = pyg.EdgeSeqFactory.from_verts(
            [0, 0], [-half_width, 0], [-half_width, underarm_y], [-shoulder_x, shoulder_y], [0, apex_y], loop=True)
        hem, side, armhole, shoulder, inside = (self.edges[i] for i in range(5))
        self.interfaces = {
            "bottom": pyg.Interface(self, hem),
            "outside": pyg.Interface(self, side),
            "armhole": pyg.Interface(self, armhole),
            "shoulder": pyg.Interface(self, shoulder),
            "inside": pyg.Interface(self, inside),
            "collar_corner": pyg.Interface(self, [shoulder, inside]),
        }


def dimensions(items):
    """Flat dimensions of the right half from the standard chart items (cm)."""
    half_chest = items["chest_circumference"] / 2
    half_width, shoulder_x = half_chest / 2, items["shoulder_width"] / 2
    slope = math.tan(math.radians(SHOULDER_SLOPE_DEG))
    hps_y = items["total_length"] - HEM_BAND_CM
    apex_y = hps_y + NECK_WIDTH_CM / 2 * slope
    shoulder_y = apex_y - shoulder_x * slope
    underarm_y = shoulder_y - ARMHOLE_PER_HALF_CHEST * half_chest
    sleeve = items["sleeve_length"] - CUFF_CM
    if shoulder_x < NECK_WIDTH_CM / 2 + 2:
        raise ValueError(f"shoulder_width {items['shoulder_width']} is too narrow for a {NECK_WIDTH_CM} cm neck")
    if underarm_y < 5:
        raise ValueError(f"total_length {items['total_length']} is too short for chest {2 * half_chest}")
    armhole = math.hypot(half_width - shoulder_x, shoulder_y - underarm_y)
    if sleeve < 10 or armhole <= SLEEVE_END_CM:
        raise ValueError(f"sleeve_length {items['sleeve_length']} or chest {2 * half_chest} is too small for a sleeve")
    return dict(half_width=half_width, shoulder_x=shoulder_x, underarm_y=underarm_y, shoulder_y=shoulder_y,
                apex_y=apex_y, armhole=armhole, sleeve=sleeve)


class HoodieHalf(pyg.Component):
    def __init__(self, side, body, d):
        super().__init__(side)
        neck_level = body["height"] - body["head_l"]
        lift = neck_level - d["apex_y"]
        torso = [Torso(f"{side}_{f}torso", d["half_width"], d["shoulder_x"], d["underarm_y"], d["shoulder_y"],
                       d["apex_y"]) for f in "fb"]
        self.ftorso, self.btorso = torso
        self.ftorso.translate_by([0, lift, 30])
        self.btorso.translate_by([0, lift, -25])

        hood = Hood2Panels(side, body, {"collar": {
            "width": {"v": NECK_WIDTH_CM}, "fc_depth": {"v": FRONT_NECK_DROP_CM},
            "bc_depth": {"v": BACK_NECK_DROP_CM},
            "component": {"hood_length": {"v": HOOD_LENGTH}, "hood_depth": {"v": HOOD_DEPTH}}}})
        hood.panel.name = f"Hood_{side}"
        hood.panel.translate_by([0, 0, -HOOD_BACK_CM])
        self.hood = hood
        necklines = []
        for panel, shape in ((self.ftorso, "front_proj"), (self.btorso, "back_proj")):
            _, cut = pyg.ops.cut_corner(hood.interfaces[shape].edges, panel.interfaces["collar_corner"])
            cut.edges.propagate_label(f"{side}_collar")  # GarmentCode pins these to the neck while draping
            necklines.append(cut)

        band_w = d["half_width"] * HEM_BAND_RATIO
        hem = [Quad(f"{side}_hem_{f}", [(0, -HEM_BAND_CM - SEAM_GAP_CM), (-band_w, -HEM_BAND_CM - SEAM_GAP_CM),
                                        (-band_w, -SEAM_GAP_CM), (0, -SEAM_GAP_CM)],
                    ("low", "outside", "top", "inside")) for f in "fb"]
        self.hem_f, self.hem_b = hem
        self.hem_f.translate_by([0, lift, 30])
        self.hem_b.translate_by([0, lift, -25])

        length, end = d["sleeve"], SLEEVE_END_CM
        cuff0 = -length - SEAM_GAP_CM
        angle = R.from_euler("XYZ", [0, 0, body["arm_pose_angle"]], degrees=True)
        shoulder = [-d["shoulder_x"] - SEAM_GAP_CM, lift + d["shoulder_y"] - SLEEVE_DROP_CM]
        sleeves, cuffs = [], []
        for f, z in (("f", SLEEVE_Z_CM), ("b", -SLEEVE_Z_CM)):
            sleeves.append(Quad(f"{side}_sleeve_{f}", [(0, 0), (-length, 0), (-length, -end), (0, -d["armhole"])],
                                ("top", "end", "under", "armhole")))
            cuffs.append(Quad(f"{side}_cuff_{f}", [(cuff0, 0), (cuff0 - CUFF_CM, 0), (cuff0 - CUFF_CM, -CUFF_WIDTH_CM),
                                                   (cuff0, -CUFF_WIDTH_CM)], ("top", "far", "under", "near")))
            for panel in (sleeves[-1], cuffs[-1]):
                panel.rotate_by(angle)
                panel.translate_by([*shoulder, z])
        self.sleeve_f, self.sleeve_b = sleeves
        self.cuff_f, self.cuff_b = cuffs

        self.stitching_rules = pyg.Stitches(
            (self.ftorso.interfaces["shoulder"], self.btorso.interfaces["shoulder"]),
            (self.ftorso.interfaces["outside"], self.btorso.interfaces["outside"]),
            (self.ftorso.interfaces["armhole"], self.sleeve_f.interfaces["armhole"]),
            (self.btorso.interfaces["armhole"], self.sleeve_b.interfaces["armhole"]),
            (self.sleeve_f.interfaces["top"], self.sleeve_b.interfaces["top"]),
            (self.sleeve_f.interfaces["under"], self.sleeve_b.interfaces["under"]),
            (self.sleeve_f.interfaces["end"], self.cuff_f.interfaces["near"]),
            (self.sleeve_b.interfaces["end"], self.cuff_b.interfaces["near"]),
            (self.cuff_f.interfaces["top"], self.cuff_b.interfaces["top"]),
            (self.cuff_f.interfaces["under"], self.cuff_b.interfaces["under"]),
            (self.ftorso.interfaces["bottom"], self.hem_f.interfaces["top"]),
            (self.btorso.interfaces["bottom"], self.hem_b.interfaces["top"]),
            (self.hem_f.interfaces["outside"], self.hem_b.interfaces["outside"]),
            (pyg.Interface.from_multiple(*necklines), hood.interfaces["bottom"]),
        )
        self.front_in = pyg.Interface.from_multiple(self.ftorso.interfaces["inside"], self.hem_f.interfaces["inside"])
        self.back_in = pyg.Interface.from_multiple(self.btorso.interfaces["inside"], hood.interfaces["back"],
                                                   self.hem_b.interfaces["inside"])
        for panel in (*torso, *hem):
            panel.set_panel_label("body")
        hood.panel.set_panel_label("body")
        for panel in (*sleeves, *cuffs):
            panel.set_panel_label("arm")


class Hoodie(pyg.Component):
    def __init__(self, name, body, items):
        super().__init__(name)
        d = dimensions(items)
        self.right = HoodieHalf("right", body, d)
        self.left = HoodieHalf("left", body, d).mirror()
        self.stitching_rules = pyg.Stitches((self.right.front_in, self.left.front_in),
                                            (self.right.back_in, self.left.back_in))

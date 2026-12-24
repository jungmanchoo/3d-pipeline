"""GarmentCode draping inputs for a BodyArtifact (S0.5, docs/specs/drape.md): body segmentation and measurement preset.

The preset also carries the rigid panel shift from the reference body to this body; pattern shapes never change.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from ..body.anny_adapter import _model
from ..schema import BodyArtifact, FileRef, GarmentCodePlacement

ROOT = Path(__file__).resolve().parents[3]
REFERENCE_YAML = ROOT / "calculators/garmentcode/reference_body.yaml"
REFERENCE_BODIES = ROOT / "third_party/GarmentCodeRC/assets/bodies"
SIDES = (("left", "L", 1.0), ("right", "R", -1.0))  # GarmentCode and Anny both have left = +x
ARM = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")
LEG = ("upperleg", "lowerleg", "foot", "toe")


def part_of(bone: str) -> str:
    if bone.startswith("eye."):
        return "face_internal"
    for side, letter, _ in SIDES:
        if bone.endswith("." + letter):
            if bone.startswith(ARM):
                return f"{side}_arm"
            if bone.startswith(LEG):
                return f"{side}_leg"
    return "body"


def segmentation() -> dict[str, list[int]]:
    """Part name -> Anny vertex ids (largest summed skin weight); the same for every body."""
    model = _model()
    parts = sorted({part_of(b) for b in model.bone_labels})
    bone_part = np.array([parts.index(part_of(b)) for b in model.bone_labels])
    weights = model.vertex_bone_weights.cpu().numpy()
    indices = model.vertex_bone_indices.cpu().numpy().astype(int)
    score = np.zeros((len(weights), len(parts)))
    np.add.at(score, (np.arange(len(weights))[:, None], bone_part[indices]), weights)
    label = score.argmax(1)
    return {p: np.flatnonzero(label == i).tolist() for i, p in enumerate(parts)}


def _mid(values):
    if not len(values):
        raise ValueError("empty landmark slice: the body is not an adult in A45, cm, Y-up")
    return (values.min() + values.max()) / 2


def landmarks(v: np.ndarray, seg: dict) -> dict[str, float]:
    """Placement landmarks in cm, computed the same way on the reference and on the user's mesh."""
    x, y, z = v.T
    shoulder_y = np.mean([y[np.abs(x - sign * 12) < 0.75].max() for *_, sign in SIDES])
    body = np.zeros(len(v), bool)
    body[seg["body"]] = True
    torso_z = _mid(z[body & (np.abs(y - (shoulder_y - 20)) < 1.5)])
    arm = []
    for side, _, sign in SIDES:
        ids = np.array(seg[f"{side}_arm"])
        ids = ids[np.abs(x[ids] - sign * 35) < 1.5]
        arm.append((_mid(y[ids]), _mid(z[ids])))
    arm_y, arm_z = np.mean(arm, axis=0)
    return dict(shoulder_y=float(shoulder_y), torso_z=float(torso_z), arm_y=float(arm_y), arm_z=float(arm_z))


def preset(reference_yaml: str, height_cm: float, delta: dict[str, float]) -> str:
    """Reference measurements with the two values that give the neck level on this body, plus the panel shift."""
    lines = reference_yaml.splitlines()
    ref = {k.strip(): float(v) for k, v in (s.split(":") for s in lines[lines.index("body:") + 1:] if s.strip())}
    neck = ref["height"] - ref["head_l"]
    ref.update(height=height_cm, head_l=height_cm - (neck + delta["shoulder_y"]))
    shift = {"body": [0.0, delta["shoulder_y"], delta["torso_z"]], "arm": [0.0, delta["arm_y"], delta["arm_z"]]}
    body = "".join(f"  {k}: {v:.4f}\n" for k, v in ref.items())
    return f"body:\n{body}  body_sample: body\npanel_shift_cm: {json.dumps(shift)}\n"


def _ref(path: Path, root: Path) -> FileRef:
    return FileRef(path=path.relative_to(root).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def add_placement(artifact: BodyArtifact, verts: np.ndarray, root: Path = ROOT) -> BodyArtifact:
    """Writes gc_segmentation.json and gc_preset.yaml next to the body mesh and updates body.json.

    `verts` is the A45 mesh of the artifact (cm).
    """
    folder = (Path(root) / artifact.mesh.path).parent
    seg = segmentation()
    reference = np.array([line.split()[1:4] for line in open(REFERENCE_BODIES / "mean_all.obj")
                          if line.startswith("v ")], dtype=float) * 100
    ref_lm = landmarks(reference, json.loads((REFERENCE_BODIES / "ggg_body_segmentation.json").read_text()))
    lm = landmarks(verts, seg)
    delta = {k: lm[k] - ref_lm[k] for k in lm}
    (folder / "gc_segmentation.json").write_text(json.dumps(seg))
    (folder / "gc_preset.yaml").write_text(preset(REFERENCE_YAML.read_text(), float(verts[:, 1].max()), delta))
    placement = GarmentCodePlacement(measurement_preset=_ref(folder / "gc_preset.yaml", Path(root)),
                                     segmentation=_ref(folder / "gc_segmentation.json", Path(root)))
    artifact = artifact.model_copy(update={"garmentcode_placement": placement})
    partial = folder / "body.json.tmp"
    partial.write_text(artifact.model_dump_json(indent=2) + "\n")
    partial.replace(folder / "body.json")  # POST /api/motion may be reading it
    return artifact

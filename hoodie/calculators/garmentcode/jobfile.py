"""DrapeJob loading for the calculator CLIs (docs/specs/drape.md). Stdlib only, Python 3.9 compatible."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_REPEATS = 5  # D-18: AC-11 judges the median of 5 drapes


class JobError(ValueError):
    pass


def checked(ref, root=ROOT):
    """The file a FileRef names, after checking its bytes."""
    path = Path(root) / ref["path"]
    if not path.is_file():
        raise JobError("%s: missing" % path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
        raise JobError("%s: sha256 differs from the job" % path)
    return path


def load_job(path, root=ROOT):
    """(job, BodyArtifact, PatternSpec) as dicts, every referenced file checked."""
    job = json.loads(Path(path).read_text())
    body = json.loads(checked(job["body_ref"], root).read_text())
    spec = json.loads(checked(job["pattern_ref"], root).read_text())
    checked(body["mesh"], root)
    placement = body.get("garmentcode_placement")
    if not placement:
        raise JobError("body %s has no garmentcode_placement" % body["body_id"])
    for ref in (placement["measurement_preset"], placement["segmentation"], spec["design_params"]["specification"]):
        checked(ref, root)
    if job.get("pose_ref"):
        checked(job["pose_ref"], root)
    return job, body, spec


def holds_waist(spec):
    """Whether the drapes pin the waistband: the sims have no elastic (docs/specs/pants.md, more-garments.md "Bottoms")."""
    return spec.get("garment") in ("pants", "shorts", "skirt")


def read_shift(preset):
    """The `panel_shift_cm: {...}` line (JSON) of gc_preset.yaml."""
    for line in Path(preset).read_text().splitlines():
        if line.startswith("panel_shift_cm:"):
            return json.loads(line.split(":", 1)[1])
    raise JobError("%s: no panel_shift_cm line" % preset)


def shift_panels(specification, shift):
    """Move each panel rigidly by the shift of its label; shapes and stitches are untouched (S0.5)."""
    for name, panel in specification["pattern"]["panels"].items():
        label = panel.get("label")
        if label == "leg" and "leg" not in shift:
            label = "body"  # leg panels are built at the reference waist level (pants.py), so they move with the torso
        if label not in shift:
            # shortcut: no skirt landmarks; add them with the first skirt.
            raise JobError("panel %s: unsupported label %r" % (name, label))
        panel["translation"] = [t + d for t, d in zip(panel["translation"], shift[label])]
    return specification

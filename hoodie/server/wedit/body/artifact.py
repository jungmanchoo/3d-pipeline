"""Anny params -> artifacts/bodies/<body_id>/{body.obj, body.glb, body.json} (docs/specs/body-fit.md, AC-8)."""
import dataclasses
import hashlib
import re
from pathlib import Path

import trimesh

from ..measure import ANNY_LANDMARKS, measure_body
from ..schema import BodyArtifact, BodySource, FileRef
from .anny_adapter import full_params, write_skinned_glb

REPO = Path(__file__).resolve().parents[3]
_BODY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # one path segment


def write_body(body_id: str, params: dict[str, float] | None, source: BodySource | str, root: Path = REPO) -> BodyArtifact:
    """FileRef paths are relative to `root` (the repo); an existing body of the same id is overwritten."""
    return _write(body_id, params, source, root)[0]


def _write(body_id, params, source, root) -> tuple[BodyArtifact, trimesh.Trimesh]:
    if not isinstance(body_id, str) or not _BODY_ID.fullmatch(body_id):
        raise ValueError(f"body_id must be letters, digits, '-' or '_', got {body_id!r}")
    source = BodySource(source)
    params = {name: float(value) for name, value in full_params(params).items()}
    folder = Path(root) / "artifacts/bodies" / body_id
    folder.mkdir(parents=True, exist_ok=True)
    mesh = write_skinned_glb(params, folder / "body.glb")
    mesh.export(folder / "body.obj")

    def ref(name):
        path = folder / name
        return FileRef(path=path.relative_to(root).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    landmarks = dataclasses.asdict(ANNY_LANDMARKS)
    landmarks.pop("vertex_count")
    landmarks.pop("arm_vertex_runs")  # a vertex set, not landmark points
    artifact = BodyArtifact(body_id=body_id, source=source, params=params, mesh=ref("body.obj"),
                            skinned_glb=ref("body.glb"), landmark_vertex_ids={k: list(v) for k, v in landmarks.items()})
    (folder / "body.json").write_text(artifact.model_dump_json(indent=2) + "\n")
    return artifact, mesh


def generate_body(body_id: str, params: dict[str, float] | None, source: BodySource | str,
                  root: Path = REPO) -> tuple[trimesh.Trimesh, dict[str, float], BodyArtifact]:
    """(mesh in cm, measure_body values, artifact with the skinned GLB path) in one call (US-202)."""
    artifact, mesh = _write(body_id, params, source, root)
    return mesh, measure_body(mesh), artifact

"""Adapter: DrapeJob -> calculator CLI (own conda env) -> checks, GLB, artifacts/<job_hash>/ (docs/specs/drape.md)."""
import hashlib
import json
import os
import shutil
import statistics
import subprocess
from pathlib import Path

import numpy as np
import trimesh

from ..measure import landmark_levels, measure_body
from ..measure.garment_landmarks import from_calc
from ..schema import (
    BlowupChecks,
    BodyArtifact,
    DrapeJob,
    DrapeResult,
    Fabric,
    FileRef,
    MaterialBundle,
    Metrics,
    PatternSpec,
    job_hash,
)
from . import checks
from .export_glb import export_glb, read_obj_positions
from .material import nedo_material

ROOT = Path(__file__).resolve().parents[3]
HOST = "rtx5070"
MAX_INIT_CROSSINGS = 50  # D-37: cloth self-crossings of a usable warm start (docs/specs/motion-fit.md)
INIT_REDRAPES = 2
# env name, interpreter override, sources hashed into env_sha (solver settings live in them), pinned checkouts
CALCULATORS = {
    "garmentcode": ("wedit-gc", "WEDIT_GC_PYTHON",
                    ("garmentcode/env.lock.txt", "garmentcode/cli.py", "garmentcode/jobfile.py",
                     "common/clothmesh.py"),
                    {"garmentcode": "GarmentCodeRC", "warp": "NvidiaWarp-GarmentCode"}),
    "nedo": ("wedit-nedo", "WEDIT_NEDO_PYTHON",
             ("nedo/env.lock.txt", "nedo/cli.py", "nedo/scene_from_garmentcode.py", "common/clothmesh.py",
              "common/clipout.py", "live/openings.py", "garmentcode/env.lock.txt", "garmentcode/cli.py",
              "garmentcode/jobfile.py"),
             {"nedo": "nedo", "garmentcode": "GarmentCodeRC", "warp": "NvidiaWarp-GarmentCode"}),
    # clip mode only (calculators/newton/cli.py); its warm start is the GarmentCode --nedo-init drape
    "newton": ("wedit-newton", "WEDIT_NEWTON_PYTHON",
               ("newton/env.lock.txt", "newton/cli.py", "common/clothmesh.py", "common/clipout.py",
                "garmentcode/env.lock.txt", "garmentcode/cli.py", "garmentcode/jobfile.py"),
               {"garmentcode": "GarmentCodeRC", "warp": "NvidiaWarp-GarmentCode"}),
}


class DrapeError(RuntimeError):
    pass


def file_ref(path: Path, root: Path = ROOT) -> FileRef:
    path = Path(path).resolve()
    return FileRef(path=path.relative_to(root).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def env_sha(calculator: str) -> str:
    digest = hashlib.sha256()
    for name in CALCULATORS[calculator][2]:
        digest.update((ROOT / "calculators" / name).read_bytes())
    return digest.hexdigest()


def _python(calculator: str) -> str:
    env, variable = CALCULATORS[calculator][:2]
    python = os.environ.get(variable) or str(Path.home() / f"anaconda3/envs/{env}/bin/python")
    if not Path(python).is_file():
        raise DrapeError(f"{env} python not found: {python} (set {variable})")
    return python


def _output(command: list) -> str:
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=1800)
    if done.returncode:
        raise DrapeError(f"{Path(str(command[1])).name} failed ({done.returncode}): {done.stderr.strip()[-2000:]}")
    return done.stdout.strip()


def nedo_init(job_json: Path, out: Path) -> None:
    """The one GarmentCode A45 drape NeDO starts from, kept in out/garment/."""
    _output([_python("garmentcode"), ROOT / "calculators/garmentcode/cli.py", "--job", job_json, "--out", out,
             "--nedo-init"])


def init_crossings(init: Path) -> int:
    """Cloth self-crossings of a `nedo_init` drape (its welded sim mesh)."""
    vertices, faces = read_obj_positions(init / "garment" / "garment_sim.obj")
    return checks.self_crossings(vertices, np.asarray(faces))


def warm_start(job_json: Path, out: Path) -> list[int]:
    """`nedo_init`, re-draped up to INIT_REDRAPES times while over MAX_INIT_CROSSINGS (D-37); the drape with the
    fewest crossings ends in `out`. Crossings per attempt, in order."""
    counts: list[int] = []
    tries = [out.with_name(f"{out.name}-try{k}") for k in range(1 + INIT_REDRAPES)]
    try:
        for attempt in tries:
            nedo_init(job_json, attempt)
            counts.append(init_crossings(attempt))
            if counts[-1] <= MAX_INIT_CROSSINGS:
                break
        shutil.rmtree(out, ignore_errors=True)
        tries[counts.index(min(counts))].rename(out)
    finally:
        for attempt in tries:
            shutil.rmtree(attempt, ignore_errors=True)
    return counts


def nedo_drape(job_json: Path, init: Path, out: Path) -> None:
    """One static NeDO drape of the job's A45 body: out/mesh.npz, out/garment_segmentation.txt."""
    _output([_python("nedo"), ROOT / "calculators/nedo/cli.py", "--job", job_json, "--garment", init, "--out", out,
             "--repeats", 1])


def nedo_layered(job_json: Path, init: Path, inner: Path, out: Path) -> None:
    """The job's garment draped over a draped inner one (mesh.npz): out/mesh.npz, segmentation, calc.json."""
    _output([_python("nedo"), ROOT / "calculators/live/layered_nedo.py", "combo", "--job", job_json,
             "--garment", init, "--inner", inner, "--out", out])


def nedo_clip(job_json: Path, init: Path, out: Path) -> None:
    """One NeDO run over the job's pose_ref: out/clip0.npz, out/garment_segmentation.txt."""
    _output([_python("nedo"), ROOT / "calculators/nedo/cli.py", "--job", job_json, "--garment", init, "--out", out,
             "--clip"])


def make_job(body_json: Path, spec_json: Path, calculator: str, pose_ref: FileRef | None = None,
             fabric: Fabric | None = None) -> DrapeJob:
    body = BodyArtifact.model_validate_json(Path(body_json).read_text())
    if body.garmentcode_placement is None:
        raise DrapeError(f"body {body.body_id} has no garmentcode_placement (wedit.drape.placement.add_placement)")
    spec = PatternSpec.model_validate_json(Path(spec_json).read_text())
    material = spec.material
    if calculator != "garmentcode":  # the engines' settings are constants of their CLIs
        material = MaterialBundle(name=f"{calculator}-default", params={})
    if calculator == "nedo" and fabric is not None:
        material = MaterialBundle(name="nedo-fabric", params=nedo_material(fabric))
    return DrapeJob(body_ref=file_ref(body_json), pattern_ref=file_ref(spec_json), pose_ref=pose_ref,
                    calculator=calculator, resolution_cm=spec.resolution_cm, material=material, host=HOST)


def run_job(job: DrapeJob, repeats: int = 3) -> tuple[DrapeResult, dict]:
    """(result, check values that are not in the contract). Overwrites artifacts/<job_hash>/."""
    calculator = job.calculator.value
    if calculator == "newton":
        raise DrapeError("newton has no static drape; run calculators/newton/cli.py --clip")
    sha = env_sha(calculator)
    digest = job_hash(job, sha)
    folder = ROOT / "artifacts" / digest
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(job.model_dump_json(indent=2))

    out = folder / "calc"
    base = [_python("garmentcode"), ROOT / "calculators/garmentcode/cli.py", "--job", folder / "job.json"]
    if calculator == "garmentcode":
        _output([*base, "--out", out, "--repeats", repeats])
    else:
        nedo_init(folder / "job.json", folder / "init")
        _output([_python("nedo"), ROOT / "calculators/nedo/cli.py", "--job", folder / "job.json",
                 "--garment", folder / "init", "--out", out, "--repeats", repeats])
        shutil.rmtree(folder / "init")

    body = BodyArtifact.model_validate_json((ROOT / job.body_ref.path).read_text())
    body_v, body_f = read_obj_positions(ROOT / body.mesh.path)
    garment_v, _ = read_obj_positions(out / "garment.obj")
    calc = json.loads((out / "calc.json").read_text())
    labels = (out / "garment_segmentation.txt").read_text().splitlines()
    info = export_glb(out / "garment.obj", out / "garment_segmentation.txt", folder / "garment.glb")

    with np.load(out / "mesh.npz") as m:
        positions, rest_2d, faces, weld, panel = (m[k] for k in ("positions", "rest_2d", "faces", "weld", "panel"))
        repeat_positions = m["repeat_positions"]  # (repeats, V, 3); the last one is positions
    nan_count = int((~np.isfinite(positions)).sum())
    body_mesh = trimesh.Trimesh(body_v, body_f, process=False)
    level = landmark_levels(body_mesh)["chest"]
    body_chest = measure_body(body_mesh)["chest_circumference"]
    names = checks.panel_names(labels, weld, panel)
    chest = checks.garment_chest_cm(positions, faces, panel, names, level)
    ac11 = [checks.ac11_ease(p, faces, weld, panel, names, body_mesh, level) for p in repeat_positions]
    depth = checks.depths(body_v, body_f, positions)
    spec = PatternSpec.model_validate_json((ROOT / job.pattern_ref.path).read_text())
    times = checks.timed(calc["drape_times_s"])

    metrics = Metrics(
        calculator=calculator, host=job.host,
        gpu=_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).splitlines()[0],
        env_name=CALCULATORS[calculator][0], env_sha=sha,
        pinned_shas={name: _output(["git", "-C", ROOT / "third_party" / repo, "rev-parse", "HEAD"])
                     for name, repo in CALCULATORS[calculator][3].items()},
        git_sha=_output(["git", "-C", ROOT, "rev-parse", "HEAD"]),
        body_mesh_hash=body.mesh.sha256, pattern_hash=job.pattern_ref.sha256,
        drape_times_s=times, drape_time_median_s=statistics.median(times),
        penetration_count=len(np.unique(weld[depth > checks.DEPTH_LIMIT_CM])),
        blowup=BlowupChecks(nan_count=nan_count, max_edge_ratio=checks.max_edge_ratio(positions, rest_2d, faces),
                            max_bbox_overshoot_cm=checks.bbox_overshoot_cm(body_v, garment_v)),
        ease_cm={"chest_circumference": chest - body_chest}, seam_hem_cm=from_calc(out, body_mesh),
    )
    result = DrapeResult(job_hash=digest, mesh=file_ref(folder / "garment.glb"), pose_ref=job.pose_ref,
                         panel_labels=info["panel_labels"], edge_labels=info["edge_labels"], metrics=metrics)
    (folder / "metrics.json").write_text(metrics.model_dump_json(indent=2))
    (folder / "manifest.json").write_text(result.model_dump_json(indent=2))
    extra = dict(
        worn=bool(garment_v[:, 1].max() > checks.shoulder_line_cm(body_v) - checks.WORN_CM),
        max_depth_cm=float(depth.max()), body_chest_cm=body_chest,
        chart_chest_cm=spec.chart_items_cm["chest_circumference"], notes=calc["notes"],
        init_time_s=calc.get("init_time_s", 0.0),  # NeDO: the GarmentCode drape it starts from
        body_chest_line_cm=checks.body_chest_line_cm(body_mesh, positions, weld, panel, names),
        contact_gap_cm=checks.contact_gap_cm(positions, faces, panel, names, body_v, body_f, level),
        ac11_ease_repeats_cm=[a["ease"] for a in ac11], ac11_levels_cm=[a["level"] for a in ac11],
        ac11_body_chest_cm=[a["body_chest"] for a in ac11], underarm_cm=[a["underarm"] for a in ac11],
    )
    return result, extra

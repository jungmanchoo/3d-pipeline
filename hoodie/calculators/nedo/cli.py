# usage: <wedit-nedo python> calculators/nedo/cli.py --job job.json --garment DIR --out DIR [--repeats N] [--clip]
"""NeDO drape of one DrapeJob (docs/specs/drape.md), settings of S0.2 with the sewn init. Runs in the wedit-nedo env.

--garment is the output of `calculators/garmentcode/cli.py --nedo-init` for the same job: NeDO starts from the
GarmentCode A45 drape, so its result depends on it. drape_times_s is NeDO alone; init_time_s is that drape.
NeDO's body contact is a soft penalty, so every drape ends with push_out (drape.md "NeDO final collision projection").
--clip (job with pose_ref) keeps every 30 fps frame instead and writes OUT/clip<run>.npz; push_out is applied to the
saved frames only, each against its own body frame (D-25).
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "garmentcode"))
from clipout import project_frames, push_out, write_body, write_clip, write_clip_summary
from clothmesh import flat_panels, read_obj
from jobfile import MAX_REPEATS, ROOT, JobError, holds_waist, load_job
from scene_from_garmentcode import NEDO, fabric_params

CHECKPOINT = "checkpoints/2026-12-05.pt"
PIN_WAIST = 100.0  # NeDO attachment stiffness of an elastic waist (M0.6): the sim has no elastic


def run(command, **kwargs):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=600, **kwargs)
    if done.returncode:
        sys.exit("nedo: %s failed (%d): %s" % (Path(str(command[1])).name, done.returncode, done.stderr[-2000:]))
    return done.stdout


def rollout(scene, out_dir):
    """One NeDO inference of the scene; its result.json."""
    run([sys.executable, "infer.py", "--config", scene / "scene.yaml", "--weights", CHECKPOINT,
         "--output", out_dir], cwd=NEDO)
    result = json.loads((out_dir / "result.json").read_text())
    if result["status"] != "complete":
        sys.exit("nedo: rollout %s: %s" % (result["status"], result["failure"]))
    return result


def clip_runs(repeats, scene, garment, out, init_time):
    """OUT/clip<i>.npz per run (format: .omc/logs/m03-notes.md) and calc.json."""
    rest_2d, _, faces, weld, panel = flat_panels(next(garment.glob("*_boxmesh.obj")))
    with np.load(scene / "body.npz") as b:
        start = b["timestamps"][0]
    times, notes = [], []
    for i in range(repeats):
        folder = out / ("run%d" % i)
        seconds = rollout(scene, folder)["seconds"]
        with np.load(folder / "rollout.npz") as r:
            frames, bodies = r["positions"] * 100.0, r["body_positions"] * 100.0
            body_f, stamps = r["body_faces"], start + r["times"]
        assert frames.shape[1] == len(weld), "rollout and box mesh vertex counts differ"
        try:
            total, note = write_clip(out, i, frames, bodies, body_f, stamps, (rest_2d, faces, weld, panel), seconds)
        except ValueError as e:
            sys.exit("nedo: run %d: %s" % (i, e))
        shutil.rmtree(folder)
        times.append(total)
        notes.append(note)
    shutil.rmtree(scene)
    write_clip_summary(out, garment, times, init_time, notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    ap.add_argument("--garment", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeats", type=int, help="default 3, with --clip 1")
    ap.add_argument("--clip", action="store_true", help="keep all 30 fps frames of the job's pose_ref")
    args = ap.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.clip else 3
    if not 1 <= args.repeats <= MAX_REPEATS:
        ap.error("--repeats must be 1..%d" % MAX_REPEATS)
    try:
        job, body, spec = load_job(args.job)
    except (JobError, KeyError) as e:
        sys.exit("nedo: %r" % e)
    if job["calculator"] != "nedo":
        sys.exit("nedo: job is for %s" % job["calculator"])
    try:
        material = fabric_params(job["material"])
    except (ValueError, KeyError, TypeError) as e:
        sys.exit("nedo: %s" % e)
    if args.clip and not job.get("pose_ref"):
        sys.exit("nedo: --clip needs a job with pose_ref")

    out = args.out.resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    garment = args.garment.resolve() / "garment"
    scene = out / "scene"
    run([sys.executable, HERE / "scene_from_garmentcode.py", garment, write_body(job, body, out, ROOT), scene,
         "--init", "sim", *(["--clip"] if args.clip else []),
         *(["--material", json.dumps(material)] if material else []),
         *(["--pin-waist", PIN_WAIST] if holds_waist(spec) else [])])
    init_time = json.loads((args.garment / "calc.json").read_text())["drape_times_s"][0]
    if args.clip:
        return clip_runs(args.repeats, scene, garment, out, init_time)

    times, drapes = [], []
    for i in range(args.repeats):
        run_dir = out / ("run%d" % i)
        times.append(rollout(scene, run_dir)["seconds"])
        with np.load(run_dir / "rollout.npz") as r:
            drapes.append(r["positions"][-1] * 100.0)
    stats = run([sys.executable, HERE / "scene_from_garmentcode.py", "--export", scene, run_dir])

    body_v, _, body_f, _ = read_obj(ROOT / body["mesh"]["path"])  # cm; a pose_ref job's final pose
    raw, pushed = drapes, []
    drapes = []
    for i, drape in enumerate(raw):
        started = time.monotonic()
        drapes.append(push_out(drape, body_v, body_f))
        times[i] += time.monotonic() - started
        move = np.linalg.norm(drapes[-1] - drape, axis=1)
        pushed.append("%d/%.2f" % ((move > 0).sum(), move.max()))

    positions = drapes[-1]
    rest_2d, _, faces, weld, panel = flat_panels(next(garment.glob("*_boxmesh.obj")))
    assert len(positions) == len(weld), "rollout and box mesh vertex counts differ"
    welded = np.zeros((weld.max() + 1, 3))
    np.add.at(welded, weld, positions)
    welded /= np.bincount(weld)[:, None]
    _, _, box_faces, _ = read_obj(next(garment.glob("*_boxmesh.obj")))
    with open(out / "garment.obj", "w") as obj:
        obj.writelines("v %.6f %.6f %.6f\n" % tuple(v) for v in welded)
        obj.writelines("f %d %d %d\n" % tuple(f + 1) for f in box_faces)
    shutil.copy(next(garment.glob("*_sim_segmentation.txt")), out / "garment_segmentation.txt")
    np.savez(out / "mesh.npz", positions=positions, rest_2d=rest_2d, faces=faces, weld=weld, panel=panel,
             repeat_positions=np.stack(drapes), raw_repeat_positions=np.stack(raw))
    (out / "calc.json").write_text(json.dumps({"drape_times_s": times, "init_time_s": init_time, "notes": [stats.strip(), "push_out vertices/max_cm per repeat: " + " ".join(pushed)]}, indent=1))
    for i in range(args.repeats):
        shutil.rmtree(out / ("run%d" % i))  # 6 MB of frames each
    shutil.rmtree(scene)
    print("garment=%s drape_times_s=%s" % (out / "garment.obj", times))


if __name__ == "__main__":
    main()

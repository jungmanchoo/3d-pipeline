# usage: <wedit-gc python> calculators/garmentcode/cli.py --job job.json --out DIR [--repeats N] [--nedo-init]
"""GarmentCode drape of one DrapeJob (docs/specs/drape.md). Runs in the wedit-gc env."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from clothmesh import flat_panels
from jobfile import MAX_REPEATS, ROOT, JobError, holds_waist, load_job, read_shift, shift_panels

GC = ROOT / "third_party/GarmentCodeRC"
SIM_PROPS = GC / "assets/Sim_props/default_sim_props.yaml"
NAME = "garment"
FATAL = ("crashes", "frame_timeout", "simulation_timeout", "gt_edges_creation", "fast_finish")


def write_body(job, body, path):
    """The A45 body in metres. With pose_ref it is the first frame of the motion, not the artifact's final mesh:
    the posed body (render_vertices), not the collision body, whose hands are a mitten (D-33)."""
    if job.get("pose_ref"):
        with np.load(ROOT / job["pose_ref"]["path"]) as seq:
            vertices = seq["render_vertices" if "render_vertices" in seq else "vertices"][0]
            faces = seq["body_triangles"]
    else:
        lines = [line.split() for line in open(ROOT / body["mesh"]["path"])]
        vertices = np.array([s[1:4] for s in lines if s[:1] == ["v"]], dtype=float)
        faces = np.array([[int(t.split("/")[0]) - 1 for t in s[1:4]] for s in lines if s[:1] == ["f"]])
    with open(path, "w") as out:
        out.writelines("v %.10f %.10f %.10f\n" % tuple(v / 100) for v in vertices)
        out.writelines("f %d %d %d\n" % tuple(f + 1) for f in faces)


def write_inputs(job, body, spec, work):
    """Body under the names GarmentCode hard-codes, and the re-placed pattern specification."""
    bodies = work / "bodies"
    bodies.mkdir(parents=True)
    write_body(job, body, bodies / "body.obj")
    placement = body["garmentcode_placement"]
    preset = ROOT / placement["measurement_preset"]["path"]
    shutil.copy(preset, bodies / "mean_all.yaml")
    shutil.copy(ROOT / placement["segmentation"]["path"], bodies / "ggg_body_segmentation.json")
    specification = json.loads((ROOT / spec["design_params"]["specification"]["path"]).read_text())
    placed = work / (NAME + "_specification.json")
    placed.write_text(json.dumps(shift_panels(specification, read_shift(preset))))
    (work / "system.json").write_text(json.dumps(dict(
        output=str(work), datasets_path="", datasets_sim="", sim_configs_path="./assets/Sim_props",
        bodies_default_path=str(bodies), body_samples_path="")))
    return placed


def hold_waist(config):
    """Pants, shorts, skirt: the sim has no elastic, so `lower_interface` stays attached for the whole drape (docs/specs/pants.md)."""
    from pygarment.meshgen.sim_config import SimConfig

    released_at = config["options"]["attachment_frames"]
    config["options"]["attachment_frames"] = config["max_sim_steps"]
    update = SimConfig.update_min_steps

    def update_min_steps(self):  # it waits for the release before testing for rest; there is none here
        update(self)
        self.min_sim_steps = min(self.min_sim_steps, released_at + 5)

    SimConfig.update_min_steps = update_min_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--nedo-init", action="store_true",
                    help="one A45 drape with the pattern's material, kept in DIR/garment/ as NeDO's or Newton's start")
    args = ap.parse_args()
    if not 1 <= args.repeats <= MAX_REPEATS:
        ap.error("--repeats must be 1..%d" % MAX_REPEATS)
    try:
        job, body, spec = load_job(args.job)
    except (JobError, KeyError) as e:
        sys.exit("garmentcode: %r" % e)
    # --nedo-init is the warm start of both motion engines
    if job["calculator"] not in (("nedo", "newton") if args.nedo_init else ("garmentcode",)):
        sys.exit("garmentcode: job is for %s" % job["calculator"])
    if args.nedo_init:
        args.repeats, material = 1, spec["material"]["params"]
    elif job.get("pose_ref"):
        sys.exit("garmentcode: panel placement assumes A45; pose_ref is not supported")
    else:
        material = job["material"]["params"]

    out = args.out.resolve()
    shutil.rmtree(out, ignore_errors=True)
    work = out if args.nedo_init else out / "gc"
    work.mkdir(parents=True)
    placed = write_inputs(job, body, spec, work)

    os.environ["PYOPENGL_PLATFORM"] = "egl"
    sys.path.insert(0, str(GC))
    os.chdir(GC)  # its config names textures relative to the checkout; nothing is written there
    import pygarment.data_config as data_config
    from pygarment.meshgen.boxmeshgen import BoxMesh
    from pygarment.meshgen.sim_config import PathCofig

    props = data_config.Properties(str(SIM_PROPS))
    props.set_section_stats("sim", fails={}, sim_time={}, spf={}, fin_frame={}, body_collisions={}, self_collisions={})
    props.set_section_stats("render", render_time={})
    config = props["sim"]["config"]
    config["resolution_scale"] = job["resolution_cm"]
    if set(config["material"]) != set(material):
        sys.exit("garmentcode: material params must be exactly %s" % sorted(config["material"]))
    config["material"].update(material)
    if holds_waist(spec):
        hold_waist(props["sim"]["config"])

    paths = PathCofig(in_element_path=work, out_path=str(work), in_name=NAME, body_name="mean_all", smpl_body=False,
                      add_timestamp=False, system_path=str(work / "system.json"))
    mesh = BoxMesh(paths.in_g_spec, config["resolution_scale"])
    mesh.load()
    mesh.serialize(paths, store_panels=False, uv_config=props["render"]["config"]["uv_texture"])
    assert placed == paths.in_g_spec

    from pygarment.meshgen.simulation import run_sim

    times, notes, drapes = [], [], []
    for _ in range(args.repeats):
        props.set_section_stats("sim", fails={}, sim_time={}, spf={}, fin_frame={}, body_collisions={},
                                self_collisions={})
        run_sim(mesh.name, props, paths, save_v_norms=False, store_usd=False, optimize_storage=False, verbose=False)
        stats = props["sim"]["stats"]
        fails = {kind: names for kind, names in stats["fails"].items() if names}
        if set(fails) & set(FATAL):
            sys.exit("garmentcode: simulation failed: %s" % sorted(fails))
        times.append(stats["sim_time"][mesh.name])
        if not args.nedo_init:  # the next repeat overwrites sim.obj
            drapes.append(np.array([line.split()[1:4] for line in open(paths.g_sim) if line.startswith("v ")],
                                   dtype=float))
        notes.append("frames=%d body_collisions=%s self_collisions=%s fails=%s" % (
            stats["fin_frame"][mesh.name] + 1, stats["body_collisions"].get(mesh.name),
            stats["self_collisions"].get(mesh.name), sorted(fails)))

    if args.nedo_init:  # boxmesh, segmentation, specification and sim.obj stay in DIR/garment/
        shutil.copy(placed, paths.out_el / placed.name)
        (out / "calc.json").write_text(json.dumps({"drape_times_s": times, "notes": notes}, indent=1))
        return
    rest_2d, _, faces, weld, panel = flat_panels(paths.g_box_mesh)
    final = drapes[-1]
    assert len(final) == weld.max() + 1, "sim.obj and boxmesh.obj vertex counts differ"
    shutil.copy(paths.g_sim, out / "garment.obj")
    shutil.copy(paths.g_mesh_segmentation, out / "garment_segmentation.txt")
    np.savez(out / "mesh.npz", positions=final[weld], rest_2d=rest_2d, faces=faces, weld=weld, panel=panel,
             repeat_positions=np.stack([d[weld] for d in drapes]))
    (out / "calc.json").write_text(json.dumps({"drape_times_s": times, "notes": notes}, indent=1))
    shutil.rmtree(work)  # textures and renders; the outputs above are all that is read
    print("garment=%s drape_times_s=%s" % (out / "garment.obj", [round(t, 2) for t in times]))


if __name__ == "__main__":
    main()

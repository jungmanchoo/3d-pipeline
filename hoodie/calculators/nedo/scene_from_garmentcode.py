# usage: python scene_from_garmentcode.py GARMENTCODE_RUN_DIR body.obj|body_seq.npz OUT_DIR [--init boxmesh|sim] [--clip]   (env wedit-nedo)
#        python scene_from_garmentcode.py --export OUT_DIR ROLLOUT_DIR   -> final_cm.obj + seam gaps
"""GarmentCode panels+stitches and a body OBJ or sequence NPZ (metres, Y-up) -> NeDO scene (garment.npz, body.npz, scene.yaml).

Panels are recovered from *_boxmesh.obj: its UV islands are the flat panels, and a 3D vertex used by two
islands is a stitch. --init sim starts from the GarmentCode-sewn *_sim.obj (same vertex order) instead.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from clothmesh import clip_frames, flat_panels, read_body, read_obj

NEDO = Path(__file__).resolve().parents[2] / "third_party/nedo"
CLIP_SAVE_STRIDE = 10  # 30 fps output: every 10th solver step of 1/300 s
# Per-job fabric (material "nedo-fabric"), bounds around the table of docs/specs/product-reader.md.
MATERIAL_RANGES = {"tri_ke": (1.0, 100.0), "tri_ka": (1.0, 200.0), "density": (0.05, 1.0), "friction": (0.0, 1.0)}


def fabric_params(material):
    """NeDO's `material` override of a DrapeJob material, None for nedo-default; ValueError on anything else."""
    name, params = material["name"], material["params"]
    if name == "nedo-default" and not params:
        return None
    if name != "nedo-fabric" or not isinstance(params, dict) or set(params) != set(MATERIAL_RANGES):
        raise ValueError("material must be nedo-default without params or nedo-fabric with %s" % ", ".join(MATERIAL_RANGES))
    for key, (low, high) in MATERIAL_RANGES.items():
        value = params[key]
        if type(value) not in (int, float) or not low <= value <= high:  # NaN fails the comparison
            raise ValueError("material %s must be a number in %g..%g, got %r" % (key, low, high, value))
    return {key: float(params[key]) for key in MATERIAL_RANGES}


def placed(rest2d, positions, weld, panel):
    """Undo boxmesh's seam welding: put each whole flat panel where its non-seam vertices already are."""
    seam = np.bincount(weld)[weld] > 1
    rest = np.c_[rest2d, np.zeros(len(rest2d))]
    out = np.empty_like(rest)
    for p in range(panel.max() + 1):
        ids = panel == p
        known = ids & ~seam
        assert known.sum() >= 3, f"panel {p}: too few non-seam vertices to place"
        a, b = rest[known] - rest[known].mean(0), positions[known] - positions[known].mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        rotation = u @ vt
        out[ids] = (rest[ids] - rest[known].mean(0)) @ rotation + positions[known].mean(0)
        error = np.abs(out[known] - positions[known]).max()
        assert error < 0.05, f"panel {p}: placement is not rigid (error {error:.3f} cm)"
    return out


def stitches(weld):
    """(i, j, j) rows with ratio 0: NeDO pulls panel vertex i onto panel vertex j."""
    order = np.argsort(weld, kind="stable")
    first = order[np.r_[True, np.diff(weld[order]) != 0]]  # one panel vertex per welded id
    partner = first[weld]
    rows = np.flatnonzero(partner != np.arange(len(weld)))
    return np.stack((rows, partner[rows], partner[rows]), 1)


def waist_pins(scene, body_m, body_f):
    """NeDO attachment keys that hold the first garment's highest opening where it starts (pants have no elastic)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
    from openings import openings

    faces = scene["weld_id"][scene["triangles"]]
    positions = scene["cloth_positions"]
    rim = max((np.unique(e) for e in openings(faces)), key=lambda r: positions[np.isin(scene["weld_id"], r), 1].mean())
    ids = np.flatnonzero(np.isin(scene["weld_id"], rim))
    tri = body_m[body_f]
    centre = tri.mean(1)
    near = np.array([np.argmin(((centre - positions[i]) ** 2).sum(1)) for i in ids])
    first = tri[near, 1] - tri[near, 0]
    first /= np.linalg.norm(first, axis=1)[:, None]
    normal = np.cross(first, tri[near, 2] - tri[near, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    basis = np.stack((first, np.cross(normal, first), normal), axis=-1)  # as nedo.scene.attachment_targets
    offset = np.einsum("nij,ni->nj", basis, positions[ids] - centre[near])
    return dict(cloth_vertex_ids=ids, body_vertex_ids=body_f[near],
                barycentric=np.full((len(ids), 3), 1 / 3, np.float32), local_offset=offset.astype(np.float32))


def clip_steps(times):
    """Solver steps of a clip: one stride per 30 fps output interval."""
    return clip_frames(times) * CLIP_SAVE_STRIDE


def build(args):
    boxmesh = next(args.run_dir.glob("*_boxmesh.obj"))
    rest2d, positions, faces, weld, panel = flat_panels(boxmesh)
    spec = json.loads(next(args.run_dir.glob("*_specification.json")).read_text())["pattern"]
    assert panel.max() + 1 == len(spec["panels"]), "UV islands do not match the panels of the specification"
    if args.init == "sim":
        sim, _, _, _ = read_obj(next(args.run_dir.glob("*_sim.obj")))
        assert len(sim) == weld.max() + 1, "sim.obj and boxmesh.obj vertex counts differ"
        positions = sim[weld]
    else:
        positions = placed(rest2d, positions, weld, panel)
    body_v, body_f, times = read_body(args.body)
    assert 50 < positions[:, 1].max() < 250, "garment is not in cm/Y-up"
    ties = stitches(weld)

    args.out.mkdir(parents=True, exist_ok=True)
    rest = np.c_[rest2d, np.zeros(len(rest2d))] / 100
    cloth = dict(rest=rest.astype(np.float32), cloth_positions=(positions / 100).astype(np.float32),
                 cloth_velocities=np.zeros_like(rest, dtype=np.float32), triangles=faces, component_id=panel,
                 stitch_indices=ties, stitch_ratio=np.zeros(len(ties), np.float32), weld_id=weld)
    if args.pin_waist:
        cloth.update(waist_pins(cloth, body_v[0].astype(np.float32), body_f))
    np.savez(args.out / "garment.npz", **cloth)
    np.savez(args.out / "body.npz", vertices=body_v.astype(np.float32), body_triangles=body_f,
             timestamps=times)
    plan = dict(base_config=str(NEDO / "config.yaml"), sequence=".", stitch_stiffness=args.stitch_stiffness,
                steps=clip_steps(times) if args.clip else args.steps,
                save_stride=CLIP_SAVE_STRIDE if args.clip else 30, check_stride=60)
    # Without damping the folds keep moving at step 1500 (p99 up to 1 cm per 0.1 s in the S0.2 runs).
    plan["physics"] = dict(damping_rate=args.damping)
    if args.body_radius is not None:
        plan["physics"]["body_contact_radius"] = args.body_radius
    if args.pin_waist:
        plan["attachment_stiffness"] = args.pin_waist
    if args.material:
        plan["material"] = fabric_params({"name": "nedo-fabric", "params": args.material})
    (args.out / "scene.yaml").write_text(yaml.safe_dump(plan))
    print(f"scene={args.out} panels={panel.max() + 1} vertices={len(weld)} welded={weld.max() + 1} "
          f"faces={len(faces)} stitches={len(ties)} init={args.init} max_start_gap_cm="
          f"{np.linalg.norm(positions[ties[:, 0]] - positions[ties[:, 1]], axis=1).max():.2f}")


def export(scene_dir, rollout_dir):
    result = json.loads((rollout_dir / "result.json").read_text())
    assert result["status"] == "complete", f"rollout {result['status']}: {result['failure']}"
    with np.load(scene_dir / "garment.npz") as g:
        ties = g["stitch_indices"]
    with np.load(rollout_dir / "rollout.npz") as r:
        frames, faces, times, saved = r["positions"] * 100, r["faces"], r["times"], r["saved_steps"]
    final = frames[-1]
    assert np.isfinite(final).all(), "NaN/inf in the final frame"
    with open(rollout_dir / "final_cm.obj", "w") as f:
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in final)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
    gap = np.linalg.norm(final[ties[:, 0]] - final[ties[:, 1]], axis=1)
    move = np.percentile(np.linalg.norm(np.diff(frames, axis=0), axis=2), 99, axis=1)
    # settle step: first saved step from which every later save interval (30 steps = 0.1 s) moves < limit
    settle = {limit: next((int(saved[i + 1]) for i in range(len(move)) if (move[i:] < limit).all()), None)
              for limit in (0.5, 0.1)}
    print(f"final={rollout_dir / 'final_cm.obj'} seam_gap_cm median={np.median(gap):.3f} p99={np.percentile(gap, 99):.3f} "
          f"max={gap.max():.3f} move_last_{times[-1] - times[-2]:.2f}s_cm p99={move[-1]:.3f} "
          f"settle_step_below_0.5cm={settle[0.5]} below_0.1cm={settle[0.1]} hem_y_cm={final[:, 1].min():.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", nargs=2, type=Path, metavar=("SCENE_DIR", "ROLLOUT_DIR"))
    ap.add_argument("run_dir", type=Path, nargs="?")
    ap.add_argument("body", type=Path, nargs="?")
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--init", choices=("boxmesh", "sim"), default="boxmesh")
    ap.add_argument("--stitch-stiffness", type=float, default=100.0)
    ap.add_argument("--damping", type=float, default=5.0, help="NeDO velocity damping rate (1/s)")
    ap.add_argument("--body-radius", type=float, help="override body_contact_radius (m)")
    ap.add_argument("--steps", type=int, default=1500, help="solver steps of 1/300 s")
    ap.add_argument("--material", type=json.loads, help="JSON of tri_ke, tri_ka, density, friction")
    ap.add_argument("--pin-waist", type=float, help="attachment stiffness that holds the highest opening")
    ap.add_argument("--clip", action="store_true", help="30 fps frames over the body sequence's duration (ignores --steps)")
    args = ap.parse_args()
    if args.export:
        return export(*args.export)
    if not args.out:
        ap.error("run_dir, body and out are required")
    if not (args.steps > 0 and 0 < args.stitch_stiffness < float("inf")):
        ap.error("--steps and --stitch-stiffness must be positive and finite")
    if not 0 <= args.damping < float("inf"):
        ap.error("--damping must be finite and >= 0")
    if args.pin_waist is not None and not 0 < args.pin_waist < float("inf"):
        ap.error("--pin-waist must be positive and finite")
    if args.body_radius is not None and not 0 < args.body_radius < 0.1:
        ap.error("--body-radius must be in (0, 0.1) m")
    build(args)


if __name__ == "__main__":
    main()

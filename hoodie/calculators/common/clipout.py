"""Output side of both motion engines: the output-only body projection (D-25) and the clip files. numpy + warp."""
import json
import shutil
import time

import numpy as np
import warp as wp

BODY_GAP_CM = 0.2  # NeDO's body_contact_radius
MAX_PUSH_CM = 1.0  # deeper than this is a failed drape, left for the penetration check
PUSH_PASSES = 3  # one push can land inside another body part
DEPTH_LIMIT_CM = 0.2  # D-06 / D-25, same value as wedit.drape.checks


@wp.func
def _push_point(mesh: wp.uint64, p: wp.vec3, accuracy: float):
    """(p moved outside if it is inside by at most MAX_PUSH_CM, depth of p inside the mesh); shared with the live gate.

    accuracy: of the winding number; warp's default 2.0 offline.
    """
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6, accuracy)
    if q.sign >= 0.0:
        return p, 0.0
    closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    depth = wp.length(closest - p)
    if depth > MAX_PUSH_CM:
        return p, depth
    normal = (closest - p) / depth if depth > 1.0e-4 else wp.mesh_eval_face_normal(mesh, q.face)
    return closest + normal * BODY_GAP_CM, depth


@wp.kernel
def _push_out(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    moved, _ = _push_point(mesh, points[i], 2.0)
    out[i] = moved


@wp.kernel
def _depth(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    _, depth = _push_point(mesh, points[i], 2.0)
    out[i] = depth


def body_mesh(body_v, body_f):
    wp.config.quiet = True
    wp.init()
    return wp.Mesh(points=wp.array(body_v, dtype=wp.vec3, device="cpu"),
                   indices=wp.array(np.asarray(body_f).ravel(), dtype=wp.int32, device="cpu"),
                   support_winding_number=True)


def depths(points, mesh):
    """Depth (cm) of each point inside the body mesh, 0 outside."""
    out = wp.zeros(len(points), dtype=wp.float32, device="cpu")
    wp.launch(_depth, dim=len(points), inputs=[mesh.id, wp.array(points, dtype=wp.vec3, device="cpu")],
              outputs=[out], device="cpu")
    return out.numpy().copy()


def push_out(points, body_v, body_f, mesh=None):
    """Points (cm) inside the body move BODY_GAP_CM outside its surface; all others are returned unchanged."""
    mesh = mesh or body_mesh(body_v, body_f)
    before = np.asarray(points, dtype=np.float32)
    now = before
    for _ in range(PUSH_PASSES):
        out = wp.zeros(len(now), dtype=wp.vec3, device="cpu")
        wp.launch(_push_out, dim=len(now), inputs=[mesh.id, wp.array(now, dtype=wp.vec3, device="cpu")],
                  outputs=[out], device="cpu")
        moved, now = not np.array_equal(out.numpy(), now), out.numpy().copy()
        if not moved:
            break
    result = np.array(points, dtype=float)
    changed = (now != before).any(1)
    result[changed] = now[changed]
    return result


def project_frames(frames, bodies, body_f, weld):
    """D-25: each frame (F,N,3 cm) projected against its own body frame; the solver state is not involved.

    Returns the float32 frames and per-frame metrics; vertex counts are welded vertices.
    """
    if len(frames) != len(bodies):
        raise ValueError("%d cloth frames but %d body frames" % (len(frames), len(bodies)))
    if not (np.isfinite(frames).all() and np.isfinite(bodies).all()):
        raise ValueError("NaN/inf in the clip frames")
    out = np.empty(np.shape(frames), dtype=np.float32)
    raw_max, projected, jump, passed = [], [], [], []
    for i, (cloth, body) in enumerate(zip(frames, bodies)):
        mesh = body_mesh(body, body_f)
        out[i] = cloth
        raw = depths(out[i], mesh)
        inside = np.flatnonzero(raw > 0)  # only these can move or fail; a whole-garment query is ~50 ms
        deep = False
        if len(inside):
            out[i, inside] = push_out(out[i, inside], body, body_f, mesh)
            deep = (depths(out[i, inside], mesh) > DEPTH_LIMIT_CM).any()
        moved = inside[(out[i, inside] != np.asarray(cloth, dtype=np.float32)[inside]).any(1)]
        raw_max.append(raw.max())
        projected.append(len(np.unique(weld[moved])))
        jump.append(np.linalg.norm(out[i] - out[i - 1], axis=1).max() if i else 0.0)
        passed.append(not deep)
    return out, dict(raw_max_depth_cm=np.array(raw_max, np.float32), projected_count=np.array(projected),
                     max_jump_cm=np.array(jump, np.float32), d25_pass=np.array(passed))


def write_body(job, body, out, root):
    """body.obj (static A45) or body_seq.npz (pose_ref: A45 -> the job's pose) in metres."""
    if job.get("pose_ref"):
        with np.load(root / job["pose_ref"]["path"]) as seq:
            np.savez(out / "body_seq.npz", vertices=seq["vertices"] / 100, body_triangles=seq["body_triangles"],
                     timestamps=seq["timestamps"])
            if "render_vertices" in seq.files:  # the body to show, where "vertices" is the collision body (D-30)
                render = seq["render_vertices"]
                if render.shape != seq["vertices"].shape or not np.isfinite(render).all():
                    raise ValueError("pose_ref render_vertices must be finite and shaped like vertices")
                np.savez(out / "render_seq.npz", vertices=render, timestamps=seq["timestamps"])
        return out / "body_seq.npz"
    with open(root / body["mesh"]["path"]) as src, open(out / "body.obj", "w") as obj:
        for line in src:
            if line.startswith("v "):
                obj.write("v %.10f %.10f %.10f\n" % tuple(float(x) / 100 for x in line.split()[1:4]))
            elif line.startswith("f "):
                obj.write(line)
    return out / "body.obj"


def write_clip(out, i, frames, bodies, body_f, timestamps, panels, solve_s):
    """Project run i's frames (cm) and write OUT/clip<i>.npz; panels = (rest_2d, faces, weld, panel).

    Returns (solve + projection seconds, the run's note line); ValueError on non-finite frames.
    """
    from clothmesh import body_at  # here: the live gate imports this module without it

    rest_2d, faces, weld, panel = panels
    began = time.monotonic()
    frames, metrics = project_frames(frames, bodies, body_f, weld)
    spent = time.monotonic() - began
    render = {}
    if (out / "render_seq.npz").is_file():
        with np.load(out / "render_seq.npz") as seq:
            render["render_body"] = body_at(seq["vertices"], seq["timestamps"], timestamps)
    np.savez(out / ("clip%d.npz" % i), frames=frames, body=bodies, body_triangles=body_f, timestamps=timestamps,
             rest_2d=rest_2d, faces=faces, weld=weld, panel=panel, **metrics, **render)
    note = "run %d: frames=%d solve_s=%.2f projection_s=%.2f d25_failed_frames=%d max_raw_depth_cm=%.2f" % (
        i, len(frames), solve_s, spent, (~metrics["d25_pass"]).sum(), metrics["raw_max_depth_cm"].max())
    return solve_s + spent, note


def write_clip_summary(out, garment, times, init_time, notes):
    """garment_segmentation.txt and calc.json, the files a clip run has beside its clip<run>.npz."""
    shutil.copy(next(garment.glob("*_sim_segmentation.txt")), out / "garment_segmentation.txt")
    (out / "calc.json").write_text(json.dumps({"drape_times_s": times, "init_time_s": init_time, "notes": notes}, indent=1))
    print("\n".join(notes))

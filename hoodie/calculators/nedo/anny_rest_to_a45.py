# usage: cd server && PYTHONPATH=scripts uv run python ../calculators/nedo/anny_rest_to_a45.py A45.obj OUT_DIR   (server env)
"""Anny body sequence rest pose -> A45 for a NeDO rollout: OUT_DIR/body_seq.npz (metres, Y-up) and rest.obj.

Bone rotations are interpolated from identity to the S0.3 A45 pose. A45.obj is the static S0.5 body;
the last frame must equal it, so the end-of-rollout penetration check runs against the same mesh.
"""
import argparse
from pathlib import Path

import numpy as np
import roma
import torch

import anny
from anny_gc_placement import read_obj_vertices  # server/scripts, via PYTHONPATH (see usage)
from spike_anny import ADULT, CONFIG, a45_pose

FRAMES, SECONDS = 30, 1.0  # intervals and duration of the motion; NeDO then holds the last frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a45", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    model = anny.Anny(**CONFIG)
    rest = model(phenotype_kwargs=ADULT)
    pose = a45_pose(model, rest["bone_poses"][0, :, :3, 3])
    rotvec = roma.rotmat_to_rotvec(pose[0, :, :3, :3])

    frames = []
    for s in np.linspace(0.0, 1.0, FRAMES + 1):
        step = pose.clone()
        step[0, :, :3, :3] = roma.rotvec_to_rotmat(rotvec * float(s))
        v = model(pose_parameters=step, phenotype_kwargs=ADULT)["vertices"][0].cpu().numpy()
        frames.append(v[:, [0, 2, 1]] * [1, 1, -1])  # native Z-up facing -Y -> Y-up facing +Z
    frames = np.stack(frames)
    frames[:, :, 1] -= frames[-1, :, 1].min()  # one floor offset (A45's) so the torso does not move

    faces = torch.as_tensor(model.faces).cpu().numpy()
    error = np.abs(frames[-1] - read_obj_vertices(args.a45)).max()
    assert error < 1e-5, f"last frame differs from {args.a45} by {error:.2e} m"
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "body_seq.npz", vertices=frames.astype(np.float32), body_triangles=faces,
             timestamps=np.linspace(0.0, SECONDS, FRAMES + 1))
    with open(args.out / "rest.obj", "w") as f:
        f.writelines(f"v {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in frames[0])
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
    travel = np.linalg.norm(frames - frames[0], axis=2).max(0)
    print(f"body_seq={args.out / 'body_seq.npz'} frames={len(frames)} a45_error_m={error:.1e} "
          f"max_travel_cm={travel.max() * 100:.1f} moved_over_1cm={int((travel > 0.01).sum())}")


if __name__ == "__main__":
    main()

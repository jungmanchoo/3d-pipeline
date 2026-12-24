"""Anny phenotype / local-change parameters -> trimesh in cm, Y-up, floor at y=0, facing +Z, posed A45.

scripts/spike_anny.py shares the pose code (docs/research/env-spike-s03.md). No Blender.
"""
import math
from functools import lru_cache
from pathlib import Path

import anny
import numpy as np
import pygltflib as gl
import roma
import torch
import trimesh

ADULT_AGE = 2 / 3  # "young" anchor; Anny's 0.5 default is not an adult
ARM_DEG = 45.0
ARMS_DOWN_DEG = 5.0  # side-view render pose (body-fit.md, protocol 2e)
VIEW_ARM_DEG = {"front": ARM_DEG, "side": ARMS_DOWN_DEG}  # the 2e photo poses
ARM_BONES = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")
CONFIG = dict(rig="anny", topology="anny", pose_parameterization="local-ref", local_changes="default")
# The 13 fitted values (body-fit.md "Optimised parameters").
PHENOTYPES = ("gender", "age", "muscle", "weight", "height", "proportions")
FIT_LOCAL_CHANGES = (
    "measure-bust-circ-incr",
    "measure-waist-circ-incr",
    "measure-hips-circ-incr",
    "measure-shoulder-dist-incr",
    "measure-upperarm-length-incr",
    "measure-lowerarm-length-incr",
    "torso-scale-depth-incr",
)
ADULT_AGE_BAND = (2 / 3, 1.0)
GENDER_VALUE = {"male": 0.0, "female": 1.0}  # ends of Anny's gender phenotype (anny/models/model_data.py:43)


@lru_cache(maxsize=1)
def _model():
    return anny.Anny(**CONFIG)


def _unit(v):
    return v / v.norm()


def _rot_between(a, b):
    """Minimal rotation taking direction a to direction b."""
    a, b = _unit(a), _unit(b)
    axis = torch.linalg.cross(a, b)
    s = axis.norm()
    if s < 1e-9:
        return torch.eye(3, dtype=a.dtype, device=a.device)
    return roma.rotvec_to_rotmat(axis / s * torch.atan2(s, a @ b))


def _a45_pose(model, heads, arm_deg=ARM_DEG, azimuth_deg=0.0):
    """local-ref deltas: arms straight at arm_deg from vertical, ankles under the hips, soles flat.
    azimuth_deg turns the raised arm from sideways (0) to forward (90).
    """
    idx = model.bone_labels.index
    pose = torch.eye(4, dtype=model.dtype, device=model.device).repeat(1, model.bone_count, 1, 1)

    def segment(a, b):
        return heads[idx(b)] - heads[idx(a)]

    for side, sign in (("L", 1.0), ("R", -1.0)):
        a, z = math.radians(arm_deg), math.radians(azimuth_deg)
        # native frame is Z-up, the front is -Y
        arm = heads.new_tensor([sign * math.sin(a) * math.cos(z), -math.sin(a) * math.sin(z), -math.cos(a)])
        up = _rot_between(segment(f"upperarm01.{side}", f"lowerarm01.{side}"), arm)
        fore = _rot_between(segment(f"lowerarm01.{side}", f"wrist.{side}"), up.T @ arm)
        v = segment(f"upperleg01.{side}", f"foot.{side}")
        leg = _rot_between(v, heads.new_tensor([0.0, v[1], -torch.hypot(v[0], v[2])]))
        for bone, rot in (("upperarm01", up), ("lowerarm01", fore), ("upperleg01", leg), ("foot", leg.T)):
            pose[0, idx(f"{bone}.{side}"), :3, :3] = rot
    return pose


def _number(value, low, high, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{what} must be a number in [{low:.3g}, {high:.3g}], got {value!r}")


def full_params(params: dict[str, float] | None = None) -> dict[str, float]:
    """All 13 values, validated. Unset phenotypes are Anny's 0.5 (age: adult), unset local changes 0."""
    params = dict(params or {})
    for name, value in params.items():
        if name in PHENOTYPES:
            _number(value, -1 / 3 if name == "age" else 0.0, 1.0, f"phenotype {name!r}")
        elif name in FIT_LOCAL_CHANGES:
            _number(value, -1.0, 1.0, f"local change {name!r}")
        else:
            known = ", ".join(PHENOTYPES + FIT_LOCAL_CHANGES)
            raise ValueError(f"unknown phenotype or local change {name!r}; known: {known}")
    return {**dict.fromkeys(PHENOTYPES, 0.5), "age": ADULT_AGE, **dict.fromkeys(FIT_LOCAL_CHANGES, 0.0), **params}


def faces() -> np.ndarray:
    """(F, 3) triangle vertex indices, the same for every body."""
    return _model().faces.cpu().numpy()


def skin_weight(prefixes: tuple[str, ...]) -> np.ndarray:
    """(V,) summed skin weight of the bones whose name starts with one of the prefixes."""
    model = _model()
    bones = [i for i, name in enumerate(model.bone_labels) if name.startswith(prefixes)]
    indices = model.vertex_bone_indices.long()
    weight = model.vertex_bone_weights * torch.isin(indices, torch.tensor(bones, device=indices.device))
    return weight.sum(1).cpu().numpy()


@lru_cache(maxsize=1)
def arm_vertices() -> np.ndarray:
    """(V,) bool: vertices skinned mostly to an arm or hand bone."""
    return skin_weight(ARM_BONES) > 0.5


def _to_contract(v):
    """(x, y, z) m Z-up -> (x, z, -y) cm Y-up (floor not yet at 0)."""
    return v[..., [0, 2, 1]] * v.new_tensor([100.0, 100.0, -100.0])


def _forward(params, arm_deg):
    """(posed Anny output, vertices in cm Y-up with floor at 0, the floor offset); differentiable in tensor params.

    The pose is computed on a detached rest body.
    """
    model = _model()
    phenotype = {k: v for k, v in params.items() if k in PHENOTYPES}
    local = {k: v for k, v in params.items() if k in FIT_LOCAL_CHANGES}

    def detached(d):
        return {k: v.detach() if torch.is_tensor(v) else v for k, v in d.items()}

    with torch.no_grad():
        rest = model(phenotype_kwargs=detached(phenotype), local_changes_kwargs=detached(local))
        pose = _a45_pose(model, rest["bone_poses"][0, :, :3, 3], arm_deg)
    out = model(pose_parameters=pose, phenotype_kwargs=phenotype, local_changes_kwargs=local)
    v = _to_contract(out["vertices"][0])
    floor = torch.stack((v.new_tensor(0.0), v[:, 1].min(), v.new_tensor(0.0)))
    return out, v - floor, floor


def body_tensors(params: dict[str, torch.Tensor], arm_deg: float = ARM_DEG) -> torch.Tensor:
    """(V, 3) cm Y-up, differentiable. `params` are trusted scalar tensors (fit loop); age defaults to adult."""
    return _forward({"age": ADULT_AGE, **params}, arm_deg)[1]


def parameter_space(gender: str | None = None) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """(names, prior values, lower bounds, upper bounds) of the fitted parameters; age stays adult.
    A given gender ("female" | "male") is fixed: its prior value and both bounds are that end.
    """
    prior = full_params()
    names = list(PHENOTYPES + FIT_LOCAL_CHANGES)
    start = torch.tensor([prior[n] for n in names], dtype=torch.float64)
    low = torch.tensor([0.0 if n in PHENOTYPES else -1.0 for n in names], dtype=torch.float64)
    high = torch.ones_like(start)
    age = names.index("age")
    low[age], high[age] = ADULT_AGE_BAND
    if gender is not None:
        g = names.index("gender")
        start[g] = low[g] = high[g] = GENDER_VALUE[gender]
    return names, start, low, high


def parameter_kinks() -> torch.Tensor:
    """Per parameter (parameter_space order), the value where Anny's blendshape interpolation changes slope; NaN if none.

    Phenotypes with a middle anchor at 0.5, and local changes at 0 (separate decr/incr targets).
    """
    middle = ("muscle", "weight", "height", "proportions")
    return torch.tensor([0.5 if n in middle else 0.0 if n in FIT_LOCAL_CHANGES else math.nan
                         for n in PHENOTYPES + FIT_LOCAL_CHANGES], dtype=torch.float64)


def posed_batch(values: torch.Tensor, arm_degs: tuple[float, ...]) -> list[torch.Tensor]:
    """(B, 13) parameters in parameter_space order -> one (B, V, 3) cm Y-up tensor per arm angle, no gradients.

    Every row takes the pose of row 0's rest body, so finite differences match body_tensors' detached pose.
    """
    model = _model()
    columns = dict(zip(PHENOTYPES + FIT_LOCAL_CHANGES, values.unbind(1)))
    kwargs = dict(phenotype_kwargs={k: columns[k] for k in PHENOTYPES},
                  local_changes_kwargs={k: columns[k] for k in FIT_LOCAL_CHANGES})
    posed = []
    with torch.no_grad():
        heads = model(**kwargs)["bone_poses"][0, :, :3, 3]
        for arm_deg in arm_degs:
            pose = _a45_pose(model, heads, arm_deg).repeat(len(values), 1, 1, 1)
            v = _to_contract(model(pose_parameters=pose, **kwargs)["vertices"])
            v[..., 1] -= v[..., 1].amin(dim=1, keepdim=True)
            posed.append(v)
    return posed


def _shape_kwargs(params):
    return dict(phenotype_kwargs={k: params[k] for k in PHENOTYPES},
                local_changes_kwargs={k: params[k] for k in FIT_LOCAL_CHANGES})


def rest_heads(params: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Bone name -> rest joint position in Anny's native frame (m, Z-up, front -Y, left +X)."""
    model = _model()
    with torch.no_grad():
        out = model(**_shape_kwargs(full_params(params)))
    return dict(zip(model.bone_labels, out["bone_poses"][0, :, :3, 3].cpu().numpy()))


def bone_parents() -> dict[str, str | None]:
    """Bone name -> its parent's name (None for the root), parents before children."""
    model = _model()
    return {name: model.bone_labels[p] if p >= 0 else None for name, p in zip(model.bone_labels, model.bone_parents)}


def a45_rotations(params: dict[str, float] | None = None, arm_deg: float = ARM_DEG,
                  azimuth_deg: float = 0.0) -> dict[str, np.ndarray]:
    """The pose_body rotations of build_body(params, arm_deg); azimuth_deg 90 raises the arms forward instead."""
    model = _model()
    heads = torch.as_tensor(np.stack(list(rest_heads(params).values())), dtype=model.dtype, device=model.device)
    rots = _a45_pose(model, heads, arm_deg, azimuth_deg)[0, :, :3, :3].cpu().numpy()
    return {name: rot for name, rot in zip(model.bone_labels, rots) if not np.array_equal(rot, np.eye(3))}


def pose_body(params: dict[str, float] | None, local_rot: dict[str, np.ndarray], floor: bool = True) -> np.ndarray:
    """(V, 3) cm Y-up, floor at 0. local_rot: bone name -> 3x3 local-ref rotation (axes of Anny's native frame,
    see rest_heads); a bone's world rotation is its parent's times this one. Missing bones are identity.
    floor=False keeps the root joint at the origin instead (the lowest vertex is then wherever the pose puts it).
    """
    model = _model()
    pose = torch.eye(4, dtype=model.dtype, device=model.device).repeat(1, model.bone_count, 1, 1)
    for name, rot in local_rot.items():
        if name not in model.bone_labels:
            raise ValueError(f"unknown bone {name!r}")
        rot = np.asarray(rot, dtype=float)
        if not (rot.shape == (3, 3) and np.allclose(rot @ rot.T, np.eye(3), atol=1e-4) and np.linalg.det(rot) > 0):
            raise ValueError(f"local_rot[{name!r}] is not a 3x3 rotation matrix")
        pose[0, model.bone_labels.index(name), :3, :3] = torch.as_tensor(rot, dtype=model.dtype, device=model.device)
    with torch.no_grad():
        out = model(pose_parameters=pose, **_shape_kwargs(full_params(params)))
    v = _to_contract(out["vertices"][0])
    if floor:
        v[:, 1] -= v[:, 1].min()
    return v.cpu().numpy()


def build_body(params: dict[str, float] | None = None, arm_deg: float = ARM_DEG) -> trimesh.Trimesh:
    """Vertex order is Anny's. See full_params for names, ranges and defaults."""
    _number(arm_deg, 0.0, 90.0, "arm_deg")
    params = full_params(params)
    with torch.no_grad():
        verts = _forward(params, arm_deg)[1].cpu().numpy()
    return trimesh.Trimesh(verts, faces(), process=False)


def write_skinned_glb(params: dict[str, float], path: Path) -> trimesh.Trimesh:
    """Skinned GLB in cm, Y-up; the A45 pose is its bind pose. Returns build_body(params), from the same forward."""
    params = full_params(params)
    model = _model()
    with torch.no_grad():
        out, verts, floor = _forward(params, ARM_DEG)
        globals_ = out["bone_poses"][0].clone()
        axes = globals_.new_tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # the rotation part of _to_contract
        globals_[:, :3, :3] = axes @ globals_[:, :3, :3]
        globals_[:, :3, 3] = _to_contract(globals_[:, :3, 3]) - floor
    mesh = trimesh.Trimesh(verts.cpu().numpy(), faces(), process=False)
    # shortcut: 4 influences per vertex (three.js limit); affects re-posing only, not the A45 bind pose.
    weights, joints = top4(model.vertex_bone_weights, model.vertex_bone_indices.long())
    write_glb(Path(path), mesh.vertices, mesh.faces, mesh.vertex_normals, joints.cpu().numpy(), weights.cpu().numpy(),
              globals_.cpu().numpy(), list(model.bone_parents), list(model.bone_labels))
    return trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)  # without the normals cached on mesh


def top4(weights, indices):
    w, k = weights.topk(4, dim=1)
    return w / w.sum(1, keepdim=True), indices.gather(1, k)


def write_glb(path, verts, faces, normals, joints, weights, globals_, parents, names):
    """verts (V,3) cm; globals_ (J,4,4) joint world matrices; the given pose is the bind pose."""
    blob = bytearray()
    views, accessors = [], []

    def add(array, ctype, kind, target=None, bounds=False):
        while len(blob) % 4:
            blob.append(0)
        data = array.tobytes()
        views.append(gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target))
        blob.extend(data)
        acc = gl.Accessor(bufferView=len(views) - 1, componentType=ctype, count=len(array), type=kind)
        if bounds:
            acc.min, acc.max = array.min(0).tolist(), array.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    ab, eab = gl.ARRAY_BUFFER, gl.ELEMENT_ARRAY_BUFFER
    attributes = gl.Attributes(
        POSITION=add(verts.astype(np.float32), gl.FLOAT, "VEC3", ab, bounds=True),
        NORMAL=add(normals.astype(np.float32), gl.FLOAT, "VEC3", ab),
        JOINTS_0=add(joints.astype(np.uint16), gl.UNSIGNED_SHORT, "VEC4", ab),
        WEIGHTS_0=add(weights.astype(np.float32), gl.FLOAT, "VEC4", ab),
    )
    indices = add(faces.astype(np.uint32).reshape(-1), gl.UNSIGNED_INT, "SCALAR", eab)
    ibm = np.linalg.inv(globals_).transpose(0, 2, 1).astype(np.float32)  # glTF is column-major
    ibm_acc = add(ibm, gl.FLOAT, "MAT4")

    nodes = []
    for j, (name, parent) in enumerate(zip(names, parents)):
        local = globals_[j] if parent < 0 else np.linalg.inv(globals_[parent]) @ globals_[j]
        quat = roma.rotmat_to_unitquat(torch.from_numpy(local[:3, :3].copy())).tolist()  # xyzw
        nodes.append(gl.Node(name=name, translation=local[:3, 3].tolist(), rotation=quat,
                             children=[c for c, p in enumerate(parents) if p == j]))
    nodes.append(gl.Node(name="body", mesh=0, skin=0))
    roots = [j for j, p in enumerate(parents) if p < 0]

    gltf = gl.GLTF2(
        asset=gl.Asset(version="2.0", generator="wedit"),
        scene=0,
        scenes=[gl.Scene(nodes=roots + [len(nodes) - 1])],
        nodes=nodes,
        meshes=[gl.Mesh(primitives=[gl.Primitive(attributes=attributes, indices=indices)])],
        skins=[gl.Skin(joints=list(range(len(names))), inverseBindMatrices=ibm_acc, skeleton=roots[0])],
        accessors=accessors,
        bufferViews=views,
        buffers=[gl.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(bytes(blob))
    path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(path))

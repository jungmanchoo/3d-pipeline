"""Garment and body mesh input shared by the calculator CLIs. numpy only: it also loads in the GarmentCode env."""
import numpy as np

CLIP_FPS = 30  # clip output rate of both engines


def read_obj(path):
    v, vt, fv, ft = [], [], [], []
    for line in open(path):
        key, *items = line.split() or [""]
        if key == "v":
            v.append(items[:3])
        elif key == "vt":
            vt.append(items[:2])
        elif key == "f":
            corners = [c.split("/") for c in items]
            assert len(corners) == 3, f"{path}: non-triangle face"
            fv.append([int(c[0]) - 1 for c in corners])
            ft.append([int(c[1]) - 1 for c in corners if len(c) > 1 and c[1]])
    v = np.array(v, dtype=float)
    assert len(v) and fv and np.isfinite(v).all(), f"{path}: empty or non-finite mesh"
    return v, np.array(vt, dtype=float), np.array(fv), np.array(ft)


def components(edges, count):
    """Connected component of each of `count` nodes, numbered by each component's lowest node."""
    label = np.arange(count)
    while True:
        before = label.copy()
        np.minimum.at(label, edges[:, 0], label[edges[:, 1]])
        np.minimum.at(label, edges[:, 1], label[edges[:, 0]])
        label = label[label]
        if np.array_equal(label, before):
            return np.unique(label, return_inverse=True)[1].astype(np.int32)


def flat_panels(path):
    """Unwelded panels: rest 2D (cm), 3D (cm), faces, welded vertex id and panel id per panel vertex."""
    v, vt, fv, ft = read_obj(path)
    assert ft.shape == fv.shape, f"{path}: faces need UVs"
    pairs, faces = np.unique(np.stack((fv.ravel(), ft.ravel()), 1), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    weld, uv = pairs[:, 0], vt[pairs[:, 1]]
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    panel = components(edges, len(pairs))

    # GarmentCode divides UVs by one scale per axis; recover both from faces that touch no seam.
    seam = np.bincount(weld, minlength=len(v))[weld] > 1
    interior = edges[~seam[edges].any(1)]
    d_uv = uv[interior[:, 1]] - uv[interior[:, 0]]
    length2 = ((v[weld[interior[:, 1]]] - v[weld[interior[:, 0]]]) ** 2).sum(1)
    scale = np.sqrt(np.linalg.lstsq(d_uv**2, length2, rcond=None)[0])
    error = np.abs(np.linalg.norm(d_uv * scale, axis=1) - np.sqrt(length2)).max()
    assert error < 0.05, f"UV -> cm scale does not fit the mesh (max edge error {error:.3f} cm)"
    return uv * scale, v[weld], faces, weld, panel


def read_body(path):
    """Vertex frames (F, V, 3) in metres, triangles and timestamps (s) from a static OBJ or a sequence NPZ."""
    if path.suffix == ".npz":
        with np.load(path) as b:
            frames, faces, times = b["vertices"], b["body_triangles"], b["timestamps"]
    else:
        v, _, faces, _ = read_obj(path)
        frames, times = v[None], np.zeros(1)
    assert frames.ndim == 3 and frames.shape[2] == 3 and len(frames), f"{path}: vertices must be (frames, V, 3)"
    assert np.isfinite(frames).all(), f"{path}: non-finite body vertex"
    assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces), f"{path}: triangles must be (T, 3)"
    assert 0 <= faces.min() and faces.max() < frames.shape[1], f"{path}: triangle index out of range"
    assert times.shape == (len(frames),) and np.isfinite(times).all() and (np.diff(times) > 0).all(), \
        f"{path}: need one increasing timestamp per frame"
    height = np.ptp(frames[..., 1], axis=1)
    assert ((height > 0.5) & (height < 3.0)).all(), f"{path}: body is not in metres/Y-up"  # units check only
    return frames, faces, times


def body_at(frames, times, t):
    """Body vertices at each time in t, linear between the sequence's frames and held outside them."""
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    a = np.clip((t - times[i]) / (times[i + 1] - times[i]), 0.0, 1.0)[:, None, None]
    return ((1 - a) * frames[i] + a * frames[i + 1]).astype(np.float32)


def clip_frames(times):
    """Whole 30 fps output intervals in the sequence's duration (a shorter tail is dropped); a clip has one more frame."""
    frames = int((times[-1] - times[0]) * CLIP_FPS + 1e-3)  # 1e-3 frame: float32 timestamps
    assert frames >= 1, "clip mode needs a pose sequence of at least 1/30 s"
    return frames

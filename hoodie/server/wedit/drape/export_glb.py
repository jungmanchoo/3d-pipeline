"""Draped garment (OBJ + per-vertex GarmentCode labels) -> GLB with _PANEL/_EDGE vertex attributes (plan S0.4).

No Blender. Panel names and seam names live in the DrapeResult (contracts.md); the GLB carries integer ids.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh


class ExportError(ValueError):
    pass


# a panel identifier, or one or more comma-separated stitch ids
_LABEL = re.compile(r"stitch_\d+(,stitch_\d+)*|(?!stitch_)[A-Za-z][A-Za-z0-9_]*")


def read_obj_positions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertex positions in file order and triangle indices; ignores uv/normal splits that trimesh would add."""
    verts, faces = [], []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        kind, *tokens = line.split() or [""]
        try:
            if kind == "v":
                xyz = [float(x) for x in tokens[:3]]
                if len(xyz) != 3 or not np.isfinite(xyz).all():
                    raise ValueError("need 3 finite coordinates")
                verts.append(xyz)
            elif kind == "f":
                idx = [int(tok.split("/")[0]) - 1 for tok in tokens]
                faces.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))  # fan
        except ValueError as exc:
            raise ExportError(f"{path}:{number}: bad line {line!r}: {exc}") from None
    if not verts or not faces:
        raise ExportError(f"{path}: no vertices or faces")
    v, f = np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    if f.min() < 0 or f.max() >= len(v):
        raise ExportError(f"{path}: face index out of range")
    return v, f


def split_labels(lines: list[str], faces: np.ndarray) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """GarmentCode labels are a panel name, or stitch ids for seam vertices. Seam vertices get the
    majority panel of their face neighbours and the first stitch id as edge label."""
    n = len(lines)
    for i, s in enumerate(lines):
        if not _LABEL.fullmatch(s):
            raise ExportError(f"vertex {i}: unknown label {s!r}")
    panels = sorted({s for s in lines if not s.startswith("stitch_")})
    if not panels:
        raise ExportError("no panel labels")
    stitches = sorted({t for s in lines if s.startswith("stitch_") for t in s.split(",")}, key=lambda t: int(t.split("_")[1]))
    pid = {p: i for i, p in enumerate(panels)}
    sid = {s: i for i, s in enumerate(stitches)}
    panel = np.full(n, -1, dtype=np.int32)
    edge = np.full(n, -1, dtype=np.int32)
    for i, s in enumerate(lines):
        if s in pid:
            panel[i] = pid[s]
        else:
            edge[i] = sid[s.split(",")[0]]
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for a, b, c in faces:
        neighbours[a] += [b, c]
        neighbours[b] += [a, c]
        neighbours[c] += [a, b]
    for _ in range(3):  # seams can be a few vertices wide
        before = panel.copy()  # vote from the previous pass only, so the result ignores vertex order
        for i in np.where(before < 0)[0]:
            votes = Counter(before[j] for j in neighbours[i] if before[j] >= 0)
            if votes:
                panel[i] = votes.most_common(1)[0][0]
    if (panel < 0).any():
        raise ExportError(f"{int((panel < 0).sum())} seam vertices have no panel neighbour")
    return panel, panels, edge, stitches


def _fabric(uv: np.ndarray, image) -> trimesh.visual.TextureVisuals:
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicFactor=0.0, roughnessFactor=0.8, doubleSided=False)
    return trimesh.visual.TextureVisuals(uv=uv, material=material)


def export_glb(obj_path: Path, seg_path: Path, out_path: Path, texture=None) -> dict:
    """Write a GLB (cm, Y-up as produced by GarmentCode) and return the label maps for the DrapeResult.

    _EDGE holds one stitch per vertex (the first); "multi_edge" lists all of them for vertices on several seams.
    With a `texture` (wedit.drape.texture.bake) the GLB has the flat panel vertices (seams not welded), their UVs
    and a baseColorTexture, plus a second mesh for the inside faces in plain fabric; both are single-sided.
    """
    v, f = read_obj_positions(obj_path)
    lines = Path(seg_path).read_text().splitlines()
    if len(lines) != len(v):
        raise ExportError(f"{len(lines)} labels for {len(v)} vertices")
    panel, panels, edge, stitches = split_labels(lines, f)
    multi = {i: [stitches.index(t) for t in s.split(",")] for i, s in enumerate(lines) if "," in s}
    if texture is not None:
        weld = texture.weld
        if weld.min() < 0 or weld.max() >= len(v):
            raise ExportError(f"texture is for another mesh: vertex {int(weld.max())} of {len(v)}")
        unknown = sorted(set(texture.names) - set(panels))
        if unknown:
            raise ExportError(f"texture is for another mesh: panels {unknown}")
        # a flat vertex knows its own panel, also on a seam
        panel = np.array([panels.index(n) for n in texture.names], dtype=np.int32)[texture.panel]
        v, f, edge = v[weld], texture.faces, edge[weld]
        multi = {i: multi[w] for i, w in enumerate(weld.tolist()) if w in multi}
    mesh = trimesh.Trimesh(v, f, process=False)
    mesh.vertex_attributes["_PANEL"] = panel.astype(np.float32)
    mesh.vertex_attributes["_EDGE"] = edge.astype(np.float32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    content = mesh
    if texture is not None:
        mesh.visual = _fabric(texture.uv, texture.image)
        # the same triangles turned round, so a print never shows (mirrored) on the inside through an opening
        inside = trimesh.Trimesh(v, f[:, ::-1], process=False)
        inside.visual = _fabric(np.zeros((len(v), 2)), texture.plain)
        inside.vertex_attributes.update(mesh.vertex_attributes)  # every mesh keeps the labels
        content = trimesh.Scene([mesh, inside])
    content.export(out_path, file_type="glb")
    return {"panel_labels": panels, "edge_labels": stitches, "vertex_count": len(v), "multi_edge": multi}

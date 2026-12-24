"""Garment texture: base colour with the cloth's speckle, the product photos' prints and the pocket outline on the
flat panels
(docs/specs/product-reader.md). The atlas is GarmentCode's own flat 2D layout, so UVs need no unwrapping.

Positions are measured on the photo from the neck (HPS) down, scaled so HPS -> hem is chart A, and laid on the
flat front/back torso panels from their centre line and top edge.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ..measure.garment_landmarks import panel_names
from ..schema import GarmentDesign
from ..sizechart.product import foreground, load_rgb

TEXTURE_PX = 2048
ATLAS_MARGIN_CM = 3.0
INK_FROM, INK_FULL = 20.0, 80.0  # RGB distance from the fabric around a print: transparent .. opaque
# shortcut: kangaroo pocket outline as (x / chart C, depth / chart A), read off one product photo;
# move into GarmentDesign when a second pocket shape is needed.
POCKET = [(-0.23, 0.62), (0.23, 0.62), (0.33, 0.74), (0.36, 0.90), (-0.36, 0.90), (-0.33, 0.74)]
POCKET_LINE_CM = 0.4
_TORSO = {"front": "ftorso", "back": "btorso"}
# the flat piece of cloth whose speckle (heather) is tiled over the garment: x of chart C from the centre (from, to),
# depth of chart A (from, to); above the pocket and beside a chest print
SPECKLE_BOX = (0.05, 0.30, 0.30, 0.55)
SPECKLE_SHADING_CM = 0.5  # what varies over more than this is light and folds, not the cloth's own colour


class TextureError(ValueError):
    pass


@dataclass(frozen=True)
class Texture:
    uv: np.ndarray  # (N, 2) per flat panel vertex, v up
    weld: np.ndarray  # (N,) flat panel vertex -> vertex of the welded OBJ
    faces: np.ndarray  # (T, 3) on flat panel vertices
    panel: np.ndarray  # (N,) index into names
    names: list[str]
    plain: Image.Image  # for the inside faces: fabric only
    image: Image.Image


def photo_frame(rgb: np.ndarray, hood: bool) -> tuple[float, float, float]:
    """(centre column, HPS row, hem row) of a garment seen straight on.

    Without a hood the HPS is the top of the silhouette. With one it is where the hood meets the shoulders:
    the first narrowing below the hood's widest part. shortcut: a few cm off if the hood hides the neck.
    """
    mask = foreground(rgb)
    used = np.flatnonzero(mask.any(axis=1))
    # the garment is the tallest block of rows; specks above or below it are ignored
    rows = max(np.split(used, np.flatnonzero(np.diff(used) > 1) + 1), key=len)
    mask = mask[: rows[-1] + 1].copy()
    mask[: rows[0]] = False
    centre = float(np.nonzero(mask)[1].mean())
    middle = mask[:, max(int(centre) - 20, 0):int(centre) + 20]
    middle = middle[:, middle.any(axis=0)]
    if not middle.shape[1]:
        raise TextureError("no garment at the centre of the photo")
    hem = float(np.median(len(mask) - 1 - np.argmax(middle[::-1], axis=0)))
    if not hood:
        return centre, float(rows[0]), hem
    width = np.array([np.ptp(np.flatnonzero(mask[r])) if mask[r].any() else 0
                      for r in range(int(rows[0]), int(rows[0] + hem) // 2)])
    outline = width
    if len(width) >= 9:  # a single ragged row of the outline is not a narrowing
        width = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(width, 4, mode="edge"), 9), axis=1)
    widest = np.maximum.accumulate(width) if len(width) else width
    narrowing = np.flatnonzero(width < 0.98 * widest)
    if len(narrowing):
        below = width[narrowing[0]:]
        flare = np.flatnonzero(below > 1.05 * np.minimum.accumulate(below))
        if len(flare):
            neck = int(narrowing[0] + np.argmin(below[:flare[0]]))
            start = max(neck - 4, 0)  # the median leans toward the gentler side: take the outline's own minimum
            return centre, float(rows[0] + start + np.argmin(outline[start : neck + 5])), hem
    raise TextureError("cannot find where the hood meets the shoulders in the photo")


def _axes(rest: np.ndarray, positions: np.ndarray, name: str) -> np.ndarray:
    """2x2 signed permutation M with rest @ M = (world x, up): the atlas may mirror a panel."""
    u, _, vt = np.linalg.svd((rest - rest.mean(0)).T @ (positions[:, :2] - positions[:, :2].mean(0)))
    fitted = u @ vt
    snapped = np.where(np.abs(fitted) > 0.5, np.sign(fitted), 0.0)
    if np.abs(fitted - snapped).max() > 0.5 or abs(np.linalg.det(snapped)) != 1:
        raise TextureError(f"panel {name}: flat layout is rotated against the drape")
    return snapped


def _layer(design: GarmentDesign, face: str, photo: np.ndarray, frame: tuple, ppc: float,
           length: float, chest_half: float, base: np.ndarray) -> Image.Image:
    """RGBA in the pixels of the `face` photo: its prints' ink and, in front, the pocket outline."""
    centre, hps, _ = frame
    layer = Image.new("RGBA", (photo.shape[1], photo.shape[0]), (0, 0, 0, 0))
    if face == "front" and design.features.pocket:
        outline = [(centre + x * chest_half * ppc, hps + d * length * ppc) for x, d in POCKET]
        ImageDraw.Draw(layer).line([*outline, outline[0]], fill=(*(int(c * 0.72) for c in base), 255),
                                   width=max(1, round(POCKET_LINE_CM * ppc)), joint="curve")
    for region in design.prints:
        if region.panel != face:
            continue
        if region.photo != face:
            raise TextureError(f"a {face} print must be boxed in the {face} photo")
        x0, y0, x1, y1 = region.bbox_px
        x_cm, depth_cm = ((x0 + x1) / 2 - centre) / ppc, ((y0 + y1) / 2 - hps) / ppc
        if not (abs(x_cm) <= chest_half / 2 and 0 <= depth_cm <= length):
            raise TextureError(f"print box {region.bbox_px} is off the garment torso")
        if x1 > photo.shape[1] or y1 > photo.shape[0]:
            raise TextureError(f"print box {region.bbox_px} is outside the {photo.shape[1]}x{photo.shape[0]} {face} photo")
        crop = photo[y0:y1, x0:x1].astype(float)
        border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
        distance = np.linalg.norm(crop - np.median(border, axis=0), axis=2)
        alpha = np.clip((distance - INK_FROM) / (INK_FULL - INK_FROM), 0, 1) * 255
        if not alpha.any():
            raise TextureError(f"print box {region.bbox_px} holds nothing that differs from the fabric")
        patch = Image.fromarray(np.dstack((crop, alpha)).round().astype(np.uint8), "RGBA")
        layer.alpha_composite(patch, (x0, y0))
    return layer


def _speckle(photo: np.ndarray, frame: tuple, ppc: float, length: float, chest_half: float, prints: list,
             cm_per_px: float) -> np.ndarray | None:
    """(TEXTURE_PX, TEXTURE_PX) brightness of the cloth round 1, tiled from a flat piece of it in the front photo,
    so contrast and grain size are the photo's; None where the photo has no clear piece."""
    centre, hps, _ = frame
    near, far, top, bottom = SPECKLE_BOX
    boxes = [p.bbox_px for p in prints]
    for side in (-1, 1):  # the other side of the centre when a print is in the way
        x0, x1 = sorted(int(centre + side * x * chest_half * ppc) for x in (near, far))
        y0, y1 = (int(hps + d * length * ppc) for d in (top, bottom))
        inside = 0 <= x0 and x1 <= photo.shape[1] and 0 <= y0 and y1 <= photo.shape[0]
        if inside and not any(b[0] < x1 and b[2] > x0 and b[1] < y1 and b[3] > y0 for b in boxes):
            break
    else:
        return None
    crop = Image.fromarray(photo[y0:y1, x0:x1]).convert("L")
    radius = SPECKLE_SHADING_CM * ppc
    margin = round(2 * radius)  # the blur is one-sided there
    if min(crop.size) < 2 * margin + 16:
        return None
    grey = np.asarray(crop, float)
    high = (grey - np.asarray(crop.filter(ImageFilter.GaussianBlur(radius)), float))[margin:-margin, margin:-margin]
    limit = 3 * high.std()  # a crease or a stitch in the piece is not speckle
    high = np.clip(high - high.mean(), -limit, limit) / max(grey.mean(), 1.0)
    scale = 1 / (ppc * cm_per_px)  # texture px per photo px
    tile = Image.fromarray(high.astype(np.float32))
    tile = np.asarray(tile.resize((round(tile.width * scale), round(tile.height * scale)), Image.Resampling.BICUBIC))
    pad = [(0, max(TEXTURE_PX - n, 0)) for n in tile.shape]
    return 1 + np.pad(tile, pad, mode="symmetric")[:TEXTURE_PX, :TEXTURE_PX]  # mirrored: no step where tiles meet


def bake(mesh_npz: Path | dict, labels: list[str], design: GarmentDesign, front: bytes, back: bytes,
         total_length_cm: float, chest_half_cm: float) -> Texture:
    """`mesh_npz`: a drape's mesh.npz, or a dict of the same arrays (a clip frame); `labels`: its segmentation
    lines; lengths are chart A and C. The photos are read only for prints or a pocket."""
    for name, value in (("total_length_cm", total_length_cm), ("chest_half_cm", chest_half_cm)):
        if not (np.isfinite(value) and 20 <= value <= 150):
            raise TextureError(f"{name} must be 20..150 cm, got {value}")
    keys = ("positions", "rest_2d", "faces", "weld", "panel")
    if isinstance(mesh_npz, dict):
        positions, rest, faces, weld, panel = (np.asarray(mesh_npz[k]) for k in keys)
        mesh_npz = "mesh"  # for the messages below
    else:
        with np.load(mesh_npz) as m:
            positions, rest, faces, weld, panel = (m[k] for k in keys)
    if not (np.isfinite(rest).all() and np.isfinite(positions).all()):
        raise TextureError(f"{mesh_npz}: non-finite vertex")
    if not len(positions) == len(rest) == len(weld) == len(panel) or weld.max() >= len(labels):
        raise TextureError(f"{mesh_npz}: arrays do not match each other or the {len(labels)} labels")
    names = panel_names(labels, weld, panel)
    # the textured side of a torso panel must be its outside: front faces look to +z, back faces to -z
    faces = faces.copy()
    for i, name in enumerate(names):
        outward = 1 if _TORSO["front"] in name else -1 if _TORSO["back"] in name else 0
        own = panel[faces[:, 0]] == i
        a, b, c = (positions[faces[own, k]] for k in range(3))
        if outward * np.cross(b - a, c - a)[:, 2].sum() < 0:
            faces[own] = faces[own][:, ::-1]

    origin = rest.min(0) - ATLAS_MARGIN_CM
    side = float((rest - origin).max() + ATLAS_MARGIN_CM)  # cm across the square atlas
    cm_per_px = side / TEXTURE_PX
    uv = (rest - origin) / side
    pixels = np.column_stack((uv[:, 0], 1 - uv[:, 1])) * TEXTURE_PX
    base = np.array(design.colour_rgb)
    atlas = Image.new("RGB", (TEXTURE_PX, TEXTURE_PX), tuple(design.colour_rgb))

    for face, photo_bytes in (("front", front), ("back", back)):
        if not (any(p.panel == face for p in design.prints) or (face == "front" and design.features.pocket)):
            continue
        torso = [i for i, n in enumerate(names) if _TORSO[face] in n]
        if not torso:
            raise TextureError(f"no {_TORSO[face]} panel among {names}")
        photo = load_rgb(photo_bytes)
        frame = photo_frame(photo, design.features.hood)
        centre, hps, hem = frame
        ppc = (hem - hps) / total_length_cm
        if not ppc > 0:
            raise TextureError(f"{face} photo: the hem is not below the neck")
        layer = _layer(design, face, photo, frame, ppc, total_length_cm, chest_half_cm, base)
        if face == "front":  # the first face, so the prints go on top
            front_prints = [p for p in design.prints if p.panel == "front"]
            speckle = _speckle(photo, frame, ppc, total_length_cm, chest_half_cm, front_prints, cm_per_px)
            if speckle is not None:
                cloth = np.asarray(atlas, np.float32) * speckle[..., None]
                atlas = Image.fromarray(cloth.round().clip(0, 255).astype(np.uint8))
        mirror = 1 if face == "front" else -1  # seen from behind, world +x is on the viewer's left
        for i in torso:
            ids = panel == i
            axes = _axes(rest[ids], positions[ids], names[i])
            x, up = (rest[ids] @ axes).T
            # halves meet on the centre line: the wearer's left half lies on +x
            zero = x.min() if names[i].startswith("left_") else x.max() if names[i].startswith("right_") \
                else (x.min() + x.max()) / 2
            top = up.max()

            def to_photo(col: float, row: float) -> np.ndarray:
                q = (origin + np.array([col, TEXTURE_PX - row]) * cm_per_px) @ axes
                return np.array([centre + mirror * (q[0] - zero) * ppc, hps + (top - q[1]) * ppc])

            start = to_photo(0, 0)
            dx, dy = to_photo(1, 0) - start, to_photo(0, 1) - start
            warped = layer.transform(atlas.size, Image.Transform.AFFINE,
                                     (dx[0], dy[0], start[0], dx[1], dy[1], start[1]), Image.Resampling.BILINEAR)
            mask = Image.new("L", atlas.size, 0)
            draw = ImageDraw.Draw(mask)
            for triangle in faces[ids[faces[:, 0]]]:
                draw.polygon([tuple(pixels[v]) for v in triangle], fill=255, outline=255)
            atlas.paste(warped.convert("RGB"), (0, 0), ImageChops.multiply(warped.getchannel("A"), mask))

    return Texture(uv=uv, weld=weld, faces=faces, panel=panel, names=names, image=_png(atlas),
                   plain=_png(Image.new("RGB", (4, 4), tuple(design.colour_rgb))))


def _png(image: Image.Image) -> Image.Image:
    """trimesh embeds an image in its own format; an image made in memory needs one."""
    out = io.BytesIO()
    image.save(out, "PNG")
    return Image.open(out)

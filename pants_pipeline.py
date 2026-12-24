#!/usr/bin/env python3
"""상품 여러 벌을 사람 손 없이 처리하는 3D 바지 배치 파이프라인.

  python pants_pipeline.py --rig mocap_rig_fixed.glb --csv products.csv --out out

상품 1건 = products.csv 1행. 한 건이 실패해도 나머지는 계속 처리한다.
단계: 메시 읽기 -> 아바타에 정렬 -> 실측 치수로 변형 -> 뼈대 가중치 전이 -> 검수
     -> {sku}.glb (웹 뷰어용) + nedo/{sku}/ (천 시뮬레이션 입력) + report.csv
필요 패키지: numpy, scipy, pillow
image 열: 흰/회색 단색 배경의 앞면 사진, 또는 위=앞면 아래=뒷면으로 붙은 사진. glb 열: 3D 생성 결과를 쓸 때.
"""
import argparse, csv, io, json, struct, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

CT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
CM = 0.01
# NeDO 원단 시작값. cotton은 NeDO 예제 기본값, denim density는 14oz/yd2 환산값,
# 나머지 강성은 상대 조정값(실측 보정 전).
FABRIC = {
    "cotton": dict(density=0.20, tri_ke=12.0, tri_ka=20.0, edge_ke=3e-4, friction=0.3, cloth_friction=0.5),
    "denim": dict(density=0.475, tri_ke=24.0, tri_ka=40.0, edge_ke=1.5e-3, friction=0.4, cloth_friction=0.6),
    "poly": dict(density=0.12, tri_ke=12.0, tri_ka=20.0, edge_ke=1e-4, friction=0.2, cloth_friction=0.3),
}


class GLB:
    def __init__(self, path):
        b = Path(path).read_bytes()
        if b[:4] != b"glTF":
            raise ValueError(f"GLB 파일이 아님: {path}")
        n = struct.unpack_from("<I", b, 12)[0]
        self.j = json.loads(b[20:20 + n])
        self.bin = bytearray(b[28 + n:])

    def get(self, i):
        a = self.j["accessors"][i]; v = self.j["bufferViews"][a["bufferView"]]
        t = np.dtype(CT[a["componentType"]]); k = NC[a["type"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride") or t.itemsize * k
        raw = np.ndarray((a["count"], k), t, self.bin, o, (st, t.itemsize)).copy()
        return raw[:, 0] if k == 1 else raw

    def add(self, arr, typ, target=34962):
        arr = np.ascontiguousarray(arr)
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.j["bufferViews"].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=arr.nbytes, target=target))
        self.bin += arr.tobytes()
        a = dict(bufferView=len(self.j["bufferViews"]) - 1, count=len(arr), type=typ,
                 componentType={v: k for k, v in CT.items()}[arr.dtype.type])
        if typ == "VEC3":
            a.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def prune(self):
        """이제 안 쓰는 데이터(이전 메시, 이전 텍스처)를 버려 파일을 줄인다."""
        j = self.j; use = set()
        for m in j["meshes"]:
            for p in m["primitives"]:
                use |= {p["indices"], *p["attributes"].values()}
        use |= {s["inverseBindMatrices"] for s in j.get("skins", [])}; use = sorted(use); am = {o: i for i, o in enumerate(use)}
        new, views = bytearray(), []
        def keep(v):
            v = dict(j["bufferViews"][v]); o = v.get("byteOffset", 0); new.extend(b"\0" * (-len(new) % 4)); d = self.bin[o:o + v["byteLength"]]
            v["byteOffset"] = len(new); new.extend(d); views.append(v); return len(views) - 1
        acc = []
        vm = {}
        for i in use:
            c = dict(j["accessors"][i]); b = c["bufferView"]; vm[b] = vm[b] if b in vm else keep(b); c["bufferView"] = vm[b]; acc.append(c)
        for im in j.get("images", []):
            im["bufferView"] = keep(im["bufferView"])
        for m in j["meshes"]:
            for p in m["primitives"]:
                p["indices"] = am[p["indices"]]; p["attributes"] = {k: am[v] for k, v in p["attributes"].items()}
        for s in j.get("skins", []):
            s["inverseBindMatrices"] = am[s["inverseBindMatrices"]]
        j["accessors"], j["bufferViews"], self.bin = acc, views, new

    def save(self, path):
        self.prune()
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.j["buffers"] = [dict(byteLength=len(self.bin))]
        s = json.dumps(self.j, separators=(",", ":")).encode(); s += b" " * (-len(s) % 4)
        Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(s) + len(self.bin))
                               + struct.pack("<I4s", len(s), b"JSON") + s
                               + struct.pack("<I4s", len(self.bin), b"BIN\0") + bytes(self.bin))

    def prim(self, name):
        for n in self.j["nodes"]:
            if n.get("name") == name and "mesh" in n:
                return self.j["meshes"][n["mesh"]]["primitives"][0]
        raise ValueError(f"메시 '{name}' 없음")


def weld(v, f):
    """UV 경계 때문에 갈라진 정점을 위치 기준으로 합친다. 순서를 가정하지 않는다."""
    _, first, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    used = np.unique(f); re = np.full(len(first), -1); re[used] = np.arange(len(used))
    return v[first][used], re[f]


def cut(v, f, y):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); a, b = v[e[:, 0]], v[e[:, 1]]
    m = (a[:, 1] - y) * (b[:, 1] - y) < 0
    t = ((y - a[m, 1]) / (b[m, 1] - a[m, 1]))[:, None]
    return (a[m] + t * (b[m] - a[m]))[:, [0, 2]]


def flat(p):
    """단면(cm): 평평하게 눕혀 잰 폭 = 단면 둘레의 절반."""
    if len(p) < 6:
        raise ValueError("단면을 잴 수 없음: 메시가 끊겼거나 비어 있음")
    return ConvexHull(p).area / 2 / CM


def landmarks(v):
    top, bot = np.percentile(v[:, 1], [99.7, 0.3]); mid = np.median(v[:, 0])
    c = v[(np.abs(v[:, 0] - mid) < 0.02 * (top - bot)), 1]
    c = c[(c > bot + .45 * (top - bot)) & (c < top - .1 * (top - bot))]
    if not len(c):
        raise ValueError("가랑이 위치를 찾지 못함: 바지 모양이 아닐 수 있음")
    return top, bot, c.min(), mid


def measure(v, f):
    top, bot, cr, mid = landmarks(v); L = top - bot
    leg = lambda y: np.mean([flat(q) for p in [cut(v, f, y)] for q in (p[p[:, 0] < mid], p[p[:, 0] >= mid])])
    return dict(length=L / CM, rise=(top - cr) / CM, waist=flat(cut(v, f, top - .03 * L)),
                thigh=leg(cr - .03 * L), hem=leg(bot + .04 * L))


def resize(v, f, spec):
    """실측표에 맞게 세로(밑위/다리)와 가로(허리/허벅지/밑단)를 구간별로 변형."""
    v = v.astype(float).copy()
    for _ in range(6):
        top, bot, cr, mid = landmarks(v); cur = measure(v, f); L = top - bot
        s = {k: spec[k] / cur[k] for k in spec}
        ys = [bot + .04 * L, cr - .03 * L, top - .03 * L]
        sc = np.interp(v[:, 1], ys, [s.get("hem", 1), s.get("thigh", 1), s.get("waist", 1)])
        up = v[(v[:, 1] > cr)]; cz = np.median(up[:, 2])
        c = np.tile([mid, cz], (len(v), 1)); low = v[:, 1] < cr
        for side in (v[:, 0] < mid, v[:, 0] >= mid):          # 다리는 각 다리 중심축 기준
            q = v[side & low]; g = np.linspace(bot, cr, 12); h = (cr - bot) / 12
            cc = np.array([q[np.abs(q[:, 1] - y) < h][:, [0, 2]].mean(0) for y in g])
            w = np.clip((cr - v[side, 1]) / (.15 * (cr - bot)), 0, 1)[:, None]
            ax = np.c_[np.interp(v[side, 1], g, cc[:, 0]), np.interp(v[side, 1], g, cc[:, 1])]
            c[side] = (1 - w) * c[side] + w * ax
        v[:, [0, 2]] = c + (v[:, [0, 2]] - c) * sc[:, None]
        length = spec.get("length", cur["length"]) * CM; rise = spec.get("rise", cur["rise"]) * CM
        y = v[:, 1].copy()
        v[:, 1] = np.where(y > cr, top + (y - top) * rise / (top - cr),
                           top - rise + (y - cr) * (length - rise) / (cr - bot))
    return v


def normals(v, f, wv, wf):
    n = np.zeros_like(wv); fn = np.cross(wv[wf[:, 1]] - wv[wf[:, 0]], wv[wf[:, 2]] - wv[wf[:, 0]])
    for k in range(3):
        np.add.at(n, wf[:, k], fn)
    n = n[cKDTree(wv).query(v)[1]]
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def photo_views(path):
    """상품 사진에서 앞/뒤를 나누고 바지인지 판별한 뒤, 실루엣에서 비율을 잰다."""
    im = np.asarray(Image.open(path).convert("RGB")); a = im.astype(int)
    bg = np.median(np.vstack([a[2:8].reshape(-1, 3), a[-8:-2].reshape(-1, 3)]), 0)
    m = ndimage.binary_opening(np.abs(a - bg).max(2) > 28, iterations=2)
    lab, n = ndimage.label(m); size = ndimage.sum(m, lab, range(1, n + 1))
    if not n:
        raise ValueError("사진에서 옷을 찾지 못함")
    views = []
    for i in np.argsort(-size)[:2]:
        if size[i] < .4 * size.max():
            continue
        r, c = ndimage.find_objects(lab)[i]
        views.append((r.start, im[r, c], ndimage.binary_fill_holes(lab[r, c] == i + 1)))
    out = []
    for _, rgb, k in sorted(views, key=lambda q: q[0]):
        h, w = k.shape; mid = w // 2
        col = k[:, mid - w // 50:mid + w // 50].mean(1) > .5
        # 가운데가 갈라졌거나(보통), 다리가 붙어 찍혔으면 밑단 가운데가 파여 있는지로 바지 판별
        low = np.where(k.any(0), h - np.argmax(k[::-1], 0), 0); c0, c1 = int(.42 * w), int(.58 * w); notch = c0 + int(np.argmin(low[c0:c1]))
        split = not col[int(.85 * h):int(.97 * h)].any(); touching = h > 1.6 * w and low[notch] < .985 * h
        if not (split or touching) or not col[int(.05 * h):int(.25 * h)].all():
            raise ValueError("바지가 아님(다리 갈라짐 없음): 지금은 바지만 처리함")
        mid = mid if split else notch; cr = int(np.flatnonzero(col).max()) if split else int(.45 * h)
        near = ndimage.distance_transform_edt(~ndimage.binary_erosion(k, iterations=3), return_distances=False, return_indices=True)
        if not split:                                     # 다리 사이로 비친 배경색은 가까운 옷감 색으로 채움
            ok = ndimage.binary_erosion(k, iterations=3); yy, xx = np.mgrid[:h, :w]; lum = np.abs(rgb.astype(int) - bg).max(2)
            zone = (yy > .22 * h) & (np.abs(xx - mid) < .16 * w); typical = np.median(lum[ok]); bad = zone & (lum < .72 * typical)
            ok &= ~ndimage.binary_dilation(bad, iterations=5)
            near = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        fill = rgb[near[0], near[1]]
        ed = np.zeros((h, 4))                             # 행마다 왼쪽다리 바깥/안, 오른쪽다리 안/바깥
        for y in range(h):
            x = np.flatnonzero(k[y]); L, R = x[x < mid], x[x >= mid]
            ed[y] = [L.min(), L.max(), R.min(), R.max()] if len(L) and len(R) else ed[y - 1]
        ed = ndimage.uniform_filter1d(ed, 9, axis=0, mode="nearest"); ed[:cr, 1:3] = mid
        if not split:                                     # 붙어 찍힌 다리: 가운데 틈의 배경색이 묻지 않게 안쪽을 조금 띄움
            ed[cr:, 1] = np.minimum(ed[cr:, 1], mid - .035 * w); ed[cr:, 2] = np.maximum(ed[cr:, 2], mid + .035 * w)
        b0 = int(.85 * h); wd = ed[b0:, 1] - ed[b0:, 0] + ed[b0:, 3] - ed[b0:, 2]
        hemrow = b0 + max(0, int(np.argmax(wd >= .99 * wd.max())) - 2)   # 기울어진 밑단: 바깥 모서리 위에서 폭을 고정
        ed[hemrow:] = ed[hemrow]; ed[:int(.012 * h)] = ed[int(.012 * h)]
        out.append(dict(img=fill, ed=ed, cr=cr, h=h, mask=k))
    f = out[0]; h, cr, e = f["h"], f["cr"], f["ed"]
    leg = lambda y: (e[y, 1] - e[y, 0] + e[y, 3] - e[y, 2]) / 2
    rs = min(.3, cr / h)
    ratio = dict(rise=rs, waist=np.ptp(e[int(.015 * h)]) / h, hip=np.ptp(e[int(.68 * rs * h)]) / h, thigh=leg(int((rs + .03) * h)) / h,
                 hem=leg(int(.95 * h)) / h)
    return out, ratio


def polar(q, c, th):
    """단면 점들의 볼록한 바깥 윤곽을 각도별 반지름으로."""
    p = q[ConvexHull(q).vertices] - c; e = np.roll(p, -1, 0) - p; d = np.c_[np.cos(th), np.sin(th)]
    n = np.c_[e[:, 1], -e[:, 0]]; n *= np.sign((n * p).sum(1))[:, None]; den = d @ n.T
    return np.where(den > 1e-9, (n * p).sum(1)[None] / np.maximum(den, 1e-9), np.inf).min(1)


def wrap(rad, half, u, ease, th):
    """윤곽을 일정 간격 d 만큼 띄워 앞/뒤 둘레 합이 2*half 가 되게 한다. 앞·뒤 반쪽 점을 돌려준다."""
    cs = np.stack([np.cos(th), np.sin(th)], 1); cs = np.concatenate([cs, cs[:1]]); r = np.concatenate([rad, rad[:1]])[:, None]; k = len(th) // 2
    def steps(d):
        c = (r + d) * cs; e = c[1:] - c[:-1]; return c, np.sqrt(e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1])
    lo, hi = (-.95 * rad.min() if ease is None else ease), .5; goal = 2 * half; flo, fhi = steps(lo)[1].sum() - goal, steps(hi)[1].sum() - goal
    if flo >= 0: d = lo
    elif fhi <= 0: d = hi
    else:                                                 # 둘레는 d에 거의 비례하므로 직선으로 어림해 몇 번 만에 찾는다
        for _ in range(60):
            d = hi - fhi * (hi - lo) / (fhi - flo); f = steps(d)[1].sum() - goal
            if abs(f) < 1e-9 or hi - lo < 1e-10: break
            if f < 0: lo, flo, fhi = d, f, fhi * .5
            else: hi, fhi, flo = d, f, flo * .5
    c, s = steps(d); o = []
    for q, l in ((c[:k + 1], s[:k]), (c[k:][::-1], s[k:][::-1])):
        t = np.concatenate([[0], np.cumsum(l)]); o.append(np.stack([np.interp(u * t[-1], t, q[:, j]) for j in (0, 1)], 1))
    return o, steps(0)[1].sum() / 2 / half - 1


def sew(views, spec, bv, bf, rows=72, N=36):
    """앞판/뒤판을 사진 실루엣대로 만들고 옆선·안쪽선을 이어 몸 둘레에 두른다. UV = 사진 좌표."""
    fr = views[0]; h = fr["h"]; e = fr["ed"]; L = spec["length"] * CM; rise = spec["rise"] * CM
    # 몸 단면(중심, 반지름)을 높이별로
    S = np.ptp(bv[:, 1]) / 1.84                           # 184cm 기준 상수를 이 몸 키에 맞춤
    ys = np.arange(.03, 1.25, .015) * S; W, G = [], []; th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    def box(q): c = (q.min(0) + q.max(0)) / 2; return np.r_[c, polar(q, c, th)]
    for y in ys:
        q = cut(bv, bf, y); q = q[np.abs(q[:, 0]) < .27]; W.append(box(q)); G.append(box(q[q[:, 0] > 0]))
    W, G = np.array(W), np.array(G)
    at = lambda T, y: np.array([np.interp(y, ys, T[:, i]) for i in range(T.shape[1])])
    gap = [y for y in ys if y > .5 * S and (np.abs(cut(bv, bf, y)[:, 0]) < .004).any()]
    ycr = min(gap) - .012; top = ycr + rise; rc = int(round(rows * rise / L)); H = N // 2
    yrow = np.r_[np.linspace(top, ycr, rc + 1), np.linspace(ycr, top - L, rows - rc + 1)[1:]]
    prow = np.linspace(0, h - 1, rows + 1); E = np.stack([np.interp(prow, np.arange(h), e[:, i]) for i in range(4)], 1)
    legw = (E[:, 1] - E[:, 0] + E[:, 3] - E[:, 2]) / 2 / h * L; allw = (E[:, 3] - E[:, 0]) / h * L
    lv = dict(waist=1, hip=int(rc * .68), thigh=min(rc + 2, rows), hem=int(.95 * rows)); rr = np.arange(rows + 1)
    lo = slice(lv["thigh"], None); legw[lo] = ndimage.gaussian_filter1d(legw[lo], 7, mode="nearest")   # 가랑이 겹침 때문에 생긴 꺾임 완화
    fit = lambda wd, ks: wd * np.interp(rr, [lv[k] for k in ks], [spec[k] * CM / wd[lv[k]] for k in ks])
    allw, legw = fit(allw, ("waist", "hip")), fit(legw, ("thigh", "hem")); allw[lv["hip"]:] = allw[lv["hip"]]; legw[:lv["thigh"]] = legw[lv["thigh"]]
    # 옷은 실측 둘레·길이를 그대로 지킨다. 몸보다 작아도 늘리지 않는다.
    u = np.linspace(0, 1, N + 1); ul = np.linspace(0, 1, H + 1)
    girth = lambda b: np.linalg.norm(np.diff(np.vstack([(c := b[2:, None] * np.c_[np.cos(th), np.sin(th)]), c[:1]]), axis=0), axis=1).sum()
    seg = lambda c: np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
    fu = fl = 1.0
    for it in range(9):
        P = np.zeros((2, 2, rows + 1, H + 1, 3)); body_g = np.zeros(rows + 1)          # [앞/뒤][+x/-x][행][바깥->안]
        for r, y in enumerate(yrow):
            g = at(G, np.clip(y, .085 * np.ptp(bv[:, 1]), ycr - .015));   # 발목 아래는 발 모양을 따라가지 않고 그대로 떨어짐
            lp, _ = wrap(g[2:], legw[r], ul, None, th); rx = max(lp[0][:, 0].max(), -min(lp[0][:, 0].min(), lp[1][:, 0].min()))
            cx = max(g[0], -min(lp[0][:, 0].min(), lp[1][:, 0].min()) + .002); w = at(W, max(y, ycr + .015)); w[0] = 0
            wp, _ = wrap(w[2:], allw[r], u, None, th); sm = lambda a_: (lambda q: q * q * (3 - 2 * q))(np.clip((r / rc - a_) / (1 - a_), 0, 1))
            k = (sm(.68) * (1 - ul ** 3) + sm(.78) * ul ** 3)[:, None]; body_g[r] = girth(w) if r < rc else girth(g)
            for s_ in (0, 1):
                l0 = np.c_[cx + lp[s_][:, 0], g[1] + lp[s_][:, 1]]
                for m in (0, 1):
                    l = l0.copy(); l[-1] = [0, g[1]] if r == rc else l[-1]
                    if r > rc:                            # 가랑이 바로 아래는 천천히 벌어지게
                        q = np.exp(-(r - rc) / 3) * ul ** 4; l[:, 0] = l[:, 0] * (1 - q)
                    if r <= rc:
                        wh = np.c_[wp[s_][: H + 1, 0], w[1] + wp[s_][: H + 1, 1]] if m == 0 else np.c_[-wp[s_][::-1][: H + 1, 0], w[1] + wp[s_][::-1][: H + 1, 1]]
                        l = wh * (1 - k) + l * k; l[:, 0] -= l[-1, 0] * ul ** 6
                    P[s_, m, r] = np.c_[l[:, 0] * (1 if m == 0 else -1), np.full(H + 1, y), l[:, 1]]
            # 섞는 과정에서 달라진 둘레를 실측값으로 정확히 되돌림
            side = [P[:, :, r]] if r <= lv["hip"] else [P[:, 0:1, r], P[:, 1:2, r]] if r > rc + 1 else []   # 엉덩이~가랑이는 실측값이 없는 연결 구간
            for q in side:
                tgt = 2 * (allw[r] if r <= rc else legw[r]); c = np.array([0, 0, q[..., 2].mean()]) if r <= rc else q.reshape(-1, 3).mean(0); c[1] = y
                for _ in range(3):
                    q[:] = c + (q - c) * (tgt / sum(seg(q[i, j]) for i in range(q.shape[0]) for j in range(q.shape[1])))
        # 옆선 길이(몸 굴곡을 따라 잰 총장)가 실측 총장과 같도록 높이 조정
        o = P[0, 0, :, 0][:, [0, 2]]; d2 = (np.diff(o, axis=0) ** 2).sum(1); got = np.linalg.norm(np.diff(P[0, 0, :, 0], axis=0), axis=1)
        if it > 2:
            fu *= rise / got[:rc].sum(); fl *= (L - rise) / got[rc:].sum()
        ds = np.r_[np.full(rc, fu * rise / rc), np.full(rows - rc, fl * (L - rise) / (rows - rc))]
        dy = np.sqrt(np.maximum(ds ** 2 - d2, (.5 * ds) ** 2)); yrow = ycr + np.r_[np.cumsum(dy[:rc][::-1])[::-1], 0, -np.cumsum(dy[rc:])] if it < 8 else yrow
    real = lambda r, one: sum(seg(P[i, j, r]) for i in (0, 1) for j in ((0,) if one else (0, 1))) / 2
    fit = {k: (2 * real(lv[k], k in ("thigh", "hem")) / CM, body_g[lv[k]] / CM) for k in ("waist", "hip", "thigh")}
    V, F, UV = [], [], []; base = 0; SZ = 1024
    for s_, q in ((0, fr), (1, views[1] if len(views) > 1 else fr)):
        hh, ww = q["img"].shape[:2]; k = q["mask"]; X = np.arange(ww)
        lowest = np.where(k.any(0), hh - 1 - np.argmax(k[::-1], 0), hh - 1); highest = np.where(k.any(0), np.argmax(k, 0), 0)
        pr = np.linspace(0, hh - 1, rows + 1); Q = np.stack([np.interp(pr, np.arange(hh), q["ed"][:, i]) for i in range(4)], 1)
        for m in (0, 1):
            right = (m == 0) ^ (s_ == 1)                  # 앞 사진은 +x가 오른쪽, 뒤 사진은 왼쪽
            o, i = (Q[:, 3], Q[:, 2]) if right else (Q[:, 0], Q[:, 1])
            x = o[:, None] + (i - o)[:, None] * ul[None] ; x += (3 if not right else -3) * (1 - ul[None])
            t = np.linspace(0, 1, rows + 1)[:, None]
            y = pr[:, None] + (np.interp(x, X, lowest) - 4 - (hh - 1)) * np.clip((t - .75) / .25, 0, 1) + (np.interp(x, X, highest) + 4) * np.clip(1 - t / .1, 0, 1)
            V.append(P[s_, m].reshape(-1, 3)); UV.append(np.c_[(np.clip(x / ww, .001, .999) / 2 + .5 * s_).ravel(), np.clip(y / hh, .001, .999).ravel()])
            I = np.arange((rows + 1) * (H + 1)).reshape(rows + 1, H + 1) + base; base += I.size
            A, B, C, D = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel()
            t1, t2 = np.c_[A, B, C], np.c_[B, D, C]
            F += [t1, t2] if (m == 0) ^ (s_ == 1) is False else [t1[:, ::-1], t2[:, ::-1]]
    atlas = Image.new("RGB", (2 * SZ, SZ))
    for n, q in enumerate((fr, views[1] if len(views) > 1 else fr)):
        atlas.paste(Image.fromarray(q["img"]).resize((SZ, SZ), Image.LANCZOS), (n * SZ, 0))
    buf = io.BytesIO(); atlas.save(buf, "JPEG", quality=92)
    dims = dict(length=np.linalg.norm(np.diff(P[0, 0, :, 0], axis=0), axis=1).sum(), rise=np.linalg.norm(np.diff(P[0, 0, :rc + 1, 0], axis=0), axis=1).sum(), **{k: real(lv[k], k in ("thigh", "hem")) for k in ("waist", "hip", "thigh", "hem")})
    rr_ = np.arange(rows + 1); short = (np.where(rr_ <= rc, 2 * allw, 2 * legw) < body_g - .005) & ((rr_ <= lv["hip"]) | (rr_ > rc)); col = np.tile(np.repeat(short, H + 1), 4), np.tile(np.repeat((rr_ > lv["hip"] + 1) & (rr_ <= rc + 2), H + 1), 4)
    return np.vstack(V), np.vstack(F), np.vstack(UV).astype(np.float32), buf.getvalue(), {k: x / CM for k, x in dims.items()}, fit, col


def hang(v, f, bv, bf, spec, rows=72, N=36):
    """바지를 중력으로 늘어뜨린다. 둘레와 길이는 옷본 값에 묶어 두고, 허리선만 몸에 고정한다."""
    from top_pipeline import WORKERS, colors, dense_surface, pack, springs
    H = N // 2; rc = int(round(rows * spec["rise"] / spec["length"])); first, inv = np.unique(np.round(v, 5) + 0.0, axis=0, return_index=True, return_inverse=True)[1:]; inv = inv.reshape(-1); x = v[first].copy(); n = len(x)
    I = inv.reshape(2, 2, rows + 1, H + 1); row = np.zeros(n, int); side = np.zeros(n); g = np.arange(rows + 1)
    for s in (0, 1):
        for m in (0, 1): row[I[s, m]] = g[:, None]; side[I[s, m, rc + 1:]] = 1 - 2 * m
    E = {}; D = lambda a, b: np.linalg.norm(v0[a] - v0[b], axis=-1); v0 = x.copy(); step = (spec["length"] - spec["rise"]) * CM / (rows - rc)
    def add(a, b, L, k):
        a, b, L = np.broadcast_arrays(a, b, L)
        for i, j, l in zip(a.ravel().tolist(), b.ravel().tolist(), L.ravel().tolist()):
            if i != j: E.setdefault((min(i, j), max(i, j)), (l, k))
    for s in (0, 1):
        for m in (0, 1):
            q = I[s, m]; add(q[:, :-1], q[:, 1:], D(q[:, :-1], q[:, 1:]), 0); add(q[:rc, :], q[1:rc + 1, :], D(q[:rc], q[1:rc + 1]), 0); add(q[rc:-1], q[rc + 1:], step, 0)
            w = (D(q[:-1, :-1], q[:-1, 1:]) + D(q[1:, :-1], q[1:, 1:])) / 2; d = np.hypot(w, step); add(q[rc:-1, :-1], q[rc + 1:, 1:], d[rc:], 1); add(q[rc:-1, 1:], q[rc + 1:, :-1], d[rc:], 1)
            add(q[rc:-2], q[rc + 2:], 2 * step, 2); add(q[:, :-2], q[:, 2:], D(q[:, :-2], q[:, 2:]), 3)
    e = np.array(list(E)); L = np.array([a for a, _ in E.values()]); K = np.array([b for _, b in E.values()]); G = [(e[c, 0], e[c, 1], L[c], np.choose(K[c], (1., .5, 1., .0))[:], np.choose(K[c], (.5, .12, .1, .14))[:]) for c in colors(e, n)]
    bn = normals(bv, bf, bv, bf).astype(float); B, M = dense_surface(bv, bn, bf); tree = cKDTree(B); pin = row <= int(rc * .62); own = side != 0; vel = np.zeros_like(x); h = 1 / 60
    def hit():
        d, i = tree.query(x, workers=WORKERS); w = x - B[i]; k = (w * M[i]).sum(1); c = ~pin & (k < .004) & (d < .09) & (d * d - k * k < .025 ** 2); x[c] += M[i[c]] * (.004 - k[c])[:, None]
        c = own & (x[:, 0] * side < .002) & (row > rc + 2); x[c, 0] = side[c] * .002                 # 두 다리의 천이 서로 뚫지 않게
    fast = pack(G, pin) if springs else None
    def solve(k):
        if fast: return springs(x, *fast, k)
        for _ in range(k):
            for a, b, l, ks, kc in G:
                d = x[b] - x[a]; q = np.sqrt((d * d).sum(1)) + 1e-9; s_ = (q - l) / q * np.where(q > l, ks, kc); wa, wb = ~pin[a], ~pin[b]; t = np.maximum(wa * 1. + wb, 1); d *= (s_ / t)[:, None]; x[a] += d * wa[:, None]; x[b] -= d * wb[:, None]
    for t in range(110):
        p = x.copy(); vel[:, 1] -= 9.8 * h * .25; vel *= .94 if t < 75 else .8; x[~pin] += vel[~pin] * h
        for _ in range(3): solve(5); hit()
        vel = (x - p) / h; sp = np.linalg.norm(vel, axis=1); vel *= np.minimum(1, 1.5 / np.maximum(sp, 1e-9))[:, None]
    ln = lambda i: np.linalg.norm(np.diff(x[i], axis=0), axis=1).sum() / CM; full = lambda r, ms: sum(ln(I[s, m, r]) for s in (0, 1) for m in ms) / 2
    def dims(): return dict(length=ln(I[0, 0, :, 0]), waist=full(1, (0, 1)), hip=full(int(rc * .68), (0, 1)), thigh=full(min(rc + 2, rows), (0,)), hem=full(int(.95 * rows), (0,)))
    order = np.concatenate(colors(e, n)); ea, eb = row[e[order, 0]], row[e[order, 1]]; flat_ = (ea == eb) & np.isin(K[order], (0, 3)); hr = int(rc * .68); tr = min(rc + 2, rows); mr = int(.95 * rows)
    span = dict(length=(ea != eb) & np.isin(K[order], (0, 2)), waist=flat_ & (ea <= 3), hip=flat_ & (np.abs(ea - hr) <= 3), thigh=flat_ & (ea >= tr) & (ea <= tr + 4), hem=flat_ & (np.abs(ea - mr) <= 4)); best = (9, x.copy())
    for t in range(200):                                  # 마무리: 잰 치수와 실측의 차이를 그 부위 실 길이에 되먹여 0.05cm 안으로 맞춘다
        solve(10); hit()
        if t > 9 and t % 5 == 4:
            got = dims(); use = [k for k in got if k in spec]; bad = max(abs(got[k] - spec[k]) for k in use)
            if bad < best[0] - .005: best = (bad, x.copy())
            if bad < .05: break
            if fast:
                for k in use: fast[2][span[k]] *= np.clip(spec[k] / got[k], .985, 1.015) ** .7
    if best[0] < 9: x[:] = best[1]
    return x[inv], dims()


def set_texture(rig, pants, data, mime):
    rig.bin += b"\0" * (-len(rig.bin) % 4)
    rig.j["bufferViews"].append(dict(buffer=0, byteOffset=len(rig.bin), byteLength=len(data))); rig.bin += data
    rig.j["images"] = [dict(bufferView=len(rig.j["bufferViews"]) - 1, mimeType=mime)]; rig.j["textures"] = [dict(source=0)]
    rig.j["materials"][pants["material"]]["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=0)


def nedo_scene(d, wv, wf, bv, bf, fabric, seconds=2.0):
    d.mkdir(parents=True, exist_ok=True)
    # 허리 정점을 가장 가까운 몸 삼각형에 붙인다 (핀)
    pin = np.flatnonzero(wv[:, 1] > np.percentile(wv[:, 1], 99.7) - .05 * np.ptp(wv[:, 1]))
    t = bf[cKDTree(bv[bf].mean(1)).query(wv[pin])[1]]; T = bv[t]; o = T.mean(1)
    u = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    a = u(T[:, 1] - T[:, 0]); n = u(np.cross(a, T[:, 2] - T[:, 0])); B = np.stack([a, np.cross(n, a), n], -1)
    z = lambda x: np.asarray(x, np.float32)              # NeDO는 Y-up (중력이 Y축)
    np.savez(d / "garment.npz", cloth_positions=z(wv), rest=z(wv), cloth_velocities=np.zeros_like(wv, np.float32),
             triangles=wf.astype(np.int64), component_id=np.zeros(len(wv), np.int64), cloth_vertex_ids=pin,
             body_vertex_ids=t.astype(np.int64), barycentric=np.full((len(pin), 3), 1 / 3, np.float32),
             local_offset=np.einsum("nji,nj->ni", B, wv[pin] - o).astype(np.float32))
    np.savez(d / "body.npz", vertices=np.repeat(z(bv)[None], 2, 0), body_triangles=bf.astype(np.int64),
             timestamps=np.array([0, seconds], np.float32))  # 정지 자세. 동작은 프레임을 추가
    mat = "".join(f"  {k}: {x}\n" for k, x in FABRIC[fabric].items())
    (d / "scene.yaml").write_text(f"""base_config: /kaggle/working/nedo/config.yaml
sequence: .
material:
{mat}attachment_stiffness: 1000.0
save_stride: 10
check_stride: 30
""")


def process(row, a, rig_path):
    rig = GLB(rig_path); body, pants = rig.prim(a.body), rig.prim(a.pants)
    bA, pA = body["attributes"], pants["attributes"]
    bv = rig.get(bA["POSITION"]).astype(float); bf = rig.get(body["indices"]).reshape(-1, 3).astype(np.int64)
    names = [rig.j["nodes"][i]["name"] for i in rig.j["skins"][0]["joints"]]
    arm = np.array([any(t in n for t in ("clavicle", "shoulder", "arm", "wrist", "finger", "metacarpal")) for n in names])
    J, W = rig.get(bA["JOINTS_0"]), rig.get(bA["WEIGHTS_0"]).astype(float)
    keep = (W * arm[J]).sum(1) < .3; re = np.cumsum(keep) - 1      # 팔은 엉덩이 옆에 있어 단면 계산에서 뺀다
    fullv, fullf = bv, bf; bf = re[bf[keep[bf].all(1)]]; bv, J, W = bv[keep], J[keep], W[keep]
    ref = rig.get(pA["POSITION"]).astype(float); own = bool(row.get("glb"))
    if own:                                      # 새 상품 메시: 텍스처까지 교체
        g = GLB(a.csv.parent / row["glb"]); prims = [p for m in g.j["meshes"] for p in m["primitives"]]
        p = max(prims, key=lambda q: g.j["accessors"][q["attributes"]["POSITION"]]["count"])
        v, f = g.get(p["attributes"]["POSITION"]).astype(float), g.get(p["indices"]).reshape(-1, 3).astype(np.int64)
        if "TEXCOORD_0" not in p["attributes"]:
            raise ValueError("UV 없음: 텍스처를 입힐 수 없음")
        uv = g.get(p["attributes"]["TEXCOORD_0"])
        ax = int(np.argmax(np.ptp(v, axis=0)))
        if ax == 2:
            v = np.c_[v[:, 0], v[:, 2], -v[:, 1]]
        s = np.ptp(ref[:, 1]) / np.ptp(v[:, 1])
        v = (v - (v.max(0) + v.min(0)) / 2) * s + (ref.max(0) + ref.min(0)) / 2
        tex = g.j["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        im = g.j["images"][g.j["textures"][tex]["source"]]; bvw = g.j["bufferViews"][im["bufferView"]]
        data = bytes(g.bin[bvw.get("byteOffset", 0):bvw.get("byteOffset", 0) + bvw["byteLength"]])
        pA["TEXCOORD_0"] = rig.add(uv, "VEC2"); pants["indices"] = rig.add(f.astype(np.uint32).ravel(), "SCALAR", 34963)
        set_texture(rig, pants, data, im["mimeType"])
    else:
        v, f = ref.copy(), rig.get(pants["indices"]).reshape(-1, 3).astype(np.int64)
    fabric = row.get("fabric") or "cotton"
    if fabric not in FABRIC:
        raise ValueError(f"모르는 원단: {fabric} (가능: {', '.join(FABRIC)})")
    wv, wf = weld(v, f); before = measure(wv, wf); notes = []
    spec = {k: float(row[k + "_cm"]) for k in (("hip", *before) if row.get("image") else before) if row.get(k + "_cm")}
    views = None
    if row.get("image"):
        views, ratio = photo_views(a.csv.parent / row["image"])
        if len(views) < 2:
            notes.append("뒷면 사진 없음(앞면으로 대체)")
        if "length" not in spec:
            spec["length"] = 104.0; notes.append("총장 실측 없음(104cm 가정)")
        for k, x in ratio.items():                       # 실측표에 없는 치수만 사진 비율로 채움
            # 턱/주름이 접힌 만큼 사진 폭이 실제보다 좁다 -> 실측 엉덩이가 있으면 그 비율로 허벅지 보정
            fold = max(1, spec["hip"] / (ratio["hip"] * spec["length"])) if k == "thigh" and "hip" in spec else 1
            spec.setdefault(k, x * spec["length"] * fold)
    if views:
        v, f, uv, tex, after, fit, (short, link) = sew(views, spec, bv, bf)
        tol = float(row.get("max_stretch_pct") or 0) / 100   # 상품 페이지에 적힌 신축성만 인정. 없으면 0
        ko = dict(waist="허리", hip="엉덩이", thigh="허벅지"); bad = [f"{ko[k]} {g_ - b_:.1f}cm" for k, (g_, b_) in fit.items() if g_ * (1 + tol) < b_ - .5]
        if bad:
            notes.append("안 맞음: " + ", ".join(bad))
    else:
        top0 = landmarks(ref)[0]; v = resize(v, f, spec) if spec else v; v[:, 1] += top0 - landmarks(v)[0]
        after = measure(*weld(v, f))
    # 몸보다 작은 부분은 입었을 때 늘어난 것으로 보고 몸 표면 밖 5mm로 민다
    bn = normals(bv, bf, bv, bf); tree = cKDTree(bv); tight = 0.0 if views else None
    _, first, same = np.unique(np.round(v, 5) + 0.0, axis=0, return_index=True, return_inverse=True)
    link = link[first] if views else True
    v = v[first]                                          # 봉제선 양쪽을 한 점으로 묶어 같이 움직인다
    for _ in range(4):                                    # 사진으로 만든 옷은 실측 부위를 절대 건드리지 않고, 실측값이 없는 가랑이 연결부만 몸 밖으로 뺀다
        i = tree.query(v)[1]; gap = np.einsum("ij,ij->i", v - bv[i], bn[i]); near = np.linalg.norm(v - bv[i], axis=1) < .12
        push = np.where(near & link, np.clip(.005 - gap, 0, .1), 0)
        tight = (push > .005).mean() if tight is None else tight
        v = v + bn[i] * push[:, None]
    v = v[same.reshape(-1)]
    if views:
        flat_, got = hang(v, f, bv, bf, dict(spec, length=spec["length"], rise=spec["rise"]))
        if max(abs(got[k] - spec[k]) for k in got if k in spec) <= .45: v = flat_; after.update(got)   # 몸보다 작아 다 맞출 수 없으면 원래 모양을 지킨다
    if views:
        pA["TEXCOORD_0"] = rig.add(uv, "VEC2"); pants["indices"] = rig.add(f.astype(np.uint32).ravel(), "SCALAR", 34963)
        set_texture(rig, pants, tex, "image/jpeg")
        c4 = np.ones((len(v), 4), np.float32); c4[short] = [1, .25, .2, 1]; pA["COLOR_0"] = rig.add(c4, "VEC4")   # 몸보다 작은 부분은 빨강
    wv, wf = weld(v, f)
    # 뼈대 가중치: 가까운 몸 정점 4개에서 거리 가중 평균으로 전이
    dense = np.zeros((len(bv), int(J.max()) + 1)); np.add.at(dense, (np.arange(len(bv))[:, None], J), W)
    dist, idx = cKDTree(bv).query(v, k=4); k = 1 / (dist + 1e-4); k /= k.sum(1, keepdims=True)
    pw = np.einsum("nk,nkj->nj", k, dense[idx])
    # 골반-다리 경계에서 뼈대 영향이 뚝 끊기면 층이 생기므로, 옷 표면을 따라 부드럽게 퍼뜨린다
    _, fi, inv = np.unique(np.round(v, 5) + 0.0, axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); g_ = inv[f]
    from scipy.sparse import coo_matrix, diags
    e_ = np.vstack([g_[:, [0, 1]], g_[:, [1, 2]], g_[:, [2, 0]]]); A_ = coo_matrix((np.ones(2 * len(e_)), (np.r_[e_[:, 0], e_[:, 1]], np.r_[e_[:, 1], e_[:, 0]])), shape=(len(fi),) * 2).tocsr(); A_.data[:] = 1
    M_ = diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_; q_ = pw[fi]
    for _ in range(40):
        q_ = .4 * q_ + .6 * (M_ @ q_)
    pw = q_[inv]; top = np.argsort(-pw, 1)[:, :4]
    w = np.take_along_axis(pw, top, 1); w /= w.sum(1, keepdims=True)
    pA["POSITION"] = rig.add(v.astype(np.float32), "VEC3"); pA["NORMAL"] = rig.add(normals(v, f, wv, wf), "VEC3")
    pA["JOINTS_0"] = rig.add(top.astype(np.uint16), "VEC4"); pA["WEIGHTS_0"] = rig.add(w.astype(np.float32), "VEC4")
    rig.save(a.out / f"{row['sku']}.glb")
    # 검수
    i = tree.query(wv)[1]
    dep = -np.einsum("ij,ij->i", wv - bv[i], bn[i]); inside = dep > .002
    err = max((abs(after[k] - spec[k]) for k in spec), default=0)
    nedo_scene(a.out / "nedo" / row["sku"], wv, wf, fullv, fullf, fabric)
    why = ([f"치수 오차 {err:.1f}cm"] if err > 1 else []) + ([f"몸 관통 {inside.mean():.1%}"] if inside.mean() > .05 and not views else [])
    why += notes
    return dict(status="review" if why else "ok", fit={k: dict(garment=round(g_, 1), body=round(b_, 1), ease=round(g_ - b_, 1)) for k, (g_, b_) in fit.items()} if views else None, known=all(row.get(k + "_cm") for k in ("waist", "hip", "length")), reason="; ".join(why), fabric=fabric, max_size_error_cm=round(err, 2),
                inside_body_pct=round(100 * inside.mean(), 2), tight_pct=round(100 * tight, 1), verts=len(wv),
                **{f"{k}_result_cm": round(x, 1) for k, x in after.items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rig", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True); ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--body", default="Anny_Body"); ap.add_argument("--pants", default="pants_clean")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); rep = []
    for row in csv.DictReader(open(a.csv, encoding="utf-8-sig")):
        t = time.perf_counter()
        try:
            r = process(row, a, a.rig)
        except Exception as e:
            (a.out / f"{row['sku']}.error.txt").write_text(traceback.format_exc()); r = dict(status="failed", reason=str(e))
        r = dict(sku=row["sku"], **r, seconds=round(time.perf_counter() - t, 2)); rep.append(r)
        print(r["sku"], r["status"], r["reason"], f"{r['seconds']}s", flush=True)
    keys = list(dict.fromkeys(k for r in rep for k in r))
    with open(a.out / "report.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, keys); w.writeheader(); w.writerows(rep)
    json.dump([{k: r.get(k) for k in ("sku", "fabric", "status", "reason", "fit", "known")} for r in rep if r["status"] != "failed"], open(a.out / "items.json", "w"))
    n = {s: sum(r["status"] == s for r in rep) for s in ("ok", "review", "failed")}
    print(f"총 {len(rep)}건 | 통과 {n['ok']} | 검토 {n['review']} | 실패 {n['failed']} | 평균 {np.mean([r['seconds'] for r in rep]):.2f}s/건")


if __name__ == "__main__":
    main()

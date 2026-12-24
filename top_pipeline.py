#!/usr/bin/env python3
"""상의(맨투맨·니트)를 실측 옷본으로 만들어 꿰매고, 몸 위에 내려앉혀 저장한다.

  1) 옷본: 총장·어깨·가슴·소매·밑단 실측으로 앞판·뒤판·소매 2개를 평면에 그린다
  2) 무늬: 상품 사진을 옷본 좌표(cm)로 옮긴다. 사진에 안 보이는 옆면은 이웃한 무늬를 이어 채운다
  3) 봉제: 어깨선·옆선·소매 둘레를 같은 점으로 묶는다
  4) 착장: 중력을 주고 몸에 부딪히게 해 주름까지 만든다(PBD). 점 사이 길이는 옷본 길이로 되돌려 늘어나지 않게 한다
옷본 없이 추정하는 값: 목둘레, 소매통, 어깨 기울기 (상품 치수표에 없음)
"""
import io, time
import cv2, numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from pants_pipeline import CM, GLB, cut, flat, normals, weld

RIB = .30                                                 # 밑단 시보리가 늘어나는 한도(가정). 몸판과 소매는 늘리지 않는다
RA, RB, NC, RS = 16, 30, 40, 40                           # 암홀 위 줄, 아래 줄, 가로 칸, 소매 줄
DEBUG = None


# ---------- 사진 ----------
def photo_views(path):
    im = np.asarray(Image.open(path).convert("RGB")); a = im.astype(int)
    bg = np.median(np.vstack([a[2:8].reshape(-1, 3), a[-8:-2].reshape(-1, 3)]), 0)
    m = ndimage.binary_opening(np.abs(a - bg).max(2) > 28, iterations=2); lab, n = ndimage.label(m); size = ndimage.sum(m, lab, range(1, n + 1)); out = []
    for i in sorted([i for i in np.argsort(-size)[:2] if size[i] > .4 * size.max()], key=lambda i: ndimage.find_objects(lab)[i][0].start):
        r, c = ndimage.find_objects(lab)[i]; k = ndimage.binary_fill_holes(lab[r, c] == i + 1); h, w = k.shape
        near = ndimage.distance_transform_edt(~ndimage.binary_erosion(k, iterations=4), return_distances=False, return_indices=True)
        q = dict(img=im[r, c][near[0], near[1]], mask=k, h=h, w=w, mid=w / 2, hi=np.where(k.any(0), np.argmax(k, 0), h - 1), side=[]); low = h - 1
        for flip in (0, 1):                               # 바깥선 O, 소매 안쪽 I, 몸통 옆선 T (가운데에서 잰 거리, 화소)
            half = k[:, ::-1][:, : w // 2] if flip else k[:, : w // 2]; W = half.shape[1]
            O = np.array([W - np.argmax(x) if x.any() else 0 for x in half], float); I, T = np.full(h, np.nan), np.full(h, np.nan)
            for y in range(int(.4 * h), h):
                gap, g = ndimage.label(~half[y, W - int(O[y]):]) if O[y] else (None, 0)
                if g:
                    s = ndimage.find_objects(gap)[0][0]; a0, a1 = O[y] - s.start, O[y] - s.stop
                    if s.stop - s.start > 2 and a1 > .15 * w: I[y], T[y] = a0, a1
            q["side"].append((O, I, T))
        out.append(q)
    if not out:
        raise ValueError("사진에서 옷을 찾지 못함")
    f = out[0]; g = [np.flatnonzero(~np.isnan(s[1])) for s in f["side"]]
    if min(map(len, g)) < .03 * f["h"]:
        raise ValueError("소매와 몸통 사이가 보이지 않음: 소매를 벌려 펼친 사진이 필요함")
    return out


def neck_width(q):
    """사진 윤곽에서 목 옆의 두 봉우리를 찾아 가운데에서 잰 폭(화소)을 돌려준다."""
    hi = ndimage.uniform_filter1d(q["hi"].astype(float), 5); m = q["w"] // 2; w = int(.22 * q["w"]); a = m - w + int(np.argmin(hi[m - w: m - 8])); b = m + 8 + int(np.argmin(hi[m + 8: m + w])); return (b - a) / 2


def lines(q, s):
    """행마다 바깥선·소매 안쪽·몸통 옆선. 틈이 안 보이는 위쪽은 틈이 시작되는 곳의 값을 쓴다."""
    O, I, T = q["side"][s]; y = np.arange(q["h"]); g = np.flatnonzero(~np.isnan(I))
    if not len(g): return O, .72 * O, .72 * O
    top = g[: max(3, len(g) // 8)]; return O, np.interp(y, g, I[g], left=np.median(I[top])), np.interp(y, g, T[g], left=np.median(T[top]))


def fold(x, lim):
    """lim 을 넘은 좌표를 거울처럼 되접는다: 사진에 없는 옆면에 같은 무늬가 이어진다."""
    p = 2 * lim; x = np.mod(x, p); return np.where(x > lim, p - x, x)


# ---------- 옷본 ----------
def pattern(spec, q):
    L, sh, chest, hem = spec["length"], spec["shoulder"] / 2, spec["chest"] / 2, spec["hem"] / 2
    nw = spec.get("neck") or float(np.clip(neck_width(q) * spec["length"] / q["h"], .10 * spec["chest"], .17 * spec["chest"])); fd = 1.12 * nw; arm = spec.get("armhole", .40 * spec["chest"]); slope = .28
    line = lambda x: slope * np.maximum(np.abs(x) - nw, 0); tip = line(sh); pit = tip + arm; out = []
    for front in (1, 0):
        dip = fd if front else .24 * nw
        u = np.linspace(-1, 1, NC + 1); nn = int(round(nw / sh * NC / 2)); m = NC // 2; ux = np.r_[np.linspace(-1, -nw / sh, m - nn + 1)[:-1], np.linspace(-nw / sh, nw / sh, 2 * nn + 1), np.linspace(nw / sh, 1, m - nn + 1)[1:]]
        x0 = ux * sh; top = np.where(np.abs(x0) < nw - 1e-9, dip * np.sqrt(np.maximum(1 - (np.abs(x0) / nw) ** 2.4, 0)), line(x0)); rows = []
        for r in range(RA + 1):
            t = r / RA; rows.append(np.c_[ux * (sh + (chest - sh) * t ** 2), top + (pit - top) * t])
        for r in range(1, RB + 1):
            t = r / RB; w = chest if r == 1 else hem + (chest - hem) * (1 - max(0, (t - 1 / RB) / (1 - 1 / RB)) ** 3); rows.append(np.c_[ux * w, np.full(NC + 1, pit + (L - pit) * t)])
        out.append(np.array(rows))
    return out, dict(pit=pit, tip=tip, nn=nn, nw=nw)


def sleeve(spec, hole, q, sc):
    """소매 반쪽(앞 또는 뒤): 위 접힌 선에서 잰 폭을 줄마다 정한다. 첫 줄은 암홀 길이와 같다."""
    O, I, _ = lines(q, 0); g = np.flatnonzero(~np.isnan(q["side"][0][1])); y1 = np.flatnonzero(O > .8 * O.max()).max()
    w = (O - I) * sc; cuff = float(np.clip(np.median(w[max(y1 - int(2 / sc), 0): y1 - 2]), 7, 14)); low = float(np.clip(np.median(w[g[: max(3, len(g) // 3)]]), cuff, 20))
    s = np.linspace(0, spec["sleeve"], RS + 1); e = spec["sleeve"]
    return s, np.interp(s, [0, .5 * e, e - 7, e - 5, e], [hole, max(.72 * hole, low), max(low, cuff * 1.15), cuff, cuff]), cuff


# ---------- 무늬 ----------
PX = 14


def bake(views, spec, S):
    """옷본 좌표(cm) 그대로의 무늬 그림. 앞판·뒤판·소매 4장을 한 장에 모은다."""
    nw_ = pattern(spec, views[0])[1]["nw"]; H = int(np.ceil(max(spec["length"], spec["sleeve"]) * PX)) + 16; Wb = int(np.ceil(max(spec["chest"], spec["shoulder"]) * PX)) + 24; Ws = int(np.ceil(S.max() * PX)) + 24
    atlas = np.zeros((H, 2 * Wb + 4 * Ws, 3), np.uint8); slot = {}; x0 = 0
    for f, q in enumerate((views[0], views[-1])):
        sc = spec["length"] / q["h"]; L = [lines(q, 0), lines(q, 1)]; X = np.arange(q["w"])
        yy, xx = np.mgrid[:H, :Wb].astype(float); cx = (xx - Wb / 2) / PX / sc; cy = (yy - 8) / PX / sc; row = np.clip(cy, 0, q["h"] - 1); mx = np.zeros_like(cx)
        for s, (_, _, T) in enumerate(L):
            g0 = np.flatnonzero(~np.isnan(q["side"][s][1])); g0 = g0[0] if len(g0) else .4 * q["h"]; dark = np.clip(1 - (row - g0) / (9 / sc), 0, 1)   # 소매와 몸통이 맞닿은 곳의 그림자가 무늬로 접혀 들어가지 않게 안쪽에서 접는다
            lim = np.interp(row, np.arange(q["h"]), T) - 5 - 3.2 / sc * dark; k = (cx < 0) if s == 0 else (cx >= 0); mx[k] = ((-1 if s == 0 else 1) * fold(np.abs(cx), lim))[k]
        mx += q["mid"]; hi = np.interp(mx, X, ndimage.uniform_filter1d(q["hi"].astype(float), 7)) + 5; line = .28 * np.maximum(np.abs(cx * sc) - nw_, 0) / sc
        my = cy + np.maximum(hi - line, 0) * np.clip(1 - (cy - line) / (22 / sc), 0, 1); my = np.minimum(np.maximum(my, hi), q["h"] - 5)
        low = q["h"] - 1 - np.argmax(q["mask"][::-1], 0); my = np.minimum(my, np.interp(mx, X, np.where(q["mask"].any(0), low, 0)) - 4) if f in (0, 1) else my
        atlas[:, x0:x0 + Wb] = cv2.remap(q["img"], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); slot["body", f] = (x0 + Wb / 2, 8); x0 += Wb
        for s, (O, I, _) in enumerate(L):
            y1 = np.flatnonzero(O > .8 * O.max()).max() - 3; ya = np.flatnonzero(O * sc >= .97 * min(spec["shoulder"] / 2, O.max() * sc)).min(); yy, xx = np.mgrid[:H, :Ws].astype(float)
            my = np.clip(ya + (yy - 8) / PX / spec["sleeve"] * (y1 - ya), 0, y1); Y = np.arange(q["h"]); o = np.interp(my, Y, O) - 5; lim = np.maximum(o - np.interp(my, Y, I) - 4, 8)
            d = o - fold(np.maximum(xx - 8, 0) / PX / sc, lim); mx = q["mid"] + (-d if s == 0 else d)
            atlas[:, x0:x0 + Ws] = cv2.remap(q["img"], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); slot["sleeve", f, s] = (x0 + 8, 8); x0 += Ws
    return atlas, slot


def relief(path, width_cm):
    """가까이 찍은 원단 사진 -> 이어 붙일 수 있는 요철 그림(normal map)과 한 장의 실제 크기(cm)."""
    g = cv2.cvtColor(np.asarray(Image.open(path).convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32); h, w = g.shape; k = width_cm / w
    g -= cv2.GaussianBlur(g, (0, 0), .35 / k); g = cv2.GaussianBlur(g, (0, 0), 1.2); g /= g.std() + 1e-6      # 조명 차이는 빼고 실 굵기만 남긴다
    m = h // 5, w // 5; t = np.linspace(0, 1, m[0], dtype=np.float32)[:, None]; g[:m[0]] = g[:m[0]] * np.sqrt(t) + g[-m[0]:] * np.sqrt(1 - t); g = g[:-m[0]]
    t = np.linspace(0, 1, m[1], dtype=np.float32)[None]; g[:, :m[1]] = g[:, :m[1]] * np.sqrt(t) + g[:, -m[1]:] * np.sqrt(1 - t); g = g[:, :-m[1]]; size = g.shape[1] * k, g.shape[0] * k
    g = cv2.resize(np.clip(g, -3, 3), (512, 512), interpolation=cv2.INTER_AREA); dx = np.roll(g, -1, 1) - np.roll(g, 1, 1); dy = np.roll(g, -1, 0) - np.roll(g, 1, 0)
    n = np.dstack([-dx, dy, np.full_like(g, 1.6)]); n /= np.linalg.norm(n, axis=2, keepdims=True); return np.uint8(n * 127.5 + 127.5), size


# ---------- 봉제 ----------
def assemble(spec, views):
    q = views[0]; sc = spec["length"] / q["h"]; P, info = pattern(spec, q); hole = np.linalg.norm(np.diff(P[0][: RA + 1, -1], axis=0), axis=1).sum()
    s_, W, cuff = sleeve(spec, hole, q, sc); atlas, slot = bake(views, spec, W); AH, AW = atlas.shape[:2]
    V2, UV, F, E, real = [], [], [], {}, []                # 화면용 점은 판마다 따로, 물리용 점은 봉제선에서 공유
    phys = []; pid = {}
    def node(key):
        if key not in pid: pid[key] = len(pid)
        return pid[key]
    def put(grid, uv, keys, flip, wide=0):
        b = len(phys); R, C = grid.shape[:2]; V2.append(grid.reshape(-1, 2)); UV.append(uv.reshape(-1, 2)); real.append((grid if wide else grid[..., ::-1]).reshape(-1, 2)); phys.extend(node(k) for k in keys); I = np.arange(R * C).reshape(R, C) + b
        A, B, C_, D = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(); f = np.r_[np.c_[A, C_, B], np.c_[B, C_, D]]; F.append(f[:, ::-1] if flip else f)
        g2 = grid.reshape(-1, 2)
        for a, c, kind in ((I[:-1], I[1:], 0), (I[:, :-1], I[:, 1:], 0), (I[:-1, :-1], I[1:, 1:], 1), (I[:-1, 1:], I[1:, :-1], 1), (I[:-2], I[2:], 2), (I[:, :-2], I[:, 2:], 2), *([] if wide else [(I[:-3], I[3:], 4), (I[:-5], I[5:], 4)]), *[(I[:-m], I[m:], 3) for m in (4, 12)], *[(I[wide:, :-m], I[wide:, m:], 3) for m in (4, 12) if m < C]):   # 3 = 멀리 떨어진 두 점. 옷본 거리보다 멀어지지만 않게 해 적은 반복으로 치수를 맞춘다
            a, c = a.ravel(), c.ravel(); d = np.linalg.norm(g2[a - b] - g2[c - b], axis=1)
            for i, j, l in zip(a, c, d):
                m, n = phys[i], phys[j]
                if m != n: E.setdefault((min(m, n), max(m, n)), []).append((l, kind))
    n0 = NC // 2 - info["nn"]; n1 = NC // 2 + info["nn"]
    def bk(f, r, c):                                      # 어깨선(목 바깥)과 옆선에서 앞뒤가 만난다
        edge = c in (0, NC) and r > RA; sh = r == 0 and (c <= n0 or c >= n1); pit = c in (0, NC) and r == RA
        return ("s", r, c) if edge or sh or pit else ("b", f, r, c)
    for f in (0, 1):
        ox, oy = slot["body", f]; g = P[f]; sx = 1 if f == 0 else -1   # 앞 사진 오른쪽 = 착용자 왼쪽(+x)
        put(g, np.stack([(ox + sx * g[..., 0] * PX) / AW, (oy + g[..., 1] * PX) / AH], -1), [bk(f, r, c) for r in range(RA + RB + 1) for c in range(NC + 1)], f == 1, RA)
    for side, c in ((0, 0), (1, NC)):                     # side 0 = -x 팔
        for f in (0, 1):
            t = np.linspace(0, 1, RA + 1); g = np.stack([np.repeat(s_[:, None], RA + 1, 1), W[:, None] * t[None]], -1); ps = side if f == 0 else 1 - side; ox, oy = slot["sleeve", f, ps]
            keys = [bk(f, k, c) if r == 0 else ("a", side, r, k if f == 0 else (2 * RA - k) % (2 * RA)) for r in range(RS + 1) for k in range(RA + 1)]
            put(g, np.stack([(ox + g[..., 1] * PX) / AW, (oy + g[..., 0] * PX) / AH], -1), keys, (side == 1) ^ (f == 1))
    keys = np.array([np.mean([l for l, _ in v]) * CM for v in E.values()]); kind = np.array([min(k for _, k in v) for v in E.values()])
    rib = np.zeros(len(pid), bool)
    for k, i in pid.items(): rib[i] = (k[0] in "bs" and P[0][k[-2], 0, 1] > spec["length"] - 6) or (k[0] == "a" and s_[k[2]] > spec["sleeve"] - 6)
    return dict(real=np.vstack(real), rib=rib, phys=np.array(phys), pat=np.vstack(V2), uv=np.vstack(UV), f=np.vstack(F), e=np.array(list(E)), rest=keys, kind=kind, pid=pid, bk=bk, P=P, info=info, W=W, s=s_, cuff=cuff, hole=hole, atlas=atlas)


# ---------- 착장 ----------
try:                                                      # numba가 있으면 같은 계산을 기계어로 바꿔 빠르게 한다. 없으면 numpy로 계산한다
    from numba import njit
except ImportError:
    njit = None


def _springs(x, a, b, l, ks, kc, wa, wb, m):
    """점 사이 길이를 옷본 길이로 되돌리기를 m번. 묶음 순서대로 하나씩 풀어 numpy 계산과 결과가 같다."""
    for _ in range(m):
        for i in range(len(a)):
            p, q = a[i], b[i]; dx, dy, dz = x[q, 0] - x[p, 0], x[q, 1] - x[p, 1], x[q, 2] - x[p, 2]; d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
            s = (d - l[i]) / d * (ks[i] if d > l[i] else kc[i]); u, v = s * wa[i], s * wb[i]
            x[p, 0] += dx * u; x[p, 1] += dy * u; x[p, 2] += dz * u; x[q, 0] -= dx * v; x[q, 1] -= dy * v; x[q, 2] -= dz * v


springs = njit(cache=True)(_springs) if njit else None
WORKERS = -1                                              # 몸 표면 찾기에 쓸 CPU 코어 수(-1이면 전부)


def pack(G, pin=None):
    """묶음들을 한 줄로 이어 붙인다. 고정점(pin)은 움직이지 않고 상대 점이 그만큼 더 움직인다."""
    a, b, l, ks, kc = (np.concatenate([np.asarray(g[k]) for g in G]) for k in range(5)); f = np.ones(int(max(a.max(), b.max())) + 1) if pin is None else (~pin).astype(float); t = np.maximum(f[a] + f[b], 1)
    return a.astype(np.int64), b.astype(np.int64), l.astype(float), ks.astype(float), kc.astype(float), f[a] / t, f[b] / t


def colors(e, n):
    """점을 공유하지 않는 묶음으로 나눠, 묶음 안은 한꺼번에 계산해도 순서대로 푼 것과 같게 한다."""
    seen = [0] * n; c = np.zeros(len(e), int)
    for i, (a, b) in enumerate(e.tolist()):
        m = seen[a] | seen[b]; k = 0
        while m >> k & 1: k += 1
        c[i] = k; seen[a] |= 1 << k; seen[b] |= 1 << k
    return [np.flatnonzero(c == k) for k in range(c.max() + 1)]


def start(A, bv, head, girth):
    """옷본을 몸 앞뒤에 세우고 소매는 팔에 끼운 상태에서 시작한다."""
    x = np.zeros((len(A["pid"]), 3)); P = A["P"]; tor = bv[(np.abs(bv[:, 0]) < .13) & (bv[:, 1] > head["spine05"][1]) & (bv[:, 1] < head["neck01"][1] - .06)]
    zc = (tor[:, 2].min() + tor[:, 2].max()) / 2; D = np.ptp(tor[:, 2]) / 2 + .015; near = bv[(np.abs(np.abs(bv[:, 0]) - A["info"]["nw"] * CM) < .012) & (bv[:, 1] > head["clavicle.L"][1])]; top = np.median(near[:, 1]) + .02 if len(near) else head["neck01"][1]
    top = max(np.max(bv[(np.abs(np.abs(bv[:, 0]) - A["info"]["nw"] * CM) < .012) & (bv[:, 1] < head["neck02"][1]), 1]) + .012, head["neck01"][1] - .02)
    zt = head["neck01"][2]; L = A["P"][0][-1, 0, 1] * CM; low = top - L; need = abs(A["P"][0][-1, 0, 0]) * 2; lo_y = low   # 밑단이 엉덩이보다 좁으면 들어가는 높이까지만 내려온다
    ys = np.arange(head["spine03"][1], low, -.01); wide = [y for y in ys if girth(y) > need * (1 + RIB)]
    if len(wide): lo_y = max(low, wide[0] + .01)
    squeeze = (top - lo_y - A["info"]["pit"] * CM) / (L - A["info"]["pit"] * CM); A["rib_by"] = float(np.clip((max(girth(y) for y in np.arange(lo_y, lo_y + .06, .01)) + 2) / need, 1, 1 + RIB)); row = {i: k[-2] for k, i in A["pid"].items() if k[0] in "bs" and A["rib"][i]}
    for j, (a, b) in enumerate(A["e"].tolist()):
        if a in row and b in row: A["rest"][j] *= A["rib_by"] if row[a] == row[b] else 1 + (A["rib_by"] - 1) * .6 * (A["kind"][j] == 1)
    pit = A["info"]["pit"] * CM; rib = L - 6 * CM; squeeze = (top - lo_y - pit - 6 * CM) / (rib - pit)   # 시보리는 접지 않고, 남는 길이는 그 위에서 접힌다
    fy = lambda y: y if y < pit else pit + (min(y, rib) - pit) * squeeze + max(y - rib, 0)
    for key, i in A["pid"].items():
        if key[0] in "bs":
            f = key[1] if key[0] == "b" else 0; r, c = key[-2:]; p = P[f][r, c] * CM; w = np.abs(P[f][r, -1, 0]) * CM; u = abs(p[0]) / w; k = np.sqrt(max(1 - u ** 4, 0)); down = np.clip(p[1] / .12, 0, 1); z0 = zt * (1 - down) + zc * down
            z = 0 if key[0] == "s" else (1 if f == 0 else -1) * D * k * np.sqrt(down); x[i] = [p[0] * .9, top - fy(p[1]), z0 + z]
    cuffs = []
    for side, sg, L in ((0, -1, ".R"), (1, 1, ".L")):
        c = 0 if side == 0 else NC; ring = np.array([x[A["pid"][A["bk"](0, k, c)]] for k in range(RA + 1)]); c0 = ring.mean(0)
        path = np.array([head["upperarm02" + L], head["lowerarm01" + L], head["lowerarm02" + L], head["wrist" + L]]); path = path[np.abs(path[:, 0]) > abs(c0[0]) + .02]; path = np.vstack([c0, path])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; arm = d[-1]; full = A["s"][-1] * CM; reach = full
        ax = path[-1] - path[-2]; ax /= np.linalg.norm(ax)
        for r in range(1, RS + 1):
            sl = A["s"][r] * CM; s = sl if full <= reach else (sl * (reach - 5 * CM) / (full - 5 * CM) if sl < full - 5 * CM else reach - (full - sl)); o = np.array([np.interp(s, d, path[:, j]) for j in range(3)]) + ax * max(s - arm, 0); s2 = min(s + .02, d[-1]); s1 = max(s2 - .05, 0)
            tan = np.array([np.interp(s2, d, path[:, j]) - np.interp(s1, d, path[:, j]) for j in range(3)]); tan /= np.linalg.norm(tan); up = np.array([-sg * tan[1] * sg * sg, abs(tan[0]), 0]) * [1, 1, 1]; up = np.array([0, 1., 0]) - tan * tan[1]; up /= np.linalg.norm(up); fw = np.array([0, 0, 1.]) - tan * tan[2]; fw -= up * (fw @ up); fw /= np.linalg.norm(fw)
            rad = max(2 * A["W"][r] * CM / (2 * np.pi), .028)
            for k in range(2 * RA):
                key = ("a", side, r, k)
                if key in A["pid"]:
                    a = np.pi * k / RA; x[A["pid"][key]] = o + rad * (np.cos(a) * up + np.sin(a) * fw)
        cuffs.append((np.array([A["pid"][("a", side, RS, k)] for k in range(2 * RA)]), True, full - arm))
    return x, cuffs


def dense_surface(v, n, f):
    """몸 표면에 점을 더 촘촘히 놓는다(면 가운데, 모서리 가운데). 어깨처럼 굽은 곳에서 옷이 뜨지 않는다."""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); u = np.unique(f); p = np.vstack([v[u], v[e].mean(1), v[f].mean(1)]); m = np.vstack([n[u], n[e].mean(1), n[f].mean(1)])
    return p, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


TOL = .05                                                 # 허용 오차(cm)


def groups(A):
    """치수마다 그 길이를 만드는 실(간선)의 번호. 계산 순서대로 늘어놓은 fine 묶음의 번호와 같다."""
    e, kind = A["e"], A["kind"]; order = np.concatenate(colors(e, len(A["pid"]))); near = np.array([kind[i] in (0, 3) for i in order]); inv = {i: k for k, i in A["pid"].items()}
    out = {k: [] for k in ("length", "chest", "sleeve")}; body = lambda k: k[0] in "bs"
    for j, i in enumerate(order):
        if not near[j]: continue
        a, b = inv[e[i, 0]], inv[e[i, 1]]
        if body(a) and body(b):
            if a[-1] == b[-1] and a[-2] != b[-2]: out["length"].append(j)
            elif a[-2] == b[-2] and abs(a[-2] - RA - 1) <= 3: out["chest"].append(j)
        elif a[0] == b[0] == "a" and a[3] == b[3] and a[2] != b[2]: out["sleeve"].append(j)
    return {k: np.array(v) for k, v in out.items()}


def drape(A, bv, bn, x, cuffs, spec=None, steps=170, sweeps=12):
    e, rest, kind = A["e"], A["rest"], A["kind"]; bend = np.where(A["rib"][e].all(1), .8, .3); n = len(x); tree = cKDTree(bv); C = colors(e, n)
    pick = lambda c, w: np.choose(kind[c], [np.full(len(c), w[0]), np.full(len(c), w[1]), np.minimum(bend[c], 1) * w[2], np.full(len(c), w[3]), np.full(len(c), w[4])])      # 늘어남 / 눌림을 되돌리는 세기: 실선, 대각선, 굽힘
    G = [(e[c, 0], e[c, 1], rest[c], pick(c, (1., .5, 1, .8, 0)), pick(c, (.35, .1, 1, 0, .22))) for c in C]; fine = [(e[c, 0], e[c, 1], rest[c], pick(c, (1., .05, 0, 1, 0)), pick(c, (.3, .02, .03, 0, .05))) for c in C]
    v = np.zeros_like(x); h = 1 / 60; hold = [(i, x[i].copy()) for i, far, _ in cuffs if far]
    fast = {id(q): pack(q) for q in (G, fine)} if springs else None
    def solve(m, G=G):
        if fast: return springs(x, *fast[id(G)], m)
        for _ in range(m):
            for a, b, l, ks, kc in G:
                d = x[b] - x[a]; q = np.sqrt((d * d).sum(1)) + 1e-9; s = (q - l) / q * .5; d *= (s * np.where(s > 0, ks, kc))[:, None]; x[a] += d; x[b] -= d
    last = [None]
    NRM = lambda c: bn[last[0][c]]
    def hit(gap=.004):
        d, i = tree.query(x, workers=WORKERS); last[0] = i; w = x - bv[i]; g = (w * bn[i]).sum(1); k = (g < gap) & (d < .09) & (d * d - g * g < .025 ** 2);          # 몸 표면 바로 위아래에 있을 때만(손목 끝처럼 표면이 끊긴 곳에서 걸리지 않게)
        x[k] += bn[i[k]] * (gap - g[k])[:, None]; return k
    for t in range(steps):
        p = x.copy(); v[:, 1] -= 9.8 * h * .2; v *= .93 if t < steps * .7 else .8; x += v * h; k = np.zeros(n, bool)
        for _ in range(3):
            solve(sweeps // 3)
            for i, to in hold: x[i] += to.mean(0) - x[i].mean(0)
            c = hit(); x[c] -= .5 * (x[c] - p[c] - ((x[c] - p[c]) * NRM(c)).sum(1)[:, None] * NRM(c)); k |= c
        v = (x - p) / h; v[k] *= .55; sp = np.linalg.norm(v, axis=1); v *= np.minimum(1, 1.5 / np.maximum(sp, 1e-9))[:, None]
    # 마무리: 잰 치수와 실측의 차이를 그 부위 실 길이에 되먹여, 0.05cm 안으로 맞을 때까지
    span = groups(A) if spec else {}; best = (9, x.copy()); r0 = fast[id(fine)] if fast else None
    for t in range(420):
        solve(12, fine); hit()
        if spec and t % 10 == 9 and t >= 19:
            got = measure(A, x); bad = max(abs(got[k] - spec[k]) for k in span)
            if bad < best[0] - .005: best = (bad, x.copy())
            if bad < TOL: break
            if fast:
                for k, m in span.items(): r0[2][m] *= np.clip(spec[k] / got[k], .985, 1.015) ** .7
        elif not spec and t >= 59: break
    if spec and best[0] < 9: x[:] = best[1]
    return x


# ---------- 전체 ----------
def out_sign(v, n):
    k = v[:, 1] > np.percentile(v[:, 1], 80); return 1 if ((v[k] - v[k].mean(0)) * n[k])[:, [0, 2]].sum() > 0 else -1


KO = dict(length="총장", shoulder="어깨", chest="가슴", sleeve="소매", hem="밑단")


def measure(A, x):
    """완성된 3D에서 실측 부위를 다시 잰다(cm)."""
    i = A["pid"]; bk = A["bk"]; ln = lambda k: np.linalg.norm(np.diff(x[[i[q] for q in k]], axis=0), axis=1).sum() / CM; n1 = NC // 2 + A["info"]["nn"]; R = RA + RB; ring = lambda r: (ln([bk(0, r, c) for c in range(NC + 1)]) + ln([bk(1, r, c) for c in range(NC + 1)])) / 2
    arm = [ln([bk(0, 0, c)] + [("a", s, r, 0) for r in range(1, RS + 1)]) for s, c in ((0, 0), (1, NC))]
    return dict(length=ln([bk(1, r, n1) for r in range(R + 1)]), chest=ring(RA + 1), hem=ring(R), sleeve=float(np.mean(arm)))


def flat_shoulder(A):
    return abs(A["P"][0][0, -1, 0]) * 2


def process(image, spec, base, out, stretch=0, fabric=None, fabric_cm=8.):
    """상품 사진 + 실측(cm) + 바지까지 입은 아바타 GLB -> 상의를 덧입힌 GLB"""
    t0 = time.perf_counter(); g = GLB(base); b = g.prim("Anny_Body"); at = b["attributes"]; bv = g.get(at["POSITION"]).astype(float); bf = g.get(b["indices"]).reshape(-1, 3).astype(int); bn = normals(bv, bf, bv, bf).astype(float)
    J, W = g.get(at["JOINTS_0"]), g.get(at["WEIGHTS_0"]).astype(float); sk = g.j["skins"][0]; names = [g.j["nodes"][i]["name"] for i in sk["joints"]]; head = dict(zip(names, -g.get(sk["inverseBindMatrices"]).reshape(-1, 4, 4)[:, 3, :3].astype(float)))
    pp = g.prim("pants_clean"); pv = g.get(pp["attributes"]["POSITION"]).astype(float); pf = g.get(pp["indices"]).reshape(-1, 3).astype(int); pn = normals(pv, pf, *weld(pv, pf)).astype(float); pn *= out_sign(pv, pn)
    views = photo_views(image); A = assemble(spec, views); aw = (W * np.array([any(t in n for t in ("shoulder", "arm", "wrist", "finger", "metacarpal")) for n in names])[J]).sum(1) < .35; tb = bf[aw[bf].all(1)]
    girth = lambda y: flat(np.vstack([cut(bv, tb, y), cut(pv, pf, y)]))
    x, cuffs = start(A, bv, head, girth); hand = (W * np.array([any(t in n for t in ("wrist", "finger", "metacarpal")) for n in names])[J]).sum(1) > .5; see = ~(aw & (bv[:, 1] < pv[:, 1].max() - .004)) & ~hand; x = drape(A, *map(np.vstack, zip(dense_surface(bv, bn, bf[see[bf].all(1)]), dense_surface(pv, pn, pf))), x, cuffs, spec)   # 바지에 가려진 몸은 빼서 상의가 바지 안으로 들어가지 않게
    if DEBUG is not None: DEBUG.update(A=A, x=x)
    got = measure(A, x); err = {k: round(float(got[k] - spec[k]), 2) for k in got if k != "hem"}; notes = ["목둘레·소매통·어깨 기울기는 치수표에 없어 추정"]
    # 몸과 비교 (팔 제외 몸통 가슴둘레의 절반)
    arm = np.array([any(t in n for t in ("shoulder", "arm", "wrist", "finger", "metacarpal")) for n in names]); trunk = (W * arm[J]).sum(1) < .35; tf = bf[trunk[bf].all(1)]
    body = max(flat(cut(bv, tf, y)) for y in np.linspace(head["spine01"][1] - .06, head["spine01"][1] + .02, 6)); fit = dict(chest=(round(2 * spec["chest"], 1), round(2 * body, 1)))
    if 2 * spec["chest"] * (1 + stretch / 100) < 2 * body - .5: notes.append(f"안 맞음: 가슴 {2 * (spec['chest'] - body):.1f}cm")
    if cuffs[0][2] > .03: notes.append(f"소매가 손목보다 {cuffs[0][2] / CM:.0f}cm 길게 내려옴")
    if got["hem"] > spec["hem"] + .5: notes.append(f"밑단 시보리 둘레 {spec['hem'] * 2:g}cm가 바지 위에서 {got['hem'] * 2:.0f}cm로 늘어남")
    v = x[A["phys"]]; f = A["f"]; wv, wf = x, A["phys"][f]
    dense = np.zeros((len(bv), len(names))); np.add.at(dense, (np.arange(len(bv))[:, None], J), W); d, i = cKDTree(bv).query(x, k=4); k = 1 / (d + 1e-3); k /= k.sum(1, keepdims=True); pw = np.einsum("nk,nkj->nj", k, dense[i])
    e = A["e"][A["kind"] == 0]; M = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(x),) * 2).tocsr(); M = diags(1 / np.asarray(M.sum(1)).ravel()) @ M
    for _ in range(30): pw = .4 * pw + .6 * (M @ pw)
    pw = pw[A["phys"]]; ti = np.argsort(-pw, 1)[:, :4]; tw = np.take_along_axis(pw, ti, 1); tw /= tw.sum(1, keepdims=True)
    buf = io.BytesIO(); Image.fromarray(A["atlas"]).save(buf, "JPEG", quality=92); g.bin += b"\0" * (-len(g.bin) % 4); g.j["bufferViews"].append(dict(buffer=0, byteOffset=len(g.bin), byteLength=len(buf.getvalue()))); g.bin += buf.getvalue()
    g.j["images"].append(dict(bufferView=len(g.j["bufferViews"]) - 1, mimeType="image/jpeg")); g.j["textures"].append(dict(source=len(g.j["images"]) - 1)); g.j["materials"].append(dict(name="top_mat", doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(g.j["textures"]) - 1), metallicFactor=0, roughnessFactor=.95)))
    P = dict(POSITION=g.add(v.astype(np.float32), "VEC3"), NORMAL=g.add(normals(v, f, wv, wf), "VEC3"), TEXCOORD_0=g.add(A["uv"].astype(np.float32), "VEC2"), JOINTS_0=g.add(ti.astype(np.uint16), "VEC4"), WEIGHTS_0=g.add(tw.astype(np.float32), "VEC4"))
    if fabric:
        nm, (tw_, th_) = relief(fabric, fabric_cm); buf = io.BytesIO(); Image.fromarray(nm).save(buf, "JPEG", quality=90); g.bin += b"\0" * (-len(g.bin) % 4); g.j["bufferViews"].append(dict(buffer=0, byteOffset=len(g.bin), byteLength=len(buf.getvalue()))); g.bin += buf.getvalue()
        g.j["images"].append(dict(bufferView=len(g.j["bufferViews"]) - 1, mimeType="image/jpeg")); g.j.setdefault("samplers", []).append(dict(wrapS=10497, wrapT=10497, magFilter=9729, minFilter=9987)); g.j["textures"].append(dict(source=len(g.j["images"]) - 1, sampler=len(g.j["samplers"]) - 1))
        g.j["materials"][-1]["normalTexture"] = dict(index=len(g.j["textures"]) - 1, texCoord=1, scale=1.0); P["TEXCOORD_1"] = g.add((A["real"] / [tw_, th_]).astype(np.float32), "VEC2")
    g.j["meshes"].append(dict(name="top_clean", primitives=[dict(attributes=P, indices=g.add(f.astype(np.uint32).ravel(), "SCALAR", 34963), material=len(g.j["materials"]) - 1)])); ref = next(i for i, n in enumerate(g.j["nodes"]) if n.get("name") == "pants_clean"); g.j["nodes"].append(dict(name="top_clean", mesh=len(g.j["meshes"]) - 1, skin=0)); new = len(g.j["nodes"]) - 1
    (next((n["children"] for n in g.j["nodes"] if ref in n.get("children", [])), None) or g.j["scenes"][0]["nodes"]).append(new); g.save(out)
    return dict(size_error_cm=err, max_size_error_cm=max(abs(z) for z in err.values()), fit=fit, notes=notes, seconds=round(time.perf_counter() - t0, 1), points=len(x))

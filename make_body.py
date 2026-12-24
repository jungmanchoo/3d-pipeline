#!/usr/bin/env python3
"""키·체중에 맞는 Anny 아바타를 만들어 파이프라인용 리그 GLB로 저장한다.

  python make_body.py --height 168 --weight 58 --rig mocap_rig_fixed.glb --out body_168_58.glb
  (선택) --gender 0=남 ~ 1=여   --waist 허리둘레cm
필요 패키지: anny, torch (첫 실행은 모델 준비로 1분쯤 걸림)
"""
import argparse, time
from functools import lru_cache
import anny, numpy as np, torch
from anny.anthropometry import Anthropometry
from pants_pipeline import GLB, normals


@lru_cache(1)
def model():
    """Anny 준비. 프로그램이 켜져 있는 동안 한 번만 한다."""
    m = anny.Anny().to(dtype=torch.float32)
    return m, Anthropometry(m), torch.eye(4)[None, None].repeat(1, m.bone_count, 1, 1)


def slim(v, soft, goal):
    """가슴·허리·엉덩이둘레를 원하는 cm로. 그 높이를 중심으로 앞뒤·좌우만 부드럽게 줄이거나 키운다. soft=몸통이면 1, 팔이면 0"""
    from scipy.spatial import ConvexHull
    H = np.ptp(v[:, 1]); trunk = soft > .7; o = v.copy(); band = dict(chest=(.70, .76, .05), waist=(.60, .65, .05), hip=(.44, .56, .062))
    def ring(y): p = o[trunk & (np.abs(o[:, 1] - y) < .012)][:, [0, 2]]; p = p[ConvexHull(p).vertices]; return np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum()
    ys = {k: np.arange(a, b, .005) * H for k, (a, b, _) in band.items()}; at = {k: float(y[(np.argmin if k == "waist" else np.argmax)([ring(q) for q in y])]) for k, y in ys.items()}
    for _ in range(40):
        for k, cm in goal.items():
            y = at[k]; c = o[trunk & (np.abs(o[:, 1] - y) < .02)][:, 2]; z = (c.min() + c.max()) / 2; g = 1 + (cm / 100 / ring(y) - 1) * np.exp(-((v[:, 1] - y) / (band[k][2] * H)) ** 2) * soft; o[:, 0] *= g; o[:, 2] = z + (o[:, 2] - z) * g
    print("둘레(cm):", {k: round(ring(y) * 100, 1) for k, y in at.items()}); return o


def reach(v, head, W, J, names, cm):
    """팔 길이(어깨 관절~손목 관절)를 원하는 cm로. 위팔·아래팔을 같은 비율로 늘이고 손은 그대로 옮긴다."""
    v, head = v.copy(), head.copy(); H = {n: head[i].copy() for i, n in enumerate(names)}; T = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")
    for S in "LR":
        a, b, c = H["upperarm01." + S], H["lowerarm01." + S], H["wrist." + S]; k = cm / 100 / (np.linalg.norm(b - a) + np.linalg.norm(c - b)) - 1
        mv = lambda p: sum((np.clip((p - o) @ (e - o) / ((e - o) @ (e - o)), 0, 1)[:, None] * (e - o) * k) for o, e in ((a, b), (b, c)))
        own = np.array([n.endswith("." + S) and any(t in n for t in T) for n in names]); w = (W * own[J]).sum(1); v += mv(v) * w[:, None]; head[own] += mv(head[own])
    return v, head


def shape(x, gender, age):
    m, size, eye = model(); h, w, mu = torch.sigmoid(x)
    p = dict(gender=torch.tensor([gender]), age=torch.tensor([age]), muscle=mu[None], weight=w[None], height=h[None], proportions=torch.tensor([.5]))
    o = m(pose_parameters=eye, phenotype_kwargs=p); return o, size(o["rest_vertices"])


def build(height, weight, gender, waist=None, out="body.glb", rig="mocap_rig_fixed.glb", age=2 / 3, girths=None, arm_cm=None):
    """키·체중(+허리)에 맞는 체형 계수를 찾아 리그 GLB로 저장하고 결과 치수를 돌려준다."""
    m = model()[0]; x = torch.zeros(3); lam = 1e-2
    def miss(x):                                          # 맞춰야 할 차이들. 근육량은 정보가 없으니 중간값 쪽으로만 약하게 당긴다
        _, q = shape(x, gender, age); r = [(q["height"][0] - height / 100) * 50, (q["mass"][0] - weight) * .5, .1414 * x[2]]
        return torch.stack(r + ([(q["waist_circumference"][0] - waist / 100) * 50] if waist else []))
    def slope(x):
        x = x.clone().requires_grad_(); r = miss(x)
        return r.detach(), torch.stack([torch.autograd.grad(k, x, retain_graph=True)[0] for k in r])
    r, J = slope(x)
    for _ in range(25):                                   # 기울기로 다음 값을 한 번에 어림(Levenberg-Marquardt). 보통 5~8번이면 맞는다
        A = J.T @ J; step = torch.linalg.solve(A + lam * torch.diag(A.diagonal() + 1e-6), -J.T @ r); new = (x + step.clamp(-2, 2)).clamp(-6, 6)
        with torch.no_grad(): rn = miss(new)
        if rn.square().sum() < r.square().sum():
            done = (new - x).abs().max() < 1e-3; x, lam = new, lam * .2; r, J = slope(x)
            if done: break
        else:
            lam *= 8
            if lam > 1e6: break
    with torch.no_grad():
        o, q = shape(x, gender, age); q = {k: float(v) for k, v in q.items()}
    up = lambda p: np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)      # Anny Z-up -> Y-up
    v = up(o["rest_vertices"][0].numpy()); head = up(o["rest_bone_heads"][0].numpy()); lo = v[:, 1].min()
    v[:, 1] -= lo; head[:, 1] -= lo; f = np.asarray(m.faces).astype(np.int64)
    J, W = m.vertex_bone_indices.numpy(), m.vertex_bone_weights.numpy()
    top = np.argsort(-W, 1)[:, :4]; J, W = np.take_along_axis(J, top, 1), np.take_along_axis(W, top, 1); W = W / W.sum(1, keepdims=True)
    if arm_cm: v, head = reach(v, head, W, J, m.bone_labels, arm_cm)
    if girths:
        arm = np.array([any(t in n for t in ("clavicle", "shoulder", "arm", "wrist", "finger", "metacarpal")) for n in m.bone_labels]); v = slim(v, 1 - (W * arm[J]).sum(1), girths)
    if J.shape[1] < 4:
        pad = ((0, 0), (0, 4 - J.shape[1])); J, W = np.pad(J, pad), np.pad(W, pad)

    g = GLB(rig); skin = g.j["skins"][0]; nodes = g.j["nodes"]; idx = {nodes[i]["name"]: i for i in skin["joints"]}
    par = [int(p) for p in m.bone_parents]
    for b, name in enumerate(m.bone_labels):
        n = nodes[idx[name]]
        for k in ("rotation", "scale", "matrix", "children"):
            n.pop(k, None)
        n["translation"] = (head[b] - (head[par[b]] if par[b] >= 0 else 0)).tolist()
    for b, name in enumerate(m.bone_labels):
        if par[b] >= 0:
            nodes[idx[m.bone_labels[par[b]]]].setdefault("children", []).append(idx[name])
    for i, n in enumerate(nodes):
        if i not in idx.values():
            for k in ("rotation", "scale", "matrix", "translation"):
                n.pop(k, None)
    skin["joints"] = [idx[n] for n in m.bone_labels]
    ib = np.tile(np.eye(4, dtype=np.float32), (len(head), 1, 1)); ib[:, 3, :3] = -head       # 열 우선 저장
    skin["inverseBindMatrices"] = g.add(ib.reshape(-1, 16), "MAT4"); g.j["bufferViews"][-1].pop("target")
    p = g.prim("Anny_Body"); A = p["attributes"]
    A["POSITION"] = g.add(v.astype(np.float32), "VEC3"); A["NORMAL"] = g.add(normals(v, f, v, f), "VEC3")
    A["JOINTS_0"] = g.add(J.astype(np.uint16), "VEC4"); A["WEIGHTS_0"] = g.add(W.astype(np.float32), "VEC4")
    p["indices"] = g.add(f.astype(np.uint32).ravel(), "SCALAR", 34963); g.save(out)
    return dict(height=q["height"] * 100, weight=q["mass"], waist=q["waist_circumference"] * 100, coef=torch.sigmoid(x).numpy().round(3).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, d in dict(height=None, weight=None, gender=.5, age=2 / 3, waist=None, set_chest=None, set_waist=None, set_hip=None, set_arm=None).items():
        ap.add_argument("--" + k, type=float, default=d, required=d is None and k != "waist" and not k.startswith("set_"))
    ap.add_argument("--rig", default="mocap_rig_fixed.glb"); ap.add_argument("--out", default="body.glb"); a = ap.parse_args(); t = time.perf_counter()
    q = build(a.height, a.weight, a.gender, a.waist, a.out, a.rig, a.age, {k: v for k, v in dict(chest=a.set_chest, waist=a.set_waist, hip=a.set_hip).items() if v}, a.set_arm)
    print(f"키 {q['height']:.1f}cm | 체중 {q['weight']:.1f}kg | 허리둘레 {q['waist']:.1f}cm | 계수 {q['coef']} | {time.perf_counter() - t:.1f}초")
    if abs(q["height"] - a.height) > 1 or abs(q["weight"] - a.weight) > 1.5:
        print("주의: 이 조합은 모델 범위 밖이라 완전히 맞추지 못함")

#!/usr/bin/env python3
"""옷을 여러 벌 넣어 파이프라인이 한 벌에 몇 초 걸리는지 재고 평균을 표로 보여준다.

  python3 bench.py                 bench_products/ 의 옷을 한 사이즈씩
  python3 bench.py --repeat 3      같은 측정을 3번 해서 평균
  python3 bench.py --compare       빠르게 하기 전과 후를 번갈아 재서 단계별로 비교 (오래 걸림)
  python3 bench.py --products 폴더  다른 옷으로
"""
import argparse, json, platform, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent


SPENT = {}


def timed(module, name):
    """중력 계산 함수에 걸린 시간만 따로 모은다."""
    f = getattr(module, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); SPENT["g"] = SPENT.get("g", 0) + time.perf_counter() - t; return r
    setattr(module, name, g)


def compare(fs, body, repeat):
    import top_pipeline as T, pants_pipeline as G
    fast = T.springs
    if fast is None: raise SystemExit("numba가 없어 빠른 계산을 잴 수 없습니다. 먼저 실행: python3 -m pip install numba")
    timed(T, "drape"); timed(G, "hang"); R = {}; steps = ("사진 전처리", "옷본 만들기·저장", "중력 계산", "합계")
    with tempfile.TemporaryDirectory() as store:
        one(fs[0], body, store)                                              # 첫 실행의 준비 시간(기계어로 바꾸는 시간)은 빼고 잰다
        for f in fs: one(f, body, store)
        for n in range(repeat):
            for f in fs:
                for mode in ("전", "후"):
                    T.springs, T.WORKERS = (None, 1) if mode == "전" else (fast, -1); SPENT.clear(); print(f"측정 중 {n + 1}/{repeat} · {f.name} · 개선 {mode}", flush=True)
                    k, _, p, s, e = one(f, body, store); g = SPENT.get("g", 0); R.setdefault((k, mode), []).append((p, s - g, g, p + s, e))
    N = {k: len(R.get((k, "전"), [])) // repeat for k in ("바지", "상의")}; R.update({("전체", m): sum((R.get((k, m), []) for k in N), []) for m in ("전", "후")}); N["전체"] = sum(N.values()); K = [k for k in N if N[k]]
    L = ["| 단계 | " + " | ".join(f"{k} {N[k]}벌 전 → 후" for k in K) + " |", "|---" * (len(K) + 1) + "|"]
    for i, t in enumerate(steps): L.append(f"| {t} | " + " | ".join("{:.1f}초 → {:.1f}초".format(*(np.mean([x[i] for x in R[(k, m)]]) for m in ("전", "후"))) for k in K) + " |")
    L.append("| 치수 오차 | " + " | ".join("{:.2f}cm → {:.2f}cm".format(*(np.mean([x[4] for x in R[(k, m)]]) for m in ("전", "후"))) for k in K) + " |")
    return "\n".join(L) + f"\n\n{platform.system()} {platform.machine()}, 옷마다 한 사이즈, {repeat}번 평균. 여자 162/58 체형."


def one(f, body, store):
    """사진과 치수표 하나 -> (종류, 이름, 전처리 초, 3D 생성+치수 검사 초, 치수 오차 cm)"""
    import pipeline as P
    from preprocess import prepare
    with tempfile.TemporaryDirectory() as t:
        a = time.perf_counter(); d = prepare(f, t); b = time.perf_counter(); z = list(d["sizes"])[len(d["sizes"]) // 2]; dims = d["sizes"][z]
        if d["kind"] == "top":
            import top_pipeline
            base = P.dressed(store, body); b0 = time.perf_counter()          # 받쳐 입는 바지는 체형마다 한 번만 만들므로 뺀다
            r = top_pipeline.process(Path(d["image"]), dims, base, Path(t) / "o.glb", d["stretch"] or 0, Path(d["closeup"]) if d.get("closeup") else None, d.get("closeup_cm") or 8)
        else:
            from pants_pipeline import process
            b0 = time.perf_counter(); r = process(dict(sku="o", image=d["image"], fabric=d["fabric"], max_stretch_pct="", **{k + "_cm": v for k, v in dims.items()}), SimpleNamespace(csv=ROOT / "x", out=Path(t), body="Anny_Body", pants="pants_clean"), Path(body["glb"]))
        return "상의" if d["kind"] == "top" else "바지", f"{d['name']} {z}", b - a, time.perf_counter() - b0, r["max_size_error_cm"]


if __name__ == "__main__":
    import pipeline as P
    ap = argparse.ArgumentParser(); ap.add_argument("--products", type=Path, default=ROOT / "bench_products"); ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--compare", action="store_true"); a = ap.parse_args()
    g = ROOT / "bodies/f_162_58.glb"; body = dict(id="f", height=162, weight=58, gender=1, glb=str(g), sha=P.file_sha(g)); fs = sorted(p for p in a.products.iterdir() if p.is_dir() and not p.name.startswith(".")); got = {}
    if a.compare:
        text = compare(fs, body, a.repeat); print("\n" + text); (ROOT / "bench_result.md").write_text(text + "\n", encoding="utf-8"); print("\nbench_result.md 에 저장했습니다"); raise SystemExit
    with tempfile.TemporaryDirectory() as store:
        for n in range(a.repeat):
            for f in fs:
                print(f"측정 중 {n + 1}/{a.repeat} · {f.name}", flush=True)
                try: got.setdefault(f.name, []).append(one(f, body, store))
                except Exception as e: print("  건너뜀:", e)
    M = [(v[0][0], v[0][1], *np.mean([x[2:] for x in v], 0)) for v in got.values()]; M.sort(key=lambda x: x[0]); L = ["| 종류 | 상품 | 전처리 | 3D 생성·치수 검사 | 합계 | 치수 오차 |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {n} | {p:.2f}초 | {s:.1f}초 | {p + s:.1f}초 | {e:.2f}cm |" for k, n, p, s, e in M]
    for t in ("상의", "바지", "전체"):
        q = [m for m in M if t in (m[0], "전체")]
        if q: p, s, e = np.mean([m[2:] for m in q], 0); L.append(f"| **{t} 평균** | {len(q)}벌 | {p:.2f}초 | {s:.1f}초 | **{p + s:.1f}초** | {e:.2f}cm |")
    text = "\n".join(L) + f"\n\n{platform.system()} {platform.machine()}, 옷마다 한 사이즈, {a.repeat}번 평균. 여자 162/58 체형."; print("\n" + text); (ROOT / "bench_result.md").write_text(text + "\n", encoding="utf-8"); print("\nbench_result.md 에 저장했습니다")

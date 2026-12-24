#!/usr/bin/env python3
"""기획전별로 상품 데이터에서 3D 핏까지 실제로 돌린 과정을 한 화면(showcase.html)에 모은다.

  python showcase.py scenarios/list.json --out out/showcase
"""
import argparse, json, os, shutil, tempfile, time
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import make_body
import pipeline as P
from pants_pipeline import process
import top_pipeline
from preprocess import KO, TOP_KO, prepare


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file", type=Path); ap.add_argument("--out", type=Path, default=P.ROOT / "out/showcase"); a = ap.parse_args()
    shutil.rmtree(a.out, ignore_errors=True); a.out.mkdir(parents=True); make_body.model(); made = {}; res = []

    def body(b):
        k = json.dumps(b, sort_keys=True)
        if k not in made:
            kid = b["who"] == "k"; f = a.out / f"_body{len(made)}.glb"; t = time.perf_counter()
            make_body.build(b["height"], b["weight"], P.KID["gender"] if kid else int(b["who"] == "f"), b.get("waist"), str(f), str(P.ROOT / "bodies/rig.glb"), P.KID["age"] if kid else 2 / 3)
            sec = round(time.perf_counter() - t, 1); std = P.ROOT / f"bodies/{b['who']}_{b['height']:g}_{b['weight']:g}.glb"
            if std.exists():                              # 다른 데모와 같은 표준 체형을 쓴다
                shutil.copy(std, f)
            made[k] = f, sec
        return made[k]

    def garment(d, dims, glb, name):
        with tempfile.TemporaryDirectory() as t:
            s = time.perf_counter(); row = dict(sku="g", image=d["image"], fabric=d["fabric"], max_stretch_pct="", **{k + "_cm": round(v, 2) for k, v in dims.items()})
            r = process(row, SimpleNamespace(csv=P.ROOT / "x", out=Path(t), body="Anny_Body", pants="pants_clean"), Path(glb)); shutil.copy(Path(t) / "g.glb", a.out / name)
            return dict(file=name, fit=r["fit"], error=r["max_size_error_cm"], seconds=round(time.perf_counter() - s, 1), dims={KO[k]: round(v, 1) for k, v in dims.items()})

    def outfit(n, s, tmp):
        """상하의를 한 벌로: 바지를 먼저 입히고 그 위에 상의를 입힌다. 버튼(looks)마다 사람 수만큼 만든다."""
        P_.clear(); ps = {k: timed(k, tmp) for k in dict.fromkeys(x[k][0] for c in s["cols"] for x in c["looks"] for k in ("top", "pants") if x.get(k))}; cols, avatars, jobs = [], [], {}
        for c, col in enumerate(s["cols"]):
            f, sec = body(col); avatars.append(dict(label=col["label"], seconds=sec)); items = []
            for i, look in enumerate(col["looks"]):
                name = f"{n}_{c}_{i}.glb"; d = ps[look["pants"][0]]; z = look["pants"][1]; key = (str(f), look["pants"][0], z); base = a.out / f"_p{abs(hash(key))}.glb"
                if key not in jobs: jobs[key] = garment(d, d["sizes"][z], f, base.name); temps.append(base)
                g = dict(jobs[key], file=name); parts = [f"{d['name']} {z}"]
                if look.get("top"):
                    d, z = ps[look["top"][0]], look["top"][1]; r = top_pipeline.process(d["image"], d["sizes"][z], base, a.out / name, d["stretch"] or 0, d["closeup"], d["closeup_cm"]); q, b = r["fit"]["chest"]
                    g.update(fit=dict(chest=dict(garment=q, body=b, ease=round(q - b, 1)), **g["fit"]), error=max(g["error"], r["max_size_error_cm"]), seconds=round(g["seconds"] + r["seconds"], 1), notes=r["notes"]); parts.insert(0, f"{d['name']} {z}")
                    if r["max_size_error_cm"] > .5: raise ValueError(f"{name}: 치수 오차 {r['size_error_cm']}")
                else: shutil.copy(base, a.out / name)
                g["wear"] = " + ".join(parts); items.append(g); print("  ", name, g["wear"], {k: v["ease"] for k, v in g["fit"].items()}, "오차", g["error"], g["seconds"], flush=True)
            cols.append(dict(label=col["label"], items=items))
        return ps, cols, avatars

    temps, P_ = [], []
    def timed(k, tmp):
        t = time.perf_counter(); d = prepare(a.file.parent / k, Path(tmp) / k); P_.append(time.perf_counter() - t); return d

    for n, s in enumerate(json.loads(a.file.read_text(encoding="utf-8"))):
        if s.get("cols"):
            with tempfile.TemporaryDirectory() as tmp:
                t = time.perf_counter(); ps, cols, avatars = outfit(n, s, tmp); first = next(iter(ps.values())); t = time.perf_counter(); im = Image.open(first["image"]).convert("RGB"); im.thumbnail((500, 1300)); im.save(a.out / f"{n}_photo.jpg", quality=88)
                top = first["kind"] == "top"; ts = [g["seconds"] for c in cols for g in c["items"]]; prep = round(sum(P_), 1)
                res.append(dict(title=s["title"], why=s["why"], caution=s.get("caution", ""), name=" / ".join(d["name"] for d in ps.values()), photo=f"{n}_photo.jpg", photo_note="", table={z: {(TOP_KO if top else KO)[k]: round(v, 1) for k, v in x.items()} for z, x in first["sizes"].items()}, notes=[x for d in ps.values() for x in d["notes"]], prep=prep, avatars=avatars, sizes=s["buttons"], shown=s["cols"][0]["looks"][s.get("first", 0)].get("top", s["cols"][0]["looks"][0]["pants"])[1], first=s.get("first", 0), cols=cols, garment=[min(ts), max(ts)], error=max(g["error"] for c in cols for g in c["items"])))
            continue
        t = time.perf_counter(); folder = a.file.parent / s["product"]
        with tempfile.TemporaryDirectory() as tmp:
            d = prepare(folder, tmp); prep = round(time.perf_counter() - t, 1)
            im = Image.open(d["image"]).convert("RGB"); im.thumbnail((500, 700)); im.save(a.out / f"{n}_photo.jpg", quality=88); cols = []
            if s.get("tailor"):                           # 같은 사람: 기성 사이즈와, 몸 둘레 + 여유분으로 계산한 맞춤 치수
                b = s["people"][0]; f, sec = body(b); z = s["size"]; ready = garment(d, d["sizes"][z], f, f"{n}_0_0.glb"); dims = dict(d["sizes"][z]); fit = ready["fit"]
                for i in range(3):                        # 허리선 높이가 바뀌면 몸 둘레도 조금 달라져 몇 번 맞춘다
                    dims.update({k: (fit[k]["body"] + s["tailor"][k]) / 2 for k in ("waist", "hip", "thigh")}); own = garment(d, dims, f, f"{n}_1_0.glb"); fit = own["fit"]
                cols = [dict(label=f"기성 {z}", items=[ready]), dict(label="맞춤 치수", items=[own])]; sizes = [""]; avatars = [dict(label=b["label"], seconds=sec)]
            else:
                sizes = list(d["sizes"]); avatars = []
                for c, b in enumerate(s["people"]):
                    f, sec = body(b); avatars.append(dict(label=b["label"], seconds=sec)); cols.append(dict(label=b["label"], items=[garment(d, d["sizes"][z], f, f"{n}_{c}_{i}.glb") for i, z in enumerate(sizes)]))
        ts = [g["seconds"] for c in cols for g in c["items"]]
        res.append(dict(title=s["title"], why=s["why"], caution=s.get("caution", ""), name=d["name"], photo=f"{n}_photo.jpg", photo_note=s.get("photo_note", ""), table={z: {KO[k]: round(v, 1) for k, v in x.items()} for z, x in d["sizes"].items()}, notes=d["notes"], prep=prep, avatars=avatars, sizes=sizes, shown=s.get("size"), first=max(0, sizes.index(s["size"]) if s.get("size") in sizes else 0), cols=cols, garment=[min(ts), max(ts)], error=max(g["error"] for c in cols for g in c["items"])))
        print(s["title"], "|", " / ".join(f"{c['label']}: " + ", ".join(f"{sizes[i]} " + " ".join(f"{k}{v['ease']:+}" for k, v in g["fit"].items()) for i, g in enumerate(c["items"])) for c in cols), "|", ts, flush=True)
    for f in set(temps): os.remove(f)
    for f, _ in made.values():
        os.remove(f)
    (a.out / "data.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

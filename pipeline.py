#!/usr/bin/env python3
"""상품 폴더 -> 전처리 -> 3D -> 저장소. 데모·서비스는 저장된 3D를 필요할 때 꺼내 쓴다.

  python pipeline.py sync                     products/ 를 읽어 새 상품·바뀐 상품만 처리
  python pipeline.py status                   상품별 현재 버전과 상태
  python pipeline.py history <상품>           버전 기록
  python pipeline.py approve <상품>           '확인 필요' 버전을 사람이 보고 공개
  python pipeline.py rollback <상품> <버전>   이전 버전으로 되돌림
  python pipeline.py get <상품> <사이즈> --body f              저장된 3D 경로와 핏(없으면 오류)
  python pipeline.py get <상품> <사이즈> --gender f --height 163 --weight 52   그 체형으로 바로 생성
  python pipeline.py serve                    켜 두고 요청을 받음(새 체형도 빠르게): /fit?product=regular&size=M&gender=f&height=163&weight=52
  python pipeline.py compare regular f:168:58 f:165:75   같은 옷을 다른 체형에 입힌 비교 화면
  python pipeline.py demo                     공개된 상품으로 웹캠 데모 폴더(out/) 생성

저장소(store/): catalog.db = 상품·버전 기록, assets/ = 3D 파일(내용으로 이름 지음), photos/ = 전처리된 사진
"""
import argparse, csv, hashlib, json, os, shutil, sqlite3, subprocess, sys, tempfile, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from preprocess import KO as PKO, TOP_KO, prepare

ROOT = Path(__file__).resolve().parent
KO = PKO | TOP_KO
KID = dict(gender=.5, age=.33)                            # Anny 나이 값: 약 0.33이 초등학생, 0.67이 성인
SCHEMA = """
create table if not exists product(id text primary key, active int, state text not null, message text, input_sha text, updated text);
create table if not exists version(product text, ver int, status text, change text, data text, created text, primary key(product, ver));
"""
sha = lambda *x: hashlib.sha256("\0".join(map(str, x)).encode()).hexdigest()[:20]
file_sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:20]
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, path):
        self.path = Path(path).resolve()
        for d in ("assets", "photos"):
            (self.path / d).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path / "catalog.db"); self.db.row_factory = sqlite3.Row; self.db.executescript(SCHEMA)

    def product(self, i): return self.db.execute("select * from product where id=?", (i,)).fetchone()
    def products(self): return self.db.execute("select * from product order by id").fetchall()
    def versions(self, i): return self.db.execute("select * from version where product=? order by ver", (i,)).fetchall()

    def data(self, i, ver):
        r = self.db.execute("select data from version where product=? and ver=?", (i, ver)).fetchone()
        return json.loads(r["data"]) if r else None

    def set(self, i, **k):
        with self.db:
            self.db.execute("insert or ignore into product(id, state) values(?, 'new')", (i,)); k["updated"] = now()
            self.db.execute(f"update product set {', '.join(x + '=?' for x in k)} where id=?", (*k.values(), i))

    def publish(self, i, data, status, change, input_sha):
        """새 버전 기록과 공개 전환을 한 트랜잭션으로. '확인 필요'면 기록만 하고 공개는 그대로 둔다."""
        ver = (self.db.execute("select max(ver) m from version where product=?", (i,)).fetchone()["m"] or 0) + 1
        with self.db:
            self.db.execute("insert or ignore into product(id, state) values(?, 'new')", (i,))
            self.db.execute("insert into version values(?,?,?,?,?,?)", (i, ver, status, change, json.dumps(data, ensure_ascii=False), now()))
            if status == "ok":
                self.db.execute("update product set active=?, state='active', message='', input_sha=?, updated=? where id=?", (ver, input_sha, now(), i))
            else:
                self.db.execute("update product set state='review', message=?, input_sha=?, updated=? where id=?", (f"v{ver}: " + "; ".join(n for n in data["notes"] if "확인 필요" in n), input_sha, now(), i))
        return ver


def body_path(b, folder=ROOT / "bodies"):
    return folder / f"{b['id']}_{b['height']:g}_{b['weight']:g}{'_w%g' % b['waist'] if b.get('waist') else ''}{'_a%g' % b['age'] if b.get('age') else ''}.glb"


def body_glb(b):
    p = body_path(b)
    if not p.exists():
        cmd = [sys.executable, str(ROOT / "make_body.py"), "--rig", str(ROOT / "bodies/rig.glb"), "--out", str(p) + ".tmp"]
        for k in ("height", "weight", "gender", "waist", "age"):
            cmd += [f"--{k}", str(b[k])] if b.get(k) is not None else []
        subprocess.run(cmd, check=True, stdout=sys.stderr); os.replace(str(p) + ".tmp", p)
    return dict(b, glb=str(p), sha=file_sha(p))


def asset_key(data, size, body):
    """3D 결과를 바꾸는 입력만 모은 지문. 이름·설명·가격이 바뀌어도 그대로다."""
    k = [data["photo_sha"], json.dumps(data["sizes"][size], sort_keys=True), data["fabric"], data["stretch"], body["sha"], file_sha(ROOT / "pants_pipeline.py")]
    if data.get("kind") == "top":
        k += [file_sha(ROOT / "top_pipeline.py"), data.get("closeup_sha"), data.get("closeup_cm"), folder_sha(under(body))]
    return sha(*k)


def under(body): return ROOT / "under" / ("kid" if body.get("age") else "big" if body.get("weight", 0) > 70 else "adult")


def dressed(store, body):
    """상의는 바지 위에 입으므로, 받쳐 입을 바지(under/)를 이 체형에 맞는 사이즈로 먼저 입혀 둔다."""
    from pants_pipeline import process
    out = Path(store) / "under" / f"{sha(body['sha'], folder_sha(under(body)), file_sha(ROOT / 'pants_pipeline.py'))}.glb"
    if out.exists(): return out
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as t:
        d = prepare(under(body), t)
        for z, dims in d["sizes"].items():                # 가장 작은 사이즈부터, 끼지 않는 첫 사이즈
            r = process(dict(sku="u", image=d["image"], fabric=d["fabric"], max_stretch_pct="", **{k + "_cm": v for k, v in dims.items()}), SimpleNamespace(csv=ROOT / "x", out=Path(t), body="Anny_Body", pants="pants_clean"), Path(body["glb"]))
            if all(f["ease"] >= 0 for f in r["fit"].values()): break
        os.replace(Path(t) / "u.glb", out)
    return out


def make_top(store, data, size, body, key):
    import top_pipeline
    with tempfile.TemporaryDirectory(dir=store) as t:
        close = data.get("closeup"); g = Path(t) / "g.glb"
        r = top_pipeline.process(Path(store) / data["photo"], data["sizes"][size], dressed(store, body), g, data["stretch"] or 0, Path(store) / close if close else None, data.get("closeup_cm") or 8)
        if r["max_size_error_cm"] > .5: raise ValueError(f"치수 오차 {r['max_size_error_cm']}cm (0.5cm 넘음)")
        a, b = r["fit"]["chest"]; bad = [n for n in r["notes"] if n.startswith("안 맞음")]
        meta = dict(fit=dict(chest=dict(garment=a, body=b, ease=round(a - b, 1))), fabric=data["fabric"], size_error_cm=r["max_size_error_cm"], reason="; ".join(bad), notes=[n for n in r["notes"] if n not in bad])
        (Path(t) / "m.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8"); A = Path(store) / "assets"; os.replace(g, A / f"{key}.glb"); os.replace(Path(t) / "m.json", A / f"{key}.json")

def make_asset(job):
    """(치수, 사진, 체형) 하나 -> assets/<지문>.glb + .json. 완성된 뒤에만 제 이름을 얻는다."""
    store, data, size, body, key = job
    try:
        if data.get("kind") == "top":
            make_top(store, data, size, body, key); return key, None
        from pants_pipeline import process
        with tempfile.TemporaryDirectory(dir=store) as t:
            row = dict(sku=key, image=str(Path(store) / data["photo"]), fabric=data["fabric"], max_stretch_pct="" if data["stretch"] is None else data["stretch"],
                       **{k + "_cm": round(x, 2) for k, x in data["sizes"][size].items()})
            r = process(row, SimpleNamespace(csv=ROOT / "x", out=Path(t), body="Anny_Body", pants="pants_clean"), Path(body["glb"]))
            if r["max_size_error_cm"] > .5:
                raise ValueError(f"치수 오차 {r['max_size_error_cm']}cm (0.5cm 넘음)")
            meta = dict(fit=r["fit"], fabric=r["fabric"], size_error_cm=r["max_size_error_cm"], reason=r["reason"], notes=[n for n in r["reason"].split("; ") if n and not n.startswith("안 맞음")])
            shutil.make_archive(str(Path(t) / "nedo"), "zip", Path(t) / "nedo" / key)
            (Path(t) / "m.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8"); A = Path(store) / "assets"
            os.replace(Path(t) / "nedo.zip", A / f"{key}.nedo.zip"); os.replace(Path(t) / f"{key}.glb", A / f"{key}.glb"); os.replace(Path(t) / "m.json", A / f"{key}.json")
        return key, None
    except Exception as e:
        return key, str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


def folder_sha(f):
    return sha(*[f"{p.name}:{file_sha(p)}" for p in sorted(f.iterdir()) if p.is_file() and not p.name.startswith(".")])


def describe(old, new):
    """무엇이 바뀌었는지 사람 말로."""
    if old is None:
        return "첫 등록"
    c = ["사진"] if old["photo_sha"] != new["photo_sha"] else []
    a, b = old["sizes"], new["sizes"]
    c += [f"사이즈 추가 {'·'.join(s for s in b if s not in a)}"] if set(b) - set(a) else []
    c += [f"사이즈 삭제 {'·'.join(s for s in a if s not in b)}"] if set(a) - set(b) else []
    for s in b:
        d = [f"{KO[k]} {a[s].get(k, '-')}→{b[s].get(k, '-')}" for k in KO if s in a and a[s].get(k) != b[s].get(k)]
        c += [f"{s} 치수({', '.join(d)})"] if d else []
    c += [n for k, n in (("fabric", "소재"), ("stretch", "신축성"), ("gender", "성별"), ("name", "상품명"), ("note", "설명"), ("material", "소재 표기"), ("closeup_sha", "원단 확대 사진")) if old.get(k) != new.get(k)]
    return ", ".join(c) or "처리 방식(코드·체형)"


def sync(st, folder, bodies, jobs=2, log=print):
    """products/ 와 저장소를 맞춘다. 바뀐 것만 만들고, 실패하면 공개 중인 버전을 건드리지 않는다."""
    t0 = time.perf_counter(); folders = {p.name: p for p in sorted(Path(folder).iterdir()) if p.is_dir() and not p.name.startswith((".", "_"))}
    env = sha(*[b["id"] + b["sha"] for b in bodies], file_sha(ROOT / "pants_pipeline.py"), file_sha(ROOT / "top_pipeline.py"), file_sha(ROOT / "preprocess.py")); n = dict(built=0, reused=0, skipped=0); todo = []
    for i, f in folders.items():
        old = st.product(i); s = sha(folder_sha(f), env)
        if old and old["input_sha"] == s and old["state"] != "inactive":
            n["skipped"] += 1; continue
        try:
            with tempfile.TemporaryDirectory(dir=st.path) as t:
                d = prepare(f, t); d["photo_sha"] = file_sha(d["image"]); d["photo"] = f"photos/{d['photo_sha']}.png"; os.replace(d.pop("image"), st.path / d["photo"])
                if d["closeup"]:
                    d["closeup_sha"] = file_sha(d["closeup"]); c = f"photos/{d['closeup_sha']}{Path(d['closeup']).suffix}"; shutil.copy(d["closeup"], st.path / c); d["closeup"] = c
            d["assets"] = {f"{b['id']}/{z}": asset_key(d, z, b) for b in bodies if b.get("wears", b["id"]) in d["gender"] for z in d["sizes"]}
            if not d["assets"]:
                raise ValueError("이 성별에 해당하는 체형이 config.json에 없음")
            todo.append((i, s, d))
        except Exception as e:
            fail(st, i, s, str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}", log)
    B = {b["id"]: b for b in bodies}; need = {}
    for i, s, d in todo:
        for k, key in d["assets"].items():
            b, z = k.split("/", 1); have = (st.path / "assets" / f"{key}.json").exists()
            n["reused"] += have
            if not have:
                need[key] = (str(st.path), d, z, B[b], key)
    n["built"] = len(need)
    with ProcessPoolExecutor(jobs) as ex:
        err = {k: e for k, e in ex.map(make_asset, need.values()) if e}
    for i, s, d in todo:
        bad = {k: err[key] for k, key in d["assets"].items() if key in err}
        if bad:                                           # 일부 사이즈만 공개하면 품절처럼 보이므로 통째로 보류
            k, e = next(iter(bad.items())); fail(st, i, s, f"{k}: {e}", log); continue
        for key in d["assets"].values():
            d["notes"] += json.loads((st.path / "assets" / f"{key}.json").read_text(encoding="utf-8"))["notes"]
        d["notes"] = list(dict.fromkeys(d["notes"])); vs = st.versions(i); prev = json.loads(vs[-1]["data"]) if vs else None
        if prev == d:                                     # 파일만 다시 저장됐거나 판매가 재개됨. 되돌리기(rollback)한 버전도 그대로 둔다
            wait = vs[-1]["status"] == "review"; st.set(i, state="review" if wait else "active", message="approve 대기 중" if wait else "", input_sha=s); log(f"{i}: 내용 변화 없음"); continue
        ok = not any("확인 필요" in x for x in d["notes"]); ch = describe(prev, d); v = st.publish(i, d, "ok" if ok else "review", ch, s)
        log(f"{i}: v{v} {'공개' if ok else '확인 필요 (approve 전까지 공개 안 함)'} - {ch}")
    for r in st.products():                               # 폴더가 사라진 상품: 내리기만 하고 3D와 기록은 남긴다
        if r["id"] not in folders and r["state"] != "inactive":
            st.set(r["id"], state="inactive", message="상품 폴더가 없어짐"); log(f"{r['id']}: 판매 종료로 내림 (기록은 보관)")
    n["failed"] = sum(r["state"] == "failed" for r in st.products()); n["seconds"] = round(time.perf_counter() - t0, 1)
    log(f"\n변화 없음 {n['skipped']} | 3D 새로 만듦 {n['built']} | 재사용 {n['reused']} | 실패 상태 {n['failed']} | {n['seconds']}초")
    return n


def fail(st, i, s, msg, log):
    old = st.product(i); keep = old["active"] if old else None; st.set(i, state="failed", message=msg.splitlines()[0], input_sha=s)
    log(f"{i}: 실패 - {msg}" + (f" (공개 중인 v{keep} 유지)" if keep else ""))


def get(st, i, size, body):
    """서비스가 부르는 함수. 저장된 3D를 돌려주고, 새 체형이면 그 자리에서 만들어 저장한다."""
    p = st.product(i)
    if not p or not p["active"] or p["state"] == "inactive":
        raise ValueError(f"공개된 상품이 아님: {i}")
    d = st.data(i, p["active"])
    if size not in d["sizes"]:
        raise ValueError(f"없는 사이즈: {size} (가능: {', '.join(d['sizes'])})")
    if body.get("wears", body["id"]) not in d["gender"]:
        raise ValueError(f"이 상품은 {d['gender']} 전용")
    key = asset_key(d, size, body); stored = d["assets"].get(f"{body['id']}/{size}"); A = st.path / "assets"; hit = True
    if not (A / f"{key}.json").exists():
        if stored and body.get("standard"):               # 코드가 바뀐 뒤 아직 sync 전: 공개된 결과를 쓴다
            key = stored
        else:
            hit = False; e = make_asset((str(st.path), d, size, body, key))[1]
            if e:
                raise ValueError(e)
    m = json.loads((A / f"{key}.json").read_text(encoding="utf-8"))
    return dict(product=i, name=d["name"], version=p["active"], size=size, body=body.get("label", body["id"]), glb=str(A / f"{key}.glb"), fit=m["fit"], notes=d["notes"], cached=hit,
                outdated=p["state"] in ("failed", "review"), message=p["message"])  # outdated: 상품이 바뀌었지만 새 버전이 아직 공개 전


def compare(st, product, people, out):
    """같은 상품을 체형이 다른 사람들에게 입힌 비교 화면(compare.html)용 자료."""
    out = Path(out) / "compare"; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); d = st.data(product, st.product(product)["active"]); res = []
    for n, x in enumerate(people):
        g, hgt, wgt = x.split(":"); kid = g == "k"
        b = body_glb(dict(id=g, label=f"{dict(f='여자', m='남자', k='아동')[g]} {hgt}cm / {wgt}kg", gender=KID["gender"] if kid else int(g == "f"), height=float(hgt), weight=float(wgt), age=KID["age"] if kid else None)); fits = {}
        for z in d["sizes"]:
            r = get(st, product, z, b); shutil.copy(r["glb"], out / f"{n}_{z}.glb"); fits[z] = r["fit"]
        res.append(dict(label=b["label"], fit=fits))
    (out / "data.json").write_text(json.dumps(dict(name=d["name"], sizes=list(d["sizes"]), people=res, notes=d["notes"]), ensure_ascii=False), encoding="utf-8")


def demo(st, bodies, out):
    """요청이 있을 때만: 공개된 상품을 웹캠 데모가 읽는 폴더로 꺼낸다."""
    out = Path(out); items, prods = {}, []
    for b in bodies:
        shutil.rmtree(out / b["id"], ignore_errors=True); (out / b["id"]).mkdir(parents=True)
    for p in st.products():
        if not p["active"] or p["state"] == "inactive":
            continue
        d = st.data(p["id"], p["active"]); dot = lambda x: x if x.endswith(".") else x + "."
        prods.append(dict(id=p["id"], g="".join(sorted({k.split("/")[0] for k in d["assets"]}, reverse=True)), kind=d.get("kind", "pants"), name=d["name"], sizes=list(d["sizes"]), note=" ".join(dot(x) for x in (d["material"], d["note"], *d["notes"]) if x and not x.startswith(("소매가 ", "밑단 시보리")))))
        for k, key in d["assets"].items():
            b, z = k.split("/", 1); m = json.loads((st.path / "assets" / f"{key}.json").read_text(encoding="utf-8")); sku = f"{p['id']}_{z}"
            shutil.copy(st.path / "assets" / f"{key}.glb", out / b / f"{sku}.glb"); items[f"{b}/{sku}"] = dict(sku=sku, fabric=m["fabric"], cloth=d.get("cloth") or None, status="ok", reason=m["reason"], fit=m["fit"])
    (out / "items.json").write_text(json.dumps(dict(bodies=[[b["id"], b["label"]] for b in bodies], products=prods, items=items), ensure_ascii=False), encoding="utf-8")
    return prods


def serve(st_path, port):
    """Anny를 켜 둔 채 요청을 받는다. 준비 시간은 켤 때 한 번만 든다. 개발용이라 내 컴퓨터에서만 열린다."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse
    import make_body
    make_body.model(); one = threading.Lock()             # 같은 체형을 동시에 두 번 만들지 않게 하나씩 처리

    class H(BaseHTTPRequestHandler):
        def send(self, code, data, kind="application/json; charset=utf-8"):
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path.startswith("/asset/"):
                    f = Path(st_path).resolve() / "assets" / Path(u.path).name
                    return self.send(200, f.read_bytes(), "model/gltf-binary") if f.suffix == ".glb" and f.exists() else self.send(404, b"{}")
                if u.path != "/fit":
                    return self.send(404, b"{}")
                hgt, wgt, g = float(q["height"]), float(q["weight"]), q["gender"]; w = float(q["waist"]) if q.get("waist") else None
                if g not in ("f", "m", "k") or not ((100 <= hgt <= 165 and 14 <= wgt <= 70) if g == "k" else 140 <= hgt <= 200 and 35 <= wgt <= 160 and (w is None or 50 <= w <= 150)):
                    raise ValueError("성별은 f/m/k(아동), 키 140~200cm·체중 35~160kg(아동 100~165cm·14~70kg), 허리 50~150cm만 지원")
                t = time.perf_counter()
                with one:
                    b = dict(id=g, label=f"{hgt:g}cm/{wgt:g}kg", gender=KID["gender"] if g == "k" else int(g == "f"), height=hgt, weight=wgt, waist=w, age=KID["age"] if g == "k" else None); p = body_path(b); new = not p.exists()
                    if new:
                        make_body.build(hgt, wgt, b["gender"], w, str(p) + ".tmp", str(ROOT / "bodies/rig.glb"), b["age"] or 2 / 3); os.replace(str(p) + ".tmp", p)
                    t1 = time.perf_counter(); r = get(Store(st_path), q["product"], q["size"], dict(b, glb=str(p), sha=file_sha(p)))
                r.update(glb="/asset/" + Path(r["glb"]).name, avatar_new=new, avatar_seconds=round(t1 - t, 2), garment_seconds=round(time.perf_counter() - t1, 2))
                self.send(200, json.dumps(r, ensure_ascii=False).encode())
            except (KeyError, ValueError) as e:
                self.send(400, json.dumps(dict(error=str(e)), ensure_ascii=False).encode())
    print(f"준비됨: http://127.0.0.1:{port}/fit?product=regular&size=M&gender=f&height=163&weight=52", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=ROOT / "store"); ap.add_argument("--config", type=Path, default=ROOT / "config.json"); sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("sync"); q.add_argument("--products", type=Path, default=ROOT / "products"); q.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    sp.add_parser("status"); q = sp.add_parser("serve"); q.add_argument("--port", type=int, default=8002); q = sp.add_parser("demo"); q.add_argument("--out", type=Path, default=ROOT / "out")
    for c in ("history", "approve"):
        sp.add_parser(c).add_argument("product")
    q = sp.add_parser("compare"); q.add_argument("product"); q.add_argument("people", nargs="+", help="예: f:168:58 f:165:75"); q.add_argument("--out", type=Path, default=ROOT / "out"); q = sp.add_parser("rollback"); q.add_argument("product"); q.add_argument("version", type=int)
    q = sp.add_parser("get"); q.add_argument("product"); q.add_argument("size"); q.add_argument("--body"); q.add_argument("--gender", choices=["f", "m", "k"])
    for k in ("height", "weight", "waist"):
        q.add_argument("--" + k, type=float)
    a = ap.parse_args(argv); st = Store(a.store); std = lambda: [dict(body_glb(b), standard=True) for b in json.loads(a.config.read_text(encoding="utf-8"))["bodies"]]
    try:
        if a.cmd == "sync":
            return sync(st, a.products, std(), a.jobs)
        if a.cmd == "serve":
            return serve(a.store, a.port)
        if a.cmd == "status":
            for p in st.products():
                print(f"{p['id']:<16} {p['state']:<9} 공개 {'v%d' % p['active'] if p['active'] else '없음':<4} {p['message'] or ''}")
        elif a.cmd == "history":
            for v in st.versions(a.product):
                print(f"v{v['ver']} {v['created']} {v['status']:<7} {v['change']}" + ("  <- 공개 중" if v["ver"] == st.product(a.product)["active"] else ""))
        elif a.cmd in ("approve", "rollback"):
            vs = {v["ver"]: v for v in st.versions(a.product)}; v = a.version if a.cmd == "rollback" else max(vs, default=None)
            if v not in vs:
                raise ValueError("그런 상품이나 버전이 없음")
            with st.db:
                st.db.execute("update version set status='ok' where product=? and ver=?", (a.product, v))
            st.set(a.product, active=v, state="active", message="" if a.cmd == "approve" else "이전 버전으로 되돌림"); print(f"{a.product}: v{v} 공개")
        elif a.cmd == "compare":
            compare(st, a.product, a.people, a.out); print("python -m http.server 8001 -> http://localhost:8001/compare.html")
        elif a.cmd == "get":
            if a.height or a.weight:
                if not (a.gender and a.height and a.weight):
                    raise ValueError("--gender --height --weight 를 함께 넣어 주세요")
                b = body_glb(dict(id=a.gender, label=f"{a.height:g}cm/{a.weight:g}kg", gender=KID["gender"] if a.gender == "k" else int(a.gender == "f"), height=a.height, weight=a.weight, waist=a.waist, age=KID["age"] if a.gender == "k" else None))
            else:
                b = next((b for b in std() if b["id"] == (a.body or a.gender)), None)
                if not b:
                    raise ValueError("--body f 또는 m 이 필요함")
            print(json.dumps(get(st, a.product, a.size, b), ensure_ascii=False, indent=1))
        else:
            print(f"{len(demo(st, std(), a.out))}개 상품을 {a.out} 에 꺼냄. python -m http.server 8001 -> http://localhost:8001/webcam_tryon.html")
    except ValueError as e:
        sys.exit(f"오류: {e}")


if __name__ == "__main__":
    main()

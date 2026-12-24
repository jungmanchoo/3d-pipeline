#!/usr/bin/env python3
"""직접 시험하는 데모: 사진과 치수를 넣으면 -> 파이프라인이 단계별로 돌고 -> 웹캠에서 입어 본다.

  python studio.py            http://localhost:8001 을 연다. 내 컴퓨터에서만 열린다.
"""
import base64, json, os, re, shutil, sys, threading, time, traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pipeline as P
import preprocess as Q
import lag

ROOT = P.ROOT; OUT = ROOT / "out"; WORK = ROOT / "studio_work"; ONE = threading.Lock(); JOBS = {}
BODY = dict(id="f", label="여자 162/5X", gender=1, height=162, weight=58)


def body():
    p = ROOT / "bodies/f_162_58.glb"; return dict(BODY, glb=str(p), sha=P.file_sha(p), standard=True)


def thumb(src, out):
    from PIL import Image
    im = Image.open(src).convert("RGB"); w, h = im.size; im = im.crop((0, 0, w, int(h * .49))) if h > 1.6 * w else im; im.thumbnail((640, 800)); im.save(out, quality=88)


def work(job, d):
    """실제 파이프라인 함수를 순서대로 부르고, 단계가 끝날 때마다 화면에 알린다."""
    J = JOBS[job]; t = [time.perf_counter()]
    def step(k, text, **x):
        now = time.perf_counter(); J["steps"].append(dict(k=k, text=text, sec=round(now - t[0], 2), **x)); t[0] = now
    with ONE:
        t[0] = time.perf_counter()
        try:
            f = WORK / job; shutil.rmtree(f, ignore_errors=True); f.mkdir(parents=True); J["at"] = 0
            for n in ("front", "back", "fabric"):
                if d.get(n):
                    kind, data = d[n].split(",", 1); ext = {"image/jpeg": ".jpg", "image/webp": ".webp"}.get(kind[5:].split(";")[0], ".png"); (f / (n + ext)).write_bytes(base64.b64decode(data))
            (f / "size.txt").write_text(d["size"], encoding="utf-8"); (f / "product.json").write_text(json.dumps(dict(name=d.get("name") or "내 상품", category=d["category"], gender="f", material=d.get("material", ""), **{k: float(d[k]) for k in ("weight_gsm", "fabric_cm") if str(d.get(k) or "").strip()}), ensure_ascii=False), encoding="utf-8")
            st = P.Store(ROOT / "store_studio"); x = Q.prepare(f, st.path / "tmp"); x["photo_sha"] = P.file_sha(x["image"]); x["photo"] = f"photos/{x['photo_sha']}.png"; os.replace(x.pop("image"), st.path / x["photo"])
            if x["closeup"]:
                x["closeup_sha"] = P.file_sha(x["closeup"]); c = f"photos/{x['closeup_sha']}{Path(x['closeup']).suffix}"; shutil.copy(x["closeup"], st.path / c); x["closeup"] = c
            shutil.copy(st.path / x["photo"], OUT / "studio" / f"{job}.png"); thumb(st.path / x["photo"], OUT / "studio" / f"{job}.jpg"); step(0, "배경을 지우고 앞뒤를 나눴습니다", photo=f"./out/studio/{job}.png")
            J["at"] = 1; step(1, f"{'상의' if x['kind'] == 'top' else '바지'}, {len(x['sizes'])}개 사이즈", notes=x["notes"]); J["at"] = 2; b = body(); metas = {}
            for n, z in enumerate(x["sizes"]):
                J["now"] = f"{z} 사이즈 만드는 중 ({n + 1}/{len(x['sizes'])})"; key = P.asset_key(x, z, b)
                if not (st.path / "assets" / f"{key}.json").exists():
                    e = P.make_asset((str(st.path), x, z, b, key))[1]
                    if e: raise ValueError(e.splitlines()[0])
                metas[z] = key, json.loads((st.path / "assets" / f"{key}.json").read_text(encoding="utf-8"))
            J["now"] = ""; step(2, f"{len(metas)}개 사이즈를 만들었습니다"); J["at"] = 3; err = max(m["size_error_cm"] for _, m in metas.values()); step(3, f"실측과 최대 {err}cm 차이" if err >= .1 else "실측과 0.1cm 미만 차이"); J["at"] = 4
            I = json.loads((OUT / "items.json").read_text(encoding="utf-8")); I["products"] = [dict(id=job, g="f", kind=x["kind"], name=x["name"], sizes=list(x["sizes"]), by=dict(f=list(x["sizes"])), photo=f"./out/studio/{job}.jpg", note=x["material"])] + [p for p in I["products"] if p["id"] != job]
            for z, (key, m) in metas.items():
                shutil.copy(st.path / "assets" / f"{key}.glb", OUT / "f" / f"{job}_{z}.glb"); I["items"][f"f/{job}_{z}"] = dict(sku=f"{job}_{z}", fabric=m["fabric"], cloth=x.get("cloth") or None, status="ok", reason=m["reason"], fit=m["fit"])
            (OUT / "items.json").write_text(json.dumps(I, ensure_ascii=False), encoding="utf-8"); step(4, "저장했습니다. 이제 입어 볼 수 있습니다")
            J["fits"] = {z: m["fit"] for z, (_, m) in metas.items()}; J["done"] = True
        except Exception as e:
            J["error"] = str(e) if isinstance(e, ValueError) else f"처리하지 못했습니다: {type(e).__name__}: {e}"
            if not isinstance(e, ValueError): traceback.print_exc()


class H(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def end_headers(self): self.send_header("Cache-Control", "no-cache"); super().end_headers()
    def js(self, x, code=200):
        b = json.dumps(x, ensure_ascii=False, default=float).encode(); self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/": self.path = "/shop.html"
        if self.path.startswith("/job/"): return self.js(JOBS.get(self.path[5:], dict(error="없는 작업")))
        if self.path == "/lag": return self.js(lag.summary())
        if self.path.split("?")[0].endswith(".db"): return self.js(dict(error="없는 주소"), 404)
        super().do_GET()
    def do_POST(self):
        if self.path not in ("/make", "/lag"): return self.js(dict(error="없는 주소"), 404)
        if self.headers.get("Origin") and not re.match(r"http://(localhost|127\.0\.0\.1):", self.headers["Origin"]): return self.js(dict(error="막힘"), 403)
        n = int(self.headers["Content-Length"])
        if n > 60_000_000: return self.js(dict(error="사진이 너무 큼"), 413)
        if self.path == "/lag":                               # 지연 측정이 끝나면 화면이 저절로 보낸다
            if n > 100_000: return self.js(dict(error="너무 큼"), 413)
            try: return self.js(dict(saved=lag.save(json.loads(self.rfile.read(n)))))
            except (ValueError, AttributeError, TypeError) as e: return self.js(dict(error=str(e)), 400)
        d = json.loads(self.rfile.read(n)); job = f"my{int(time.time())}"; JOBS[job] = dict(steps=[], at=0, now="", done=False); threading.Thread(target=work, args=(job, d), daemon=True).start(); self.js(dict(job=job))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001; (OUT / "studio").mkdir(parents=True, exist_ok=True); (OUT / "f").mkdir(exist_ok=True)
    if not (OUT / "items.json").exists(): (OUT / "items.json").write_text(json.dumps(dict(bodies=[["f", BODY["label"]]], products=[], items={})), encoding="utf-8")
    print(f"준비됨: http://localhost:{port}", flush=True); ThreadingHTTPServer(("127.0.0.1", port), partial(H, directory=str(ROOT))).serve_forever()

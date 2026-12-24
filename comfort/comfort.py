"""이전 팀원의 등록 폴더를 읽어 동작별 압력을 재고 comfort.json 을 쓴다. 이전 팀원의 파일은 읽기만 하고, comfort.json 말고는 아무것도 쓰지 않는다.
comfort.json 에는 입력 파일의 해시와 계산 코드 버전을 적는다. 둘 중 하나라도 바뀌면 다시 계산한다.
  python3 comfort/comfort.py artifacts/live/<reg_id> [--root 이전 팀원 레포]     없거나 낡은 사이즈만 계산
  python3 comfort/comfort.py --watch artifacts/live                         새 등록이 끝나면 저절로 계산
가정: 천 2500 N/m, 허리 밴드 800 N/m, 마찰 0.25. 실제 원단을 재면 바꾼다.
"""
import sys,json,time,argparse,hashlib,os; from pathlib import Path; from multiprocessing import get_context
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/"comfort"),str(R),str(R/"study")]
import numpy as np, press as PR; from advise import advise
KB,GSM=800.,200               # 허리 밴드의 뻣뻣함(N/m), 천 무게(g/m2)
POSES=PR.LEG
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
CODE=("comfort/comfort.py","comfort/press.py","comfort/advise.py","comfort/fold.py","comfort/gwn.c","engine/cloth.c","study/force.py","study/study_pants.py","pants_pipeline.py","bodies/f_162_58.glb")
def version(): return hashlib.sha256("".join(sha(R/c) for c in CODE).encode()).hexdigest()   # 계산에 쓰는 파일 전체의 해시
def save(o,rec): t=o.with_name(f".comfort.{os.getpid()}.tmp"); t.write_text(json.dumps(rec,ensure_ascii=False,indent=1)); t.replace(o)
def obj(p):
    V,T=[],[]
    for l in open(p):
        if l.startswith("v "): V.append([float(q) for q in l.split()[1:4]])
        elif l.startswith("f "): T.append([int(q.split("/")[0])-1 for q in l.split()[1:4]])
    return np.array(V)/100,np.array(T)
def garment(folder):
    z=np.load(Path(folder)/"mesh.npz"); pos,flat,fc,wd,pn=[z[k] for k in ("positions","rest_2d","faces","weld","panel")]; u,inv=np.unique(wd,return_inverse=True); X=np.zeros((len(u),3)); X[inv]=pos/100; tri=inv[fc]
    ids=np.unique(pn); hi=np.array([pos[pn==k][:,1].min()/100 for k in ids]); band=np.isin(pn,ids[hi>X[:,1].max()-.10]); bv=np.zeros(len(X),bool); bv[inv[band]]=1; bt=band[fc[:,0]]   # 맨 위 10cm 안에만 있는 조각 = 허리 밴드
    return X,tri,flat[fc]/100,bv,bt
def one(job):
    folder,body,name=job; X,tri,cor,bv,bt=garment(folder); c=PR.cloth(X,tri,cor,GSM,np.where(bt,KB/PR.K,1.),bt); return name,PR.measure(c,PR.Body(R/"bodies/f_162_58.glb",*obj(body)),name,bv)
def run(reg,root):
    ver=version()
    for g in sorted(p for p in reg.iterdir() if p.is_dir()):
        recs={}; width={}
        for d in sorted(p for p in g.iterdir() if (p/"mesh.npz").is_file() and (p/"job.json").is_file()):
            r_=garment(d)[2]; a_,b_=r_[:,1]-r_[:,0],r_[:,2]-r_[:,0]; width[d.name]=float(np.abs(a_[:,0]*b_[:,1]-a_[:,1]*b_[:,0]).sum())    # 천 넓이. 작은 사이즈부터 견준다
            o=d/"comfort.json"; body=(root/json.loads((d/"job.json").read_text())["body_ref"]["path"]).with_name("body.obj")
            src={"mesh.npz":sha(d/"mesh.npz"),"job.json":sha(d/"job.json"),"body.obj":sha(body) if body.is_file() else None}
            old=json.loads(o.read_text()) if o.is_file() else {}
            if old.get("inputs_sha256")==src and old.get("code_version")==ver: recs[o]=old; continue
            t=time.time(); rec=dict(schema_version=2,inputs_sha256=src,code_version=ver)
            try:
                if g.name!="pants": raise ValueError("지금은 바지만 잰다")
                with get_context("spawn").Pool(2) as p: res=dict(p.map(one,[(str(d),str(body),n) for n in POSES],chunksize=1))
                bad=[n for n,v in res.items() if "error" in v]
                if bad: raise ValueError("계산이 터졌다: "+", ".join(bad))
                rec.update(state="done",assumed=dict(cloth_N_per_m=PR.K,band_N_per_m=KB,friction=PR.MU,gsm=GSM),poses=res,seconds=round(time.time()-t))
            except Exception as x: rec.update(state="failed",reason=str(x))
            save(o,rec); recs[o]=rec; print(g.name,d.name,rec["state"],rec.get("seconds",rec.get("reason")),flush=True)
        ok={o.parent.name:v["poses"] for o,v in recs.items() if v["state"]=="done"}
        if not ok: continue
        ok={z:dict(poses=ok[z]) for z in sorted(ok,key=lambda z:width.get(z,0))}; q=advise(ok)
        for o,v in recs.items():       # 추천은 사이즈끼리 비교한 결과라 각 comfort.json 안에 같이 적는다
            if v.get("recommend")!=q: v["recommend"]=q; save(o,v)
if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("path",type=Path); a.add_argument("--root",type=Path); a.add_argument("--watch",action="store_true"); a=a.parse_args(); p=a.path.resolve()
    if a.watch:
        root=a.root or p.parents[1]
        while True: [run(q,root) for q in sorted(p.iterdir()) if q.is_dir()]; time.sleep(5)
    run(p,a.root or p.parents[2])

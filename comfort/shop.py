"""등록된 상품(out/items.json)의 옷을 화면에 나오는 몸과 옷 그대로 읽어 동작별 압력을 재고 out/comfort.json 에 쓴다.
  python3 comfort/shop.py out [--body f] [--only slacks]     없거나 낡은 것만 계산
천 무게는 상품에 적혀 있으면 그 값, 없으면 230 g/m2
"""
import sys,json,time,argparse,hashlib; from pathlib import Path; from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parent)); import press as PR; import numpy as np; from advise import advise
from pants_pipeline import GLB,weld
KID=("k","c"); CODE=("comfort/press.py","comfort/shop.py","comfort/fold.py","comfort/gwn.c","engine/cloth.c","study/force.py","study/study_pants.py")
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(glb,kind):
    g=GLB(glb); p=g.prim("top_clean" if kind=="top" else "pants_clean"); a=p["attributes"]; v=g.get(a["POSITION"]).astype(float); t=g.get(p["indices"]).reshape(-1,3).astype(int); X,tri=weld(v,t)
    if kind!="top": return X,tri,None,X[:,1]>X[:,1].max()-.04
    if "TEXCOORD_1" not in a: return X,tri,None,None
    q=g.get(a["TEXCOORD_1"]).astype(float)[t]; e=np.vstack([q[:,k]-q[:,(k+1)%3] for k in range(3)]); l=np.concatenate([np.linalg.norm(v[t[:,k]]-v[t[:,(k+1)%3]],axis=1) for k in range(3)])    # 천 무늬 좌표 = 옷본 위치 / 무늬 크기. 무늬 크기를 되찾아 옷본을 얻는다
    u,w=np.abs(e[:,0]),np.abs(e[:,1]); A,B=(w<.05*u)&(u>1e-4),(u<.05*w)&(w>1e-4); s=np.array([np.median(l[A]/u[A]),np.median(l[B]/w[B])]); return X,tri,q*s,None
def one(job):
    glb,kind,gsm,name=job; t=time.time(); X,tri,cor,band=load(glb,kind); c=PR.cloth(X,tri,cor,gsm); r=PR.measure(c,PR.Body(glb),name,band); return name,r,(None if kind=="top" or "error" in r else (c.start,c.sm,c.x.copy())),time.time()-t
def room(g,x):
    from scipy.spatial import cKDTree
    b=g.prim("Anny_Body"); B=g.get(b["attributes"]["POSITION"]).astype(float); t=g.get(b["indices"]).reshape(-1,3).astype(int); return np.clip(cKDTree(np.vstack([B,B[t].mean(1)])).query(x)[0]*1000,0,255).astype(np.uint8)
def feel(o,glb,got):
    """화면에서 옷에 물들일 압력 지도와 흘러내린 모양. 화면에 그리는 점 순서로 적는다
    u16 점 수, u16 허리 압력(Pa) 8개, i16 서 있을 때 옮겨 간 거리(0.1mm) xyz, u8 압력(10Pa) 지도 8장: 서기, 걷기 왼/오, 계단 왼/오, 앉기, 뛰기 왼/오, u8 서 있을 때 몸과 옷 사이(mm)"""
    from scipy.spatial import cKDTree
    g=GLB(glb); v=g.get(g.prim("pants_clean")["attributes"]["POSITION"]).astype(float); G={n:(r,d) for n,r,d,_ in got}; X=G["서기"][1][0]; t=cKDTree(X); i=t.query(v)[1]; j=t.query(v*[-1,1,1])[1]; m=[]; w=[]
    for n,both in (("서기",0),("걷기",1),("계단",1),("앉기",0),("뛰기",1)):
        for q in (i,j)[:1+both]: m.append(np.clip(G[n][1][1][q]*100,0,255).astype(np.uint8)); w.append(int(G[n][0]["허리"]["kPa"]*1000))
    D=np.clip((G["서기"][1][2]-X)[i]*1e4,-32000,32000).astype("<i2"); o.parent.mkdir(parents=True,exist_ok=True); o.write_bytes(np.array([len(v),*w],"<u2").tobytes()+D.tobytes()+np.vstack(m).tobytes()+room(g,v+D/1e4).tobytes())
def main():
    a=argparse.ArgumentParser(); a.add_argument("out",type=Path); a.add_argument("--body"); a.add_argument("--only"); a=a.parse_args(); D=json.loads((a.out/"items.json").read_text()); o=a.out/"comfort.json"; J=json.loads(o.read_text()) if o.is_file() else dict(items={}); ver=hashlib.sha256("".join(sha(PR.R/c) for c in CODE).encode()).hexdigest()
    J["assumed"]=dict(cloth_N_per_m=PR.K,friction=PR.MU,note="천의 뻣뻣함과 마찰은 가정한 값. 입어 보고 확인하지 않았다")
    with get_context("spawn").Pool(2) as pool:
        for q in D["products"]:
            if a.only and q["id"] not in a.only.split(","): continue
            for body,sizes in q["by"].items():
                if body in KID or (a.body and body!=a.body): continue
                for z in sizes:
                    k=f"{body}/{q['id']}_{z}"; glb=a.out/f"{k}.glb"; it=D["items"].get(k)
                    if not it or not glb.is_file(): continue
                    h=sha(glb); old=J["items"].get(k,{})
                    if old.get("glb")==h and old.get("code")==ver and (q["kind"]=="top" or (a.out/"feel"/f"{k}.bin").is_file()): continue
                    t=time.time(); gsm=(it.get("cloth") or {}).get("gsm",230); got=list(pool.imap(one,[(str(glb),q["kind"],gsm,n) for n in (PR.ARM if q["kind"]=="top" else PR.LEG)])); r={n:v for n,v,_,_ in got}; feel(a.out/"feel"/f"{k}.bin",glb,got) if all(g[2] for g in got) else None
                    fit=it["fit"].get("waist") or it["fit"].get("chest"); J["items"][k]=dict(glb=h,code=ver,gsm=gsm,ease=fit["ease"],poses=r,seconds=round(time.time()-t)); w=o.with_suffix(".tmp"); w.write_text(json.dumps(J,ensure_ascii=False,indent=1)); w.replace(o); print(k,r,round(time.time()-t),"초",flush=True)
    J["advice"]={}
    for q in D["products"]:                                      # 추천은 사이즈끼리 견준 결과라 다 잰 뒤에 만든다. 치수를 몸에 맞춰 만든 "맞춤"은 파는 사이즈가 아니라 뺀다
        for body,sizes in q["by"].items():
            S={z:J["items"][f"{body}/{q['id']}_{z}"] for z in sizes if z!="맞춤" and f"{body}/{q['id']}_{z}" in J["items"]}
            if len(S)>1: J["advice"][f"{body}/{q['id']}"]=advise(dict(sorted(S.items(),key=lambda k:k[1]["ease"])))
    o.write_text(json.dumps(J,ensure_ascii=False,indent=1))
if __name__=="__main__": main()

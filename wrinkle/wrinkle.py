"""옷을 저장할 때 NeDO로 주름을 더한다. 준비와 마무리는 CPU, run만 NVIDIA GPU가 필요하다.

  python wrinkle/wrinkle.py prepare out/f/slacks_066.glb work/slacks_066 [--fabric poly]
  python wrinkle/wrinkle.py run     work/slacks_066 --nedo ~/nedo            (GPU 서버에서. 폴더만 옮기면 된다)
  python wrinkle/wrinkle.py finish  out/f/slacks_066.glb work/slacks_066 out/f/slacks_066_fine.glb

원래 GLB는 고치지 않는다. 움직이는 화면은 원래 옷을, 멈춘 화면은 _fine.glb 를 쓴다.
NeDO 설정값(감쇠, 단계 수, 허리 고정)은 이전 팀원의 t-man-fit(a2e3532)에서 가져왔다.
"""
import argparse, json, subprocess, sys; from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
STEPS,DAMPING,PIN,WEIGHTS=1500,5.0,100.0,"checkpoints/2026-12-05.pt"     # t-man-fit calculators/nedo
MAX_CROSS=50                                                             # 천끼리 겹친 곳이 이보다 많으면 NeDO가 풀지 못한다(t-man-fit D-37)
MAX_SIZE_CM,MAX_IN=1.0,.002                                              # 마무리 검사: 둘레 변화, 몸을 2mm 넘게 뚫은 점의 비율
EDGE=.011                                                                # 잔주름이 접힐 수 있게 변의 가운데값이 1.1cm 아래가 될 때까지 나눈다

def split(p,a,f):
    """삼각형 하나를 넷으로. 위치와 무늬 좌표 같은 값(a)은 변의 가운데값을 쓴다"""
    e=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1); u,i=np.unique(e,axis=0,return_inverse=True); i=i.ravel()+len(p); m=len(f); x,y,z=i[:m],i[m:2*m],i[2*m:]
    q=lambda v:np.vstack([v,(v[u[:,0]]+v[u[:,1]])/2]); return q(p),{k:q(v) for k,v in a.items()},np.vstack([np.c_[f[:,0],x,z],np.c_[x,f[:,1],y],np.c_[z,y,f[:,2]],np.c_[x,y,z]])
def load(glb):
    """옷과 몸을 읽고 옷을 촘촘하게 나눈다. inv: 화면용 점 -> 꿰매어 붙은 점"""
    from pants_pipeline import GLB
    g=GLB(glb); top=any("top_clean" in str(m.get("name"))+json.dumps(m) for m in g.j["meshes"]) or any(n.get("name")=="top_clean" for n in g.j["nodes"])
    p=g.prim("top_clean" if top else "pants_clean"); A=p["attributes"]; v=g.get(A["POSITION"]).astype(float); f=g.get(p["indices"]).reshape(-1,3).astype(np.int64); n=len(g.j["skins"][0]["joints"])
    W=np.zeros((len(v),n)); np.add.at(W,(np.arange(len(v))[:,None],g.get(A["JOINTS_0"]).astype(int)),g.get(A["WEIGHTS_0"]).astype(float)); a={"W":W,**{k:g.get(i).astype(float) for k,i in A.items() if k.startswith("TEXCOORD")}}
    key=np.unique(np.round(v,5)+0.,axis=0,return_inverse=True)[1].ravel(); v=np.array([np.bincount(key,v[:,k])/np.bincount(key) for k in range(3)]).T[key]
    while np.median(np.linalg.norm(v[f[:,0]]-v[f[:,1]],axis=1))>EDGE: v,a,f=split(v,a,f)
    first,inv=np.unique(np.round(v,6)+0.,axis=0,return_index=True,return_inverse=True)[1:]; inv=inv.ravel(); X=v[first]; t=inv[f]; ok=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0])
    b=g.prim("Anny_Body"); return g,p,top,v,a,f,X,t[ok],inv,g.get(b["attributes"]["POSITION"]).astype(float),g.get(b["indices"]).reshape(-1,3).astype(np.int64)
def pins(X,t,B,F):
    """바지와 치마의 허리 끝을 몸에 붙인다. 고무줄이나 벨트가 없어 흘러내리기 때문이다"""
    from scipy.spatial import cKDTree
    e=np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1); u,c=np.unique(e,axis=0,return_counts=True); rim=np.unique(u[c==1]); rim=rim[X[rim,1]>X[:,1].max()-.06]
    T=B[F]; o=T.mean(1); i=cKDTree(o).query(X[rim])[1]; n=lambda x:x/np.linalg.norm(x,axis=1)[:,None]; x=n(T[i,1]-T[i,0]); z=n(np.cross(x,T[i,2]-T[i,0])); R=np.stack([x,np.cross(z,x),z],-1)
    return dict(cloth_vertex_ids=rim,body_vertex_ids=F[i],barycentric=np.full((len(rim),3),1/3,np.float32),local_offset=np.einsum("nij,ni->nj",R,X[rim]-o[i]).astype(np.float32))
def girth(X,t,y):
    """높이 y 에서 옷을 자른 길이의 합(cm)"""
    P=X[t]; s=P[:,:,1]-y; q=[]
    for a,b in ((0,1),(1,2),(2,0)):
        k=s[:,a]*s[:,b]<0; r=np.full((len(t),3),np.nan); r[k]=P[k,a]+(P[k,b]-P[k,a])*(s[k,a]/(s[k,a]-s[k,b]))[:,None]; q.append(r)
    q=np.stack(q,1); m=np.isfinite(q[:,:,0]); k=m.sum(1)==2; return float(np.linalg.norm(np.diff(q[k][m[k]].reshape(-1,2,3),axis=1),axis=2).sum()*100)

def prepare(glb,out,fabric):
    from pants_pipeline import FABRIC; from tools import push_out,self_crossings
    g,p,top,v,a,f,X,t,inv,B,F=load(glb); S=push_out(X*100,B*100,F)/100; cross=self_crossings(S*100,t); m=FABRIC[fabric]; out.mkdir(parents=True,exist_ok=True); z=lambda q:np.asarray(q,np.float32)
    s=dict(rest=z(X),cloth_positions=z(S),cloth_velocities=np.zeros_like(X,np.float32),triangles=t,component_id=np.zeros(len(X),np.int64)); s.update({} if top else pins(S,t,B,F)); np.savez(out/"garment.npz",**s)
    np.savez(out/"body.npz",vertices=np.repeat(z(B)[None],2,0),body_triangles=F,timestamps=np.array([0,STEPS/300],np.float32))
    keep="" if top else f"attachment_stiffness: {PIN}\n"; (out/"scene.yaml").write_text(f"base_config: __NEDO__/config.yaml\nsequence: .\nsteps: {STEPS}\nsave_stride: 30\ncheck_stride: 60\nphysics:\n  damping_rate: {DAMPING}\nmaterial:\n"+"".join(f"  {k}: {m[k]}\n" for k in ("density","tri_ke","tri_ka","friction"))+keep)
    r=dict(점=len(X),삼각형=len(t),점간격_mm=round(float(np.median(np.linalg.norm(X[t[:,0]]-X[t[:,1]],axis=1)))*1000,1),천끼리_겹친_곳=cross,NeDO에_넣어도_되나=cross<=MAX_CROSS); print(json.dumps(r,ensure_ascii=False)); return r
def run(work,nedo):
    y=(work/"scene.yaml").read_text().replace("__NEDO__",str(nedo.resolve())); (work/"scene_run.yaml").write_text(y)
    subprocess.run([sys.executable,"infer.py","--config",str((work/"scene_run.yaml").resolve()),"--weights",WEIGHTS,"--output",str((work/"result").resolve())],cwd=nedo,check=True)
    r=json.loads((work/"result/result.json").read_text())
    if r["status"]!="complete": sys.exit(f"NeDO 실패: {r}")
def finish(glb,work,out):
    from pants_pipeline import normals; from tools import push_out,depths_cm
    g,p,top,v,a,f,X,t,inv,B,F=load(glb); Y=np.load(work/"result/rollout.npz")["positions"][-1].astype(float)
    if Y.shape!=X.shape or not np.isfinite(Y).all(): sys.exit("NeDO 결과의 점이 준비한 옷과 다르다. 원래 옷을 쓴다")
    Y=push_out(Y*100,B*100,F)/100; H=np.ptp(X[:,1]); lv=[X[:,1].min()+H*k for k in ((.45,.60,.75) if top else (.62,.75,.90))]; dy=Y[:,1].mean()-X[:,1].mean(); d=[girth(Y,t,y+dy)-girth(X,t,y) for y in lv]; ins=float((depths_cm(Y*100,B*100,F)>.2).mean())
    e=np.unique(np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); st=np.linalg.norm(Y[e[:,0]]-Y[e[:,1]],axis=1)/np.linalg.norm(X[e[:,0]]-X[e[:,1]],axis=1); r=dict(천이_늘어난_정도_중앙값=round(float(np.median(st)-1)*100,2),둘레_변화_cm=[round(q,1) for q in d],몸을_뚫은_점_퍼센트=round(100*ins,2),평균_이동_cm=round(float(np.linalg.norm(Y-X,axis=1).mean())*100,2))
    r["써도_되나"]=bool(ins<=MAX_IN and abs(np.median(st)-1)<=.01); print(json.dumps(r,ensure_ascii=False))
    if not r["써도_되나"]: sys.exit("검사를 통과하지 못했다. 원래 옷을 쓴다")
    P=Y[inv]; k=np.argsort(-a["W"],1)[:,:4]; w=np.take_along_axis(a["W"],k,1); w/=w.sum(1,keepdims=True); A=p["attributes"]; A.update(POSITION=g.add(P.astype(np.float32),"VEC3"),NORMAL=g.add(normals(P,f,Y,t).astype(np.float32),"VEC3"),JOINTS_0=g.add(k.astype(np.uint16),"VEC4"),WEIGHTS_0=g.add(w.astype(np.float32),"VEC4"),**{n:g.add(q.astype(np.float32),"VEC2") for n,q in a.items() if n!="W"})
    for n in [n for n in A if n not in ("POSITION","NORMAL","JOINTS_0","WEIGHTS_0") and not n.startswith("TEXCOORD")]: A.pop(n)      # 점 수가 달라져 못 쓰는 값
    p["indices"]=g.add(f.astype(np.uint32).ravel(),"SCALAR",34963); g.save(out); print("저장:",out)
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); s=q.add_subparsers(dest="c",required=True); b=s.add_parser("prepare"); b.add_argument("glb",type=Path); b.add_argument("work",type=Path); b.add_argument("--fabric",default="cotton",choices=("cotton","denim","poly")); b=s.add_parser("run"); b.add_argument("work",type=Path); b.add_argument("--nedo",type=Path,required=True); b=s.add_parser("finish"); [b.add_argument(n,type=Path) for n in ("glb","work","out")]; a=q.parse_args()
    prepare(a.glb,a.work,a.fabric) if a.c=="prepare" else run(a.work,a.nedo) if a.c=="run" else finish(a.glb,a.work,a.out)

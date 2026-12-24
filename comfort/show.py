"""이전 팀원의 등록 폴더(mesh.npz + 몸)를 화면이 읽는 GLB로 바꾼다. 이전 팀원의 파일은 읽기만 한다.
  python3 comfort/show.py artifacts/live/<reg_id>/pants/M body.obj out/j/junho_M.glb
천의 점과 삼각형은 줄이지 않고 그대로 쓴다. 무늬와 색은 등록 폴더에 없어 한 가지 색으로 칠한다."""
import sys,io; from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/"comfort"),str(R),str(R/"study")]
import numpy as np, press as PR; from comfort import garment,obj; from pants_pipeline import GLB,normals,set_texture; from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix,diags; from PIL import Image
RIG=R/"bodies/f_162_58.glb"
def heads(P,G,V):
    """관절을 새 체형으로 옮긴다. 살이 충분히 붙은 뼈는 그 둘레의 변화로, 작은 뼈는 윗뼈가 움직인 만큼"""
    n=P.nm; H=np.array([P.h0[k] for k in n]); out=H.copy(); done=set()
    for i,k in enumerate(n):
        w=(P.W*(P.J==i)).sum(1); m=w>.2
        if m.sum()>40:
            q=np.sqrt(w[m])[:,None]; A=np.c_[G[m]-H[i],np.ones(m.sum())]*q; reg=np.diag([.02,.02,.02,0])*m.sum()**.5*.05; M=np.linalg.lstsq(np.r_[A,reg],np.r_[(V-H[i])[m]*q,reg[:,:3]],rcond=None)[0]; out[i]=H[i]+M[3]; done.add(k)
    for i,k in enumerate(n):
        if k not in done:
            up=[u for u in P.up[k][1:] if u in done]
            if up: j=n.index(up[0]); out[i]=H[i]+out[j]-H[j]
    for b,h in P.h.items():
        if any(q in b for q in ("upperleg01","lowerleg01","clavicle","upperarm01","lowerarm01")): out[n.index(b)]=h
    return out
def run(src,body,out,color=(52,60,78)):
    V,T=obj(body); P=PR.SP.Person(RIG); P.h0=dict(P.h); G0=P.v.copy(); B=PR.Body(RIG,V,T); P.h=B.h; H=heads(P,G0,V)
    X,tri,_,_,_=garment(src); z=np.load(Path(src)/"mesh.npz"); fc,uv=z["faces"],z["rest_2d"]; pos=X[np.unique(z["weld"],return_inverse=True)[1]]
    keep=P.arm<.3; bv=V[keep]; D=np.zeros((keep.sum(),len(P.nm))); np.add.at(D,(np.arange(keep.sum())[:,None],P.J[keep]),P.W[keep])
    d,i=cKDTree(bv).query(X,k=4); k=1/(d+1e-4); k/=k.sum(1,keepdims=True); w=np.einsum("nk,nkj->nj",k,D[i]); e=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
    A=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(X),)*2).tocsr(); A.data[:]=1; A=diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
    for _ in range(120): w=.4*w+.6*(A@w)
    inv=np.unique(z["weld"],return_inverse=True)[1]; top=np.argsort(-w,1)[:,:4]; w=np.take_along_axis(w,top,1); w/=w.sum(1,keepdims=True)
    g=GLB(R/"out/f/slacks_066.glb"); sk=g.j["skins"][0]; N=g.j["nodes"]; at=dict(zip(sk["joints"],H)); par={c:i for i,n in enumerate(N) for c in n.get("children",[])}
    for j,h in at.items(): N[j]["translation"]=(h-at.get(par.get(j),0)).tolist()
    ib=np.tile(np.eye(4,dtype=np.float32),(len(H),1,1)); ib[:,3,:3]=-H; sk["inverseBindMatrices"]=g.add(ib.reshape(-1,16),"MAT4"); g.j["bufferViews"][-1].pop("target")
    b=g.prim("Anny_Body"); b["attributes"].update(POSITION=g.add(V.astype(np.float32),"VEC3"),NORMAL=g.add(B.n.astype(np.float32),"VEC3")); b["indices"]=g.add(T.astype(np.uint32).ravel(),"SCALAR",34963)
    p=g.prim("pants_clean"); p["attributes"]=dict(POSITION=g.add(pos.astype(np.float32),"VEC3"),NORMAL=g.add(normals(pos,fc,X,tri).astype(np.float32),"VEC3"),TEXCOORD_0=g.add((uv/12).astype(np.float32),"VEC2"),JOINTS_0=g.add(top[inv].astype(np.uint16),"VEC4"),WEIGHTS_0=g.add(w[inv].astype(np.float32),"VEC4")); p["indices"]=g.add(fc.astype(np.uint32).ravel(),"SCALAR",34963)
    y,x=np.mgrid[:256,:256]; t=np.array(color)*(1+.05*np.sin((x+y)*np.pi/4))[...,None]+np.random.default_rng(0).normal(0,1.5,(256,256,1)); f=io.BytesIO(); Image.fromarray(t.clip(0,255).astype(np.uint8)).save(f,"JPEG",quality=90); set_texture(g,p,f.getvalue(),"image/jpeg")
    Path(out).parent.mkdir(parents=True,exist_ok=True); g.save(out); print(out,"천 점",len(X),"삼각형",len(tri),"키",round(float(np.ptp(V[:,1]))*100,1),"바지",np.round([X[:,1].min(),X[:,1].max()],3),"관절이 옮겨진 거리(cm) 최대",round(float(np.linalg.norm(H-np.array([P.h0[k] for k in P.nm]),axis=1).max())*100,1))
if __name__=="__main__": run(*sys.argv[1:4])

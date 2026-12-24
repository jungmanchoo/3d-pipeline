import sys,tempfile,json,csv,time; import numpy as np; from pathlib import Path; from types import SimpleNamespace
import __main__ as M0
if hasattr(M0,"Cloth"): FM=M0
else: import force as FM
from pants_pipeline import GLB,process,weld,normals,cut; from preprocess import prepare
from scipy.spatial import ConvexHull,cKDTree
R=FM.R; f,i4,ptr,L,F=FM.f,FM.i4,FM.ptr,FM.L,FM.F
# 동작: 넓적다리를 앞으로 올린 각도(왼,오른), 무릎 굽힘(왼,오른), 앉아서 살이 퍼지는 정도 0~1
POSE={"서기":(0,0,0,0,0),"걷기":(28,-18,10,30,0),"계단":(65,0,75,5,0),"앉기":(88,88,88,88,1),"뛰기":(50,-22,85,45,0)}
GROW=dict(waist=1.65,hip=4.62,thigh=.82)                 # 앉을 때 늘어나는 둘레(cm), 한국 여성 측정 연구값
def rot(a): c,s=np.cos(a),np.sin(a); m=np.eye(4); m[1:3,1:3]=[[c,-s],[s,c]]; return m
def about(h,a): t=np.eye(4); t[:3,3]=h; u=np.eye(4); u[:3,3]=-h; return t@rot(a)@u
class Person:
    def __init__(s,glb):
        G=GLB(glb); b=G.prim("Anny_Body"); a=b["attributes"]; s.v=G.get(a["POSITION"]).astype(float); s.t=G.get(b["indices"]).reshape(-1,3).astype(int); s.J=G.get(a["JOINTS_0"]).astype(int); s.W=G.get(a["WEIGHTS_0"]).astype(float); s.W/=s.W.sum(1,keepdims=True)
        sk=G.j["skins"][0]; s.nm=[G.j["nodes"][i]["name"] for i in sk["joints"]]; s.h=dict(zip(s.nm,-G.get(sk["inverseBindMatrices"]).reshape(-1,4,4)[:,3,:3].astype(float)))
        par={c:i for i,n in enumerate(G.j["nodes"]) for c in n.get("children",[])}; name=lambda i:G.j["nodes"][i].get("name",""); s.up={}
        for i,n in zip(sk["joints"],s.nm):
            c=[n]; q=i
            while q in par: q=par[q]; c.append(name(q))
            s.up[n]=c
        arm=np.array([any(k in n for k in ("clavicle","shoulder","arm","wrist","finger","metacarpal")) for n in s.nm]); s.arm=(s.W*arm[s.J]).sum(1); s.n=normals(s.v,s.t,*weld(s.v,s.t)).astype(float)
        if (s.n*(s.v-s.v.mean(0)))[:,[0,2]].sum()<0: s.n*=-1
        s.off=np.where(s.arm>.3,-1.,0.)
    def mats(s,p):
        l,r,kl,kr,_=np.radians(p[:4]).tolist()+[0]; out=[]
        for n in s.nm:
            m=np.eye(4); c=s.up[n]
            for S,hip,kn in (("L",l,kl),("R",r,kr)):
                if "upperleg01."+S in c:
                    m=about(s.h["upperleg01."+S],-hip)
                    if "lowerleg01."+S in c: m=m@about(s.h["lowerleg01."+S],kn)
            out.append(m)
        return np.array(out)
    def grown(s,sit,at):
        """앉으면 살이 퍼지는 만큼 표면을 바깥으로 민다(둘레 / 2파이)"""
        d=np.zeros(len(s.v)); 
        for k,cm in GROW.items(): d+=cm/100/(2*np.pi)*np.exp(-((s.v[:,1]-at[k])/.06)**2)
        return s.v+s.n*(d*sit*(s.arm<.3))[:,None]
def main():
    q=prepare(R/"bench_products/slacks",tempfile.mkdtemp()); P=Person(R/"bodies/f_162_58.glb"); rows=[]; info={}; K0=2500
    keep=P.arm<.3; re=np.cumsum(keep)-1; bt=re[P.t[keep[P.t].all(1)]]; girth=lambda y:2*0+ConvexHull(cut(P.v[keep],bt,y)).area*100
    for z,dims in q["sizes"].items():
        o=Path(tempfile.mkdtemp()); r=process(dict(sku="o",image=q["image"],fabric=q["fabric"],max_stretch_pct="",**{k+"_cm":v for k,v in dims.items()}),SimpleNamespace(csv=R/"x",out=o,body="Anny_Body",pants="pants_clean"),R/"bodies/f_162_58.glb")
        g=GLB(o/"o.glb"); p=g.prim("pants_clean"); v=g.get(p["attributes"]["POSITION"]).astype(float); t=g.get(p["indices"]).reshape(-1,3).astype(int); x,tri=weld(v,t)
        top=x[:,1].max(); cr=min(P.h["upperleg01.L"][1]-.07,top-dims["rise"]/100+.0); rise=dims["rise"]/100; at=dict(waist=top-.02,hip=top-rise*.68,thigh=top-rise-.03); info[z]={k:(round(2*dims[k],1),round(girth(at[k]) if k!="thigh" else ConvexHull((lambda c:c[c[:,0]>0])(cut(P.v[keep],bt,at[k]))).area*100,1)) for k in at}
        if "-v" in sys.argv: print(z,info[z],r["fit"],len(x))
        for K in ([K0,800,5000] if z=="066" else [K0]):
            for g_ in ((9.81,0) if K==K0 else (9.81,)):
                for name,ps in POSE.items():
                    c=FM.Cloth(x,tri,K,230); wt=c.va.sum()*.23*9.81; FM.body(P.v,P.t,P.off); base=f(P.v); 
                    L.body_init(len(P.v),len(P.t),ptr(base),ptr(np.array(P.J,np.uint16)),ptr(f(P.W)),ptr(i4(P.t)),ptr(f(P.off)))
                    def pose(k,N=45):
                        u=min(1,k/N); u=u*u*(3-2*u); a=tuple(q_*u for q_ in ps); base[:]=P.grown(a[4],at); m=f(P.mats(a).transpose(0,2,1)); L.body_pose(ptr(m)); FM.KEEP.pop()
                    pose(0); pose(0); pf=c.run(110,g=g_,S=24,mean=15,pose=pose); s=c.strain(); y=x[:,1]
                    # 부위: 옷본에서의 높이로 나눈다
                    ang=np.arctan2(x[:,2],np.abs(x[:,0])); reg=dict(허리=y>top-.04,엉덩이=(y>top-rise*.85)&(y<top-rise*.45),허벅지=(y<top-rise)&(y>top-rise-.18),무릎=np.abs(y-P.h["lowerleg01.L"][1])<.07)
                    hor=np.abs(x[c.e[:,0],1]-x[c.e[:,1],1])<.004; tree=cKDTree(c.x)
                    nb=tree.query_ball_point(c.x,.03); sm=np.array([pf[j].sum()/c.va[j].sum() for j in nb])/1000
                    for k,m in reg.items():
                        e=hor&m[c.e[:,0]]&m[c.e[:,1]]; T=K*np.maximum(s[e],0)
                        rows.append(dict(size=z,K=K,g=g_,pose=name,part=k,stretch=round(float(np.percentile(s[e],95))*100,2),tension=round(float(np.percentile(T,95)),1),mean=round(float((np.minimum(sm,np.percentile(sm[m],98))*c.va)[m].sum()/c.va[m].sum()),3),peak=round(float(np.percentile(sm[m],90)),3),touch=round(float((pf[m]>0).mean()),2),weight=round(wt,2),drop=round(float((x[m,1]-c.x[m,1]).mean()*100),1)))
                    if "-v" in sys.argv: print(z,K,g_,name,[(q_["part"],q_["stretch"],q_["mean"],q_["peak"],q_["drop"]) for q_ in rows[-4:]],"nan" if not np.isfinite(c.x).all() else "",flush=True)
                    np.savez(R/f"study/out_{z}_{K}_{int(g_)}_{list(POSE).index(name)}.npz",x=c.x,t=c.t,pf=sm)
    (R/"study/slacks.json").write_text(json.dumps(dict(info=info,rows=rows),ensure_ascii=False))

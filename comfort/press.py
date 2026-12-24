"""어떤 옷이든 몸에 주는 압력을 잰다. 옷은 (점, 삼각형, 재단 크기)만 있으면 된다. 부위는 옷이 아니라 몸에서 나눈다.
가정: 천 2500 N/m, 마찰 0.25. 실제 원단을 재면 바꾼다. 안에 받쳐 입은 옷은 세지 않는다(맨몸 위 한 겹).
"""
import sys,os,hashlib,tempfile; from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/"comfort"),str(R),str(R/"study")]
import numpy as np, force as FM, study_pants as SP
from fold import Fold; from scipy.spatial import cKDTree
f,i4,ptr,L,F=FM.f,FM.i4,FM.ptr,FM.L,FM.F
K,MU,LIM,SUB=2500.,.25,1.15,60       # SUB: 한 장면을 나누는 횟수. 24로는 앉을 때 천이 덜 풀려 가짜로 늘어났다
STILL=.001
BAD,SHARE=.30,.02                    # 30% 넘게 늘어난 점은 빼고, 뺀 넓이가 2%를 넘으면 그 부위는 쓰지 않는다
LEG=("서기","걷기","계단","앉기","뛰기")   # 뛰기는 다리를 가장 벌린 순간의 모양만 잰다. 발이 닿는 충격은 넣지 않았다
ARM=("서기","팔 앞으로","앉기")   # 만세는 밑단이 25cm 올라가는데 실제 옷과 비교하지 못해 뺐다
REACH={"팔 앞으로":(.25,-.05,1.),"만세":(.45,1.,.1)}     # 왼팔이 향하는 방향. 오른팔은 거울

def turn(a,b,t):
    """방향 a 를 b 쪽으로 t 만큼 돌리는 행렬"""
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); k=np.cross(a,b); s=np.linalg.norm(k); w=np.arctan2(s,a@b)*t; k=k/(s+1e-12); Q=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); m=np.eye(4); m[:3,:3]+=np.sin(w)*Q+(1-np.cos(w))*Q@Q; return m
def about(h,m): a,b=np.eye(4),np.eye(4); a[:3,3]=h; b[:3,3]=-h; return a@m@b

class Body(SP.Person):
    def __init__(s,glb,V=None,T=None):
        super().__init__(glb)
        if V is not None: s.reshape(V,T)
        h=s.h; s.hip=(h["upperleg01.L"][1]+h["upperleg01.R"][1])/2; s.k=np.ptp(s.v[:,1])/1.62; s.at=dict(waist=s.hip+.163*s.k,hip=s.hip-.02*s.k,thigh=s.hip-.115*s.k); s.key=hashlib.sha256(f(s.v).tobytes()+i4(s.t).tobytes()+(R/"comfort/press.py").read_bytes()+(R/"comfort/fold.py").read_bytes()+(R/"study/study_pants.py").read_bytes()).hexdigest()[:16]
        y=(s.v[:,1]-s.hip)/s.k; x=np.abs(s.v[:,0])/s.k; W=lambda *t:(s.W*np.array([any(q in n for q in t) for n in s.nm])[s.J]).sum(1); up=W("upperarm"); lo=W("lowerarm"); s.hand=W("wrist","finger","metacarpal")>.5; body=(s.arm<.35)|((W("clavicle","shoulder")>.3)&(up<.3)); neck=W("neck","head")
        s.part={"허리":body&(y>.10)&(y<.21),"엉덩이":(s.arm<.3)&(y>-.07)&(y<.06),"허벅지":(s.arm<.3)&(y>-.25)&(y<-.07),"가슴":body&(y>.32)&(y<.43),"어깨":(neck<.4)&(y>.445)&(x>.05)&(x<.20),"위팔":(up>.6)&(x>.20),"아래팔":lo>.6}
        s.id=np.full(len(s.v),-1)
        for i,m in enumerate(s.part.values()): s.id[m&(s.id<0)]=i
    def reshape(s,V,T):
        """점 순서가 같은 다른 체형으로 바꾸고, 관절도 그 체형으로 옮긴다"""
        from pants_pipeline import normals,weld
        G=s.v
        if len(V)!=len(G): raise ValueError(f"몸의 점 {len(V)}개가 Anny({len(G)})와 다르다")
        for b in [a+q for a in ("upperleg01","lowerleg01","clavicle","upperarm01","lowerarm01") for q in (".L",".R")]:
            w=(s.W*(s.J==s.nm.index(b))).sum(1); k=w>.2; q=np.sqrt(w[k])[:,None]
            if k.sum()>8: s.h[b]=np.r_[s.h[b],1]@np.linalg.lstsq(np.c_[G[k],np.ones(k.sum())]*q,V[k]*q,rcond=None)[0]
        s.v=V; s.t=T; s.n=normals(V,T,*weld(V,T)).astype(float)
        if (s.n*(V-V.mean(0)))[:,[0,2]].sum()<0: s.n*=-1
    def skin(s,name,t):
        p=tuple(q*t for q in SP.POSE.get(name,(0,0,0,0,0))); v=s.grown(p[4],s.at) if p[4] else s.v; M=s.mats(p)
        if name in REACH:                                       # 팔을 올리면 어깨뼈가 1/3, 팔이 2/3 를 돈다
            for S,sg in (("L",1),("R",-1)):
                c,u=s.h["clavicle."+S],s.h["upperarm01."+S]; a=s.h["lowerarm01."+S]-u; b=np.array(REACH[name])*[sg,1,1]; A=about(c,turn(a,b,t/3)); U=A@about(u,turn(a,b,t*2/3))
                for i,n in enumerate(s.nm):
                    if "upperarm01."+S in s.up[n]: M[i]=U
                    elif "clavicle."+S in s.up[n]: M[i]=A
        h=np.c_[v,np.ones(len(v))]; return sum(s.W[:,k,None]*np.einsum("nij,nj->ni",M[s.J[:,k]],h)[:,:3] for k in range(4))
    def motion(s,name,n=12):
        """동작 n 장면의 몸 모양. 겹친 살을 편다. 옷과 상관없으니 한 번 계산해 저장한다"""
        o=Path(os.environ.get("COMFORT_CACHE",Path(tempfile.gettempdir())/"comfort_cache"))/f"{s.key}_{name}.npy"
        if o.is_file(): return np.load(o)
        H=s.v[:,1].max(); fo=Fold(s.v,s.t,(s.arm<.3)&(s.v[:,1]>.19*H)&(s.v[:,1]<.735*H)); V=[s.skin(name,t) for t in np.linspace(0,1,n)]
        if name in SP.POSE and name!="서기": V=[fo.solve(v)[0] for v in V]
        V=f(V); o.parent.mkdir(parents=True,exist_ok=True); t=o.with_suffix(f".{os.getpid()}.npy"); np.save(t,V); t.replace(o); return V

def cloth(X,tri,corner=None,gsm=230,soft=None,elastic=None):
    """corner: 삼각형 꼭짓점의 재단 위치(m). 없으면 지금 모양이 재단 크기. soft: 삼각형마다 천 대비 뻣뻣함. elastic: 고무줄 삼각형. 늘어난 채로 꿰매고 입으면 늘어나는 게 정상이라, 이음새 길이를 고무줄 쪽에서 읽고 늘어남 제한과 검사에서 뺀다"""
    r=X[tri] if corner is None else corner; a,b=r[:,1]-r[:,0],r[:,2]-r[:,0]; A=np.sqrt(np.maximum((a*a).sum(1)*(b*b).sum(1)-(a*b).sum(1)**2,0))/2; soft=np.ones(len(tri)) if soft is None else soft; w=np.ones(len(tri)) if elastic is None else np.where(elastic,1e3,1)
    FM.KEEP.clear(); c=FM.Cloth.__new__(FM.Cloth); c.K=K; c.x=f(X); c.t=i4(tri); c.n=len(X); c.gsm=gsm; E=np.sort(np.vstack([tri[:,[k,(k+1)%3]] for k in range(3)]),1); c.e,at=np.unique(E,axis=0,return_inverse=True); at=at.ravel(); c.e=i4(c.e); n=len(c.e)
    c.va=np.zeros(c.n); [np.add.at(c.va,tri[:,k],A/3) for k in range(3)]; c.w=f(1/np.maximum(c.va*gsm/1000,2e-6)); d=np.concatenate([np.linalg.norm(r[:,k]-r[:,(k+1)%3],axis=1) for k in range(3)]); w3=np.tile(w,3); c.l=np.maximum(np.bincount(at,d*w3,n)/np.bincount(at,w3,n),5e-4); c.es=np.bincount(at,np.tile(A*soft,3),n)/c.l**2*FM.CAL
    opp=tri[:,[2,0,1]].T.ravel(); o=np.argsort(at,kind="stable"); s=at[o]; j=np.flatnonzero(s[1:]==s[:-1]); p,q=opp[o[j]],opp[o[j+1]]; ok=p!=q; H=i4(np.c_[c.e[s[j]],p,q][ok])      # 접히는 선: 변 하나를 나눠 가진 두 삼각형
    L.cloth_init(0,c.n,n,len(H),len(tri),ptr(c.x),ptr(c.w),ptr(c.e),ptr(f(c.l)),ptr(H),ptr(c.t),ptr(c.x.copy()),ptr(f(X))); L.cloth_set(0,F(K),F(K*.12),F(5e-6),F(MU),F(.0025),F(.3),F(8),F(0),F(LIM)); L.cloth_edge(0,ptr(f(c.es))); L.cloth_sweeps(0,4); L.cloth_grip(0,1); c.loose=np.zeros(n,np.uint8) if elastic is None else np.array(np.bincount(at,np.tile(elastic,3),n)>0,np.uint8); L.cloth_loose(0,ptr(c.loose)); return c

def measure(c,P,name,band=None,sub=SUB):
    """옷 c 를 몸 P 에 입히고 동작까지 움직여 부위별 압력을 잰다. band: 허리에 묶이는 점(바지, 치마). 없으면 어깨에 걸리는 옷으로 본다"""
    X=c.x.copy(); D=P.motion(name); N=len(P.v); off=f(np.where(P.arm>.3,-1.,0.) if band is not None else np.where(P.hand,-1.,0.))       # 바지는 팔을, 윗옷은 굽은 손가락을 뺀다(소매 끝이 걸린다)
    W=np.zeros((N,4)); W[:,0]=1; base=f(D[0]); near=lambda v,x:cKDTree(v[off>=0]).query(x); ix=np.flatnonzero(off>=0)
    L.body_init(N,len(P.t),ptr(base),ptr(np.zeros((N,4),np.uint16)),ptr(f(W)),ptr(i4(P.t)),ptr(off)); I=ptr(f(np.eye(4)[None])); parts=list(P.part); hold=band if band is not None else P.id[ix[near(D[0],X)[1]]]==parts.index("어깨")
    mk=f(np.where(hold,MU,.02) if hold.any() else np.full(c.n,MU)); L.cloth_mu(0,ptr(mk))      # 움직이는 동안은 매달린 곳만 붙잡고, 다 움직이면 모두 붙잡는다
    def pose(k): t=min(1,k/45); t=t*t*(3-2*t); q=t*(len(D)-1); i=min(int(q),len(D)-2); base[:]=D[i]*(1-(q-i))+D[i+1]*(q-i); L.body_pose(I)
    pose(0); pose(0); pf=np.zeros(c.n); last=c.x.copy(); grip=end=None
    for k in range(360):                                         # 시간을 정해 두지 않고 옷이 멈출 때까지 본다(1/6초에 평균 1mm 아래)
        pose(min(k,46)); L.cloth_step(0,F(1/60),sub,F(9.81))
        if k>=55 and k%10==5:
            v=np.linalg.norm(c.x-last,axis=1).mean(); last=c.x.copy(); still=v<STILL
            if grip is None and (still or k>=235): mk[:]=MU; grip=k
            elif grip is not None and end is None and k>=grip+20 and (still or k>=335): end=k
        elif k==45: last=c.x.copy()
        if end is not None:
            if k>end: pf+=np.ctypeslib.as_array(L.cloth_press(0,F(9.81)),(c.n,))/15
            if k==end+15: break
    nf=k+1
    if not np.isfinite(c.x).all(): return dict(error="계산이 터졌다")
    st=c.strain(); wide=np.zeros(c.n,bool); wide[c.e[(st>BAD)&(c.loose==0)].ravel()]=1; near_=cKDTree(c.x).query_ball_point(c.x,.03); sm=np.array([pf[j].sum()/c.va[j].sum() for j in near_])/1000
    d,j=near(D[-1],c.x); part=P.id[ix[j]]; sel={k:(part==i)&(d<.05) for i,k in enumerate(parts)}
    if band is not None: sel["허리"]=band; [sel.pop(k) for k in ("가슴","어깨","위팔","아래팔")]
    out={}
    for k,m in sel.items():
        area=c.va[m].sum()
        if area<.004: continue                                   # 40cm² 보다 적게 덮으면 그 부위를 입지 않은 것
        g=m&~wide; share=1-c.va[g].sum()/area; s=np.minimum(sm[g],np.percentile(sm[g],98)) if g.any() else np.zeros(1); out[k]=dict(kPa=round(float((s*c.va[g]).sum()/max(c.va[g].sum(),1e-9)),2),use=bool(share<=SHARE),overstretched_pct=round(100*float(share),1))
    y=X[:,1]-c.x[:,1]; low=X[:,1]<X[:,1].min()+.02
    if band is not None: out["허리"]["slip_cm"]=round(float(y[band].mean()*100),1)
    else: out["밑단"]=dict(rise_cm=round(float(-y[low].mean()*100),1))
    out["계산"]=dict(frames=nf,settled=bool(nf<350)); c.sm,c.wide,c.start=sm,wide,X; return out

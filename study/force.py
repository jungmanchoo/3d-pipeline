"""옷 한 벌이 몸에 주는 힘을 중력·장력·접촉력으로 나눠 잰다. 계산은 engine/cloth.c 를 그대로 쓴다.
  python3 study/force.py check     이론값을 아는 원통으로 검산
  python3 study/force.py slacks    사이즈 x 동작 표
"""
import ctypes as C, os, sys, tempfile, subprocess, json, csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); SO=Path(tempfile.gettempdir())/f"libcloth_{os.getpid()}.so"   # 여럿이 같이 돌 때 서로의 파일을 덮지 않게
subprocess.run(["cc","-O3","-march=native","-ffast-math","-w","-shared","-fPIC","-x","c",str(R/"engine/cloth.c"),"-lm","-o",str(SO)],check=True)
L=C.CDLL(str(SO)); SO.unlink(); L.cloth_press.restype=C.POINTER(C.c_float); F=C.c_float; KEEP=[]
f=lambda a:np.array(a,np.float32,order="C"); i4=lambda a:np.array(a,np.int32,order="C")
def ptr(a): KEEP.append(a); return a.ctypes.data_as(C.c_void_p)

def uniq(t): return np.unique(np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0)
def areas(x,t): return np.linalg.norm(np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]]),axis=1)/2

class Cloth:
    """K: 천 1m 폭을 두 배로 늘이는 힘에 해당하는 뻣뻣함(N/m)"""
    def __init__(s,x,tri,K,gsm,mu=.25,th=.0025,rest=None,mask=None):
        KEEP.clear(); rest=x if rest is None else rest; s.K=K; s.x=f(x); s.t=i4(tri); s.e=i4(uniq(tri)); s.n=len(x); s.l=np.linalg.norm(rest[s.e[:,0]]-rest[s.e[:,1]],axis=1)
        A=areas(rest,tri); s.va=np.zeros(s.n); [np.add.at(s.va,tri[:,k],A/3) for k in range(3)]; s.w=f(1/np.maximum(s.va*gsm/1000,2e-6)); s.gsm=gsm
        at={tuple(q):i for i,q in enumerate(s.e.tolist())}; ea=np.zeros(len(s.e)); op={}; H=[]
        for a,c in zip(A,tri.tolist()):
            for k in range(3):
                p,q,o=c[k],c[(k+1)%3],c[(k+2)%3]; g=(min(p,q),max(p,q)); ea[at[g]]+=a
                if g in op: H.append((*g,op[g],o)) if op[g]!=o else 0
                else: op[g]=o
        s.es=ea/s.l**2*CAL; H=i4(H); L.cloth_init(0,s.n,len(s.l),len(H),len(tri),ptr(s.x),ptr(s.w),ptr(s.e),ptr(f(s.l)),ptr(H),ptr(s.t),ptr(s.x.copy()),ptr(f(rest)))
        L.cloth_set(0,F(K),F(K*.12),F(5e-6),F(mu),F(th),F(.3),F(8),F(0),F(0)); L.cloth_edge(0,ptr(f(s.es))); L.cloth_sweeps(0,4); L.cloth_grip(0,1)
        if mask is not None: L.cloth_mask(0,ptr(np.array(mask,np.uint8)),None)
    def run(s,frames,g=9.81,S=40,mean=0,pose=None):
        p=np.zeros(s.n)
        for k in range(frames):
            if pose: pose(k)
            L.cloth_step(0,F(1/60),S,F(g))
            if k>=frames-mean: p+=np.ctypeslib.as_array(L.cloth_press(0,F(g)),(s.n,))/max(mean,1)
        return p
    def strain(s): d=np.linalg.norm(s.x[s.e[:,0]]-s.x[s.e[:,1]],axis=1); return d/s.l-1
CAL=.94   # 삼각 격자에서 한 방향으로 당겼을 때 힘이 K가 되도록 맞추는 값. check 에서 확인한다

def body(v,t,off=None):
    n=len(v); bi=np.zeros((n,4),np.uint16); bw=f(np.zeros((n,4))); bw[:,0]=1; o=ptr(f(np.zeros(n) if off is None else off)); L.body_init(n,len(t),ptr(f(v)),ptr(bi),ptr(bw),ptr(i4(t)),o)

def check():
    """반지름 R 원통에 e% 작은 천 통을 씌우면 압력 = 당기는 힘 / R"""
    print("원통 검산: 압력 = 천의 당기는 힘 / 반지름"); rows=[]
    for Rr in (.08,.12):
        for ee in (.02,.05):
            NN=120; hh=.24; a=np.linspace(0,2*np.pi,NN,endpoint=False); ys=np.linspace(-.3,.3,61); V=np.array([[Rr*np.cos(q),y,Rr*np.sin(q)] for y in ys for q in a]); T=[]
            for r in range(60):
                for c in range(NN): p,q=r*NN+c,r*NN+(c+1)%NN; T+=[[p,p+NN,q],[q,p+NN,q+NN]]
            M=f(np.eye(4)); m=72; b=np.linspace(0,2*np.pi,m,endpoint=False); yc=np.linspace(-hh/2,hh/2,25); r0=(Rr+.0025)/(1+ee); X=np.array([[r0*np.cos(q),y,r0*np.sin(q)] for y in yc for q in b]); Q=[]
            for r in range(24):
                for c in range(m): p,q=r*m+c,r*m+(c+1)%m; Q+=[[p,p+m,q],[q,p+m,q+m]]
            X1=X*[1+ee,1,1+ee]; K=2500.; c=Cloth(X1,np.array(Q),K,230,rest=X,mu=0); body(V,np.array(T)); L.body_pose(ptr(M)); L.body_pose(ptr(M)); pf=c.run(60,g=0,mean=20)
            ring=np.arange(c.n)//m; mid=(ring>5)&(ring<19); P=pf[mid].sum()/c.va[mid].sum()/(1+ee); s=c.strain(); hor=(ring[c.e[:,0]]==ring[c.e[:,1]])&mid[c.e[:,0]]; eps=s[hor].mean()
            # 세로로 자른 단면에 걸리는 힘 (실마다 k*(d-l), 옆방향 성분)
            fe=K*c.es*(s*c.l)*np.where(s>0,1,.12); d=(c.x[c.e[:,1]]-c.x[c.e[:,0]]); 
            tq=0; ang=np.arctan2(c.x[:,2],c.x[:,0]); a0,a1=ang[c.e[:,0]],ang[c.e[:,1]]; dl=np.angle(np.exp(1j*(a1-a0))); k=mid[c.e[:,0]]&mid[c.e[:,1]]; tq=(fe*np.abs(dl)*Rr/np.linalg.norm(d,axis=1)*np.abs(dl)/(2*np.pi))[k].sum(); H=(yc[18]-yc[6]); Tn=tq/H
            th=Tn/(Rr+.0025); rows.append((Rr,ee,eps,Tn,K*eps,th,P)); print(f"  반지름 {Rr*100:.0f}cm, {ee*100:.0f}% 작은 천: 늘어남 {eps*100:.2f}%  당기는 힘 {Tn:.0f} N/m (재료값 {K*eps:.0f})  압력 이론 {th/1000:.3f} kPa, 엔진 {P/1000:.3f} kPa")
    print("걸림 검산: 꼭 끼는 천 통이 세운 원통에서 버티는가. 마찰 x 누르는 힘 > 무게 이면 버텨야 한다")
    for mu in (.05,.25,.5):
        Rr=.10; c=Cloth(X1*[Rr/.12,1,Rr/.12],np.array(Q),2500.,230,rest=X*[Rr/.12*1.05/1.01,1,Rr/.12*1.05/1.01],mu=mu); V2=V*[Rr/.12,1,Rr/.12]; body(V2,np.array(T)); L.body_pose(ptr(M)); L.body_pose(ptr(M)); y0=c.x[:,1].mean(); pf=c.run(60,mean=10); W=c.va.sum()*.23*9.81; print(f"  마찰 {mu}: 버티는 힘 {mu*pf.sum():.2f} N, 무게 {W:.2f} N -> {'버팀' if mu*pf.sum()>W else '미끄러짐'} 예상, 1초 동안 {100*(y0-c.x[:,1].mean()):.2f}cm 내려감")
    return rows
if __name__=="__main__":
    if sys.argv[1:]==["check"]: check()
    else:
        sys.path.insert(0,str(R/"study")); import study_pants; study_pants.main()

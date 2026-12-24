
import numpy as np, ctypes as CT, time
from scipy.sparse import coo_matrix,diags,identity
from scipy.sparse.linalg import spsolve
import subprocess,tempfile,os; from pathlib import Path
_so=Path(tempfile.gettempdir())/f'gwn_{os.getpid()}.so'; subprocess.run(['cc','-O3','-march=native','-ffast-math','-shared','-fPIC',str(Path(__file__).with_name('gwn.c')),'-o',str(_so),'-lm'],check=True); W=CT.CDLL(str(_so)); _so.unlink()
def wind(p,v,t):
    p=np.ascontiguousarray(p,float);v=np.ascontiguousarray(v,float);t=np.ascontiguousarray(t,np.int32);o=np.zeros(len(p));q=lambda a:a.ctypes.data_as(CT.c_void_p);W.gwn(len(p),q(p),len(t),q(t),q(v),q(o));return o
class Fold:
    """겹친 살을 바깥으로 편 충돌용 몸 (이전 팀원 D-30 의 방식을 우리 몸에 맞게 다시 쓴 것)"""
    def __init__(s,V,T,ok):
        s.T=T; s.ids=np.flatnonzero(ok); e=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); s.e=np.unique(np.sort(e,1),axis=0); n=len(V)
        A=coo_matrix((np.ones(2*len(s.e)),(np.r_[s.e[:,0],s.e[:,1]],np.r_[s.e[:,1],s.e[:,0]])),(n,n)).tocsr(); s.A=A; s.Lp=(diags(np.asarray(A.sum(1)).ravel())-A).tocsr()
        s.sign=1 if wind(np.array([V[ok].mean(0)]),V,T)[0]>0 else -1; s.base=s.bad(V)     # 서 있을 때도 안쪽인 점(원래 겹친 곳)
    def bad(s,v):
        T=s.T; fn=np.cross(v[T[:,1]]-v[T[:,0]],v[T[:,2]]-v[T[:,0]]); N=np.zeros_like(v); [np.add.at(N,T[:,k],fn) for k in range(3)]; N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-15
        return s.ids[s.sign*wind(v[s.ids]+s.sign*N[s.ids]*.001,v,T)>.5]
    def fill(s,v,r):
        i=np.flatnonzero(r); b=np.flatnonzero(~r); o=v.copy(); 
        if len(i): o[i]=spsolve(s.Lp[i][:,i].tocsc(),-(s.Lp[i][:,b]@v[b]))
        return o
    def solve(s,v,r=None,rounds=20):
        r=np.zeros(len(v),bool) if r is None else r.copy(); o=s.fill(v,r); first=None
        for k in range(rounds):
            b=s.bad(o); first=len(b) if first is None else first
            if not len(b): break
            r[b]=1; r=(s.A@r.astype(float))>0 if k else (r|((s.A@r.astype(float))>0)); r|=np.isin(np.arange(len(v)),b); o=s.fill(v,r)
        return o,r,first,len(b),k

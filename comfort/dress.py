"""치수표(cm)로 민소매 원피스를 만든다. 재단 길이는 치수 그대로 두고, 몸에 둘러 놓은 뒤 엔진으로 입혀 모양을 얻는다.
  python3 comfort/dress.py bodies/f_162_58.glb out     comfort/dresses.json 의 옷을 만들어 압력까지 잰다
치수에 없는 값(목 너비와 깊이, 어깨 기울기, 진동 곡선, 허리 높이)은 추정이다.
"""
import sys,json,time; from pathlib import Path; from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parent)); import press as PR; import numpy as np
from scipy.spatial import ConvexHull
N=48                                                   # 앞판(뒤판) 한 장의 칸 수
def pattern(s):
    """앞판·뒤판의 재단. 칸(col)마다 윗선 높이와, 줄마다 반폭(cm). y 는 목 옆점에서 아래로"""
    nw=s.get("neck",8.); sw=s["shoulder"]/2; sl=s.get("slope",3.6); ch=s["chest"]/2; dy=np.sqrt(s["armhole"]**2-(ch-sw)**2); pit=sl+dy; ws=s.get("waist_y",33.); ub=s.get("under")      # under: 가슴 아래 가로 솔기 높이
    lo=np.linspace(pit,s["length"],1+int(round((s["length"]-pit)/1.6))); lo[np.argmin(abs(lo-ws))]=ws; lo[1+np.argmin(abs(lo[1:]-(ub or ws)))]=ub or ws; hip=[(ws+20,s["hip"]/2)] if "hip" in s else []; wd=np.interp(lo,[pit,ws-2.5,ws+1.5,*[h[0] for h in hip],s["length"]],[ch,s["waist"]/2,s["waist"]/2,*[h[1] for h in hip],s["hem"]/2])
    if "shape" in s: y,g=np.array(s["shape"]).T; wd=np.interp(lo,[pit,*y],[ch,*g/4])      # shape: 목 옆점에서 내려온 거리마다 옷 둘레. 사진의 옆선에서 잰 곡선이다. 직선으로 이으면 골반이 끼어 옷이 밀려 올라간다
    if ub: lo[1+np.argmin(abs(lo[1:]-ub))]=ub
    up=int(round((pit-sl)/1.5))
    return dict(neck_pow=s.get("neck_pow",2),bu=ub or pit+5,arm_in=s.get("arm_in",2.6),ub=ub,bust=s.get("bust",0),long=s.get("long",(1,1)),nw=nw,sw=sw,sl=sl,ch=ch,pit=pit,ws=ws,lo=lo,wd=wd,up=up,depth=(s.get("neck_front",7.5),s.get("neck_back",2.5)))
def topline(p,x,back):
    """윗선: 어깨 끝 -> 목 옆점은 곧은 어깨선, 그 안쪽은 둥근 목선"""
    x=np.abs(x); d=p["depth"][back]; return np.where(x>=p["nw"],(x-p["nw"])/(p["sw"]-p["nw"])*p["sl"],d*np.maximum(1-(x/p["nw"])**p["neck_pow"],0)**(1/p["neck_pow"]))
def build(P,s):
    p=pattern(s); V=P.v; tor=(P.arm<.3)&((P.W*np.array([any(q in n for q in ("neck02","neck03","head")) for n in P.nm])[P.J]).sum(1)<.3); k=P.k
    w3=np.array([[a,b,6-a-b] for a in range(7) for b in range(7-a)])/6; fill=lambda m:np.einsum("kc,tcx->tkx",w3,V[P.t[m[P.t].all(1)]]).reshape(-1,3)      # 몸 표면을 촘촘히 채운 점
    B=fill(tor); nk=(P.W*np.array([any(q in n for q in ("neck02","neck03","head")) for n in P.nm])[P.J]).sum(1); S=fill(((P.arm<.75)|(np.abs(V[:,0])<s["shoulder"]/200+.02))&(nk<.3))      # 어깨 끝은 팔에 속한 살이라 끈이 닿는 데까지는 넣는다. 빼면 끈이 살 속에서 시작해 바깥으로 튕겨 나간다
    c=np.linspace(-1,1,N+1); xt=np.interp(c,[-1,-p["nw"]/p["sw"]*.98,0,p["nw"]/p["sw"]*.98,1],[-p["sw"],-p["nw"],0,p["nw"],p["sw"]])      # 윗선에서의 가로 위치
    X=np.abs(S[:,0]); ridge=lambda x:S[np.abs(X-x)<.012][:,1].max(); hps=ridge(p["nw"]/100)+.006; Yp=hps-p["pit"]/100*.97; pts=[]; idx={}; flat=[]; tri=[]
    def ring(y,w,gap=.007):
        """높이 y 의 몸통 둘레를 둘레 w(m) 이상으로 감싼 고리. 앞 가운데에서 도는 각도"""
        q=B[np.abs(B[:,1]-y)<.013][:,[0,2]]; h=q[ConvexHull(q).vertices]; cz=(h[:,1].min()+h[:,1].max())/2; a=np.linspace(0,2*np.pi,2*N,endpoint=False); r=np.zeros(2*N)
        for i in range(len(h)):
            A,D=h[i],h[(i+1)%len(h)]; e=D-A
            for j,t in enumerate(a):
                d=np.array([np.sin(t),np.cos(t)]); den=d[0]*e[1]-d[1]*e[0]
                if abs(den)<1e-12: continue
                u=(A[0]*e[1]-(A[1]-cz)*e[0])/den; v=(A[0]*d[1]-(A[1]-cz)*d[0])/den
                if u>0 and -1e-6<=v<=1+1e-6: r[j]=max(r[j],u)
        r+=gap; per=lambda r:np.linalg.norm(np.diff(np.c_[np.sin(a)*r,np.cos(a)*r],axis=0,append=[[0,r[0]]]),axis=1).sum(); r=r+max(0,(w-per(r))/(2*np.pi)); C=np.c_[np.sin(a)*r,np.cos(a)*r+cz]; C=np.vstack([C,C[:1]]); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]
        left=np.argmin(C[:-1,0]); right=np.argmax(C[:-1,0])     # 옆선: 가장 왼쪽/오른쪽 점
        def arc(i,j):                                          # i 에서 앞(증가 방향)으로 j 까지를 N 칸으로 고르게
            a_,b_=L[i],L[j]+(L[-1] if j<=i else 0); t=np.linspace(a_,b_,N+1)%L[-1]; return np.c_[np.interp(t,L,C[:,0]),np.interp(t,L,C[:,1])]
        return arc(left,right),arc(right,left)[::-1]           # 앞판, 뒤판 (둘 다 왼쪽 -> 오른쪽)
    def node(key,q):
        if key not in idx: idx[key]=len(pts); pts.append(q)
        return idx[key]
    base=ring(Yp,2*2*p["ch"]/100)
    for back in (0,1):
        g=[]; F=[]                                            # 3D 점 번호, 재단 위치
        top=topline(p,xt,back); half=lambda y:np.interp(y,[p["sl"],p["sl"]+.55*(p["pit"]-p["sl"]),p["pit"]-2.5,p["pit"]],[p["sw"],p["sw"]-.9,p["ch"]-p["arm_in"],p["ch"]])
        paths=[]
        for j in range(N+1):                                  # 칸마다 겨드랑이 높이에서 몸을 타고 어깨(또는 목선)까지 가는 길
            xw=np.interp(c[j],[-1,1],[-1,1]); q=S[(np.abs(S[:,0]-xt[j]/100)<.008)&(S[:,1]>Yp-.02)&(S[:,1]<hps+.002)][:,[2,1]]; h=q[ConvexHull(q).vertices]; a=h[:,1].argmax(); s_=1 if back==0 else -1; f=h[(h[:,0]-h[a,0])*s_>=0]; f=f[np.argsort(f[:,1])]; f=np.vstack([[base[back][j,1],Yp],f[f[:,1]>Yp+.02]+[.007*s_,.0]]); f[-1]=h[a]+[0,.007] if abs(xt[j])>=p["nw"]-1e-6 else f[-1]; paths.append(f)
        for i in range(p["up"]):                              # 위에서 아래로
            t=i/p["up"]; row=[]; fr=[]
            for j in range(N+1):
                y=top[j]+(p["pit"]-top[j])*t; w=half(max(y,p["sl"])); xf=xt[j]+(c[j]*p["ch"]-xt[j])*t if abs(xt[j])<p["nw"] else c[j]*w if i else xt[j]
                f=paths[j]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(f,axis=0),axis=1))]; full=(p["pit"]-topline(p,np.array([max(abs(xt[j]),p["nw"])]),back)[0]); go=L[-1]*(p["pit"]-y)/full; z,yy=np.interp(go,L,f[:,0]),np.interp(go,L,f[:,1]); x3=xt[j]/100*(1-t)+base[back][j,0]*t
                key=("sh",j) if i==0 and abs(xt[j])>=p["nw"]-1e-6 else ("p",back,i,j); row.append(node(key,[x3,yy,z])); fr.append([xf,y])
            g.append(row); F.append(np.array(fr))
        for i,y in enumerate(p["lo"]):
            R=ring(Yp-(y-p["pit"])/100,4*p["wd"][i]/100)[back] if i else base[back]; Yi=Yp-(y-p["pit"])/100; row=[]
            for j in range(N+1): key=("side",i,j) if j in (0,N) else ("q",back,i,j); row.append(node(key,[R[j,0],Yi,R[j,1]]))
            g.append(row); F.append(np.c_[c*p["wd"][i],np.full(N+1,y)])
        for i in range(len(g)-1):
            for j in range(N):
                a,b,d,e=g[i][j],g[i][j+1],g[i+1][j],g[i+1][j+1]
                if i>=p["up"]:                                # 허리 아래: 조각마다 조금씩 넓어지는 천. 칸마다 사다리꼴로 재단한다
                    wa,wb=(F[i][j+1,0]-F[i][j,0]),(F[i+1][j+1,0]-F[i+1][j,0]); h=F[i+1][j,1]-F[i][j,1]; q=np.array([[-wa/2,0],[wa/2,0],[-wb/2,h],[wb/2,h]])
                else: q=np.array([F[i][j],F[i][j+1],F[i+1][j],F[i+1][j+1]])
                if i<p["up"]: q[:,1]*=p["long"][back]              # 사진에서 잰 높이는 납작한 값이라, 가슴과 등을 타고 넘는 만큼 끈과 윗부분을 길게 재단한다
                if p["bust"] and back==0 and i>=p["up"] and F[i][:,1].min()<p["bu"]:      # 가슴 다트: 앞판 가운데는 가슴이 나온 만큼 세로로 길게 재단한다
                    u=abs((j+.5)/N*2-1); q[:,1]=q[0,1]+(q[:,1]-q[0,1])*(1+p["bust"]/(p["bu"]-p["pit"])*np.interp(u,[.62,.95],[1,0]))
                T=[(0,2,1),(1,2,3)] if (i+j)%2 else [(0,2,3),(0,3,1)]
                for t in T:
                    t=t if back==0 else t[::-1]; m=[a,b,d,e]; ids=[m[z] for z in t]
                    if len(set(ids))<3: continue
                    tri.append(ids); flat.append(q[list(t)]/100)
    pts=np.array(pts); tri=np.array(tri); mv=np.array([k_[0]=="p" for k_ in idx]); E=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),1),axis=0)      # 윗부분 시작 모양을 이웃끼리 섞어 편다(어깨선과 겨드랑이 줄은 그대로)
    for _ in range(60):
        a=np.zeros_like(pts); n=np.zeros(len(pts))
        for u,v in (E.T,E.T[::-1]): np.add.at(a,u,pts[v]); np.add.at(n,u,1)
        pts[mv]=.4*pts[mv]+.6*(a/n[:,None])[mv]
    gore=np.full(len(pts),9.); hold=np.zeros(len(pts),bool)
    for key,i in idx.items():
        j=key[-1]; hold[i]=key[0]=="sh"
        if not p["ub"]: gore[i]=min(abs(abs(j/N*2-1)-q) for q in (0,.52)) if key[0]!="side" else .0; continue
        # 가슴 아래 가로 솔기, 그 아래 앞뒤 세로 다트, 뒤 가운데 지퍼
        y=p["lo"][key[-2]] if key[0] in ("q","side") else -1; dart=key[0]=="q" and abs(abs(j-N/2)-N/4)<.1 and p["ub"]<=y<p["ws"]+14; zipper=key[0] in ("p","q") and key[1]==1 and j==N//2; gore[i]=0. if y==p["ub"] or key[0]=="side" or dart or zipper else 9.
    p["wi"]=[i for key,i in idx.items() if key[0] in ("q","side") and p["lo"][key[-2]]==p["ws"]]; return p,pts,tri,np.array(flat),gore,hold
POSES=("서기","걷기","계단","앉기","뛰기","팔 앞으로")
def one(job):
    glb,s,gsm,name=job; P=PR.Body(glb); p,X,tri,flat,gore,hold=build(P,s); c=PR.cloth(X,tri,flat,gsm); PR.L.cloth_set(0,*[PR.F(v) for v in (PR.K,PR.K*.12,4e-5,PR.MU,.0025,.3,8,.004,PR.LIM)])      # 넓은 치마는 겹쳐 접히므로 천끼리 부딪히게 하고, 도톰한 정장 천이라 덜 접히게 한다
    c.loose[c.l<.003]=1                                      # 목선 옆에 생긴 3mm 도 안 되는 칸은 늘어남 검사에서 뺀다
    r=PR.measure(c,P,name); return name,r,c.x.astype(float),c.sm,(c.e,c.l,tri,gore,hold,p)
def main():
    from advise import advise; from scipy.spatial import cKDTree
    glb,out=Path(sys.argv[1]),Path(sys.argv[2]); L=[d for d in json.loads((PR.R/"comfort/dresses.json").read_text()) if len(sys.argv)<4 or d["id"] in sys.argv[3:]]; P=PR.Body(glb); T=np.vstack([P.v,P.v[P.t].mean(1)]); near=lambda x:cKDTree(T).query(x)[0]; girth=lambda y:0
    B=P.v; keep=P.arm<.3; re=np.cumsum(keep)-1; bt=re[P.t[keep[P.t].all(1)]]; from pants_pipeline import cut; ring=lambda y:ConvexHull(cut(B[keep],bt,y)).area*100
    chest=max(ring(y) for y in np.arange(P.hip+.30*P.k,P.hip+.42*P.k,.01)); waist=min(ring(y) for y in np.arange(P.hip+.12*P.k,P.hip+.28*P.k,.01)); (out/"dress"/"f").mkdir(parents=True,exist_ok=True); items=[]; ys=np.arange(P.hip+.12*P.k,P.hip+.28*P.k,.005); yw=ys[np.argmin([ring(y) for y in ys])]      # yw: 몸에서 가장 잘록한 높이
    with get_context("spawn").Pool(2) as pool:
        for d in L:
            S={}
            for z,s in d["sizes"].items():
                t=time.time(); G={g[0]:g[1:] for g in pool.imap(one,[(str(glb),s,d["gsm"],n) for n in POSES])}; bad=[n for n,g in G.items() if "error" in g[0]]
                if bad: raise SystemExit(f"{d['id']} {z}: 계산이 터졌다 {bad}")
                x=G["서기"][1]; e,l,tri,gore,hold,p=G["서기"][3]; mir=cKDTree(x*[-1,1,1]).query(x)[1]; maps=[]; peak=[]
                for n,both in (("서기",0),("걷기",1),("계단",1),("앉기",0),("뛰기",1)):
                    for q in (np.arange(len(x)),mir)[:1+both]: maps.append(np.clip(G[n][2][q]*100,0,255).astype(int).tolist())
                u=lambda a,k:np.round(np.asarray(a,float)*k).astype(int).ravel().tolist()
                (out/"dress"/"f"/f"{d['id']}_{z}.json").write_text(json.dumps(dict(x=u(x,1e4),tri=tri.ravel().tolist(),e=e.ravel().tolist(),l=u(l,1e5),maps=maps,gap=np.clip(near(x)*1000,0,255).astype(int).tolist(),seam=[int(i) for i in np.flatnonzero(gore<.012)],hold=[int(i) for i in np.flatnonzero(hold)],waist_row=round(float(p["ws"]),1),color=d["color"],gsm=d["gsm"],**{k:d[k] for k in ("stretch","bend","shine") if k in d}),separators=(",",":")))
                drop=round(float(yw-x[p["wi"],1].mean())*100,1); print("허리선이 몸 허리보다 내려온 거리(cm)",drop,"밑단 높이",round(float(x[:,1].min())*100,1)); S[z]=dict(waist_drop=drop,poses={n:g[0] for n,g in G.items()},ease=round(2*s["chest"]-chest,1),fit=dict(chest=dict(garment=2*s["chest"],body=round(chest,1),ease=round(2*s["chest"]-chest,1)),waist=dict(garment=2*s["waist"],body=round(waist,1),ease=round(2*s["waist"]-waist,1)))); print(d["id"],z,S[z]["fit"],{n:{k:(v["kPa"],v["overstretched_pct"]) for k,v in g[0].items() if "kPa" in v and k in("가슴","허리","어깨")} for n,g in G.items()},round(time.time()-t),"초",flush=True)
            items.append(dict(id=d["id"],name=d["name"],sizes=list(d["sizes"]),fit={z:v["fit"] for z,v in S.items()},poses={z:v["poses"] for z,v in S.items()},advice=advise({z:dict(poses=v["poses"],ease=v["ease"]) for z,v in S.items()})))
    o=out/"dress"/"list.json"; old=json.loads(o.read_text()) if o.is_file() else []; new={i["id"]:i for i in items}; items=[new.pop(i["id"],i) for i in old]+list(new.values()); o.write_text(json.dumps(items,ensure_ascii=False))
if __name__=="__main__": main()

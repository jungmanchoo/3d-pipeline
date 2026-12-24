"""체형 화면(body_scan.html)이 쓰는 몸 자료를 만든다: 성별마다 키 3단계 x 몸무게 5단계의 몸을 미리 만들어 두면, 브라우저가 그 사이를 섞어 원하는 키와 몸무게의 몸을 만든다.
윤곽의 너비와 두께에서 둘레를 구하는 비율도 여기서 구한다. 이미 답을 아는 가상의 몸 60개의 윤곽을 재서 맞춘 값이다.
  python3 scan/make_model.py       -> scan/body.bin, scan/body.json   (anny, torch 필요. 한 번만 돌리면 된다)
"""
import sys,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np,torch; from scipy.spatial import ConvexHull; from make_body import model,shape
HS,WS=[.12,.5,.88],[.1,.35,.6,.8,.97]; m=model()[0]; F=np.asarray(m.faces).astype(int); names=m.bone_labels
J,W=m.vertex_bone_indices.numpy(),m.vertex_bone_weights.numpy(); arm=np.array([any(t in n for t in("clavicle","shoulder","arm","wrist","finger","metacarpal")) for n in names]); soft=1-(W*arm[J]).sum(1)
def body(g,h,w,mu=.5,prop=.5):
    lg=lambda p:float(np.log(p/(1-p)))
    with torch.no_grad():
        o,q=shape(torch.tensor([lg(h),lg(w),lg(mu)]),float(g),2/3)
    v=o["rest_vertices"][0].numpy(); v=np.stack([v[:,0],v[:,2],-v[:,1]],1); v[:,1]-=v[:,1].min(); return v,float(q["mass"][0]),float(q["height"][0])
def vol(v): a,b,c=v[F[:,0]],v[F[:,1]],v[F[:,2]]; return abs(np.einsum("ij,ij->i",a,np.cross(b,c)).sum()/6)
def cut_rows(v,ys):
    """몸통만의 단면: 높이마다 (둘레, 너비, 두께)"""
    k=soft>.7; f=F[k[F].all(1)]; e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); out=[]
    for y in ys:
        a,b=v[e[:,0]],v[e[:,1]]; s=(a[:,1]<y)!=(b[:,1]<y); t=((y-a[s,1])/(b[s,1]-a[s,1]))[:,None]; p=(a[s]+(b[s]-a[s])*t)[:,[0,2]]; h=p[ConvexHull(p).vertices]; out.append((np.linalg.norm(np.diff(np.vstack([h,h[:1]]),axis=0),axis=1).sum(),np.ptp(h[:,0]),np.ptp(h[:,1])))
    return np.array(out)
BAND=dict(chest=(.70,.76,np.argmax),waist=(.60,.65,np.argmin),hip=(.44,.56,np.argmax))
if __name__=="__main__":
    rng=np.random.default_rng(1); D={k:[] for k in BAND}
    for i in range(60):
        v,_,_=body(i%2,rng.uniform(.1,.9),rng.uniform(.1,.97),rng.uniform(.25,.75)); H=np.ptp(v[:,1])
        for k,(a,b,f) in BAND.items(): r=cut_rows(v,np.arange(a,b,.005)*H); D[k].append(r[f(r[:,0])])
    fit={}
    for k,r in D.items(): r=np.array(r); c=np.linalg.lstsq(r[:,1:],r[:,0],rcond=None)[0]; e=(r[:,1:]@c-r[:,0])*100; fit[k]=c.round(4).tolist(); print(k,"둘레 =",c.round(3),"x (너비, 두께)  오차 평균",abs(e).mean().round(2),"최대",abs(e).max().round(2),"cm")
    B=[]; info=[]
    for g in (0,1):
        for h in HS:
            for w in WS:
                v,ma,he=body(g,h,w); B.append(np.round(v*1.3e4).astype(np.int16)); info.append([round(he*100,2),round(ma,2),round(float(ma/vol(v)),2)])
    assert abs(np.array(B)).max()<32767; k=len(soft); (R/"scan/body.bin").write_bytes(np.array(B).tobytes()+np.round(soft*255).clip(0,255).astype(np.uint8).tobytes()+b"\0"*(-k%2)+F.astype(np.uint16).tobytes())
    (R/"scan/body.json").write_text(json.dumps(dict(n=k,faces=len(F),nh=len(HS),nw=len(WS),size=info,girth=fit))); print("점",k,"몸",len(B),info[:5],info[15:20],(R/"scan/body.bin").stat().st_size)

// 착용감을 눈으로 보여 준다: 조이는 곳은 빨갛게, 여유 있는 곳은 파랗게 물들고, 허리 밴드 위로 살이 올라오고, 큰 바지는 걸음마다 내려간다
// 압력 지도와 내려간 모양은 comfort/shop.py 가 계산한 값이다. 살이 올라오는 높이는 허리 압력에 비례하게 정한 표현이다
import * as T from "three";
const sm=T.MathUtils.smoothstep,STEPS=6;
const KIND={walk:1,stairs:3,run:6};
// 지금 동작이 서기·걷기·계단·앉기·뛰기 지도 가운데 어느 것에 얼마나 가까운가
function weights(act,phase,sit){const w=[1,0,0,0,0,0,0,0],k=KIND[act];if(k){const s=Math.sin(phase);w[k]=Math.max(0,s);w[k+1]=Math.max(0,-s);w[0]=1-Math.abs(s)}else if(act==="sit"){w[5]=sit;w[0]=1-sit}return w}
// 원피스는 점마다 색을 직접 바꾼다. 빨강은 조임, 파랑은 여유
export class DressFeel{
  // 색이 진한 옷(빨강, 파랑)은 조임 표시와 섞여 안 보이므로, 이 화면에서만 회색 천으로 바꿔 보여 준다
  constructor(K){this.K=K;this.w=new Float32Array(8);this.w[0]=1;const b=K.base;let hi=0,lo=1,m=0;for(let k=0;k<3;k++){hi=Math.max(hi,b[k]);lo=Math.min(lo,b[k])}for(let i=0;i<b.length;i+=3)m=Math.max(m,b[i],b[i+1],b[i+2]);if(hi-lo>.15)for(let i=0;i<b.length;i+=3){const v=.42*Math.max(b[i],b[i+1],b[i+2])/m;b[i]=b[i+1]=b[i+2]=v}}
  step(dt,act,phase,sit){const w=weights(act,phase,sit),f=1-Math.exp(-dt*12),W=this.w,{maps,gap,base,n}=this.K,c=this.K.mesh.geometry.attributes.color,a=c.array;for(let i=0;i<8;i++)W[i]+=(w[i]-W[i])*f;
    for(let i=0;i<n;i++){let p=0;for(let k=0;k<8;k++)if(W[k]>.01)p+=W[k]*maps[k][i];const r=Math.min(1,Math.max(0,(p/100-.35)/1.15)),b=r>.03?0:Math.min(1,Math.max(0,(gap[i]-20)/50)),t=r>.03?.85*r:.62*b,q=r>.03?[.75,.03,.02]:[.03,.16,.72];for(let k=0;k<3;k++)a[3*i+k]=base[3*i+k]*(1-t)+q[k]*t}c.needsUpdate=true}
}
export class Feel{
  constructor(buf,A){const n=this.n=new Uint16Array(buf,0,1)[0],P=this.P=A.pants.geometry.attributes.position;if(n!==P.count)throw new Error("압력 지도와 옷의 점 수가 다르다");
    this.waist=Array.from(new Uint16Array(buf,2,8),v=>v/1000);this.D=new Int16Array(buf,18,3*n);this.map=new Uint8Array(buf,18+6*n,8*n);this.gap=new Uint8Array(buf,18+14*n,n);this.p0=P.array.slice();this.easy=A.cloth.geometry.attributes.easy;this.easy.array.fill(0);this.w=new Float32Array(8);this.w[0]=1;this.u=0;this.steps=0;this.last=null;this.t=9;this.drawn=-1;
    let top=-9;for(let i=0;i<n;i++)top=Math.max(top,this.p0[3*i+1]);this.top=top;let s=0,m=0;for(let i=0;i<n;i++)if(this.p0[3*i+1]>top-.022){s+=this.D[3*i+1];m++}this.down=-s/m/1e4;
    // 허리 둘레의 몸 점: 살이 올라오는 곳
    const B=this.B=A.body.geometry.attributes,q=B.position;this.b0=q.array.slice();this.n0=B.normal.array.slice();this.ids=[];for(let i=0;i<q.count;i++)if(Math.abs(q.getX(i))<.22&&Math.abs(q.getY(i)-top)<.14)this.ids.push(i);this.h=-1}
  // act 동작, phase 걸음 위상(라디안), sit 앉은 정도 0~1
  step(dt,act,phase,sit){const k=KIND[act],w=weights(act,phase,sit);
    const f=1-Math.exp(-dt*12);for(let i=0;i<8;i++)this.w[i]+=(w[i]-this.w[i])*f;
    // 허리선은 발을 디디는 순간에만 한 칸 내려가고, 그 사이에는 몸에 딱 붙어 있다. 늦게 따라오는 것이 아니라 흘러내리는 것으로 보인다
    if(k){const c=Math.floor(phase/Math.PI-.5);if(this.last!==null&&c!==this.last&&this.steps<STEPS){this.steps++;this.t=0}this.last=c;this.t+=dt;this.u=Math.max(this.u,(this.steps-1+sm(this.t,0,.14))/STEPS)}
    else{this.last=null;if(act==="sit")this.u=Math.max(this.u,sit);else{this.u=Math.max(0,this.u-dt/.5);this.steps=0}if(act==="sit"&&sit>.95)this.steps=STEPS}
    const u=this.down>.015?this.u:1;if(Math.abs(u-this.drawn)>1e-3){this.drawn=u;const a=this.P.array,o=this.p0,D=this.D;for(let i=0;i<this.n;i++){const g=u*1e-4*sm(o[3*i+1],.12,.45);for(let c=0;c<3;c++)a[3*i+c]=o[3*i+c]+g*D[3*i+c]}this.P.needsUpdate=true}
    this.paint();this.flesh(u)}
  paint(){const a=this.easy.array,n=this.n,W=this.w;for(let i=0;i<n;i++){let p=0;for(let k=0;k<8;k++)if(W[k]>.01)p+=W[k]*this.map[k*n+i];const r=Math.min(1,Math.max(0,(p/100-.35)/1.15));a[i]=r>.03?-r:Math.min(1,Math.max(0,(this.gap[i]-20)/50));if(a[i]<0)a[i]*=sm(this.p0[3*i+1],.12,.3)/* 발등에 쌓인 천의 무게는 조임이 아니라서 뺀다 */}this.easy.needsUpdate=true}
  flesh(u){let p=0;for(let k=0;k<8;k++)p+=this.w[k]*this.waist[k];const h=Math.min(.012,Math.max(0,p-.5)*.0095),y=this.top-this.down*u;if(Math.abs(h-this.h)<1e-4&&Math.abs(y-this.y)<1e-3)return;this.h=h;this.y=y;const P=this.B.position.array,N=this.B.normal.array,b=this.b0,m=this.n0;
    for(const i of this.ids){const j=3*i,d=b[j+1]-y,g=(c,s)=>Math.exp(-(((d-c)/s)**2)),e=h*(g(.018,.016)-.45*g(-.02,.016)),k=h*(-2*(d-.018)/.016**2*g(.018,.016)+.9*(d+.02)/.016**2*g(-.02,.016)),l=Math.hypot(m[j],m[j+2])||1;P[j]=b[j]+m[j]/l*e;P[j+2]=b[j+2]+m[j+2]/l*e;const Y=m[j+1]-k*l,L=Math.hypot(m[j],Y,m[j+2]);N[j]=m[j]/L;N[j+1]=Y/L;N[j+2]=m[j+2]/L}this.B.position.needsUpdate=this.B.normal.needsUpdate=true}
}
export const loadFeel=async(url,A)=>{const r=await fetch(url);return r.ok?new Feel(await r.arrayBuffer(),A):null};

// 키와 몸무게로 몸을 만들고, 잰 둘레에 맞춰 가슴·허리·엉덩이를 고친다. 몸 자료는 scan/make_model.py 가 만든다
const BAND={chest:[.70,.76,.05],waist:[.60,.65,.05],hip:[.44,.56,.062]};
export async function loadModel(){const u=n=>new URL(n,import.meta.url),I=await(await fetch(u("body.json"))).json(),b=await(await fetch(u("body.bin"))).arrayBuffer(),{n,faces,nh,nw}=I,N=2*nh*nw,s=N*n*6;
  return{...I,V:new Int16Array(b,0,N*n*3),soft:Float32Array.from(new Uint8Array(b,s,n),v=>v/255),faces:new Uint16Array(b,s+n+n%2,faces*3)}}
const volume=(v,F)=>{let s=0;for(let i=0;i<F.length;i+=3){const a=3*F[i],b=3*F[i+1],c=3*F[i+2];s+=v[a]*(v[b+1]*v[c+2]-v[b+2]*v[c+1])+v[a+1]*(v[b+2]*v[c]-v[b]*v[c+2])+v[a+2]*(v[b]*v[c+1]-v[b+1]*v[c])}return Math.abs(s)/6};
function hull(p){p.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);const c=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]),h=q=>{const s=[];for(const v of q){while(s.length>1&&c(s.at(-2),s.at(-1),v)<=0)s.pop();s.push(v)}s.pop();return s};return[...h(p),...h(p.slice().reverse())]}
// 몸통을 높이 y 에서 잘라 줄자처럼 두른 둘레(m)와 앞뒤 가운데
function ring(M,v,y){const F=M.faces,S=M.soft,p=[];for(let i=0;i<F.length;i+=3){if(S[F[i]]<.7||S[F[i+1]]<.7||S[F[i+2]]<.7)continue;for(let k=0;k<3;k++){const a=3*F[i+k],b=3*F[i+(k+1)%3];if(v[a+1]<y===v[b+1]<y)continue;const t=(y-v[a+1])/(v[b+1]-v[a+1]);p.push([v[a]+(v[b]-v[a])*t,v[a+2]+(v[b+2]-v[a+2])*t])}}const h=hull(p);let L=0,lo=9,hi=-9;h.forEach((a,i)=>{const b=h[(i+1)%h.length];L+=Math.hypot(a[0]-b[0],a[1]-b[1]);lo=Math.min(lo,a[1]);hi=Math.max(hi,a[1])});return[L,(lo+hi)/2]}
const tall=v=>{let a=9,b=-9;for(let i=1;i<v.length;i+=3){a=Math.min(a,v[i]);b=Math.max(b,v[i])}return b-a};
export function girths(M,v){const H=tall(v),o={},at={};for(const k in BAND){const[a,b]=BAND[k];let best=null;for(let f=a;f<b;f+=.005){const L=ring(M,v,f*H)[0];if(best===null||(k==="waist"?L<best:L>best)){best=L;at[k]=f*H}}o[k]=best*100}return{o,at}}
export function avatar(M,g,cm,kg,goal={}){const{n,nh,nw,size}=M,o=g*nh*nw,mix=(a,b)=>{ // a 키 칸, b 몸무게 칸(소수)
    const i=Math.max(0,Math.min(nh-2,Math.floor(a))),j=Math.max(0,Math.min(nw-2,Math.floor(b))),s=a-i,t=b-j,Q=[[i,j,(1-s)*(1-t)],[i+1,j,s*(1-t)],[i,j+1,(1-s)*t],[i+1,j+1,s*t]],v=new Float32Array(3*n);let den=0;for(const[x,y,w]of Q){const k=o+x*nw+y,f=k*3*n;den+=w*size[k][2];for(let z=0;z<3*n;z++)v[z]+=M.V[f+z]*w/1.3e4}return{v,den}};
  // 키와 몸무게가 맞을 때까지 칸을 옮긴다. 자료 밖의 키는 마지막에 전체 크기로 맞춘다
  const col=j=>{let s=0;for(let i=0;i<nh;i++)s+=size[o+i*nw+j][0];return s/nh};let a=(nh-1)/2,b=(nw-1)/2,r;const clamp=(x,m,e=.6)=>Math.max(-e,Math.min(m+e,x));
  const at=(a,b)=>{const q=mix(a,b),H=tall(q.v)*100;return{...q,H,W:volume(q.v,M.faces)*q.den}};
  for(let t=0;t<14;t++){r=at(a,b);const e=[cm-r.H,kg-r.W];if(Math.abs(e[0])<.05&&Math.abs(e[1])<.05)break;const p=at(a+.05,b),q=at(a,b+.05),A=(p.H-r.H)/.05,B=(q.H-r.H)/.05,C=(p.W-r.W)/.05,D=(q.W-r.W)/.05,d=A*D-B*C||1e-9;a=clamp(a+(e[0]*D-B*e[1])/d,nh-1);b=clamp(b+(A*e[1]-C*e[0])/d,nw-1,3)}
  r=at(a,b);const z=cm/r.H;let lo=9;for(let i=1;i<3*n;i+=3)lo=Math.min(lo,r.v[i]);for(let i=0;i<3*n;i++)r.v[i]=(r.v[i]-(i%3===1?lo:0))*z;
  const W=volume(r.v,M.faces)*r.den,s=Math.sqrt(kg/W);if(Math.abs(s-1)>.004)for(let i=0;i<n;i++){r.v[3*i]*=1+(s-1)*M.soft[i];r.v[3*i+2]*=1+(s-1)*M.soft[i]}
  const v0=r.v.slice(),v=r.v,first=girths(M,v),H=cm/100;if(Object.keys(goal).length)for(let t=0;t<30;t++)for(const k in goal){const y=first.at[k],[L,c]=ring(M,v,y),u=goal[k]/100/L-1;for(let i=0;i<n;i++){const f=1+u*Math.exp(-(((v0[3*i+1]-y)/(BAND[k][2]*H))**2))*M.soft[i];v[3*i]*=f;v[3*i+2]=c+(v[3*i+2]-c)*f}}
  return{v,girth:Object.keys(goal).length?Object.fromEntries(Object.keys(BAND).map(k=>[k,ring(M,v,first.at[k])[0]*100])):first.o,mass:volume(v,M.faces)*r.den}}

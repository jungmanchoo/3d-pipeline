// 웹캠 앞에서 정면과 옆모습을 한 번씩 찍어 몸통의 너비와 두께를 잰다. 장면은 어디에도 저장하거나 보내지 않는다
const med=a=>{const s=[...a].sort((x,y)=>x-y);return s[s.length>>1]},FR=24,KNEE=[.292,.306]; // 한 자세에서 모으는 장면 수
export class Scan{
  constructor(o){Object.assign(this,o);this.dead=false}
  stop(){this.dead=true}
  beep(f=880,s=.18){try{const c=this.au??=new AudioContext(),o=c.createOscillator(),g=c.createGain();o.frequency.value=f;g.gain.value=.15;o.connect(g).connect(c.destination);o.start();o.stop(c.currentTime+s)}catch{}}
  async start(){this.fulls=[];this.knees=[];this.beep(440,.05);this.tell("카메라를 여는 중");const base=new URL("../vendor/",import.meta.url).href;let st=null,pose=null;try{
      st=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720},facingMode:"user"},audio:false});const V=await import(base+"mp/vision_bundle.mjs"),fs=await V.FilesetResolver.forVisionTasks(base+"mp"),mk=d=>V.PoseLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:base+"pose_landmarker_lite.task",delegate:d},runningMode:"VIDEO",numPoses:1,outputSegmentationMasks:true});pose=await mk("CPU");
      const v=document.createElement("video");v.muted=true;v.playsInline=true;v.srcObject=st;await v.play();const W=this.canvas.width=v.videoWidth,H=this.canvas.height=v.videoHeight,x=this.canvas.getContext("2d"),out={};
      for(const side of[false,true]){const got=[];let hold=0,bad=0,prev=null,last=-1;for(;;){if(this.dead)return null;await new Promise(r=>v.requestVideoFrameCallback?v.requestVideoFrameCallback(r):setTimeout(r,33));const t=performance.now();if(t<=last)continue;last=t;const r=pose.detectForVideo(v,t),L=r.landmarks[0],m=r.segmentationMasks?.[0];x.drawImage(v,0,0,W,H);
          const why=L?this.check(L,side,W,H):"카메라 앞에 서 주세요";let step=0;if(L&&prev){for(const i of[11,12,23,24,15,16])step=Math.max(step,Math.hypot((L[i].x-prev[i].x)*W,(L[i].y-prev[i].y)*H)/H)}prev=L;let row=null;
          if(!why&&m){row=this.rows(m.getAsFloat32Array(),m.width,m.height,L,side);if(typeof row!=="string")this.draw(x,row,W/m.width,H/m.height)}
          for(const q of r.segmentationMasks??[])q.close();
          if(why||typeof row==="string"||step>.05){hold=0;if(++bad>45){got.length=0;this.bar(0)}this.tell(why||(typeof row==="string"?row:"그대로 멈춰 주세요"));continue}
          bad=0;hold++;if(hold<(got.length?3:10)){this.tell("좋아요, 그대로 계세요");continue}got.push(row);this.bar(got.length/FR);this.tell(side?"옆모습을 재는 중":"정면을 재는 중");if(got.length===FR)break}
        // 높이(0 발바닥 ~ 1 정수리)마다 가운데 값. cm 로 바꾼다
        out[side?"side":"front"]=Float32Array.from({length:201},(_,k)=>{const q=got.map(r=>r.w[k]).filter(z=>z>0);return q.length>FR/2?med(q)*this.height:0});(this.fulls??=[]).push(got.filter(r=>r.full).length>FR/2);(this.knees??=[]).push(med(got.map(r=>r.knee)));this.beep(side?1320:990,.35);this.bar(0)}
      out.full=this.fulls.every(v=>v);this.last=out;return this.girth(out)}finally{pose?.close();for(const t of st?.getTracks()??[])t.stop()}}
  // 자세가 맞는지 본다. 틀리면 할 말을 돌려준다. 화면을 보기 어려운 거리라서 무엇이 모자란지 하나만 말한다
  check(L,side,W,H){const P=i=>[L[i].x*W,L[i].y*H],a=P(11),b=P(12),c=P(23),d=P(24),T=Math.hypot((a[0]+b[0]-c[0]-d[0])/2,(a[1]+b[1]-c[1]-d[1])/2),turn=Math.abs(a[0]-b[0])/T,knee=Math.min(L[25].y,L[26].y);if(L[0].y<.02)return"머리가 잘려요. 화면을 뒤로 젖혀 주세요";if(knee>.97)return"무릎까지 나오게 뒤로 가 주세요";if(T/H<.13)return"조금만 앞으로 와 주세요";
    if(!side){if(turn<.42)return"정면을 봐 주세요";for(const[w,h]of[[15,23],[16,24]])if(Math.abs(P(w)[0]-P(h)[0])<.18*T)return"두 팔을 몸에서 떼어 옆으로 벌려 주세요";return""}
    if(turn>.4)return"이제 옆으로 돌아 주세요";const s=(a[1]+b[1])/2,w=Math.min(Math.abs(P(15)[1]-s),Math.abs(P(16)[1]-s));return w>.65*T?"두 팔을 앞으로 뻗어 주세요":""}
  // 윤곽을 200칸 높이로 나눠, 몸통 가운데를 지나는 덩어리의 너비를 잰다(키를 1로 본 값)
  rows(m,w,h,L,side){let top=-1,bot=-1;const edge=(y,x0,s)=>{let x=x0;while(x>0&&x<w-1&&m[y*w+x]>.5)x+=s;const a=m[y*w+x-s],b=m[y*w+x];return x-s+s*Math.min(1,Math.max(0,(a-.5)/(a-b||1)))},best=y=>{let q=0;for(let x=0;x<w;x++)q=Math.max(q,m[y*w+x]);return q};
    // 정수리는 코에서 위로, 발바닥은 발목에서 아래로 몸을 따라가며 찾는다. 화면 전체에서 찾으면 의자나 뒤에 있는 물건을 몸으로 잘못 안다
    const T=Math.abs(L[23].y+L[24].y-L[11].y-L[12].y)/2*h,band=(y,x0,x1)=>{let q=0;for(let x=Math.max(0,Math.round(x0));x<=Math.min(w-1,Math.round(x1));x++)q=Math.max(q,m[y*w+x]);return q},go=(y0,s,x0,x1)=>{let y=Math.max(0,Math.min(h-1,Math.round(y0))),v=band(y,x0,x1);if(v<=.5)return null;for(;;){const z=y+s;if(z<0||z>=h)return s<0?-1:h;const u=band(z,x0,x1);if(u<=.5)return y+s*(v-.5)/(v-u||1);y=z;v=u}};
    const nx=L[0].x*w;top=go(L[0].y*h,-1,nx-.22*T,nx+.22*T);if(top===null)return"얼굴이 보이게 서 주세요";if(top<1)return"머리가 잘려요. 화면을 뒤로 젖혀 주세요";
    const an=Math.max(L[27].y,L[28].y),fx=[27,28,29,30,31,32].map(i=>L[i].x*w);bot=an<.97&&Math.max(L[27].visibility??1,L[28].visibility??1)>.6?go(an*h,1,Math.min(...fx)-.08*T,Math.max(...fx)+.08*T):null;
    // 발이 안 보이면 정수리에서 무릎까지의 길이로 키를 어림한다. 무릎은 바닥에서 키의 KNEE(정면, 옆) 만큼 위에 있다(가상의 몸에서 잰 비율)
    const ky=(L[25].y+L[26].y)/2*h;let full=bot!==null&&bot<h-1&&Math.abs((bot-ky)/(bot-top)-KNEE[side?1:0])<.05;if(!full)bot=top+(ky-top)/(1-KNEE[side?1:0]);
    const H=bot-top,cx=k=>{const s=(L[11].x+L[12].x)/2*w,p=(L[23].x+L[24].x)/2*w,ys=(L[11].y+L[12].y)/2*h,yp=(L[23].y+L[24].y)/2*h,t=Math.min(1.2,Math.max(0,(k-ys)/(yp-ys)));return s+(p-s)*t},o=new Float32Array(201),xs=[];for(let k=70;k<=180;k++){const y=bot-H*k/200,yi=Math.round(y);if(yi<0||yi>=h)continue;let c=Math.round(cx(y));if(m[yi*w+c]<=.5)continue;const a=edge(yi,c,-1),b=edge(yi,c,1);o[k]=(b-a)/H;xs.push([a,b,y])}return{w:o,xs,full,knee:(bot-ky)/H}}
  draw(x,r,sx,sy){x.fillStyle="rgba(123,216,143,.75)";for(const[a,b,y]of r.xs)if(Math.round(y)%3===0){x.fillRect(a*sx-3,y*sy,6,2);x.fillRect(b*sx-3,y*sy,6,2)}}
  // 너비와 두께 -> 둘레. 비율은 답을 아는 가상의 몸 60개로 맞췄다
  girth({front:f,side:s}){const G=(k,n)=>f[k]>0&&s[k]>0?this.k[n][0]*f[k]+this.k[n][1]*s[k]:0,pick=(a,b,n,low)=>{let r=0;for(let k=Math.round(a*200);k<=Math.round(b*200);k++){const v=G(k,n);if(v&&(!r||(low?v<r:v>r)))r=v}return r};
    // 팔이 붙는 겨드랑이 위로는 너비가 갑자기 커진다. 그 아래까지만 본다
    let cap=.76;for(let k=133;k<=152;k++)if(f[k]>f[k-3]*1.1||s[k]>s[k-3]*1.12){cap=(k-3)/200;break}
    const o={chest:pick(.68,Math.max(.69,cap),"chest"),waist:pick(.60,.65,"waist",true),hip:pick(.44,.56,"hip")};if(!o.chest||!o.waist||!o.hip)throw Error("윤곽이 끊겼어요. 밝은 곳에서 다시 재 주세요");o.cap=cap;o.full=this.last?.full;o.knee=this.knees;return o}}

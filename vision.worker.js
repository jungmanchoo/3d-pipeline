// 자세·손 인식을 화면 그리기와 다른 스레드에서 돌린다. 두 모델을 한 줄로 세워 서로 GPU를 뺏지 않게 하고,
// 처음 몇 장으로 GPU와 CPU 가운데 이 컴퓨터에서 빠른 쪽을 골라 쓴다
let M,fs,base,pose=null,hand=null,which="GPU",log={GPU:[],CPU:[]},settled=false,slow=null;
const url=async h=>{const near=base+(h?"hand_landmarker.task":"pose_landmarker_lite.task"),far="https://storage.googleapis.com/mediapipe-models/"+(h?"hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task":"pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task");return(await fetch(near,{method:"HEAD"})).ok?near:far};
const make=async(h,d)=>M[h?"HandLandmarker":"PoseLandmarker"].createFromOptions(fs,{baseOptions:{modelAssetPath:await url(h),delegate:d},runningMode:"VIDEO",...(h?{numHands:2}:{numPoses:1})});
const med=a=>[...a].sort((x,y)=>x-y)[a.length>>1];let last=0;
onmessage=async({data:m})=>{
  if(m.init){try{base=m.base;M=await import(base+"mp/vision_bundle.mjs");fs=await M.FilesetResolver.forVisionTasks(base+"mp");try{pose=await make(0,"GPU")}catch{pose=await make(0,"CPU");which="CPU";settled=true}postMessage({ready:1})}catch(e){postMessage({error:String(e?.message??e)})}return}
  const at=Math.max(last+1,m.t);last=at;const t=performance.now(),r=pose.detectForVideo(m.bmp,at),ms=performance.now()-t;postMessage({k:m.k,ms,landmarks:r.landmarks,world:r.worldLandmarks,which});
  if(!settled){const L=log[which];L.push(ms);if(L.length===14){const now=med(L.slice(4));if(which==="GPU"){if(now<14)settled=true;else{try{slow=pose;pose=await make(0,"CPU");which="CPU"}catch{settled=true}}}else{settled=true;if(now>med(log.GPU.slice(4))){pose.close();pose=slow;which="GPU"}else slow.close();slow=null}}}
  if(m.hand&&settled){try{if(hand===null){hand=false;hand=await make(1,which)}if(hand){const h=hand.detectForVideo(m.bmp,at);postMessage({hands:h.landmarks})}}catch(e){hand=false;postMessage({handError:String(e?.message??e)})}}
  m.bmp.close()};

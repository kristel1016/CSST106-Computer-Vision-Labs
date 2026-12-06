// Browser-only YOLO11n / YOLOv8n inference. COCO pretrained detection models.
const CDN='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const models={
 'yolo11n.pt':'https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx',
 'yolov8n.pt':'https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n.onnx'
};
const names='person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush'.split('|');
let runtimePromise;const sessions=new Map();
async function runtime(){if(!runtimePromise){runtimePromise=import(CDN+'ort.min.mjs').then(ort=>{ort.env.wasm.wasmPaths=CDN;ort.env.wasm.numThreads=1;return ort;}).catch(err=>{runtimePromise=null;throw err;});}return runtimePromise;}
function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c;}
function iou(a,b){const i=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));const ua=(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-i;return ua>0?i/ua:0;}
export function decodeDetections(t,conf,scale,padX,padY,w,h){
 const dims=t.dims,data=t.data;if(dims.length!==3||dims[0]!==1||!(dims[1]===84||dims[2]===84))throw Error('Unexpected YOLO output shape: '+dims.join(' × '));
 const transposed=dims[1]===84,N=transposed?dims[2]:dims[1];const at=(i,j)=>transposed?data[j*N+i]:data[i*84+j];const candidates=[];
 for(let i=0;i<N;i++){let cls=0,score=at(i,4);for(let k=1;k<80;k++){const v=at(i,k+4);if(v>score){score=v;cls=k;}}if(!Number.isFinite(score)||score<conf)continue;const cx=at(i,0),cy=at(i,1),bw=at(i,2),bh=at(i,3);const clip=(v,m)=>Math.max(0,Math.min(m,v));const x1=clip((cx-bw/2-padX)/scale,w),y1=clip((cy-bh/2-padY)/scale,h),x2=clip((cx+bw/2-padX)/scale,w),y2=clip((cy+bh/2-padY)/scale,h);if(x2>x1&&y2>y1)candidates.push({cls,score,x1,y1,x2,y2});}
 candidates.sort((a,b)=>b.score-a.score);const selected=[];for(const c of candidates.slice(0,3000)){if(!selected.some(s=>s.cls===c.cls&&iou(s,c)>0.45)){selected.push(c);if(selected.length>=300)break;}}return selected;
}
export async function detectYOLO(file,params,status){
 const model=Object.hasOwn(models,params.model_choice)?params.model_choice:'yolo11n.pt';const conf=Math.max(.05,Math.min(.95,Number(params.conf_threshold)||.25));
 status('Loading ONNX Runtime Web and pretrained YOLO weights…');const ort=await runtime();
 if(!sessions.has(model)){
   // Optional local copies under models/ take priority. External downloads are fallback only.
   const local='models/'+model.replace('.pt','.onnx');let data;let localResponse;
   try{localResponse=await fetch(local);}catch(_err){}
   if(localResponse?.ok && !localResponse.headers.get('content-type')?.includes('text/html'))data=await localResponse.arrayBuffer();
   else {const response=await fetch(models[model]);if(!response.ok)throw Error(`YOLO weights could not be downloaded (${response.status}). See the setup guide to host them locally.`);data=await response.arrayBuffer();}
   const session=await ort.InferenceSession.create(new Uint8Array(data),{executionProviders:['wasm']});sessions.set(model,session);
 }
 const session=sessions.get(model);const img=await createImageBitmap(file);const w=img.width,h=img.height;const orig=canvas(w,h);orig.getContext('2d').drawImage(img,0,0);img.close();
 // The documented external models have a fixed 480×640 input. Optional local models should use the same dimensions.
 const W=640,H=480,scale=Math.min(W/w,H/h),rw=Math.round(w*scale),rh=Math.round(h*scale),padX=Math.floor((W-rw)/2),padY=Math.floor((H-rh)/2);
 const input=canvas(W,H),ctx=input.getContext('2d',{willReadFrequently:true});ctx.fillStyle='rgb(114,114,114)';ctx.fillRect(0,0,W,H);ctx.drawImage(orig,padX,padY,rw,rh);const rgba=ctx.getImageData(0,0,W,H).data;
 const n=W*H, tensor=new Float32Array(n*3);for(let i=0;i<n;i++){tensor[i]=rgba[4*i]/255;tensor[n+i]=rgba[4*i+1]/255;tensor[n*2+i]=rgba[4*i+2]/255;}
 status('Running YOLO object detection in your browser…');const start=performance.now();const feeds={[session.inputNames[0]]:new ort.Tensor('float32',tensor,[1,3,H,W])};const raw=await session.run(feeds);const ms=performance.now()-start;const found=decodeDetections(raw[session.outputNames[0]],conf,scale,padX,padY,w,h);
 const annotated=canvas(w,h),a=annotated.getContext('2d');a.drawImage(orig,0,0);const font=Math.max(12,Math.round(Math.min(w,h)*.025));a.font=`bold ${font}px sans-serif`;a.lineWidth=Math.max(2,font/7);const counts={};const detections=[];
 for(const d of found){const name=names[d.cls];const percent=`${(d.score*100).toFixed(1)}%`;const [x1,y1,x2,y2]=[d.x1,d.y1,d.x2,d.y2].map(Math.round);const color=`hsl(${d.cls*67%360} 82% 46%)`;a.strokeStyle=color;a.strokeRect(x1,y1,x2-x1,y2-y1);const label=`${name} ${percent}`,tw=a.measureText(label).width+8,ly=Math.max(0,y1-font-7);a.fillStyle=color;a.fillRect(x1,ly,tw,font+7);a.fillStyle='white';a.fillText(label,x1+4,ly+font+1);counts[name]=(counts[name]||0)+1;detections.push({class:name,confidence:percent,box:`[${x1}, ${y1}, ${x2}, ${y2}]`,width_height:`${x2-x1} × ${y2-y1} px`});}
 for(const t of Object.values(raw))t.dispose?.();Object.values(feeds).forEach(t=>t.dispose?.());
 return {results:{engine:'Ultralytics YOLO · ONNX Runtime Web (WASM)',model_used:model.replace('.pt','.onnx'),conf_threshold:`${conf.toFixed(2)} (${Math.round(conf*100)}%)`,inference_time:`${ms.toFixed(1)} ms`,total_objects:detections.length,class_summary:Object.entries(counts).map(([k,v])=>`${v}x ${k}`).join(', ')||'None',detections,images:{original:'lab6_original.png',detected:'lab6_detected.png'}},images:{'lab6_original.png':orig.toDataURL('image/png'),'lab6_detected.png':annotated.toDataURL('image/png')}};
}

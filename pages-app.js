'use strict';
const lab = new URLSearchParams(location.search).get('lab') || 'home';
const content = document.getElementById('lab-content');
const output = document.getElementById('lab-results');
const statusBox = document.getElementById('pages-status');
function status(message='', isError=false) {
  statusBox.textContent=message; statusBox.hidden=!message;
  statusBox.setAttribute('role',isError?'alert':'status');
}
const drop = document.getElementById('labDropdownContainer');
const dropButton = document.getElementById('labDropdownBtn');
function closeMenu(){drop.classList.remove('open');dropButton.setAttribute('aria-expanded','false');}
dropButton.addEventListener('click',e=>{e.stopPropagation();dropButton.setAttribute('aria-expanded',String(drop.classList.toggle('open')));});
document.addEventListener('click',e=>{if(!drop.contains(e.target))closeMenu();});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMenu();});
function setupUpload(zone){
  const input=zone.querySelector('input[type=file]'), empty=zone.querySelector('.photo-empty-state'), preview=zone.querySelector('.photo-preview-state'), thumb=zone.querySelector('.photo-preview-thumb');
  let url='';
  function refresh(){if(url)URL.revokeObjectURL(url);url=''; const file=input.files[0];
    if(file){url=URL.createObjectURL(file);thumb.src=url;zone.querySelector('.photo-filename').textContent=file.name;zone.querySelector('.photo-filesize').textContent=file.size>1048576?`${(file.size/1048576).toFixed(2)} MB`:`${(file.size/1024).toFixed(1)} KB`;}
    else thumb.removeAttribute('src');
    empty.style.display=file?'none':'flex';preview.style.display=file?'flex':'none';zone.classList.toggle('has-file',!!file);
  }
  input.addEventListener('change',refresh);
  zone.querySelector('.btn-clear-photo')?.addEventListener('click',e=>{e.stopPropagation();input.value='';refresh();});
  zone.querySelector('.btn-change-photo')?.addEventListener('click',e=>{e.stopPropagation();input.click();});
  zone.addEventListener('dragover',e=>{e.preventDefault();zone.style.borderColor='var(--pink-600)';});
  zone.addEventListener('dragleave',()=>zone.style.borderColor='');
  zone.addEventListener('drop',e=>{e.preventDefault();zone.style.borderColor='';if(e.dataTransfer.files.length){const dt=new DataTransfer();dt.items.add(e.dataTransfer.files[0]);input.files=dt.files;refresh();}});
}
let worker;
function runWorker(payload, transfers=[]){return new Promise((resolve,reject)=>{
  if(!worker)worker=new Worker('pages-worker.js');
  const cleanup=()=>{worker.removeEventListener('message',onMessage);worker.removeEventListener('error',onError);};
  function onMessage(e){const m=e.data;if(m.type==='status'){status(m.message);return;}cleanup();m.type==='result'?resolve(m.html):reject(new Error(m.message));}
  function onError(e){cleanup();worker.terminate();worker=null;reject(new Error(e.message||'Browser worker failed to start.'));}
  worker.addEventListener('message',onMessage);worker.addEventListener('error',onError);worker.postMessage(payload,transfers);
});}
async function getText(path){const r=await fetch(path);if(!r.ok)throw new Error(`Cannot load ${path} (${r.status}). Check that the original repository files are still present.`);return r.text();}
function imageSize(file){return new Promise((resolve,reject)=>{const image=new Image();const url=URL.createObjectURL(file);image.onload=()=>{URL.revokeObjectURL(url);resolve([image.naturalWidth,image.naturalHeight]);};image.onerror=()=>{URL.revokeObjectURL(url);reject(new Error('Cannot decode the uploaded image. Try PNG or JPG.'));};image.src=url;});}
async function validate(file){if(!file||!file.size)throw new Error('Please choose an image.');if(file.size>16*1024*1024)throw new Error('Maximum image upload size is 16 MB.');const [w,h]=await imageSize(file);if(w*h>4000000||Math.max(w,h)>4000)throw new Error('For browser memory safety, use an image at most 4 megapixels and 4000 pixels on either side.');if(w<4||h<4)throw new Error('Please use an image at least 4 × 4 pixels.');}
async function openLab(){
 if(lab==='home')return;
 if(!/^lab[1-7]$/.test(lab)){status('Unknown laboratory activity. Choose a lab from the navigation.',true);return;}
 document.body.classList.remove('is-overview-page');document.body.classList.add('is-lab-page');
 document.querySelectorAll('[data-lab]').forEach(el=>el.classList.toggle('active',el.dataset.lab===lab));
 const label=document.querySelector(`.dropdown-item-link[data-lab="${lab}"] .dropdown-item-title`).textContent;
 document.querySelector('.dropdown-trigger-label').textContent=`Lab ${lab.slice(-1)}: ${label}`;
 status('Loading laboratory interface…');
 try{
  const source=await getText(`templates/${lab}.html`);
  for(const part of ['hero_kicker','hero_title','hero_subtitle']){const re=new RegExp(`{%\\s*block ${part}\\s*%}([\\s\\S]*?){%\\s*endblock\\s*%}`);const m=source.match(re);if(m)document.getElementById(part.replace('_','-')).innerHTML=m[1];}
  const start=source.indexOf('{% block content %}')+'{% block content %}'.length;
  const end=source.indexOf('{% if results %}',start);
  if(start<19||end<start)throw new Error('Original template format changed; the Pages adapter needs updating.');
  const formHTML=source.slice(start,end).replace(/{% if error %}[\s\S]*?{% endif %}/g,'').replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi,'');
  const template=source.slice(end).replace(/{%\s*endblock\s*%}\s*$/,'');
  content.innerHTML=formHTML;
  content.querySelectorAll('.photo-upload-zone').forEach(setupUpload);
  const form=content.querySelector('form');if(!form)throw new Error('Lab upload form not found.');
  if(lab==='lab6'){const el=form.querySelector('input[readonly]');if(el)el.value='ONNX Runtime Web · CPU/WASM';}
  const note=document.createElement('p');note.className='pages-note';note.textContent='Images are processed on this device. The first run downloads browser computation libraries (and YOLO weights for Lab 6). No image is uploaded to a server.';form.after(note);
  if(lab==='lab4')note.textContent+=' SURF and SIFT availability depends on the OpenCV build; the original detector fallback applies.';
  if(lab==='lab5')note.textContent+=' The original PCA routine uses synthetic faces and image transformations, not a real-world face dataset.';
  form.addEventListener('submit',async e=>{
   e.preventDefault();const button=form.querySelector('button[type=submit]');if(button.disabled)return;button.disabled=true;output.replaceChildren();status('Preparing image…');
   try{
    const fd=new FormData(form), first=fd.get('image'), second=fd.get('image2');await validate(first);if(second?.size)await validate(second);
    const params={};for(const [k,v] of fd)if(typeof v==='string')params[k]=v;
    let html;
    if(lab==='lab6'){
      const {detectYOLO}=await import('./pages-yolo.js');const {results,images}=await detectYOLO(first,params,status);
      html=await runWorker({kind:'render',template,results,images});
    }else{
      const primary=await first.arrayBuffer(), secondary=second?.size?await second.arrayBuffer():null;
      html=await runWorker({kind:'process',lab,template,params,primary,secondary},secondary?[primary,secondary]:[primary]);
    }
    output.innerHTML=html;status('Processing complete. Results are shown below.');
   }catch(err){status(`Processing failed: ${err.message||err}`,true);}finally{button.disabled=false;}
  });
  status('');
 }catch(err){status(err.message,true);}
}
openLab();

'use strict';
const CDN='https://cdn.jsdelivr.net/pyodide/v0.28.2/full/';
let engine, initializing;
const modules={lab1:'lab1_image_ops',lab2:'lab2_edge_ops',lab3:'lab3_hist_ops',lab4:'lab4_feature_ops',lab5:'lab5_pca_ops',lab7:'lab7_segmentation_ops'};
function tell(message){self.postMessage({type:'status',message});}
async function init(){if(engine)return engine;if(!initializing){initializing=(async()=>{tell('Loading browser Python runtime (first run may take a while)…');importScripts(CDN+'pyodide.js');const py=await loadPyodide({indexURL:CDN});await py.loadPackage('Jinja2');engine=py;return py;})().catch(e=>{initializing=null;throw e;});}return initializing;}
const renderCode=`
import json, os, base64
from jinja2 import Environment
req = json.loads(request_json)
results = req.get('results')
images = req.get('images', {})
if req['kind'] == 'process':
    import importlib.util, cv2, numpy as np
    folder = '/tmp/cv_pages_job'
    import shutil
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    # Source is the user's original repository file, loaded by the worker.
    spec = importlib.util.spec_from_file_location('cv_lab', '/tmp/cv_lab.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def prepare(src, dst):
        arr = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is None: raise ValueError('OpenCV could not decode this image. Try PNG or JPG.')
        if not cv2.imwrite(dst, arr): raise ValueError('Cannot prepare image.')
    primary = folder + '/input.png'
    prepare('/tmp/cv_primary', primary)
    secondary = None
    if req['has_secondary']:
        secondary = folder + '/input2.png'
        prepare('/tmp/cv_secondary', secondary)
    out = folder + '/outputs'
    params = req['params']
    lab = req['lab']
    args = {
       'lab1': [params.get('coord_x',50),params.get('coord_y',50),params.get('scale_percent',50)],
       'lab2': [params.get('blur_ksize',3),params.get('canny_thresh1',100),params.get('canny_thresh2',200)],
       'lab3': [params.get('clip_limit',2.0),params.get('tile_grid',8)],
       'lab4': [secondary,params.get('detector_name','ORB'),params.get('n_features',500)],
       'lab5': [params.get('n_components',50)],
       'lab7': [params.get('k_clusters',3),params.get('adaptive_block',11)],
    }[lab]
    results = getattr(mod,'process_'+lab)(primary,out,*args)
    if lab == 'lab5':
        # The original function incorrectly reports the max count as 90% if the threshold is never reached.
        if float(results['var_explained_total'].rstrip('%')) < 90:
            results['var_90_threshold'] = '90% not reached with the selected components'
    for name in os.listdir(out):
        with open(os.path.join(out,name),'rb') as f:
            images[name] = 'data:image/png;base64,' + base64.b64encode(f.read()).decode('ascii')
    shutil.rmtree(folder, ignore_errors=True)
    for temp in ('/tmp/cv_primary','/tmp/cv_secondary'):
        if os.path.exists(temp): os.remove(temp)
def url_for(endpoint, filename):
    return images.get(filename.rsplit('/',1)[-1], '')
html = Environment(autoescape=True).from_string(req['template']).render(results=results,url_for=url_for)
html
`;
self.onmessage=async ({data:m})=>{
 try{
  const py=await init();
  const req={kind:m.kind,template:m.template};
  if(m.kind==='process'){
    tell('Loading OpenCV and required scientific libraries…');
    const packages=['opencv-python','numpy'];if(['lab3','lab5'].includes(m.lab))packages.push('matplotlib');if(m.lab==='lab5')packages.push('scikit-learn');
    await py.loadPackage(packages);
    const path=modules[m.lab];if(!path)throw Error('Unknown lab');const resp=await fetch(`labs/${path}.py`);if(!resp.ok)throw Error(`Original algorithm file ${path}.py is missing`);
    py.FS.writeFile('/tmp/cv_lab.py',await resp.text());py.FS.writeFile('/tmp/cv_primary',new Uint8Array(m.primary));if(m.secondary)py.FS.writeFile('/tmp/cv_secondary',new Uint8Array(m.secondary));
    Object.assign(req,{lab:m.lab,params:m.params,has_secondary:!!m.secondary});
    tell('Running original image-processing algorithm in your browser…');
  }else Object.assign(req,{results:m.results,images:m.images});
  py.globals.set('request_json',JSON.stringify(req));
  let html=await py.runPythonAsync(renderCode);self.postMessage({type:'result',html});
 }catch(e){self.postMessage({type:'error',message:String(e.message||e).slice(-2500)});}
};

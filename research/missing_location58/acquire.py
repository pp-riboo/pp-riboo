"""Pin additional real photographs and evaluation-only geometry from the authors."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE.parent
TREE = json.loads((R/'external_v18/source/PIXIE-dataset-tree.json').read_text('utf-8'))
INDEX = {e['path']:e for e in TREE['tree'] if e['type']=='blob'}
def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')

def select():
    used=set()
    for d in R.iterdir():
        if not d.is_dir() or d==HERE: continue
        for pattern in ('*acquisition*.json','*selection*.json','source/*acquisition*.json','source/*selection*.json','external-plan.json','external-manifest.json'):
            for file in d.glob(pattern):
                used.update(re.findall(r'IMG_\d+\.JPG',file.read_text(encoding='utf-8'),re.I))
    names=[p for p in INDEX if '/data/' in p and p.lower().endswith('.jpg') and Path(p).name.upper() not in {s.upper() for s in used}]
    rows=[]
    for model in ('model1','model2','model3','model4'):
        group=[p for p in names if f'/{model}/' in p]
        scenarios=sorted({p.split('/')[3] for p in group if 'assembly_mistake' in p and 'clutter' not in p})[:2]
        def rank(p):return hashlib.sha256(('missing58/'+p).encode()).hexdigest()
        for scenario in [*scenarios,'normal']:
            candidates=[p for p in group if (p.split('/')[3].startswith('color') if scenario=='normal' else p.split('/')[3]==scenario)]
            for p in sorted(candidates,key=rank)[:2 if scenario=='normal' else 3]:
                state=p.split('/')[3]
                gt=p.replace('/data/','/gt/').rsplit('/',1)[0]
                rows.append(dict(model=model,state=state,abnormal=scenario!='normal',source=p,pose=gt+'/'+Path(p).stem+'.json',camera=gt+'/camera_calibration.json',mesh=gt+'/model.obj',canonical=f'dataset/{model}/{model}.obj'))
    write(HERE/'external-plan.json',dict(commit=TREE['sha'],excluded_filenames=len(used),rows=rows))

def fetch(p):
    e=INDEX[p]; suffix=Path(p).suffix.lower(); name=e['sha']+( '.png' if suffix=='.jpg' else suffix)
    dest=HERE/'public'/name
    local=R/'external_v18/public/pixie'/p
    def digest(blob):return hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()
    data=local.read_bytes() if local.is_file() else b''
    if digest(data)!=e['sha']:
        url='https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/'+TREE['sha']+'/'+p
        with urlopen(Request(url,headers={'User-Agent':'assembly-research'}),timeout=45) as res:data=res.read(e['size']+1)
    assert len(data)==e['size'] and digest(data)==e['sha'],p
    original_shape=None
    if suffix=='.jpg':
        with Image.open(io.BytesIO(data)) as im:
            # Calibration and projections use original raster orientation; the authors rotate pixels in-camera.
            im=im.convert('RGB');original_shape=list(im.size);im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            Image.frombytes('RGB',im.size,im.tobytes()).save(dest)
        with Image.open(dest) as im: assert not im.getexif()
    else:dest.write_bytes(data)
    return dict(upstream=p,path='public/'+name,git_blob=e['sha'],sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),original_size=original_shape)

if __name__=='__main__':
    if not (HERE/'external-plan.json').is_file():select()
    if 'fetch' in sys.argv:
        rows=json.loads((HERE/'external-plan.json').read_text('utf-8'))['rows']; paths=sorted({r[k] for r in rows for k in ('source','pose','camera','mesh','canonical')})
        (HERE/'public').mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as pool: files=list(pool.map(fetch,paths))
        write(HERE/'acquisition.json',dict(commit=TREE['sha'],files=files)); print(len(rows),'photos,',len(files),'files')

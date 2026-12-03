"""Local GPU training, no external experiment service. Test is opened only after freeze."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import sys,json,time,hashlib,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageEnhance,ImageFilter
from io import BytesIO
from core import ROOT,encoder,encode_image,Net
AREA=Path(__file__).resolve().parent;OUT=AREA/'results';CACHE=AREA/'features'
OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(split):return [r for r in read(AREA/'render-records.json')['records'] if r['split']==split]
def prepare(split):
    path=CACHE/(split+'.pt')
    if path.exists():return torch.load(path,weights_only=True)
    enc=encoder('cuda');xs=[];ys=[];masks=[];parts=[];ids=[];fractions=[];boxes=[]
    asset=read(ROOT/'unity/Assets/Yaneodo/Resources/Lego/car-step-21.json');part_ids=[p['id'] for p in asset['parts']]
    for i,r in enumerate(records(split)):
        im=Image.open(AREA/r['image']).convert('RGB');normal=Image.open(AREA/r['normal']).convert('RGB')
        diff=np.abs(np.array(im).astype(float)-np.array(normal).astype(float)).max(2)>12;fraction=float(diff.mean())
        visible=r['kind']!='normal' and fraction>.001
        if split in ('train','dev') and r['kind']!='normal' and not visible:continue
        repeats=(8 if r['kind']=='normal' else 2) if split=='train' else 1
        for aug in range(repeats):
            photo=im.copy()
            if aug:
                rng=random.Random(34000+i*13+aug);photo=ImageEnhance.Brightness(photo).enhance(rng.uniform(.65,1.3));photo=ImageEnhance.Color(photo).enhance(rng.uniform(.6,1.3));photo=ImageEnhance.Contrast(photo).enhance(rng.uniform(.8,1.2));photo=photo.filter(ImageFilter.GaussianBlur(rng.uniform(0,.6)))
            b=BytesIO();photo.save(b,format='JPEG',quality=75 if aug else 95);photo=Image.open(BytesIO(b.getvalue())).convert('RGB');b=BytesIO();photo.save(b,format='JPEG',quality=92);photo=Image.open(BytesIO(b.getvalue())).convert('RGB');q=encode_image(enc,photo,'cuda');x0,y0,x1,y1=q['box'];mask=F.adaptive_max_pool2d(torch.from_numpy(diff[y0:y1,x0:x1].copy()).float()[None,None],(40,40))[0]
            xs.append(q['features']);ys.append(int(visible));parts.append(part_ids.index(r['missing_ids'][0]) if visible else -1);masks.append(mask);ids.append(r['id']+f'-a{aug}');fractions.append(fraction);boxes.append(q['box'])
        if i%132==0:print('FEATURES',split,i,flush=True)
    data=dict(x=torch.stack(xs),y=torch.tensor(ys),mask=torch.stack(masks),part=torch.tensor(parts),ids=ids,fractions=fractions,boxes=boxes)
    torch.save(data,path);return data

if __name__=='__main__':prepare(sys.argv[1])

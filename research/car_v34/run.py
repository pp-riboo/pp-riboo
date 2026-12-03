"""Local GPU training, no external experiment service. Test is opened only after freeze."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import sys,json,time,hashlib,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageEnhance,ImageFilter
from core import ROOT,encoder,encode_image,Net
AREA=Path(__file__).resolve().parent;OUT=AREA/'results';CACHE=AREA/'cache'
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
            q=encode_image(enc,photo,'cuda');x0,y0,x1,y1=q['box'];mask=F.adaptive_max_pool2d(torch.from_numpy(diff[y0:y1,x0:x1].copy()).float()[None,None],(40,40))[0]
            xs.append(q['features']);ys.append(int(visible));parts.append(part_ids.index(r['missing_ids'][0]) if visible else -1);masks.append(mask);ids.append(r['id']+f'-a{aug}');fractions.append(fraction);boxes.append(q['box'])
        if i%132==0:print('FEATURES',split,i,flush=True)
    data=dict(x=torch.stack(xs),y=torch.tensor(ys),mask=torch.stack(masks),part=torch.tensor(parts),ids=ids,fractions=fractions,boxes=boxes)
    torch.save(data,path);return data
@torch.no_grad()
def score(net,d):
    net.eval();p=[];m=[];parts=[]
    for batch in torch.arange(len(d['y'])).split(48):
        a,b,c=net(d['x'][batch].cuda());p.append(a.sigmoid().cpu());m.append(b.sigmoid().cpu());parts.append(c.softmax(1).cpu())
    return torch.cat(p),torch.cat(m),torch.cat(parts)
def calibrate(p,d):
    # Explicit costs and zero observed wrong acceptance on development, never test.
    normal=[t for t in np.linspace(.001,.499,100) if int(((p<=t)&(d['y']==1)).sum())==0]
    missing=[t for t in np.linspace(.501,.999,100) if int(((p>=t)&(d['y']==0)).sum())==0]
    return {'normal_max':float(max(normal)) if normal else -1.,'missing_min':float(min(missing)) if missing else 1.01}
def train():
    assert torch.cuda.is_available() and not (OUT/'frozen.json').exists()
    protocol=read(AREA/'protocol.json');torch.manual_seed(protocol['seed']);np.random.seed(protocol['seed']);random.seed(protocol['seed'])
    tr=prepare('train');dv=prepare('dev');net=Net().cuda();initial={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.002)
    start=time.monotonic();best=-1e9;history=[];steps=0;maxgrad=0
    normal=torch.where(tr['y']==0)[0];missing=torch.where(tr['y']==1)[0]
    for epoch in range(protocol['epochs']):
        net.train();order=missing[torch.randperm(len(missing))];losses=[]
        for ix in order.split(24):
            ni=normal[torch.randint(len(normal),(len(ix),))];ix=torch.cat([ix,ni]);x=tr['x'][ix].cuda();y=tr['y'][ix].cuda().float();target=tr['mask'][ix].cuda();part=tr['part'][ix].cuda()
            a,b,c=net(x);bce=F.binary_cross_entropy_with_logits(b,target,reduction='none');pos=(bce*target).sum()/target.sum().clamp_min(1);neg=(bce*(1-target)).mean()
            loss=F.binary_cross_entropy_with_logits(a,y)+.25*(pos+neg)+.15*F.cross_entropy(c,part,ignore_index=-1)
            opt.zero_grad();loss.backward();maxgrad=max(maxgrad,float(torch.nn.utils.clip_grad_norm_(net.parameters(),5)));opt.step();steps+=1;losses.append(float(loss))
        p,m,parts=score(net,dv);th=calibrate(p,dv);nc=float((p[dv['y']==0]<=th['normal_max']).float().mean());mc=float((p[dv['y']==1]>=th['missing_min']).float().mean());bce=float(F.binary_cross_entropy(p,dv['y'].float()));criterion=.5*(nc+mc)-.05*bce
        history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),dev_normal_coverage=nc,dev_missing_coverage=mc,dev_bce=bce,selection=criterion))
        if criterion>best:best=criterion;torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},epoch=epoch+1),OUT/'head.pt')
        print('EPOCH',epoch+1,'normal',round(nc,3),'missing',round(mc,3),flush=True)
    saved=torch.load(OUT/'head.pt',weights_only=True);net.load_state_dict(saved['state']);p,m,parts=score(net,dv);th=calibrate(p,dv)
    # Keep part identity advisory until independent validation; no guessed repair binding.
    desc=F.normalize(F.adaptive_avg_pool2d(tr['x'].float(),(2,2)).flatten(1),dim=1);torch.save(dict(descriptors=desc),OUT/'support.pt')
    dd=F.normalize(F.adaptive_avg_pool2d(dv['x'].float(),(2,2)).flatten(1),dim=1);distance=1-(dd@desc.T).max(1).values
    proof=dict(device=torch.cuda.get_device_name(0),trainable_parameters=sum(p.numel() for p in net.parameters()),encoder_frozen=True,optimizer_steps=steps,nonzero_gradient=maxgrad>0,changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in net.state_dict().items()),seconds=round(time.monotonic()-start,2))
    write(OUT/'history.json',history);write(OUT/'training-proof.json',proof)
    write(OUT/'frozen.json',dict(model_version='car-v34-guard',data_version='car-single-part-omissions-1',core_sha256=sha(AREA/'core.py'),checkpoint_sha256=sha(OUT/'head.pt'),support_sha256=sha(OUT/'support.pt'),protocol_sha256=sha(AREA/'protocol.json'),thresholds=th,ood_max=float(torch.quantile(distance,.99)+.01),selected_epoch=saved['epoch'],test_used_for_selection=False,real_photo_approval_validated=False,part_identity_validated=False))
    print('FROZEN',proof,th,flush=True)
if __name__=='__main__':
    sys.excepthook=lambda t,v,b:print('Car34 stopped:',t.__name__,str(v)[:200])
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='prepare':prepare(sys.argv[2])

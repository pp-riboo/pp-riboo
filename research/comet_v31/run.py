"""GPU fit and development calibration; independent test is a separate command."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from pathlib import Path
import json,hashlib,random,time,sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageEnhance,ImageFilter,ImageChops
from core import encoder,base,Net,ROOT
AREA=Path(__file__).resolve().parent;OUT=AREA/'results';CACHE=AREA/'cache'
OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):p.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')

def records(split):return [r for r in read(AREA/'render-records.json')['records'] if r['split']==split]

def prepare(split):
    dest=CACHE/(split+'.pt')
    if dest.exists():return torch.load(dest,weights_only=True)
    enc=encoder('cuda');xs=[];masks=[];labels=[];stages=[];ids=[];notes=[]
    for i,r in enumerate(records(split)):
        with Image.open(AREA/r['image']) as im:im=im.convert('RGB')
        with Image.open(AREA/r['normal']) as normal:normal=normal.convert('RGB')
        diff=np.max(np.abs(np.array(im).astype(float)-np.array(normal).astype(float)),2)>12
        fraction=float(diff.mean())
        # Invisible omissions cannot be learned from a single view. Keep them in
        # test as a separate blindness audit, not contradictory normal training.
        if split in ('train','dev') and r['kind']!='normal' and fraction<=.001:continue
        label=0 if r['kind']=='normal' else 1 if r['kind']=='target' and r['step_id']!='comet-01' and fraction>.001 else 2
        # Images whose removed parts are invisible are deliberately held, never called a visible error.
        for aug in range(2 if split=='train' else 1):
            photo=im.copy()
            if aug:
                rng=random.Random(3101+i);photo=ImageEnhance.Brightness(photo).enhance(rng.uniform(.65,1.25));photo=ImageEnhance.Color(photo).enhance(rng.uniform(.65,1.15));photo=photo.filter(ImageFilter.GaussianBlur(rng.uniform(0,.75)))
            item=base.encode_image(enc,photo,'cuda');x0,y0,x1,y1=item['box']
            mask=F.adaptive_max_pool2d(torch.tensor(diff[y0:y1,x0:x1].copy()).float()[None,None],(40,40))[0]
            xs.append(item['features']);masks.append(mask if label==1 else torch.zeros_like(mask));labels.append(label);stages.append(int(r['step_id'][-2:])-1);ids.append(r['id']+('-aug' if aug else ''));notes.append({'box':item['box'],'visible_difference':fraction})
        if i%100==0:print('Features',split,i,flush=True)
    d=dict(x=torch.stack(xs),mask=torch.stack(masks),y=torch.tensor(labels),stage=torch.tensor(stages),ids=ids,notes=notes)
    torch.save(d,dest);del enc;torch.cuda.empty_cache();return d

@torch.no_grad()
def scores(net,data):
    net.eval();p=[];m=[]
    for i in range(0,len(data['y']),32):
        logits,mask=net(data['x'][i:i+32].cuda().float(),data['stage'][i:i+32].cuda());p.append(logits.softmax(1).cpu());m.append(mask.sigmoid().cpu())
    return torch.cat(p),torch.cat(m)

def calibration(p,d):
    result={}
    for stage in range(6):
        take=d['stage']==stage;truth=d['y'][take];probs=p[take];result[str(stage)]={}
        for cls in (0,1):
            candidates=[]
            for t in (.70,.75,.80,.85,.90,.93,.95,.97,.98,.99,.995,1.01):
                chosen=(probs.argmax(1)==cls)&(probs[:,cls]>=t)
                wrong=int((chosen&(truth!=cls)).sum());good=int((chosen&(truth==cls)).sum())
                if wrong==0:candidates.append((good,-t,t))
            _,_,threshold=max(candidates);result[str(stage)][str(cls)]=threshold
    return result

def train():
    assert torch.cuda.is_available();assert not (OUT/'frozen.json').exists(),'Do not overwrite a frozen experiment'
    protocol=read(AREA/'protocol.json');random.seed(protocol['seed']);np.random.seed(protocol['seed']);torch.manual_seed(protocol['seed']);torch.cuda.manual_seed_all(protocol['seed'])
    train=prepare('train');dev=prepare('dev');net=Net().cuda();initial={k:v.clone().cpu() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=protocol['learning_rate'],weight_decay=.001)
    best=-float('inf');history=[];start=time.monotonic();steps=0;maxgrad=0
    # Normal/other classes dominate naturally; use inverse frequencies without test information.
    counts=torch.bincount(train['y'],minlength=3).float();weights=(counts.sum()/counts.clamp_min(1)).cuda();weights/=weights.mean()
    for epoch in range(protocol['epochs']):
        net.train();losses=[];order=torch.randperm(len(train['y']))
        for batch in order.split(protocol['batch_size']):
            x=train['x'][batch].cuda().float();y=train['y'][batch].cuda();stage=train['stage'][batch].cuda();target=train['mask'][batch].cuda()
            logits,mask=net(x,stage);bce=F.binary_cross_entropy_with_logits(mask,target,reduction='none');positive=(bce*target).sum()/target.sum().clamp_min(1);negative=(bce*(1-target)).mean()
            loss=F.cross_entropy(logits,y,weight=weights)+.25*(positive+negative)
            opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5);maxgrad=max(maxgrad,float(grad));opt.step();steps+=1;losses.append(float(loss))
        p,m=scores(net,dev);pred=p.argmax(1);acc=[float((pred[dev['y']==c]==c).float().mean()) for c in range(3)];seg=float(F.binary_cross_entropy(m,dev['mask']));criterion=sum(acc)/3-.05*seg
        row=dict(epoch=epoch+1,loss=float(np.mean(losses)),dev_class_accuracy=acc,dev_selection_score=criterion);history.append(row)
        if criterion>best:
            best=criterion;torch.save(dict(state={k:v.cpu() for k,v in net.state_dict().items()},epoch=epoch+1),OUT/'head.pt')
        print('Epoch',epoch+1,'dev',round(criterion,4),'accuracy',[round(v,3) for v in acc],flush=True)
    selected=torch.load(OUT/'head.pt',weights_only=True);net.load_state_dict(selected['state']);p,m=scores(net,dev);thresholds=calibration(p,dev)
    # Distance is a coarse OOD guard; it does not certify photographic domain transfer.
    descriptors=F.normalize(F.adaptive_avg_pool2d(train['x'].float(),(2,2)).flatten(1),dim=1)
    torch.save(dict(descriptors=descriptors,stages=train['stage']),OUT/'support.pt')
    dv=F.normalize(F.adaptive_avg_pool2d(dev['x'].float(),(2,2)).flatten(1),dim=1);distance={}
    for s in range(6):
        d=1-(dv[dev['stage']==s]@descriptors[train['stage']==s].T).max(1).values;distance[str(s)]=float(torch.quantile(d,.99)+.01)
    write(OUT/'history.json',history)
    proof=dict(device=torch.cuda.get_device_name(0),trainable_parameters=sum(p.numel() for p in net.parameters()),encoder_frozen=True,optimizer_steps=steps,nonzero_gradient=maxgrad>0,changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in net.state_dict().items()),seconds=round(time.monotonic()-start,2))
    write(OUT/'training-proof.json',proof)
    write(OUT/'frozen.json',dict(model_version='comet-v31',data_version='comet-omr-multiview-1',checkpoint_sha256=sha(OUT/'head.pt'),support_sha256=sha(OUT/'support.pt'),core_sha256=sha(AREA/'core.py'),encoder_sha256=sha(ROOT/'research/lego_mad_v2/weights/resnet18-f37072fd.pth'),thresholds=thresholds,ood_distance=distance,selected_epoch=selected['epoch'],protocol_sha256=sha(AREA/'protocol.json'),real_photo_approval_validated=False,test_used_for_selection=False))
    print('FROZEN',proof,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='prepare':prepare(sys.argv[2])

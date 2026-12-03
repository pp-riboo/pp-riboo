import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from pathlib import Path
import torch,numpy as np,json,time,hashlib,sys
import torch.nn.functional as F
from core import ROOT,Net,residual
AREA=Path(__file__).resolve().parent;OUT=AREA/'results';CACHE=AREA/'cache'
OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(split):
    path=CACHE/(split+'.pt')
    if path.exists():return torch.load(path,weights_only=True)
    tr=torch.load(ROOT/'research/car_v36/features/train.pt',weights_only=True)
    ni=[i for i,id in enumerate(tr['ids']) if id.endswith('--1-a0')];bank=tr['x'][ni].clone();names=[tr['ids'][i].rsplit('--1-a0',1)[0] for i in ni];del tr
    if split=='train':torch.save(dict(features=bank,view_ids=names),OUT/'normal-bank.pt')
    d=torch.load(ROOT/f'research/car_v36/features/{split}.pt',weights_only=True);xs=[];distances=[]
    for i,f in enumerate(d['x']):
        own=d['ids'][i].split('-v',1)[1].split('-',1)[0];refs=bank[[j for j,n in enumerate(names) if not(split=='train' and n==f'train-v{own}')]]
        x,note=residual(f,refs,'cuda');xs.append(x.half());distances.append(note['nearest_view_distance'])
        if i%200==0:print('RESIDUAL',split,i,flush=True)
    d['x']=torch.stack(xs);d['distances']=distances;torch.save(d,path);return d
@torch.no_grad()
def scores(net,d):
    net.eval();p=[];m=[]
    for ids in torch.arange(len(d['y'])).split(64):
        a,b=net(d['x'][ids].cuda().float());p.append(a.sigmoid().cpu());m.append(b.sigmoid().cpu())
    return torch.cat(p),torch.cat(m)
def calibrate(p,d):
    n=[t for t in np.linspace(.001,.499,100) if not ((p<=t)&(d['y']==1)).any()]
    e=[t for t in np.linspace(.501,.999,100) if not ((p>=t)&(d['y']==0)).any()]
    return dict(normal_max=float(max(n)) if n else -1,missing_min=float(min(e)) if e else 1.01)
def train():
    assert torch.cuda.is_available() and not (OUT/'frozen.json').exists();torch.manual_seed(3601)
    tr=prepare('train');dv=prepare('dev');net=Net().cuda();net.load_state_dict(torch.load(ROOT/'research/car_v35/results/head.pt',weights_only=True)['state']);initial={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.002)
    best=-1e9;history=[];steps=0;start=time.monotonic();normal=torch.where(tr['y']==0)[0];missing=torch.where(tr['y']==1)[0]
    for epoch in range(60):
        net.train();losses=[]
        for ix in missing[torch.randperm(len(missing))].split(32):
            ix=torch.cat([ix,normal[torch.randint(len(normal),(len(ix),))]]);y=tr['y'][ix].cuda().float();mask=tr['mask'][ix].cuda();a,b=net(tr['x'][ix].cuda().float())
            bce=F.binary_cross_entropy_with_logits(b,mask,reduction='none');pos=(bce*mask).sum()/mask.sum().clamp_min(1);neg=(bce*(1-mask)).mean()
            loss=F.binary_cross_entropy_with_logits(a,y)+.4*(pos+neg);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();steps+=1;losses.append(float(loss))
        p,m=scores(net,dv);th=calibrate(p,dv);nc=float((p[dv['y']==0]<=th['normal_max']).float().mean());mc=float((p[dv['y']==1]>=th['missing_min']).float().mean());bce=float(F.binary_cross_entropy(p,dv['y'].float()));criterion=.5*(nc+mc)-.05*bce
        history.append(dict(epoch=epoch+1,dev_normal_coverage=nc,dev_missing_coverage=mc,dev_bce=bce,loss=float(np.mean(losses))))
        if criterion>best:best=criterion;torch.save(dict(state={k:v.cpu() for k,v in net.state_dict().items()},epoch=epoch+1),OUT/'head.pt')
        if epoch%5==0:print('EPOCH',epoch+1,round(nc,3),round(mc,3),flush=True)
    selected=torch.load(OUT/'head.pt',weights_only=True);net.load_state_dict(selected['state']);p,m=scores(net,dv);th=calibrate(p,dv)
    proof=dict(device=torch.cuda.get_device_name(0),encoder_frozen=True,parent_model='car-v35-residual-guard',parent_checkpoint_sha256=sha(ROOT/'research/car_v35/results/head.pt'),trainable_parameters=sum(p.numel() for p in net.parameters()),optimizer_steps=steps,changed_tensors=sum(not torch.equal(initial[k],v.cpu()) for k,v in net.state_dict().items()),seconds=round(time.monotonic()-start,2))
    write(OUT/'history.json',history);write(OUT/'training-proof.json',proof)
    write(OUT/'frozen.json',dict(model_version='car-v36-upload-guard',data_version='car-perspective-errors-jpeg-1',core_sha256=sha(AREA/'core.py'),checkpoint_sha256=sha(OUT/'head.pt'),bank_sha256=sha(OUT/'normal-bank.pt'),protocol_sha256=sha(AREA/'protocol.json'),thresholds=th,ood_max=float(np.quantile(dv['distances'],.99)+.015),selected_epoch=selected['epoch'],real_photo_approval_validated=False,test_used_for_selection=False,part_identity_validated=False))
    print('FROZEN',proof,th,flush=True)
if __name__=='__main__':
    sys.excepthook=lambda t,v,b:print('Car35 stopped:',t.__name__,str(v)[:200])
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='prepare':prepare(sys.argv[2])

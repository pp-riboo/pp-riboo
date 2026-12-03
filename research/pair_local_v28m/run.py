"""Frozen experiment: train/dev selection only; descriptive reused-test comparison."""
import os,sys,json,hashlib,time,random
os.environ.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
from core import Net,pair,tensor,SIZE
ROOT=Path(__file__).resolve().parents[2];AREA=Path(__file__).resolve().parent;OUT=AREA/'results'
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def seed():torch.manual_seed(2801);np.random.seed(2801);random.seed(2801)
def metrics(y,s,t):
    y=np.asarray(y).astype(bool);s=np.asarray(s);p=s>=t;tp=int((y&p).sum());fp=int((~y&p).sum());pos=s[y];neg=s[~y]
    return dict(missing=int(y.sum()),normal=int((~y).sum()),hits=tp,false_alarms=fp,recall=tp/max(1,int(y.sum())),fpr=fp/max(1,int((~y).sum())),f2=5*tp/max(1,5*tp+4*int((y&~p).sum())+fp),auc=float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()))
def threshold(y,s):
    choices=[]
    for t in [0.,*sorted(set(s)),1.000001]:
        m=metrics(y,s,t)
        if m['fpr']<=.2:choices.append(((m['f2'],-m['fpr'],t),t,m))
    return max(choices)[1:]
def prepare():
    assert not (AREA/'protocol.json').exists(),'Preserve existing protocol'
    rows=read(ROOT/'research/omr_error_v27/records.json');write(AREA/'records.json',rows)
    write(AREA/'protocol.json',dict(seed=2801,epochs=30,steps_per_epoch=30,batch_real=8,batch_synthetic=4,
        arms=['real_local','mixed_local'],selection='real Unicorn dev F2 under FPR<=0.2; identical for both arms',
        mask='binary occupancy preserved at80',classification='real data only; synthetic contributes 0.15 auxiliary segmentation loss',
        real_test='Pig/Elephant prior benchmark reused; no new independent accuracy claim',
        test_labels_for_tuning=False,source_hashes={p.name:sha(p) for p in [AREA/'run.py',AREA/'core.py']},records_sha256=sha(AREA/'records.json')))
    print('Protocol frozen',flush=True)
def load(rows):
    cache=ROOT/'research/pair_local_v28/cache';cache.mkdir(exist_ok=True);digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest();file=cache/(digest+'.pt')
    if file.exists():return torch.load(file,weights_only=True)
    q=[];r=[];a=[];m=[];notes=[];boxes=[]
    for row in rows:
        assert sha(ROOT/row['image'])==row['sha256']
        with Image.open(ROOT/row['image']) as im,Image.open(ROOT/row['reference']) as ref:qi,ri,ai,b,note=pair(im,ref)
        q.append(tensor(qi));r.append(tensor(ri));a.append(tensor(ai));boxes.append(b);notes.append(note)
        if row['mask']:
            with Image.open(ROOT/row['mask']) as im:
                mask=np.array(im.convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
            x0,y0,x1,y1=b;mask=torch.tensor(mask[y0:y1,x0:x1].copy(),dtype=torch.float32)[None,None];mask=F.adaptive_max_pool2d(mask,(80,80))[0]
        else:mask=torch.zeros(1,80,80)
        m.append(mask)
    result=dict(q=torch.stack(q),r=torch.stack(r),a=torch.stack(a),m=torch.stack(m),y=torch.tensor([row['label'] for row in rows]).float(),notes=notes,boxes=boxes)
    torch.save(result,file);return result
def batch(data,n):
    ids=[]
    for label in (0,1):
        choices=torch.where(data['y']==label)[0];ids.extend(choices[torch.randint(len(choices),(n//2,))].tolist())
    q,r,a,m,y=[data[k][ids].cuda() for k in ('q','r','a','m','y')]
    # Same reference exposure for original and aligned streams.
    fq=torch.empty(n,1,1,1,device='cuda').uniform_(.9,1.1);fr=torch.empty_like(fq).uniform_(.9,1.1)
    return (q.float()*fq).clamp(0,255),(r.float()*fr).clamp(0,255),(a.float()*fr).clamp(0,255),m,y
def segloss(pred,truth):
    # Normalize positive and negative terms separately so tiny missing parts are not swamped.
    loss=F.binary_cross_entropy_with_logits(pred,truth,reduction='none');pos=truth.sum((1,2,3));neg=(1-truth).sum((1,2,3))
    return (((loss*truth).sum((1,2,3))/pos.clamp_min(1))+(loss*(1-truth)).sum((1,2,3))/neg.clamp_min(1)).mean()
@torch.no_grad()
def infer(model,data,align=True):
    model.eval();scores=[];maps=[]
    for i in range(0,len(data['y']),8):
        q,r,a=[data[k][i:i+8].cuda() for k in ('q','r','a')];logit,mask=model(q,r,a if align else r)
        scores.extend(logit.sigmoid().cpu().tolist());maps.append(mask.sigmoid().cpu())
    return scores,torch.cat(maps)
def train():
    assert torch.cuda.is_available();p=read(AREA/'protocol.json');assert not (OUT/'frozen.json').exists()
    assert all(sha(AREA/f)==h for f,h in p['source_hashes'].items());assert sha(AREA/'records.json')==p['records_sha256']
    rows=read(AREA/'records.json');real=load([r for r in rows if r['split']=='train' and r['source']=='public_real_MAD']);syn=load([r for r in rows if r['split']=='train' and r['source']=='synthetic_omr']);dev=load([r for r in rows if r['split']=='dev' and r['source']=='public_real_MAD'])
    seed();initial=Net();weights=next((ROOT/'research/torch-cache').rglob('mobilenet_v3_small-047dcff4.pth'));pre=torch.load(weights,weights_only=True)
    initial.features.load_state_dict({k[len('features.'):]:v for k,v in pre.items() if k.startswith('features.') and int(k.split('.')[1])<4})
    init={k:v.clone() for k,v in initial.state_dict().items()};proof={}
    for arm in p['arms']:
        seed();net=Net().cuda();net.load_state_dict(init);opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.01);best=None;history=[];start=time.monotonic();grad=False
        for epoch in range(p['epochs']):
            net.train()
            for layer in net.modules():
                if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
            for step in range(p['steps_per_epoch']):
                q,r,a,m,y=batch(real,8);logit,mask=net(q,r,a);loss=F.binary_cross_entropy_with_logits(logit,y)+.5*segloss(mask,m)
                if arm=='mixed_local':
                    sq,sr,sa,sm,sy=batch(syn,4);_,sp=net(sq,sr,sa);loss=loss+.15*segloss(sp,sm)
                opt.zero_grad();loss.backward();grad=grad or bool(net.features[0][0].weight.grad.abs().sum()>0);torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            scores,_=infer(net,dev);t,metric=threshold(dev['y'],scores);key=(metric['f2'],-metric['fpr'],metric['auc']);history.append(dict(epoch=epoch+1,loss=float(loss),threshold=t,development=metric))
            if best is None or key>best:
                best=key;chosen={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};selected=dict(epoch=epoch+1,threshold=t,development=metric)
            if (epoch+1)%5==0:print(arm,epoch+1,metric,flush=True)
        OUT.mkdir(exist_ok=True);torch.save(dict(state=chosen,**selected),OUT/(arm+'.pt'));write(OUT/(arm+'-history.json'),history)
        proof[arm]=dict(cuda=True,gpu=torch.cuda.get_device_name(0),optimizer_steps=p['epochs']*p['steps_per_epoch'],parameters=sum(v.numel() for v in net.parameters()),backbone_gradient=grad,changed_feature_tensors=sum(not torch.equal(init[k],v) for k,v in chosen.items() if k.startswith('features.')),seconds=round(time.monotonic()-start,2),**selected)
    write(OUT/'training-proof.json',proof);write(OUT/'frozen.json',dict(protocol=sha(AREA/'protocol.json'),records=sha(AREA/'records.json'),sources=p['source_hashes'],checkpoints={a:sha(OUT/(a+'.pt')) for a in p['arms']}))
    write(OUT/'preprocessing-development.json',dict(real_train_alignment_accepted=sum(n['accepted'] for n in real['notes']),real_train_count=len(real['y']),real_dev_alignment_accepted=sum(n['accepted'] for n in dev['notes']),real_dev_count=len(dev['y']),synthetic_train_empty_positive_masks=int(((syn['m'].flatten(1).sum(1)==0)&(syn['y']==1)).sum())))
def evaluate():
    lock=read(OUT/'frozen.json');assert not (OUT/'comparison.json').exists();assert all(sha(AREA/f)==h for f,h in lock['sources'].items())
    rows=read(AREA/'records.json');results={}
    for source in ('public_real_MAD','synthetic_omr'):
        sub=[r for r in rows if r['split']=='test' and r['source']==source];data=load(sub);results[source]={}
        for arm,h in lock['checkpoints'].items():
            assert sha(OUT/(arm+'.pt'))==h;ck=torch.load(OUT/(arm+'.pt'),weights_only=True);net=Net().cuda();net.load_state_dict(ck['state']);scores,maps=infer(net,data);metric=metrics(data['y'],scores,ck['threshold'])
            metric['per_category']={c:metrics([r['label'] for r in sub if r['category']==c],[s for r,s in zip(sub,scores) if r['category']==c],ck['threshold']) for c in sorted({r['category'] for r in sub})};results[source][arm]=metric
            write(OUT/(source+'-'+arm+'-predictions.json'),[dict(image=r['image'],label=r['label'],score=s,threshold=ck['threshold']) for r,s in zip(sub,scores)])
    results['v27_reference']=read(ROOT/'research/omr_error_v27/results/comparison.json');write(OUT/'comparison.json',results);print(json.dumps(results,indent=2))
if __name__=='__main__':{'prepare':prepare,'train':train,'evaluate':evaluate}[sys.argv[1]]()

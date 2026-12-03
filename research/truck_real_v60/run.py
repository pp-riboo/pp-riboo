"""Local normal/error pilot. Grouped exploratory holdout; no step/part claim."""
import argparse, copy, hashlib, json, os, random, sys, time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIVATE=HERE/'private'
sys.path.insert(0,str(HERE.parent/'part_shape58'))
from recognizer import foundation, prefix, LowRankProjection
sys.path.insert(0,str(HERE.parent/'truck_real_v59'))
from intake import object_crop

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    normals=read(PRIVATE/'normal-intake.json')
    # Coarse visual-state groups reviewed on contact sheets, NOT inferred manual steps.
    bounds=[(1,7),(8,19),(20,31),(32,51),(52,71),(72,78),(79,86),(87,95)]
    split={1:'train',2:'train',3:'train',4:'test',5:'train',6:'dev',7:'test',8:'test'}
    rows=[]
    for r in normals:
        n=int(r['id'][1:]);g=next(i+1 for i,(a,b) in enumerate(bounds) if a<=n<=b)
        rows.append(dict(id=r['id'],label=0,step=None,group=f'normal-state-{g}',split=split[g],file=r['file']))
    for r in read(HERE.parent/'truck_real_v59/private/manifest.json'):
        rows.append(dict(id=r['id'],label=1,step=r['step'],group=f'error-step-{r["step"]}',split=r['split'],file='../'+ '../truck_real_v59/private/'+r['file']))
    for r in rows: r['sha256']=sha(PRIVATE/r['file'])
    assert len({r['sha256'] for r in rows})==len(rows)
    write(PRIVATE/'manifest.json',rows)
    write(HERE/'protocol.json',dict(task='normal_vs_user_labelled_error',manual_step_mapping='normal photos unknown; no inferred stage labels',
        split='normal coarse visual-state groups; errors use v59 whole-step groups; same physical build/session, NOT independent acquisition',
        limitations=['cross-class step overlap cannot be excluded without normal step labels','v59 error holdout reused; only normal images are newly supplied','no identified missing part or automatic approval'],
        seeds=[6001,6002],epochs=45,learning_rate=.0005,threshold='development balanced accuracy, ties nearest 0.5',
        training='frozen DINOv2 prefix; train final-block attention LoRA rank8 and binary head; compare same-data frozen-backbone linear head',
        manifest_sha256=sha(PRIVATE/'manifest.json')))

def pixels(im,mode=0):
    im=im.convert('RGB')
    if mode==1: im=ImageEnhance.Brightness(im).enhance(.8)
    if mode==2: im=ImageEnhance.Color(im).enhance(.65)
    tile=ImageOps.contain(im,(156,156),Image.Resampling.LANCZOS)
    frame=Image.new('RGB',(168,168),(167,167,167));frame.paste(tile,((168-tile.width)//2,(168-tile.height)//2))
    return torch.from_numpy(np.asarray(frame).copy()).permute(2,0,1)

class Net(nn.Module):
    def __init__(self,base,tune):
        super().__init__();self.block=copy.deepcopy(base.blocks[-1]).requires_grad_(False);self.norm=copy.deepcopy(base.norm).requires_grad_(False)
        if tune:self.block.attn.qkv=LowRankProjection(self.block.attn.qkv)
        self.head=nn.Linear(768,1)
    def forward(self,x):
        z=self.norm(self.block(x.float()))
        return self.head(torch.cat((z[:,0],z[:,5:].mean(1)),1)).flatten()

def metrics(y,p,threshold):
    pred=p>=threshold;pos=y==1;neg=~pos
    tp=int((pred&pos).sum());fp=int((pred&neg).sum());tn=int((~pred&neg).sum());fn=int((~pred&pos).sum())
    return dict(tp=tp,fn=fn,tn=tn,fp=fp,recall=tp/max(1,int(pos.sum())),false_alarm=fp/max(1,int(neg.sum())),balanced_accuracy=.5*(tp/max(1,int(pos.sum()))+tn/max(1,int(neg.sum()))))

def fit():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);base=foundation('cuda'); rows=read(PRIVATE/'manifest.json');start=time.monotonic()
    cache=PRIVATE/'tokens.pt'
    if cache.exists(): tokens=torch.load(cache,weights_only=True)
    else:
        tensors=[]
        for i,r in enumerate(rows):
            with Image.open(PRIVATE/r['file']) as im: batch=torch.stack([pixels(im,m) for m in range(3)]).cuda()
            with torch.no_grad(): tensors.append(prefix(base,batch).half().cpu())
            if i%25==0:print('Encoded',i,flush=True)
        tokens=torch.stack(tensors);torch.save(tokens,cache)
    x=tokens.cuda();y=torch.tensor([r['label'] for r in rows],device='cuda').float()
    idx={s:torch.tensor([i for i,r in enumerate(rows) if r['split']==s],device='cuda') for s in ('train','dev','test')}
    all_models=[]
    for tune in (False,True):
        preds=[]
        for seed in (6001,6002):
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            net=Net(base,tune).cuda();params=[p for p in net.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.03)
            w=(1-y[idx['train']]).sum()/y[idx['train']].sum(); loss_first=None
            for epoch in range(45):
                net.train();order=idx['train'][torch.randperm(len(idx['train']),device='cuda')]
                for chunk in order.split(12):
                    mode=torch.randint(0,3,(len(chunk),),device='cuda')
                    loss=F.binary_cross_entropy_with_logits(net(x[chunk,mode]),y[chunk],pos_weight=w)
                    if loss_first is None:loss_first=float(loss.detach())
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
            net.eval()
            # Only development predictions are examined before the release is fixed.
            with torch.no_grad():dev=torch.cat([net(x[c,0]).sigmoid() for c in idx['dev'].split(12)]).cpu().numpy()
            name=f'{"lora" if tune else "frozen"}-{seed}.pt'
            torch.save(net.state_dict(),PRIVATE/name)
            preds.append(dev);all_models.append(dict(file=name,tune=tune,seed=seed,sha256=sha(PRIVATE/name),trainable_parameters=sum(p.numel() for p in params),first_loss=loss_first,last_loss=float(loss.detach())))
            print('Trained',name,'params',sum(p.numel() for p in params),flush=True)
        devp=np.mean(preds,0);dy=y[idx['dev']].cpu().numpy().astype(int)
        thresholds=np.linspace(.05,.95,91)
        threshold=max(thresholds,key=lambda t:(metrics(dy,devp,t)['balanced_accuracy'],-abs(t-.5)))
        write(PRIVATE/f'{"lora" if tune else "frozen"}-policy.json',dict(threshold=float(threshold),dev=metrics(dy,devp,threshold)))
    write(PRIVATE/'freeze.json',dict(models=all_models,protocol=sha(HERE/'protocol.json'),code=sha(HERE/'run.py'),manifest=sha(PRIVATE/'manifest.json'),device='cuda',seconds=round(time.monotonic()-start,2),automatic_approval=False))

def assess():
    base=foundation('cuda'); rows=read(PRIVATE/'manifest.json');lock=read(PRIVATE/'freeze.json')
    assert lock['code']==sha(HERE/'run.py') and lock['manifest']==sha(PRIVATE/'manifest.json')
    ids=[i for i,r in enumerate(rows) if r['split']=='test'];x=torch.load(PRIVATE/'tokens.pt',weights_only=True)[ids,0].cuda()
    y=np.array([rows[i]['label'] for i in ids]);results={};individual={}
    for kind in ('frozen','lora'):
        ps=[]
        for rec in lock['models']:
            if rec['file'].startswith(kind):
                assert sha(PRIVATE/rec['file'])==rec['sha256'];net=Net(base,rec['tune']).cuda().eval();net.load_state_dict(torch.load(PRIVATE/rec['file'],weights_only=True))
                with torch.no_grad():p=torch.cat([net(b).sigmoid() for b in x.split(12)]).cpu().numpy()
                ps.append(p)
        threshold=read(PRIVATE/f'{kind}-policy.json')['threshold'];p=np.mean(ps,0)
        results[kind]=dict(threshold=threshold,**metrics(y,p,threshold));individual[kind]=[dict(id=rows[i]['id'],label=int(a),error_probability=float(b)) for i,a,b in zip(ids,y,p)]
    write(PRIVATE/'evaluation.json',dict(summary=results,predictions=individual));print(json.dumps(results),flush=True)

def predict(image):
    lock=read(PRIVATE/'freeze.json')
    if lock['code']!=sha(HERE/'run.py'):raise RuntimeError('Inference code changed since freeze')
    base=foundation('cuda');crop,_=object_crop(image)
    with torch.no_grad():x=prefix(base,pixels(crop)[None].cuda())
    scores=[]
    for r in lock['models']:
        if not r['tune']:continue
        if sha(PRIVATE/r['file'])!=r['sha256']:raise RuntimeError('Weights changed')
        net=Net(base,True).cuda().eval();net.load_state_dict(torch.load(PRIVATE/r['file'],weights_only=True))
        with torch.no_grad():scores.append(float(net(x).sigmoid()[0]))
    return dict(source='model',model_version='truck-real-v60',model_key='truck31146-real-review',category='uncertain',
        error_score=sum(scores)/len(scores),score_kind='uncalibrated_binary_probability',
        reason='정상·오류 실사진으로 학습한 참고 점수입니다. 설명서 단계와 개별 부품은 확인되지 않아 조립 승인은 보류합니다.',
        can_advance=False,real_photo_validated=False,correction=None,bbox=None,part_matches=[])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','fit','assess','assist']);ap.add_argument('--image',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--key');args=ap.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='fit':fit()
    elif args.mode=='assess':assess()
    else:
        with Image.open(args.image) as im:result=predict(im)
        write(args.output,result)

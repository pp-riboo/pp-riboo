"""Frozen train/development-only selection. Existing held errors are never tuning data."""
import os,sys,json,hashlib,random,time
os.environ.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1',HF_HUB_DISABLE_TELEMETRY='1')
sys.excepthook=lambda t,v,b:print('v29 failed:',t.__name__,str(v).replace(os.environ.get('USERPROFILE','<none>'),'<local>')[:120])
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
from core import Encoder,Net,encode_image,residual,GRID,SIZE
ROOT=Path(__file__).resolve().parents[2];AREA=Path(__file__).resolve().parent;OUT=AREA/'results';CACHE=AREA/'cache'
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def prepare():
    assert not (AREA/'protocol.json').exists()
    old=read(ROOT/'research/image_v7/results/lego/records.json');rows=[];banks={}
    for c in sorted({r['category'] for r in old}):
        normals=[r for r in old if r['category']==c and r['role']=='fit']
        banks[c]=['research/'+r['path'].replace('\\','/') for r in normals]
    for r in read(ROOT/'research/pair_local_v28/records.json'):
        if r['source']=='public_real_MAD':rows.append({**r,'references':banks[r['category']]})
    acq=read(AREA/'source/acquisition.json')
    for r in acq['records']:
        r=dict(r);r['split']='test' if r['split']=='external' else r['split'];rows.append(r);banks[r['category']]=r['references']
    for r in rows:
        r['references']=[p for p in r['references'] if p!=r['image']]
        assert len(r['references'])>=3 and sha(ROOT/r['image'])==r['sha256']
    roles={};hashroles={}
    for r in rows:
        c=r['category'];assert c not in roles or roles[c]==r['split'];roles[c]=r['split']
        for p in [r['image'],*r['references']]:
            h=sha(ROOT/p);assert h not in hashroles or hashroles[h]==r['split'];hashroles[h]=r['split']
    write(AREA/'records.json',rows);write(AREA/'banks.json',banks)
    write(AREA/'protocol.json',dict(seed=2901,epochs=30,steps_per_epoch=40,arms=['single','multi'],reference_count={'single':1,'multi':3},
        encoder='Frozen ImageNet ResNet18 layers1/2/3; GPU trained spatial decoder and monotonic image aggregator. Not full backbone finetuning.',
        initialization='ImageNet checkpoint plus newly initialized decoder, no v8/v27/v28 weights inherited',
        train_categories=['Bird','Parrot','Scorpion'],dev_categories=['Unicorn'],held_categories=['Pig','Elephant'],
        selection='MAD dev F2 with FPR<=0.2 AND MobileBrick dev reference-consistency warning<=0.2, then lower FPR then AUROC; all selected checkpoints frozen before any test scoring',
        threshold='Bank-specific normal LOO standardized query score; no error labels in reference calibration; shared threshold selected on development',
        evidence='MAD held errors historical reuse; new MobileBrick frames on previously held sequences: no new independent error dataset or new independent objects',
        source_hashes={p.name:sha(p) for p in [AREA/'core.py',AREA/'run.py']},records_sha256=sha(AREA/'records.json'),banks_sha256=sha(AREA/'banks.json'),
        counts={s:{split:sum(r['source']==s and r['split']==split for r in rows) for split in ('train','dev','test')} for s in sorted({r['source'] for r in rows})},
        exact_cross_split_hash_overlap=0,automatic_approval=False,external_tracking=False,test_labels_for_tuning=False))
    print('Frozen protocol',read(AREA/'protocol.json')['counts'],flush=True)
class Features:
    def __init__(self):
        self.device='cuda' if torch.cuda.is_available() else 'cpu';self.enc=Encoder().to(self.device).eval()
        self.enc.backbone.load_state_dict(torch.load(ROOT/'research/lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True));self.items={};CACHE.mkdir(exist_ok=True)
    def image(self,path):
        if path not in self.items:
            p=ROOT/path;cache=CACHE/('image-'+sha(p)+'.pt')
            if cache.exists():item=torch.load(cache,weights_only=True)
            else:
                with Image.open(p) as im:item=encode_image(self.enc,im,self.device)
                torch.save(item,cache)
            self.items[path]=item
        return self.items[path]
    def pair(self,path,references,k):
        refs=[p for p in references if p!=path];assert refs
        digest=hashlib.sha256(json.dumps([path,refs,k,sha(AREA/'core.py')]).encode()).hexdigest();cache=CACHE/('pair-'+digest+'.pt')
        if cache.exists():return torch.load(cache,weights_only=True)
        x,note=residual(self.image(path),[self.image(p) for p in refs],k,self.device);obj=dict(x=x.half(),note=note,box=self.image(path)['box']);torch.save(obj,cache);return obj
    def dataset(self,rows,k):
        xs=[];ms=[];notes=[];boxes=[]
        for r in rows:
            o=self.pair(r['image'],r['references'],k);xs.append(o['x']);notes.append(o['note']);boxes.append(o['box'])
            if r['mask']:
                with Image.open(ROOT/r['mask']) as im:m=np.array(im.convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
                x0,y0,x1,y1=o['box'];mask=F.adaptive_max_pool2d(torch.tensor(m[y0:y1,x0:x1].copy()).float()[None,None],(GRID,GRID))[0]
            else:mask=torch.zeros(1,GRID,GRID)
            ms.append(mask)
        return dict(x=torch.stack(xs),mask=torch.stack(ms),y=torch.tensor([r['label'] for r in rows]).float(),notes=notes,boxes=boxes,categories=[r['category'] for r in rows])
    def calibration(self,banks,k):
        # Every normal calibrates against other normals only; never itself.
        return {c:torch.stack([self.pair(p,refs,k)['x'] for p in refs]) for c,refs in banks.items()}
def metrics(y,s,t):
    y=np.array(y,dtype=bool);s=np.array(s);p=s>=t;tp=int((y&p).sum());fp=int((~y&p).sum());pos=s[y];neg=s[~y]
    return dict(missing=int(y.sum()),normal=int((~y).sum()),hits=tp,false_alarms=fp,recall=tp/max(1,int(y.sum())),fpr=fp/max(1,int((~y).sum())),f2=5*tp/max(1,5*tp+4*int((y&~p).sum())+fp),auc=float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()) if len(pos) and len(neg) else None)
@torch.no_grad()
def raw_scores(net,x):
    net.eval();return torch.cat([net(b.to('cuda').float())[0].cpu() for b in x.split(32)]).numpy()
def calibration(net,cal):
    out={}
    for c,x in cal.items():
        s=raw_scores(net,x);out[c]=(float(np.median(s)),max(.25,float((np.quantile(s,.75)-np.quantile(s,.25))/1.349)))
    return out
def standardized(net,data,cal):
    scores=raw_scores(net,data['x']);return [float((s-cal[c][0])/cal[c][1]) for s,c in zip(scores,data['categories'])]
def choose(y,s,mb):
    candidates=[]
    for t in sorted(set(s+mb+[max(s+mb)+1])):
        m=metrics(y,s,t);fpr=sum(v>=t for v in mb)/max(1,len(mb))
        if m['fpr']<=.2 and fpr<=.2:candidates.append(((m['f2'],-m['fpr']-fpr,m['auc'],-t),t,m,fpr))
    return max(candidates,key=lambda x:x[0])[1:]
def train():
    assert torch.cuda.is_available();p=read(AREA/'protocol.json');assert not (OUT/'frozen.json').exists()
    assert all(sha(AREA/f)==h for f,h in p['source_hashes'].items());assert sha(AREA/'records.json')==p['records_sha256']
    rows=read(AREA/'records.json');tr=[r for r in rows if r['split']=='train'];dv=[r for r in rows if r['split']=='dev'];bank=read(AREA/'banks.json');bank={c:v for c,v in bank.items() if c in {r['category'] for r in tr+dv}}
    features=Features();proof={}
    for arm in p['arms']:
        k=p['reference_count'][arm];print('Preparing',arm,flush=True);data=features.dataset(tr,k);dev=features.dataset(dv,k);cal=features.calibration(bank,k)
        torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed']);net=Net().cuda();initial={n:v.detach().cpu().clone() for n,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.03)
        mad_pos=[i for i,r in enumerate(tr) if r['label']==1];mad_neg=[i for i,r in enumerate(tr) if r['label']==0 and r['source']=='public_real_MAD'];mb_neg=[i for i,r in enumerate(tr) if r['source']!='public_real_MAD']
        ids_mad=[i for i,r in enumerate(dv) if r['source']=='public_real_MAD'];ids_mb=[i for i,r in enumerate(dv) if r['source']!='public_real_MAD'];best=None;history=[];start=time.monotonic();grad=False
        for epoch in range(p['epochs']):
            net.train()
            for step in range(p['steps_per_epoch']):
                ids=random.choices(mad_pos,k=6)+random.choices(mad_neg,k=6)+random.choices(mb_neg,k=4);x=data['x'][ids].cuda().float();m=data['mask'][ids].cuda();y=data['y'][ids].cuda()
                logit,mask=net(x);lossmap=F.binary_cross_entropy_with_logits(mask,m,reduction='none');pos=(lossmap*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1);neg=(lossmap*(1-m)).mean((1,2,3))
                loss=F.binary_cross_entropy_with_logits(logit,y)+.5*(pos+neg).mean();opt.zero_grad();loss.backward();grad=grad or bool(net.segment[0].weight.grad.abs().sum()>0);torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            params=calibration(net,cal);s=standardized(net,dev,params);t,m,mfpr=choose([dv[i]['label'] for i in ids_mad],[s[i] for i in ids_mad],[s[i] for i in ids_mb]);key=(m['f2'],-m['fpr']-mfpr,m['auc'])
            history.append(dict(epoch=epoch+1,loss=float(loss.detach()),threshold=t,mad_dev=m,mobilebrick_dev_warning_rate=mfpr))
            if best is None or key>best:
                best=key;chosen={n:v.detach().cpu().clone() for n,v in net.state_dict().items()};selected=dict(epoch=epoch+1,threshold=t,mad_dev=m,mobilebrick_dev_warning_rate=mfpr,calibration=params)
            if (epoch+1)%5==0:print(arm,epoch+1,'dev',m['hits'],m['false_alarms'],'MB',mfpr,flush=True)
        OUT.mkdir(exist_ok=True);torch.save(dict(state=chosen,**selected),OUT/(arm+'.pt'));write(OUT/(arm+'-history.json'),history)
        proof[arm]=dict(cuda=True,gpu=torch.cuda.get_device_name(0),optimizer_steps=p['epochs']*p['steps_per_epoch'],trainable_parameters=sum(v.numel() for v in net.parameters()),nonzero_gradient=grad,changed_tensors=sum(not torch.equal(initial[n],v) for n,v in chosen.items()),encoder_frozen=True,seconds=round(time.monotonic()-start,2),**selected)
    selected=max(proof,key=lambda a:(proof[a]['mad_dev']['f2'],-proof[a]['mad_dev']['fpr']-proof[a]['mobilebrick_dev_warning_rate'],proof[a]['mad_dev']['auc']))
    write(OUT/'training-proof.json',proof);write(OUT/'frozen.json',dict(protocol_sha256=sha(AREA/'protocol.json'),records_sha256=sha(AREA/'records.json'),banks_sha256=sha(AREA/'banks.json'),source_hashes=p['source_hashes'],checkpoints={a:sha(OUT/(a+'.pt')) for a in p['arms']},selected_arm=selected,selection='Development only, before held evaluation'))
    print('FROZEN selected',selected,flush=True)
def evaluate():
    lock=read(OUT/'frozen.json');assert not (OUT/'evaluation.json').exists();assert all(sha(AREA/f)==h for f,h in lock['source_hashes'].items())
    rows=[r for r in read(AREA/'records.json') if r['split']=='test'];banks=read(AREA/'banks.json');banks={c:v for c,v in banks.items() if c in {r['category'] for r in rows}};features=Features();results={}
    for arm,h in lock['checkpoints'].items():
        assert sha(OUT/(arm+'.pt'))==h;ck=torch.load(OUT/(arm+'.pt'),weights_only=True);net=Net().cuda().eval();net.load_state_dict(ck['state']);k=read(AREA/'protocol.json')['reference_count'][arm]
        data=features.dataset(rows,k);cal=calibration(net,features.calibration(banks,k));scores=standardized(net,data,cal);pred=[dict(image=r['image'],category=r['category'],source=r['source'],label=r['label'],score=s,threshold=ck['threshold'],**n) for r,s,n in zip(rows,scores,data['notes'])]
        write(OUT/(arm+'-predictions.json'),pred);results[arm]={s:metrics([r['label'] for r in pred if r['source']==s],[r['score'] for r in pred if r['source']==s],ck['threshold']) for s in sorted({r['source'] for r in pred})};results[arm]['per_category']={c:metrics([r['label'] for r in pred if r['category']==c],[r['score'] for r in pred if r['category']==c],ck['threshold']) for c in sorted({r['category'] for r in pred})}
    write(OUT/'evaluation.json',results);print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':{'prepare':prepare,'train':train,'evaluate':evaluate}[sys.argv[1]]()

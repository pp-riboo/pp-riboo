"""Offline CUDA fine-tuning with fixed evaluation sets and identity-free outputs."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['WANDB_MODE']='disabled'
os.environ['DO_NOT_TRACK']='1'
import argparse,copy,hashlib,json,math,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageOps
from torchvision.models import mobilenet_v3_small,resnet18
ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parent
SEED=20261127
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seed():torch.manual_seed(SEED);np.random.seed(SEED)
def safe_error(kind,value,tb):
    msg=''.join(traceback.format_exception(kind,value,tb))
    for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
        value=os.environ.get(key)
        if value:msg=msg.replace(value,'<local>')
    msg=msg.replace(str(RESEARCH.parent),'<project>')
    sys.stderr.write(msg)
sys.excepthook=safe_error
def load_images(paths,size,pad=True):
    rows=[]
    for i,p in enumerate(paths):
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im=ImageOps.pad(im,(size,size)) if pad else im.resize((size,size),Image.Resampling.BILINEAR)
            rows.append(torch.from_numpy(np.array(im,copy=True)).permute(2,0,1))
        if i%500==0:print('decoded',i,len(paths),flush=True)
    return torch.stack(rows)
def normalize(x):
    return (x/255.-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def augment(x):
    n=len(x);theta=x.new_zeros((n,2,3));angle=(torch.rand(n,device=x.device)-.5)*.24
    scale=.95+torch.rand(n,device=x.device)*.1
    theta[:,0,0]=angle.cos()*scale;theta[:,1,1]=angle.cos()*scale
    theta[:,0,1]=-angle.sin()*scale;theta[:,1,0]=angle.sin()*scale
    theta[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.06
    x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False,padding_mode='zeros')
    return (x*(.9+torch.rand(n,1,1,1,device=x.device)*.2)).clamp(0,255)
class Origami(torch.nn.Module):
    def __init__(self,state,mean,std,head):
        super().__init__();m=mobilenet_v3_small(weights=None);m.load_state_dict(state)
        self.features=m.features;self.pool=m.avgpool;self.head=torch.nn.Linear(576,21)
        self.head.load_state_dict(head);self.register_buffer('mean',mean);self.register_buffer('std',std)
    def forward(self,x):return self.head((self.pool(self.features(x)).flatten(1)-self.mean)/self.std)
def metrics(y,pred,n):
    cm=torch.bincount(y*n+pred,minlength=n*n).reshape(n,n)
    f=2*cm.diag().float()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return {'accuracy':float((y==pred).float().mean()),'macro_f1':float(f.mean()),'confusion':cm.tolist()}
@torch.inference_mode()
def classify(model,x):
    model.eval();scores=[]
    for i in range(0,len(x),48):scores.append(model(normalize(x[i:i+48].to('cuda',dtype=torch.float32))).float().cpu())
    return torch.cat(scores)
def set_train(model):
    model.train()
    # Keep pretrained BN statistics fixed; affine and convolution weights can train.
    for m in model.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
def fit(model,x,y,epochs,encoder_lr,head_lr,head_parameters,dev=None):
    seed();model=model.cuda();head_parameters=list(head_parameters);ids={id(p) for p in head_parameters}
    enc=[p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    opt=torch.optim.AdamW([{'params':enc,'lr':encoder_lr},{'params':head_parameters,'lr':head_lr}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda');weights=1/torch.bincount(y,minlength=21 if isinstance(model,Origami) else 10).float().clamp_min(1)
    weights=(weights/weights.mean()).cuda();history=[];best=None;best_value=-1.;best_epoch=0
    before={k:v.detach().cpu().clone() for k,v in model.named_parameters() if id(v) not in ids and v.requires_grad}
    start=time.monotonic();grad_seen=False
    for ep in range(epochs):
        set_train(model);order=torch.randperm(len(y));loss_sum=0.;correct=0
        for batch in order.split(32):
            inp=normalize(augment(x[batch].to('cuda',dtype=torch.float32)));target=y[batch].cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(inp);loss=F.cross_entropy(logits,target,weight=weights)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward();scaler.unscale_(opt)
            if enc:grad_seen=grad_seen or any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in enc)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);scaler.step(opt);scaler.update()
            loss_sum+=float(loss.detach())*len(batch);correct+=int((logits.argmax(1)==target).sum())
        row={'epoch':ep+1,'train_loss':loss_sum/len(y),'train_accuracy':correct/len(y)}
        if dev is not None:
            values=metrics(dev[1],classify(model,dev[0]).argmax(1),21);row['development_macro_f1']=values['macro_f1']
            if values['macro_f1']>best_value:
                best_value=values['macro_f1'];best_epoch=ep+1;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(row);print(json.dumps(row),flush=True)
    if best is not None:model.load_state_dict(best)
    changes={k:float((v.detach().cpu()-before[k]).abs().max()) for k,v in model.named_parameters() if k in before}
    proof={'trainable_encoder_parameters':sum(p.numel() for p in enc),'encoder_gradient_observed':grad_seen,
        'changed_encoder_tensors':sum(v>0 for v in changes.values()),'max_encoder_weight_change':max(changes.values(),default=0.),
        'selected_epoch':best_epoch or epochs,'training_seconds':time.monotonic()-start,'device':'cuda','peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
    if enc and not(grad_seen and proof['changed_encoder_tensors']):raise RuntimeError('No actual encoder update')
    return model,history,proof
def start(task):
    out=ROOT/'results'/task;out.mkdir(parents=True,exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Experiment already started; preserve it and use a new version')
    dump(out/'started.json',{'seed':SEED,'task':task,'epochs':12,'source_sha256':digest(Path(__file__)),
        'test_tuning':False,'telemetry':False,'identity_fields':False})
    return out
def origami():
    out=start('origami');base=RESEARCH/'domain_expansion/results/origami'
    old=torch.load(base/'shape-classifier.pt',map_location='cpu',weights_only=True)
    inv=json.loads((base/'inventory.json').read_text(encoding='utf-8'))['records']
    train=[r for r in inv if r['split']=='train'];test=[r for r in inv if r['split']=='val']
    groups={}
    for r in train:groups.setdefault(r['label'],set()).add(r['model_id'])
    dev_ids=set()
    for label,ids in groups.items():
        ids=sorted(ids,key=lambda a:hashlib.sha256((str(SEED)+a).encode()).hexdigest())
        dev_ids.update(ids[:max(1,int(.15*len(ids)))])
    fit_ids=[i for i,r in enumerate(train) if r['model_id'] not in dev_ids];dev_idx=[i for i,r in enumerate(train) if r['model_id'] in dev_ids]
    assert not({train[i]['model_id'] for i in fit_ids}&{train[i]['model_id'] for i in dev_idx})
    assert not({r['model_id'] for r in train}&{r['model_id'] for r in test})
    rows=[dict(r,role='development' if r['model_id'] in dev_ids else 'fit') for r in train]+[dict(r,role='evaluation_reused') for r in test]
    dump(out/'split.json',rows)
    cached=torch.load(base/'features.pt',map_location='cpu',weights_only=True)
    assert cached['train'][2]==[r['path'] for r in train] and cached['val'][2]==[r['path'] for r in test]
    f=cached['train'][0][fit_ids];y=cached['train'][1];mean=f.mean(0);std=f.std(0).clamp_min(.05)
    seed();head=torch.nn.Linear(576,21).cuda();opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.1)
    features=((f-mean)/std).cuda();labels=y[fit_ids].cuda();w=1/torch.bincount(labels,minlength=21).float().clamp_min(1);w/=w.mean()
    for _ in range(200):
        opt.zero_grad();loss=F.cross_entropy(head(features),labels,weight=w);loss.backward();opt.step()
    head_state={k:v.detach().cpu() for k,v in head.state_dict().items()}
    initial=Origami(old['backbone_state'],mean,std,head_state)
    paths=[RESEARCH/'domain_expansion/origami/extracted'/r['path'] for r in train+test]
    x=load_images(paths,224);tx=x[:len(train)];vx=x[len(train):];vy=cached['val'][1]
    old_model=Origami(old['backbone_state'],old['mean'],old['std'],old['head']).cuda()
    old_pred=classify(old_model,vx).argmax(1)
    old_rows=json.loads((base/'metrics.json').read_text())['rows'];assert all(r['path']==s['path'] for r,s in zip(old_rows,test))
    parity=int((old_pred!=torch.tensor([r['predicted'] for r in old_rows])).sum());del old_model
    results={'historical_frozen':{**metrics(vy,old_pred,21),'train_count':len(train),'saved_prediction_disagreements':parity}}
    for mode in ['matched_frozen','finetuned']:
        print('training',mode,flush=True);seed();model=copy.deepcopy(initial)
        if mode=='matched_frozen':model.features.requires_grad_(False)
        model,history,proof=fit(model,tx[fit_ids],y[fit_ids],12,3e-5,3e-4,model.head.parameters(),(tx[dev_idx],y[dev_idx]))
        pred=classify(model,vx).argmax(1)
        checkpoint=out/(mode+'.pt');torch.save({'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'classes':old['classes']},checkpoint)
        results[mode]={**metrics(vy,pred,21),'train_count':len(fit_ids),'development_count':len(dev_idx),'proof':proof,
            'checkpoint_sha256':digest(checkpoint),'history':history,'rows':[{'path':r['path'],'actual':int(a),'predicted':int(b)} for r,a,b in zip(test,vy,pred)]}
        dump(out/'comparison-partial.json',results);del model;torch.cuda.empty_cache()
    dump(out/'comparison.json',{'task':'finished_origami_shape_classification','evaluation_count':len(test),'evaluation_reused':True,
        'limitation':'Not fold-error detection. Historical baseline used more fit images; matched control isolates unfreezing with same split, initialization, augmentation, optimizer and development selection. No fresh physical capture test.',
        'results':results,'can_advance':False})
def lego():
    out=start('lego');base=RESEARCH/'domain_expansion/results/lego'
    splits=json.loads((base/'split.json').read_text());cats=sorted(splits)
    old=torch.load(base/'normal-memory.pt',map_location='cpu',weights_only=True);initial=old['backbone_state']
    paths=[];labels=[]
    for i,c in enumerate(cats):paths.extend(RESEARCH/p for p in splits[c]['fit']);labels.extend([i]*len(splits[c]['fit']))
    x=load_images(paths,256,pad=False);y=torch.tensor(labels);seed();model=resnet18(weights=None);model.load_state_dict(initial);model.fc=torch.nn.Linear(512,len(cats))
    model,history,proof=fit(model,x,y,12,1e-5,1e-3,model.fc.parameters())
    adapted={k:(v.detach().cpu() if not k.startswith('fc.') else initial[k]) for k,v in model.state_dict().items() if not k.startswith('fc.')}
    adapted.update({k:v for k,v in initial.items() if k.startswith('fc.')})
    torch.save({'backbone_state':adapted,'auxiliary_head':{k:v.detach().cpu() for k,v in model.fc.state_dict().items()}},out/'adapted-encoder.pt')
    dump(out/'training.json',{'objective':'10-category identity classification on official fit NORMAL images only; not supervised defect learning','history':history,'proof':proof})
    del model;torch.cuda.empty_cache()
    sys.path.insert(0,str(RESEARCH/'lego_mad_v2'))
    import train as memory
    # This script is __main__; the imported train module is the existing memory implementation.
    encoder=memory.FeatureEncoder(adapted);fitted={};records=[];per={}
    for cat in cats:
        local=[];glob=[]
        for p in splits[cat]['fit']:
            with Image.open(RESEARCH/p) as im:a,b,_=encoder.encode(im)
            local.append(a);glob.append(b)
        fit_data={'patch_bank':memory.coreset(torch.cat(local)),'global_bank':torch.cat(glob)}
        scores=[]
        for p in splits[cat]['calibration']:
            with Image.open(RESEARCH/p) as im:scores.append(memory.raw(encoder,fit_data,im,.99)[0])
        fit_data['threshold']=float(np.quantile(scores,.95));fitted[cat]=fit_data
        print('adapted memory fitted',cat,flush=True)
    ck=out/'finetuned-memory.pt';torch.save({'backbone_state':adapted,'categories':fitted},ck)
    for cat in cats:
        for p in splits[cat]['test']:
            path=RESEARCH/p
            with Image.open(path) as im:score=memory.raw(encoder,fitted[cat],im,.99)[0]
            records.append({'category':cat,'path':p,'label':int(path.parent.name!='good'),'distance':score,'raw_error':score>fitted[cat]['threshold']})
        rs=[r for r in records if r['category']==cat]
        per[cat]={'auroc':memory.auroc([r['label'] for r in rs],[r['distance'] for r in rs]),'errors':sum(r['label'] for r in rs),
            'hits':sum(r['label'] and r['raw_error'] for r in rs),'normal':sum(not r['label'] for r in rs),'false_alarms':sum(not r['label'] and r['raw_error'] for r in rs)}
    previous=json.loads((base/'metrics.json').read_text())
    assert [(r['path'],r['label']) for r in records]==[(r['path'],r['label']) for r in previous['rows']]
    def aggregate(ps):
        a=list(ps.values());return {**{key:sum(r[key] for r in a) for key in ['errors','hits','normal','false_alarms']},'category_mean_auroc':sum(r['auroc'] for r in a)/len(a)}
    dump(out/'comparison.json',{'task':'normal-memory defect score after category-supervised encoder adaptation','baseline':aggregate(previous['per_category']),
        'finetuned':aggregate(per),'per_category':per,'rows':records,'proof':proof,'checkpoint_sha256':digest(ck),'evaluation_reused':True,'can_advance':False,
        'limitation':'Normal-only adaptation; defect photos never trained on. Same fit/calibration/test and downstream memory algorithm. Not stage or repair guidance.'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['origami','lego']);a=p.parse_args()
    torch.set_num_threads(2);seed();assert torch.cuda.is_available(),'CUDA is required for this experiment'
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    globals()[a.task]()

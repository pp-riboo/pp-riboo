"""Domain-specific improvement experiments; offline CUDA, no local identity metadata."""
import os
os.environ.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import argparse,copy,hashlib,importlib.util,json,math,sys,time,traceback
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
ROOT=Path(__file__).resolve().parent;R=ROOT.parent;SEED=20261128
spec=importlib.util.spec_from_file_location('previous_fine',R/'vision_finetune/train.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seed(value=SEED):torch.manual_seed(value);np.random.seed(value)
def begin(task):
    p=ROOT/'results'/task;p.mkdir(parents=True,exist_ok=True)
    if (p/'started.json').exists():raise RuntimeError('Existing experiment is preserved; create a new version')
    (p/'training-source-at-start.py').write_bytes(Path(__file__).read_bytes())
    dump(p/'started.json',{'seed':SEED,'code_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'protocol.json'),'cuda':True,'personal_data':False});return p
class Shape(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.encoder=resnet18(weights=None)
        if state is not None:self.encoder.load_state_dict(state)
        self.encoder.fc=torch.nn.Identity();self.head=torch.nn.Sequential(torch.nn.Dropout(.25),torch.nn.Linear(512,21))
    def forward(self,x):return self.head(self.encoder(x))
class Pair(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.encoder=resnet18(weights=None)
        if state is not None:self.encoder.load_state_dict(state)
        self.encoder.fc=torch.nn.Identity();self.head=torch.nn.Sequential(torch.nn.Linear(1024,128),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(128,2))
    def forward(self,x,ref):
        a=self.encoder(x);b=self.encoder(ref)
        return self.head(torch.cat((a,(a-b).abs()),1))
def train_mode(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
@torch.inference_mode()
def scores(model,x,refs=None):
    model.eval();values=[]
    for i in range(0,len(x),32):
        a=old.normalize(x[i:i+32].cuda().float())
        z=model(a) if refs is None else model(a,old.normalize(refs[i:i+32].cuda().float()))
        values.append(z.float().cpu())
    return torch.cat(values)
def freeze_copy(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def changed(before,after):
    ds=[float((v.cpu()-before[k]).abs().max()) for k,v in after.items() if k.startswith('encoder.') and k in before and v.is_floating_point()]
    return {'changed_encoder_tensors':sum(v>0 for v in ds),'maximum_encoder_delta':max(ds,default=0.)}
def augment(x):
    x=old.augment(x)
    flip=torch.rand(len(x),device=x.device)<.5;x[flip]=x[flip].flip(-1)
    return x
def optimizer(m,lr=5e-5):
    return torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':lr},{'params':m.head.parameters(),'lr':5e-4}],weight_decay=.03)
def origami():
    out=begin('origami');split=read(R/'vision_finetune/results/origami/split.json');classes=read(R/'domain_expansion/origami/class_mapping.json')['class_to_idx']
    rows=[r for r in split if r['role']!='evaluation_reused'];evaluation=[r for r in split if r['role']=='evaluation_reused']
    fit=torch.tensor([i for i,r in enumerate(rows) if r['role']=='fit']);dev=torch.tensor([i for i,r in enumerate(rows) if r['role']=='development'])
    x=old.load_images([R/'domain_expansion/origami/extracted'/r['path'] for r in rows],256)
    y=torch.tensor([classes[r['label']] for r in rows]);state=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)
    candidates=[]
    for mode in ['sqrt_weight_smoothing','sqrt_weight_smoothing_mixup']:
        seed();m=Shape(state).cuda();initial=freeze_copy(m);opt=optimizer(m,5e-5)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda')
        counts=torch.bincount(y[fit],minlength=21).float();weights=counts.clamp_min(1).rsqrt();weights=(weights/weights.mean()).cuda()
        best=-1.;selected=None;history=[];gradient=False;start=time.monotonic()
        for ep in range(24):
            train_mode(m);order=fit[torch.randperm(len(fit))];loss_sum=0.
            for batch in order.split(32):
                inp=augment(x[batch].cuda().float());target=y[batch].cuda();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    if mode.endswith('_mixup'):
                        lam=float(np.random.beta(.2,.2));per=torch.randperm(len(batch),device='cuda');logits=m(old.normalize(lam*inp+(1-lam)*inp[per]))
                        loss=lam*F.cross_entropy(logits,target,weight=weights,label_smoothing=.1)+(1-lam)*F.cross_entropy(logits,target[per],weight=weights,label_smoothing=.1)
                    else:loss=F.cross_entropy(m(old.normalize(inp)),target,weight=weights,label_smoothing=.1)
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
                gradient=gradient or bool(m.encoder.layer3[0].conv1.weight.grad.abs().sum()>0)
                torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();loss_sum+=float(loss.detach())*len(batch)
            scheduler.step();metric=old.metrics(y[dev],scores(m,x[dev]).argmax(1),21)
            row={'epoch':ep+1,'train_loss':loss_sum/len(fit),'development_accuracy':metric['accuracy'],'development_macro_f1':metric['macro_f1']};history.append(row)
            print(mode,json.dumps(row),flush=True)
            if metric['macro_f1']>best:best=metric['macro_f1'];selected=freeze_copy(m);epoch=ep+1
        proof={**changed(initial,selected),'encoder_gradients_observed':gradient,'trainable_encoder_parameters':sum(p.numel() for p in m.encoder.parameters()),'cuda':True,'optimization_seconds':time.monotonic()-start}
        assert proof['changed_encoder_tensors']>0 and gradient
        ck=out/(mode+'.pt');torch.save({'state':selected,'classes':classes},ck)
        candidates.append({'method':mode,'selected_epoch':epoch,'development_macro_f1':best,'history':history,'proof':proof,'checkpoint_sha256':sha(ck)})
        dump(out/'candidates.json',candidates);del m;torch.cuda.empty_cache()
    selected=max(candidates,key=lambda r:r['development_macro_f1']);dump(out/'selection.json',selected)
    # Only the development-selected candidate is evaluated on the reused final set.
    bundle=torch.load(out/(selected['method']+'.pt'),weights_only=True);m=Shape().cuda();m.load_state_dict(bundle['state'])
    vx=old.load_images([R/'domain_expansion/origami/extracted'/r['path'] for r in evaluation],256);vy=torch.tensor([classes[r['label']] for r in evaluation]);pred=scores(m,vx).argmax(1)
    previous=read(R/'vision_finetune/results/origami/comparison.json')['results']['finetuned'];assert [r['path'] for r in evaluation]==[r['path'] for r in previous['rows']]
    report={'task':'21-class finished-origami classification, not fold error detection','selected':selected['method'],'checkpoint_sha256':selected['checkpoint_sha256'],
        'previous':{k:previous[k] for k in ['accuracy','macro_f1']},'improved':old.metrics(vy,pred,21),'fit':len(fit),'development':len(dev),'evaluation':len(evaluation),
        'rows':[{'path':r['path'],'model_id':r['model_id'],'actual':int(a),'predicted':int(b),'previous_predicted':s['predicted']} for r,a,b,s in zip(evaluation,vy,pred,previous['rows'])],
        'proof':selected['proof'],'evaluation_reused':True,'can_advance':False}
    dump(out/'comparison.json',report)
def auc(y,s):
    pos=np.array(s)[np.array(y)==1];neg=np.array(s)[np.array(y)==0]
    return float(((pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)).mean())
def lego():
    out=begin('lego');splits=read(R/'domain_expansion/results/lego/split.json');cats=sorted(splits);previous=read(R/'vision_finetune/results/lego/comparison.json')
    records=[]
    for cat in cats:
        for role in ['fit','calibration','test']:
            for p in splits[cat][role]:records.append({'path':p,'category':cat,'role':role,'label':int(role=='test' and Path(p).parent.name!='good')})
    dump(out/'records.json',records);x=old.load_images([R/r['path'] for r in records],256,pad=False);y=torch.tensor([r['label'] for r in records]);state=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)
    seed();feature_model=resnet18(weights=None).cuda().eval();feature_model.load_state_dict(state);feature_model.fc=torch.nn.Identity();features=F.normalize(scores(feature_model,x),dim=1)
    refs=[]
    for i,r in enumerate(records):
        possible=[j for j,s in enumerate(records) if s['category']==r['category'] and s['role']=='fit' and j!=i]
        refs.append(possible[int((features[i]@features[possible].T).argmax())])
    ref_x=x[refs];dump(out/'reference-map.json',[{'path':r['path'],'reference':records[j]['path']} for r,j in zip(records,refs)])
    del feature_model;torch.cuda.empty_cache();all_rows=[];folds=[]
    for held in cats:
        devcat=cats[(cats.index(held)+1)%len(cats)]
        train_idx=torch.tensor([i for i,r in enumerate(records) if r['role']=='fit' or (r['role']=='test' and r['category'] not in [held,devcat])])
        dev_idx=torch.tensor([i for i,r in enumerate(records) if r['role']=='test' and r['category']==devcat])
        cal_idx=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==devcat])
        test_idx=torch.tensor([i for i,r in enumerate(records) if r['role']=='test' and r['category']==held])
        held_cal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==held])
        assert not(set(train_idx.tolist())&set(dev_idx.tolist()) or set(train_idx.tolist())&set(test_idx.tolist()))
        seed();m=Pair(state).cuda();initial=freeze_copy(m);opt=optimizer(m,2e-5);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda')
        counts=torch.bincount(y[train_idx],minlength=2).float();weights=(counts.sum()/(2*counts)).cuda();best=-1.;selected=None;history=[];gradient=False;start=time.monotonic()
        for ep in range(20):
            train_mode(m);order=train_idx[torch.randperm(len(train_idx))];ls=0.
            for batch in order.split(24):
                a=old.normalize(old.augment(x[batch].cuda().float()));b=old.normalize(old.augment(ref_x[batch].cuda().float()));target=y[batch].cuda();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss=F.cross_entropy(m(a,b),target,weight=weights,label_smoothing=.05)
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
                gradient=gradient or bool(m.encoder.layer3[0].conv1.weight.grad.abs().sum()>0)
                torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();ls+=float(loss.detach())*len(batch)
            scheduler.step();cs=scores(m,x[cal_idx],ref_x[cal_idx]).softmax(1)[:,1];threshold=float(torch.quantile(cs,.95))
            ds=scores(m,x[dev_idx],ref_x[dev_idx]).softmax(1)[:,1];metric=old.metrics(y[dev_idx],(ds>threshold).long(),2)
            row={'epoch':ep+1,'train_loss':ls/len(train_idx),'development_macro_f1':metric['macro_f1'],'development_category':devcat};history.append(row)
            if metric['macro_f1']>best:best=metric['macro_f1'];selected=freeze_copy(m);epoch=ep+1
        m.load_state_dict(selected);cs=scores(m,x[held_cal],ref_x[held_cal]).softmax(1)[:,1];threshold=float(torch.quantile(cs,.95))
        bank_idx=torch.tensor([i for i,r in enumerate(records) if r['role']=='fit' and r['category']==held])
        adapted_bank=scores(m.encoder,x[bank_idx])
        ck=out/(held+'.pt');torch.save({'state':selected,'threshold':threshold,'category':held,'reference_keys':features[bank_idx],'adapted_references':adapted_bank},ck)
        proof={**changed(initial,selected),'encoder_gradients_observed':gradient,'cuda':True,'trainable_encoder_parameters':sum(p.numel() for p in m.encoder.parameters()),'optimization_seconds':time.monotonic()-start}
        assert proof['changed_encoder_tensors'] and gradient
        fold={'held_out':held,'development_category':devcat,'train_paths':[records[i]['path'] for i in train_idx],'development_paths':[records[i]['path'] for i in dev_idx],
            'evaluation_paths':[records[i]['path'] for i in test_idx],'selected_epoch':epoch,'threshold':threshold,'history':history,'proof':proof,'checkpoint_sha256':sha(ck)}
        folds.append(fold);dump(out/'folds.json',folds)
        # Held-out defect images are first inferred only after fold model selection.
        ps=scores(m,x[test_idx],ref_x[test_idx]).softmax(1)[:,1]
        for i,s in zip(test_idx,ps):all_rows.append({**records[i],'score':float(s),'raw_error':bool(s>threshold),'held_out':held})
        dump(out/'oof-partial.json',all_rows);print('completed held-out fold',held,'epoch',epoch,'dev_f1',round(best,4),flush=True)
        del m;torch.cuda.empty_cache()
    torch.save({'state':state},out/'retrieval-encoder.pt')
    per={}
    for cat in cats:
        rs=[r for r in all_rows if r['category']==cat]
        per[cat]={'errors':sum(r['label'] for r in rs),'hits':sum(r['label'] and r['raw_error'] for r in rs),'normal':sum(not r['label'] for r in rs),'false_alarms':sum(not r['label'] and r['raw_error'] for r in rs),'auroc':auc([r['label'] for r in rs],[r['score'] for r in rs])}
    aggregate={k:sum(r[k] for r in per.values()) for k in ['errors','hits','normal','false_alarms']};aggregate['category_mean_auroc']=float(np.mean([r['auroc'] for r in per.values()]))
    assert sorted((r['path'],r['label']) for r in all_rows)==sorted((r['path'],r['label']) for r in previous['rows'])
    dump(out/'comparison.json',{'task':'real-defect supervised normal-reference comparison, category-held-out OOF','previous':previous['finetuned'],'improved_oof':aggregate,'per_category':per,'rows':all_rows,
        'number_of_models':10,'evaluation_reused':True,'single_deployable_model_score':False,'normal_fit_support_includes_evaluation_category':True,'can_advance':False,
        'limit':'For each evaluated photo, its category test photos are absent from that model training and development. Other category test labels become supervised training data in this new protocol. This is exploratory OOF, not the previous normal-only protocol or a new independent physical test.'})
def diagnose():
    ROOT.mkdir(exist_ok=True);split=read(R/'vision_finetune/results/origami/split.json');o=read(R/'vision_finetune/results/origami/comparison.json')['results']['finetuned'];l=read(R/'vision_finetune/results/lego/comparison.json')
    bytype={}
    for typ in ['Missing','Stains']:
        rs=[r for r in l['rows'] if Path(r['path']).parent.name==typ];bytype[typ]={'count':len(rs),'hits':sum(r['raw_error'] for r in rs)}
    dump(ROOT/'diagnosis.json',{'origami':{'fit_class_counts':dict(Counter(r['label'] for r in split if r['role']=='fit')),'old_history':o['history'],'confusion':o['confusion'],
        'facts':['strong class imbalance','high training accuracy with low development macro-F1','finished-shape labels only, not fold errors'],
        'hypotheses':['small encoder may lack fine-grained detail','inverse-frequency loss emphasizes tiny noisy classes','heterogeneous other class overlaps named shapes'],
        'changes':['ResNet18 at 256 pixels','sqrt class weighting instead of full inverse weights','label smoothing and dropout','mixup ablation','24 epochs with cosine schedule, development-only selection']},
        'lego':{'previous_per_category':l['per_category'],'previous_by_defect':bytype,'facts':['prior encoder objective was category recognition on normal photos, not actual defect supervision','missing-part and stain detection differ','only 10 normal calibration photos and 5 normal test photos per category'],
        'changes':['real defect supervision from other categories','normal-reference Siamese network','all evaluated category test images withheld from its fold training and development','same 10 normal calibration images and same 271 photo identities for OOF comparison'],
        'protocol_change_warning':'Extra real defect labels change the training information. OOF comparison is not an isolated architecture ablation and not a new blind test.'}})
    files=[R/'vision_finetune/results/origami/finetuned.pt',R/'vision_finetune/results/origami/comparison.json',R/'vision_finetune/results/origami/split.json',R/'vision_finetune/results/lego/finetuned-memory.pt',R/'vision_finetune/results/lego/comparison.json',R/'domain_expansion/results/lego/split.json']
    dump(ROOT/'previous-lock.json',{str(p.relative_to(R)):sha(p) for p in files})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['diagnose','origami','lego']);a=p.parse_args();seed()
    assert torch.cuda.is_available();torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    globals()[a.task]()

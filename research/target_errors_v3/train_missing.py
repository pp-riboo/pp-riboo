"""Real missing-part mask supervision, category-held-out GPU research experiment."""
import os
os.environ.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import hashlib,importlib.util,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageOps
from torchvision.models import resnet18
ROOT=Path(__file__).resolve().parent;R=ROOT.parent;SEED=20261129
spec=importlib.util.spec_from_file_location('old_fine',R/'vision_finetune/train.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class MissingNet(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.encoder=resnet18(weights=None)
        if state is not None:self.encoder.load_state_dict(state)
        self.encoder.fc=torch.nn.Identity()
        self.lateral=torch.nn.ModuleList([torch.nn.Conv2d(c,48,1) for c in [64,128,256,512]])
        self.decoder=torch.nn.Sequential(torch.nn.Conv2d(192,64,3,padding=1),torch.nn.ReLU(),torch.nn.Conv2d(64,1,1))
        self.image_head=torch.nn.Linear(512,1)
    def forward(self,x):
        m=self.encoder;x=m.maxpool(m.relu(m.bn1(m.conv1(x))))
        a=m.layer1(x);b=m.layer2(a);c=m.layer3(b);d=m.layer4(c)
        ps=[F.interpolate(f(z),size=a.shape[-2:],mode='bilinear',align_corners=False) for f,z in zip(self.lateral,[a,b,c,d])]
        return self.decoder(torch.cat(ps,1)),self.image_head(d.mean((2,3))).squeeze(1)
def seed():torch.manual_seed(SEED);np.random.seed(SEED)
def paired_augment(x,mask):
    n=len(x);t=x.new_zeros((n,2,3));angle=(torch.rand(n,device=x.device)-.5)*.2
    t[:,0,0]=angle.cos();t[:,1,1]=angle.cos();t[:,0,1]=-angle.sin();t[:,1,0]=angle.sin();t[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.04
    x=F.grid_sample(x,F.affine_grid(t,x.shape,align_corners=False),align_corners=False)
    mask=F.grid_sample(mask,F.affine_grid(t,mask.shape,align_corners=False),mode='nearest',align_corners=False)
    return (x*(.9+.2*torch.rand(n,1,1,1,device=x.device))).clamp(0,255),mask
@torch.inference_mode()
def infer(model,x):
    model.eval();maps=[];scores=[]
    for block in x.split(16):
        logits,_=model(old.normalize(block.cuda().float()));p=logits.sigmoid().cpu()
        scores.extend(p.flatten(1).topk(max(1,p.shape[-1]*p.shape[-2]//100),dim=1).values.mean(1).tolist());maps.append(p)
    return np.array(scores),torch.cat(maps)
def main():
    torch.set_num_threads(2);seed();assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    out=ROOT/'results/lego';out.mkdir(parents=True,exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing experiment preserved; use a new version')
    dump(out/'started.json',{'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'protocol.json'),'device':'cuda','private_identity_fields':False})
    (out/'training-source-at-start.py').write_bytes(Path(__file__).read_bytes())
    previous=read(R/'vision_improvement_v2/results/lego/comparison.json');splits=read(R/'domain_expansion/results/lego/split.json')
    cats=sorted({r['category'] for r in previous['rows'] if Path(r['path']).parent.name=='Missing'});assert len(cats)==6
    records=[];images=[];masks=[];pixel_groups={}
    for cat in cats:
        for role in ['fit','calibration','test']:
            for rel in splits[cat][role]:
                p=R/rel;missing=p.parent.name=='Missing';assert p.parent.name in ['good','Missing']
                with Image.open(p) as im:
                    rgb=ImageOps.exif_transpose(im).convert('RGB');ph=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest();original_size=rgb.size
                    images.append(torch.from_numpy(np.array(rgb.resize((384,384),Image.Resampling.BILINEAR),copy=True)).permute(2,0,1))
                mask_path=p.parents[2]/'ground_truth/Missing'/(p.stem+'.png') if missing else None
                if missing:
                    with Image.open(mask_path) as im:
                        assert im.size==original_size
                        mask=torch.from_numpy((np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127).astype(np.float32)).unsqueeze(0)
                    assert mask.any()
                else:mask=torch.zeros(1,96,96)
                masks.append(mask);pixel_groups.setdefault(ph,[]).append((cat,role))
                records.append({'path':rel,'category':cat,'role':role,'label':int(missing),'mask':str(mask_path.relative_to(R)) if missing else None,'sha256':sha(p),'pixel_sha256':ph,'mask_sha256':sha(mask_path) if missing else None,'mask_fraction':float(mask.mean())})
    assert not any(len(set(v))>1 for v in pixel_groups.values())
    dump(out/'records.json',records);x=torch.stack(images);y=torch.tensor([r['label'] for r in records]);target=torch.stack(masks)
    initial_state=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True);folds=[];rows=[]
    for held in cats:
        devcat=cats[(cats.index(held)+1)%len(cats)]
        fit=torch.tensor([i for i,r in enumerate(records) if r['role']=='fit' or (r['role']=='test' and r['category'] not in [held,devcat])])
        dev=torch.tensor([i for i,r in enumerate(records) if r['role']=='test' and r['category']==devcat]);cal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==devcat])
        test=torch.tensor([i for i,r in enumerate(records) if r['role']=='test' and r['category']==held]);test_cal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==held])
        assert not (set(fit.tolist())&set(test.tolist()) or set(fit.tolist())&set(dev.tolist()))
        seed();m=MissingNet(initial_state).cuda();before={k:v.clone().cpu() for k,v in m.encoder.state_dict().items()};heads=list(m.lateral.parameters())+list(m.decoder.parameters())+list(m.image_head.parameters())
        opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':2e-5},{'params':heads,'lr':3e-4}],weight_decay=.01)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda');best=-1.;saved=None;history=[];gradient=False
        pos=fit[y[fit]==1];neg=fit[y[fit]==0];start=time.monotonic()
        for epoch in range(24):
            m.train()
            for module in m.modules():
                if isinstance(module,torch.nn.BatchNorm2d):module.eval()
            total=0.;steps=math.ceil(len(fit)/16)
            for _ in range(steps):
                batch=torch.cat((pos[torch.randint(len(pos),(8,))],neg[torch.randint(len(neg),(8,))]))
                image,mask=paired_augment(x[batch].cuda().float(),target[batch].cuda());labels=y[batch].cuda().float();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits,global_logits=m(old.normalize(image));bce=F.binary_cross_entropy_with_logits(logits,mask,pos_weight=logits.new_tensor(20.))
                    p=logits.sigmoid();dice=1-(2*(p*mask).sum((1,2,3))+1)/(p.sum((1,2,3))+mask.sum((1,2,3))+1)
                    loss=bce+dice.mean()+.25*F.binary_cross_entropy_with_logits(global_logits,labels)
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);gradient=gradient or bool(m.encoder.layer3[0].conv1.weight.grad.abs().sum()>0)
                torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
            schedule.step();normal,_=infer(m,x[cal]);threshold=float(np.quantile(normal,.95));sc,_=infer(m,x[dev]);metric=old.metrics(y[dev],torch.tensor(sc>threshold).long(),2)
            history.append({'epoch':epoch+1,'train_loss':total/steps,'development_macro_f1':metric['macro_f1']})
            if metric['macro_f1']>best:best=metric['macro_f1'];best_epoch=epoch+1;saved={k:v.cpu().clone() for k,v in m.state_dict().items()}
        m.load_state_dict(saved);normal,_=infer(m,x[test_cal]);threshold=float(np.quantile(normal,.95));ck=out/(held+'.pt')
        torch.save({'state':saved,'threshold':threshold,'category':held,'score_rule':'mean top 1 percent mask probabilities','resolution':384},ck)
        changes=[float((v.cpu()-before[k]).abs().max()) for k,v in m.encoder.state_dict().items() if k in before and v.is_floating_point()]
        proof={'cuda':True,'encoder_gradients_observed':gradient,'changed_encoder_tensors':sum(a>0 for a in changes),'max_encoder_delta':max(changes),'training_seconds':time.monotonic()-start};assert gradient and proof['changed_encoder_tensors']
        fold={'held_out':held,'development_category':devcat,'fit_paths':[records[i]['path'] for i in fit],'development_paths':[records[i]['path'] for i in dev],'evaluation_paths':[records[i]['path'] for i in test],'selected_epoch':best_epoch,'development_macro_f1':best,'threshold':threshold,'history':history,'proof':proof,'checkpoint_sha256':sha(ck)}
        folds.append(fold);dump(out/'folds.json',folds)
        sc,pm=infer(m,x[test]);ious=[]
        for i,s,prob in zip(test,sc,pm):
            pred=prob>.5;gt=target[i].bool();iou=float((pred&gt).sum()/((pred|gt).sum().clamp_min(1))) if y[i] else None
            rows.append({**records[i],'score':float(s),'raw_error':bool(s>threshold),'mask_iou_at_half':iou,'predicted_mask_fraction':float(pred.float().mean())})
        dump(out/'oof-partial.json',rows);print('completed',held,'epoch',best_epoch,'development_f1',round(best,4),flush=True);del m;torch.cuda.empty_cache()
    def agg(rs):
        return {'missing':sum(r['label'] for r in rs),'hits':sum(r['label'] and r['raw_error'] for r in rs),'normal':sum(not r['label'] for r in rs),'false_alarms':sum(not r['label'] and r['raw_error'] for r in rs)}
    prior=[r for r in previous['rows'] if r['category'] in cats];assert sorted((r['path'],r['label']) for r in rows)==sorted((r['path'],r['label']) for r in prior)
    report={'task':'real LEGO missing-part image decision and coarse mask research','categories':cats,'previous_same_photo_subset':agg(prior),'new_oof':agg(rows),'per_category':{c:agg([r for r in rows if r['category']==c]) for c in cats},
        'mean_missing_mask_iou_at_half':float(np.mean([r['mask_iou_at_half'] for r in rows if r['label']])),'rows':rows,'evaluation_reused':True,'can_advance':False,
        'protocol_change':'Missing-only 6-fold OOF with pixel supervision; previous was mixed-defect 10-fold OOF. Different development groups and additional mask supervision. Not a single deployable-model score or an isolated architecture ablation.'}
    dump(out/'comparison.json',report)
if __name__=='__main__':main()

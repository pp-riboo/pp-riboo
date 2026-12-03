"""Normal-reference pixel supervision, with independently selected held-category folds."""
from common import *
import math,time

def augment(x,ref,mask):
    n=len(x);theta=x.new_zeros((n,2,3));a=(torch.rand(n,device=x.device)-.5)*.15
    theta[:,0,0]=a.cos();theta[:,1,1]=a.cos();theta[:,0,1]=-a.sin();theta[:,1,0]=a.sin()
    theta[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.03
    def warp(z,mode):return F.grid_sample(z,F.affine_grid(theta,z.shape,align_corners=False),mode=mode,align_corners=False,padding_mode='border')
    gain=.9+.2*torch.rand(n,1,1,1,device=x.device)
    return (warp(x,'bilinear')*gain).clamp(0,255),(warp(ref,'bilinear')*gain).clamp(0,255),warp(mask,'nearest')

@torch.inference_mode()
def infer(m,x,ref):
    m.eval();maps=[]
    for a,b in zip(x.split(16),ref.split(16)):
        maps.append(m(normalize(a.cuda().float()),normalize(b.cuda().float())).sigmoid().cpu())
    p=torch.cat(maps);score=p.flatten(1).topk(p.shape[-1]*p.shape[-2]//100,dim=1).values.mean(1)
    return score,p
def ious(p,gt):
    a=p>.5;b=gt.bool();return ((a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1)).float()

def main():
    out=begin('lego',Path(__file__))
    old=R/'target_errors_v3/results/lego'
    records=read(old/'records.json');prior=read(old/'comparison.json');fold_template=read(old/'folds.json')
    refs={r['path']:r['reference'] for r in read(R/'vision_improvement_v2/results/lego/reference-map.json')}
    lookup={r['path']:i for i,r in enumerate(records)}
    reference_indices=[]
    for row in records:
        ref=refs[row['path']];assert ref in lookup and ref!=row['path']
        normal=records[lookup[ref]];assert normal['role']=='fit' and normal['category']==row['category']
        reference_indices.append(lookup[ref])
        assert sha(R/row['path'])==row['sha256']
    dump(out/'records.json',[{**r,'reference':refs[r['path']]} for r in records])
    dump(out/'previous-lock.json',{str(p.relative_to(R)):sha(p) for p in [old/'comparison.json',old/'folds.json',R/'vision_improvement_v2/results/lego/reference-map.json']})
    x=images([R/r['path'] for r in records],384);rx=x[reference_indices]
    y=torch.tensor([r['label'] for r in records]);masks=[]
    for r in records:
        if r['label']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:a=torch.from_numpy((np.array(im.convert('L').resize((96,96),Image.Resampling.NEAREST))>127).astype(np.float32))[None]
            assert a.any()
        else:a=torch.zeros(1,96,96)
        masks.append(a)
    gt=torch.stack(masks);initial=torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)
    results=[];folds=[]
    for previous_fold in fold_template:
        held=previous_fold['held_out'];devcat=previous_fold['development_category']
        fit=torch.tensor([lookup[p] for p in previous_fold['fit_paths']]);dev=torch.tensor([lookup[p] for p in previous_fold['development_paths']]);test=torch.tensor([lookup[p] for p in previous_fold['evaluation_paths']])
        cal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==devcat]);heldcal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==held])
        assert not(set(fit.tolist())&set(dev.tolist()) or set(fit.tolist())&set(test.tolist()))
        seed();m=ReferenceMask(initial).cuda();before=snapshot(m.encoder)
        opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':2e-5},{'params':list(m.lateral.parameters())+list(m.decoder.parameters()),'lr':3e-4}],weight_decay=.01)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda')
        pos=fit[y[fit]==1];neg=fit[y[fit]==0];best=-1.;history=[];gradient=False;start=time.monotonic()
        for epoch in range(30):
            mode(m);total=0.;steps=math.ceil(len(fit)/16)
            for _ in range(steps):
                ids=torch.cat([pos[torch.randint(len(pos),(8,))],neg[torch.randint(len(neg),(8,))]])
                a,b,mask=augment(x[ids].cuda().float(),rx[ids].cuda().float(),gt[ids].cuda());opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):logits=m(normalize(a),normalize(b))
                # Sparse positive reductions in float32, separate foreground/background averages.
                logits=logits.float();pixel=F.binary_cross_entropy_with_logits(logits,mask,reduction='none');dims=(1,2,3)
                fg=(pixel*mask).sum(dims)/mask.sum(dims).clamp_min(1);bg=(pixel*(1-mask)).sum(dims)/(1-mask).sum(dims).clamp_min(1)
                p=logits.sigmoid();dice=1-(2*(p[:8]*mask[:8]).sum(dims)+1)/(p[:8].sum(dims)+mask[:8].sum(dims)+1)
                loss=.5*fg[:8].mean()+.5*bg.mean()+.5*dice.mean()
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
                gradient=gradient or bool(m.encoder.layer3[0].conv1.weight.grad.abs().sum()>0)
                torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
            schedule.step();cs,_=infer(m,x[cal],rx[cal]);threshold=float(torch.quantile(cs,.95));ds,dm=infer(m,x[dev],rx[dev])
            measure=binary(y[dev],ds>threshold);miou=float(ious(dm,gt[dev])[y[dev]==1].mean());selection=.5*(measure['macro_f1']+miou)
            history.append({'epoch':epoch+1,'loss':total/steps,'development_macro_f1':measure['macro_f1'],'development_missing_iou':miou,'selection_score':selection})
            if selection>best:best=selection;saved=snapshot(m);selected_epoch=epoch+1
            if (epoch+1)%10==0:print(held,'epoch',epoch+1,'dev',round(selection,4),flush=True)
        m.load_state_dict(saved);cs,_=infer(m,x[heldcal],rx[heldcal]);threshold=float(torch.quantile(cs,.95));sc,pm=infer(m,x[test],rx[test]);iou=ious(pm,gt[test])
        ck=out/(held+'.pt');torch.save({'state':saved,'category':held,'threshold':threshold,'reference_required':True,'can_advance':False},ck)
        evidence={**proof(before,m.encoder),'cuda':True,'encoder_gradients_observed':gradient,'seconds':time.monotonic()-start};assert gradient and evidence['changed_encoder_tensors']
        folds.append({'held_out':held,'development_category':devcat,'fit_paths':[records[i]['path'] for i in fit],'development_paths':[records[i]['path'] for i in dev],'evaluation_paths':[records[i]['path'] for i in test],'selected_epoch':selected_epoch,'threshold':threshold,'history':history,'proof':evidence,'checkpoint_sha256':sha(ck)})
        dump(out/'folds.json',folds)
        for i,s,j in zip(test,sc,iou):results.append({**records[i],'reference':refs[records[i]['path']],'score':float(s),'raw_error':bool(s>threshold),'mask_iou_at_half':float(j) if y[i] else None})
        dump(out/'oof-partial.json',results);print('completed',held,'selected_epoch',selected_epoch,flush=True);del m;torch.cuda.empty_cache()
    assert sorted((r['path'],r['label']) for r in results)==sorted((r['path'],r['label']) for r in prior['rows'])
    def aggregate(rows):return binary(torch.tensor([r['label'] for r in rows]),torch.tensor([r['raw_error'] for r in rows]))
    dump(out/'comparison.json',{'task':'real missing detection with normal reference, exploratory OOF','previous_v3':aggregate(prior['rows']),'current':aggregate(results),'previous_missing_iou':prior['mean_missing_mask_iou_at_half'],'current_missing_iou':float(np.mean([r['mask_iou_at_half'] for r in results if r['label']])),'per_category':{c:aggregate([r for r in results if r['category']==c]) for c in prior['categories']},'rows':results,'evaluation_reused':True,'same_fit_development_test_as_v3':True,'can_advance':False})
if __name__=='__main__':main()

"""Paired spatial CNN training with a trainable ResNet18 residual stage."""
from common import *
from network import Comparator,inputs,infer
from geometry import crop_box,restore
from decision import choose_threshold,aggregate
from model import auc,mask_ap
import math,time

def deltas(before,model,prefix):
    vals=[float((v.detach().cpu()-before[k]).abs().max()) for k,v in model.state_dict().items() if k.startswith(prefix) and v.is_floating_point()]
    return {'changed_tensors':sum(v>0 for v in vals),'max_delta':max(vals,default=0.)}

def main():
    start=time.monotonic();out=begin('lego',Path(__file__));prepared=read(out/'prepared.json');assert sha(ROOT/'protocol.json')==prepared['protocol_sha256'] and sha(ROOT/'network.py')==prepared['network_sha256'] and sha(ROOT/'matching.py')==prepared['matching_sha256'];assert sha(ROOT/'cache/early.pt')==prepared['cache_sha256']
    records=read(out/'records.json');alignments=read(out/'alignments.json');templates=read(R/'recall_v8/results/lego/folds.json');old=read(R/'recall_v8/results/lego/comparison.json');oldrows={r['path']:r for r in old['rows']['v8_retrained_development_threshold']};lookup={r['path']:i for i,r in enumerate(records)};y=torch.tensor([r['label'] for r in records]);cache=torch.load(ROOT/'cache/early.pt',weights_only=True)
    started=read(out/'started.json');started.update(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),numpy=np.__version__)
    started.update({name+'_sha256':sha(ROOT/name) for name in ['network.py','matching.py','geometry.py','decision.py']});dump(out/'started.json',started)
    prior=R/'recall_v8/results/lego';locks=list(prior.glob('*.pt'))+[prior/'comparison.json',prior/'folds.json',R.parent/'dist/recall-v8-release.zip'];dump(out/'previous-lock.json',{str(p.relative_to(R.parent)):sha(p) for p in locks})
    state=torch.load(out/'encoder.pt',weights_only=True)['state'];initial={k.removeprefix('backbone.layer3.'):v for k,v in state.items() if k.startswith('backbone.layer3.')};targets=[];full=[];sizes=[]
    for r in records:
        with Image.open(R/r['path']) as im:size=im.size;sizes.append(size)
        if r['label']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');a=torch.from_numpy((np.array(im.crop(crop_box(size)).resize((192,192),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None];targets.append(F.max_pool2d(a,4)[0]);full.append(torch.from_numpy(np.array(im.resize((96,96),Image.Resampling.NEAREST))>127)[None])
        else:targets.append(torch.zeros(1,48,48));full.append(torch.zeros(1,96,96,dtype=torch.bool))
    targets=torch.stack(targets);folds=[]
    for arm in ['frozen_layer3','finetuned_layer3']:
        for template in templates:
            held=template['held_out'];devcat=template['development_category'];fit=torch.tensor([lookup[p] for p in template['fit_paths']]);devpaths=template['development_paths']+[r['path'] for r in records if r['category']==devcat and r['role']=='calibration'];dev=torch.tensor([lookup[p] for p in devpaths]);testpaths=template['evaluation_paths'];assert not(set(fit.tolist())&set(dev.tolist()));assert not(set(fit.tolist())&{lookup[p] for p in testpaths})
            seed();model=Comparator(initial,arm=='finetuned_layer3').cuda();before=snapshot(model);headparams=[p for n,p in model.named_parameters() if not n.startswith('block.')];groups=[{'params':headparams,'lr':.001}]
            if arm=='finetuned_layer3':groups.append({'params':model.block.parameters(),'lr':.00003})
            opt=torch.optim.AdamW(groups,weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.000001);scaler=torch.amp.GradScaler('cuda');pos=fit[y[fit]==1];neg=fit[y[fit]==0];best=None;history=[];headgrad=False;blockgrad=False;beg=time.monotonic()
            for epoch in range(20):
                model.train();total=0.;steps=math.ceil(len(fit)/4)
                for _ in range(steps):
                    ix=torch.cat((pos[torch.randint(len(pos),(2,))],neg[torch.randint(len(neg),(2,))]));flip=bool(torch.rand(())<.5);args=inputs(cache,ix,flip=flip);truth=targets[ix].cuda();truth=truth.flip(-1) if flip else truth
                    valid=F.interpolate((args[2]*args[3][:,:,None,None,None]).sum(1).clamp(0,1),size=(48,48),mode='nearest');truth=truth*valid;opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.float16):logit,masklogit=model(*args)
                    logit=logit.float();masklogit=masklogit.float();bce=F.binary_cross_entropy_with_logits(logit,y[ix].cuda().float(),reduction='none');image_loss=.6*bce[:2].mean()+.4*bce[2:].mean()
                    pixel=F.binary_cross_entropy_with_logits(masklogit,truth,reduction='none');dims=(1,2,3);fg=(pixel*truth).sum(dims)/truth.sum(dims).clamp_min(1);bg=(pixel*(valid-truth)).sum(dims)/(valid-truth).sum(dims).clamp_min(1)
                    prob=masklogit.sigmoid()*valid;dice=1-(2*(prob[:2]*truth[:2]).sum(dims)+1)/(prob[:2].sum(dims)+truth[:2].sum(dims)+1)
                    loss=image_loss+.25*(fg[:2].mean()+bg.mean())+.25*dice.mean();assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
                    headgrad=headgrad or bool(model.mask_head.weight.grad.abs().sum()>0)
                    if arm=='finetuned_layer3':blockgrad=blockgrad or bool(model.block[0].conv1.weight.grad.abs().sum()>0)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
                schedule.step()
                if (epoch+1)%2==0:
                    ds,dp=infer(model,cache,dev);operating=choose_threshold(y[dev],ds);area=auc(y[dev],ds);bce=float(F.binary_cross_entropy(ds.clamp(1e-6,1-1e-6),y[dev].float()));key=(operating['f2'],-operating['false_positive_rate'],area,-bce)
                    history.append({'epoch':epoch+1,'train_loss':total/steps,'development_operating':operating,'development_auc':area,'development_bce':bce})
                    if best is None or key>best:best=key;saved=snapshot(model);selected_epoch=epoch+1;threshold=operating['threshold'];selected_operating=operating
            model.load_state_dict(saved);change=deltas(before,model,'block.');headchange=deltas(before,model,'spatial.');assert headgrad and headchange['changed_tensors']>0
            if arm=='finetuned_layer3':assert blockgrad and change['changed_tensors']>0
            else:assert change['changed_tensors']==0
            ck=out/f'{arm}-{held}.pt';bundle={'state':saved,'threshold':threshold,'arm':arm,'category':held,'can_advance':False,'selected_epoch':selected_epoch};torch.save(bundle,ck)
            evidence={'cuda':True,'image_spatial_gradients':headgrad,'layer3_gradients':blockgrad,'layer3_change':change,'spatial_change':headchange,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'seconds':time.monotonic()-beg,'stem_layer1_layer2_changes':0}
            entry={k:template[k] for k in ['held_out','development_category','fit_paths','evaluation_paths']};entry.update(arm=arm,development_paths=devpaths,selected_epoch=selected_epoch,threshold=threshold,development_operating=selected_operating,history=history,proof=evidence,checkpoint_sha256=sha(ck));folds.append(entry);dump(out/'folds.json',folds);print('trained',arm,held,'epoch',selected_epoch,'dev F2',round(selected_operating['f2'],3),'sec',round(evidence['seconds'],1),flush=True)
            del model;torch.cuda.empty_cache()
    dump(out/'selection-lock.json',{'all_12_models_frozen_before_held_inference':True,'folds_sha256':sha(out/'folds.json'),'checkpoints':{p.name:sha(p) for p in list(out.glob('frozen_layer3-*.pt'))+list(out.glob('finetuned_layer3-*.pt'))}})
    allrows={}
    for arm in ['frozen_layer3','finetuned_layer3']:
        rows=[]
        for f in [f for f in folds if f['arm']==arm]:
            test=torch.tensor([lookup[p] for p in f['evaluation_paths']]);model=Comparator(finetune=False).cuda().eval();model.load_state_dict(torch.load(out/f"{arm}-{f['held_out']}.pt",weights_only=True)['state']);ds,dp=infer(model,cache,test)
            for i,s,p in zip(test.tolist(),ds,dp):
                r=records[i];a=alignments[i];pred=restore(p,sizes[i])>.5;iou=float((pred&full[i]).sum()/(pred|full[i]).sum().clamp_min(1)) if r['label'] else None
                rows.append({**oldrows[r['path']],'score':float(s),'raw_error':bool(s>f['threshold']),'threshold':f['threshold'],'v8_alignment_success':oldrows[r['path']]['alignment_success'],'alignment_success':a['success'],'references':[z['path'] for z in a['references']],'mask_iou_at_half':iou,'coarse_mask_ap':mask_ap(p,targets[i]) if r['label'] else None})
            del model
        allrows[arm]=rows
    baseline=list(oldrows.values());report={'arms':{},'baseline_v8':aggregate(baseline),'baseline_v8_localization':old['localization'],'rows':allrows,'v8_rows':baseline,'encoder_sha256':sha(out/'encoder.pt'),'seconds':time.monotonic()-start,'trained_models':12,'evaluation_reused':True,'identity_fallback_in_full_raw_metrics':True,'can_advance':False}
    for arm,rows in allrows.items():
        accepted={r['path'] for r in rows if r['alignment_success']};shared={r['path'] for r in rows if r['alignment_success'] and r['v8_alignment_success']}
        report['arms'][arm]={'full_raw':aggregate(rows),'accepted_count':len(accepted),'new_accepted_raw':aggregate([r for r in rows if r['path'] in accepted]),'v8_on_new_accepted':aggregate([r for r in baseline if r['path'] in accepted]),'shared_accepted_raw':aggregate([r for r in rows if r['path'] in shared]),'v8_on_shared_accepted':aggregate([r for r in baseline if r['path'] in shared]),'mean_missing_iou':float(np.mean([r['mask_iou_at_half'] for r in rows if r['label']])),'mean_missing_coarse_ap':float(np.mean([r['coarse_mask_ap'] for r in rows if r['label']]))}
    dump(out/'comparison.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['rows','v8_rows']},indent=2),flush=True)
if __name__=='__main__':main()

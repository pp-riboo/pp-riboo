"""GPU-trained sparse-defect head on normal correspondence; frozen backbone is explicit."""
from common import *
from patches import PatchEncoder,PatchHead,extract,correspond,score,image_score,auc,crop_box,restore
import time

def main():
    out=begin('lego',Path(__file__));started=read(out/'started.json');started['patches_sha256']=sha(ROOT/'patches.py');dump(out/'started.json',started)
    previous=R/'pretraining_v4/results/lego';records=read(previous/'records.json');oldfolds=read(previous/'folds.json');oldreport=read(previous/'comparison.json');v3=read(R/'target_errors_v3/results/lego/comparison.json')
    initial_path=R/'lego_mad_v2/weights/resnet18-f37072fd.pth'
    dump(out/'previous-lock.json',{str(p.relative_to(R)):sha(p) for p in [previous/'comparison.json',previous/'folds.json',R/'target_errors_v3/results/lego/comparison.json',initial_path]})
    dump(out/'implementation-details.json',{'mask_training':'binary actual mask resized128 then max-pooled4 to retain tiny positive patches; no image error labels invented','storage':'feature cache temporary local only, not released; normal fit banks are feature tensors, not raw images','head_only_gpu_training':True})
    m=PatchEncoder(torch.load(initial_path,weights_only=True)).cuda().eval().requires_grad_(False)
    features=[];targets=[];full_gt=[];sizes=[];crop_missing=[]
    for i,r in enumerate(records):
        assert sha(R/r['path'])==r['sha256'];features.append(extract(m,R/r['path']).cpu())
        with Image.open(R/r['path']) as im:size=ImageOps.exif_transpose(im).size
        sizes.append(size)
        if r['label']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');assert im.size==size
                full=torch.from_numpy((np.array(im.resize((96,96),Image.Resampling.NEAREST))>127).astype(np.float32))[None]
                crop=torch.from_numpy((np.array(im.crop(crop_box(size)).resize((128,128),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None]
                target=F.max_pool2d(crop,4).flatten().bool();crop_missing.append(not bool(target.any()))
        else:target=torch.zeros(1024,dtype=torch.bool);full=torch.zeros(1,96,96)
        targets.append(target);full_gt.append(full)
        if i%100==0:print('encoded',i,flush=True)
    encoder_ck=out/'encoder.pt';torch.save({'state':snapshot(m),'frozen':True},encoder_ck);del m
    features=torch.stack(features);targets=torch.stack(targets);full_gt=torch.stack(full_gt);cats=sorted({r['category'] for r in records});banks={};bank_ids={}
    pattern=torch.arange(1024).reshape(32,32)[::2,::2].flatten()
    for cat in cats:
        ids=[i for i,r in enumerate(records) if r['category']==cat and r['role']=='fit'];bank=torch.cat([features[i,pattern] for i in ids]);owner=torch.tensor(ids).repeat_interleave(len(pattern));banks[cat]=bank;bank_ids[cat]=owner
        torch.save({'features':bank,'source_paths':[records[i]['path'] for i in ids],'fit_normal_only':True},out/(cat+'-normal-bank.pt'))
    residual=[]
    for i,r in enumerate(records):
        cat=r['category'];bank=banks[cat];owner=bank_ids[cat];residual.append(correspond(features[i].cuda(),bank[owner!=i].cuda()).cpu())
        if i%100==0:print('matched',i,flush=True)
    x=torch.stack(residual);y=torch.tensor([r['label'] for r in records]);lookup={r['path']:i for i,r in enumerate(records)}
    dump(out/'records.json',records);rows=[];controls=[];folds=[]
    for fold in oldfolds:
        held=fold['held_out'];devcat=fold['development_category'];fit=torch.tensor([lookup[p] for p in fold['fit_paths']]);dev=torch.tensor([lookup[p] for p in fold['development_paths']]);test=torch.tensor([lookup[p] for p in fold['evaluation_paths']])
        cal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==devcat]);heldcal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==held])
        assert not(set(fit.tolist())&set(dev.tolist()) or set(fit.tolist())&set(test.tolist()))
        seed();flat=x[fit].reshape(-1,769);labels=targets[fit].flatten();pos=torch.where(labels)[0];neg=torch.where(~labels)[0]
        hard=neg[flat[neg,-1].float()>=torch.quantile(flat[neg,-1].float(),.9)];assert len(pos)>0 and len(hard)>0
        stats=flat[torch.randperm(len(flat))[:8192]].float();mean=stats.mean(0).cuda();std=stats.std(0).clamp_min(.01).cuda()
        model=PatchHead().cuda();before=snapshot(model);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.00001)
        best=-1.;history=[];gradient=False;start=time.monotonic()
        for epoch in range(60):
            model.train();total=0.
            for _ in range(8):
                ids=torch.cat((pos[torch.randint(len(pos),(256,))],neg[torch.randint(len(neg),(128,))],hard[torch.randint(len(hard),(128,))]));inp=(flat[ids].cuda().float()-mean)/std;target=labels[ids].cuda().float()
                opt.zero_grad(set_to_none=True);logits=model(inp);loss=F.binary_cross_entropy_with_logits(logits,target);assert torch.isfinite(loss);loss.backward()
                gradient=gradient or bool(model.layers[0].weight.grad.abs().sum()>0);torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=float(loss.detach())
            scheduler.step()
            if (epoch+1)%5==0:
                cs=image_score(score(model,x[cal],mean,std));threshold=float(torch.quantile(cs,.95));ds=image_score(score(model,x[dev],mean,std));stats=binary(y[dev],ds>threshold)
                balanced=.5*(stats['hits']/stats['missing']+1-stats['false_alarms']/stats['normal']);area=auc(y[dev],ds);selection=.5*(area+balanced)
                history.append({'epoch':epoch+1,'loss':total/8,'development_auc':area,'development_balanced_accuracy':balanced,'selection_score':selection})
                if selection>best:best=selection;saved=snapshot(model);selected_epoch=epoch+1
        model.load_state_dict(saved);cs=image_score(score(model,x[heldcal],mean,std));threshold=float(torch.quantile(cs,.95));prob=score(model,x[test],mean,std);sc=image_score(prob)
        ck=out/(held+'.pt');torch.save({'state':saved,'mean':mean.cpu(),'std':std.cpu(),'threshold':threshold,'category':held,'backbone_frozen':True,'can_advance':False},ck)
        change=proof(before,model);assert gradient and change['changed_encoder_tensors']>0
        evidence={'cuda':True,'head_gradients_observed':gradient,'changed_head_tensors':change['changed_encoder_tensors'],'max_head_delta':change['max_encoder_delta'],'changed_backbone_tensors':0,'seconds':time.monotonic()-start}
        folds.append({**{k:fold[k] for k in ['held_out','development_category','fit_paths','development_paths','evaluation_paths']},'selected_epoch':selected_epoch,'threshold':threshold,'history':history,'proof':evidence,'checkpoint_sha256':sha(ck),'bank_sha256':sha(out/(held+'-normal-bank.pt'))})
        dump(out/'folds.json',folds)
        basecal=x[heldcal,:,-1].float().topk(10,dim=1).values.mean(1);base_threshold=float(torch.quantile(basecal,.95));base_scores=x[test,:,-1].float().topk(10,dim=1).values.mean(1)
        for i,s,p,bs in zip(test,sc,prob,base_scores):
            pred=restore(p,sizes[i])>.5;gt=full_gt[i].bool();iou=float((pred&gt).sum()/(pred|gt).sum().clamp_min(1)) if y[i] else None
            rows.append({**records[i],'score':float(s),'raw_error':bool(s>threshold),'mask_iou_at_half':iou})
            controls.append({**records[i],'score':float(bs),'raw_error':bool(bs>base_threshold),'threshold':base_threshold})
        dump(out/'oof-partial.json',rows);print('completed',held,'epoch',selected_epoch,flush=True)
        del model;torch.cuda.empty_cache()
    def aggregate(rs):
        result=binary(torch.tensor([r['label'] for r in rs]),torch.tensor([r['raw_error'] for r in rs]));result['category_mean_auc']=float(np.mean([auc([r['label'] for r in rs if r['category']==c],[r['score'] for r in rs if r['category']==c]) for c in cats]));return result
    assert sorted((r['path'],r['label']) for r in rows)==sorted((r['path'],r['label']) for r in oldreport['rows'])
    dump(out/'comparison.json',{'task':'real missing detection, fixed normal patch correspondence plus GPU-trained head','previous_v3':aggregate(v3['rows']),'previous_v4':aggregate(oldreport['rows']),'untrained_patch_control':aggregate(controls),'current':aggregate(rows),'current_missing_iou':float(np.mean([r['mask_iou_at_half'] for r in rows if r['label']])),'cropped_away_missing_masks':sum(crop_missing),'encoder_sha256':sha(encoder_ck),'rows':rows,'control_rows':controls,'same_folds_as_v4':True,'evaluation_reused':True,'can_advance':False})
if __name__=='__main__':main()

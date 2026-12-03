"""Paired aligned/unaligned spatial training on identical original held-category folds."""
from common import *
from geometry import rgb,descriptor,choose,warp,crop_box,restore,cv2
from model import Encoder,SpatialHead,tensor,pair_features,image_score,auc,mask_ap,infer
import math,time

def aggregate(rows):
    if not rows:return None
    result=binary(torch.tensor([r['label'] for r in rows]),torch.tensor([r['raw_error'] for r in rows]))
    cats=sorted({r['category'] for r in rows});values=[]
    for cat in cats:
        rs=[r for r in rows if r['category']==cat]
        if len({r['label'] for r in rs})==2:values.append(auc([r['label'] for r in rs],[r['score'] for r in rs]))
    result['category_mean_auc']=float(np.mean(values)) if values else None;return result

def main():
    out=begin('lego',Path(__file__));started=read(out/'started.json')
    for name in ['geometry.py','model.py']:started[name+'_sha256']=sha(ROOT/name)
    started['opencv_version']=cv2.__version__;dump(out/'started.json',started)
    records=read(R/'recovery_v5/results/lego/records.json');fold_template=read(R/'recovery_v5/results/lego/folds.json');initial_path=R/'lego_mad_v2/weights/resnet18-f37072fd.pth'
    oldpaths=[R/'recovery_v5/results/lego/comparison.json',R/'recovery_v5/results/lego/folds.json',R/'pretraining_v4/results/lego/comparison.json',R/'target_errors_v3/results/lego/comparison.json',initial_path]
    dump(out/'previous-lock.json',{str(p.relative_to(R)):sha(p) for p in oldpaths})
    enc=Encoder(torch.load(initial_path,weights_only=True)).cuda().eval().requires_grad_(False);arrays=[];sizes=[];descs=[];keys=[];gt=[];full_gt=[]
    for i,r in enumerate(records):
        assert sha(R/r['path'])==r['sha256'];a,size=rgb(R/r['path']);arrays.append(a);sizes.append(size);descs.append(descriptor(a))
        with torch.inference_mode():_,key=enc(normalize(tensor(a)));keys.append(key[0].cpu())
        if r['label']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');assert im.size==size;crop=torch.from_numpy((np.array(im.crop(crop_box(size)).resize((192,192),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None]
                mask=F.max_pool2d(crop,4)[0];full=torch.from_numpy((np.array(im.resize((96,96),Image.Resampling.NEAREST))>127).astype(np.float32))[None]
        else:mask=torch.zeros(1,48,48);full=torch.zeros(1,96,96)
        gt.append(mask);full_gt.append(full)
        if i%100==0:print('prepared',i,flush=True)
    keys=torch.stack(keys);alignments=[];aligned=[];unaligned=[]
    for i,r in enumerate(records):
        choices=[j for j,s in enumerate(records) if s['category']==r['category'] and s['role']=='fit' and j!=i]
        best=(keys[i]@keys[choices].T).argsort(descending=True)[:8].tolist();candidates=[choices[j] for j in best]
        j,result=choose(descs[i],descs,candidates);registered,valid=warp(arrays[j],result)
        aligned.append(pair_features(enc,arrays[i],registered,valid));unaligned.append(pair_features(enc,arrays[i],arrays[j],np.ones((384,384),np.uint8)))
        alignments.append({'path':r['path'],'reference':records[j]['path'],'candidate_references':[records[k]['path'] for k in candidates],**result})
        if i%50==0:print('aligned',i,'accepted',sum(a['success'] for a in alignments),flush=True)
    dump(out/'alignments.json',alignments);dump(out/'records.json',records)
    enc_ck=out/'encoder.pt';torch.save({'state':snapshot(enc),'frozen':True},enc_ck);del enc,arrays,descs
    cache=ROOT/'cache';cache.mkdir(exist_ok=True)
    ax=torch.stack(aligned);del aligned;torch.save(ax,cache/'aligned.pt');del ax
    ux=torch.stack(unaligned);del unaligned;torch.save(ux,cache/'unaligned.pt');del ux
    target=torch.stack(gt);full_gt=torch.stack(full_gt);y=torch.tensor([r['label'] for r in records]);lookup={r['path']:i for i,r in enumerate(records)};folds=[];all_rows={}
    for arm in ['aligned','unaligned_same_reference']:
        x=torch.load(cache/('aligned.pt' if arm=='aligned' else 'unaligned.pt'),weights_only=True);rows=[]
        for template in fold_template:
            held=template['held_out'];devcat=template['development_category'];fit=torch.tensor([lookup[p] for p in template['fit_paths']]);dev=torch.tensor([lookup[p] for p in template['development_paths']]);test=torch.tensor([lookup[p] for p in template['evaluation_paths']])
            cal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==devcat]);heldcal=torch.tensor([i for i,r in enumerate(records) if r['role']=='calibration' and r['category']==held])
            assert not(set(fit.tolist())&set(dev.tolist()) or set(fit.tolist())&set(test.tolist()))
            seed();head=SpatialHead().cuda();before=snapshot(head);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.00001)
            scaler=torch.amp.GradScaler('cuda');pos=fit[y[fit]==1];neg=fit[y[fit]==0];best=-1.;gradient=False;history=[];start=time.monotonic()
            for epoch in range(30):
                head.train();steps=math.ceil(len(fit)/8);total=0.
                for _ in range(steps):
                    ids=torch.cat((pos[torch.randint(len(pos),(4,))],neg[torch.randint(len(neg),(4,))]));inp=x[ids].cuda().float();valid=inp[:,-1:];mask=target[ids].cuda()*valid;opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.float16):logits=head(inp)
                    logits=logits.float();pixel=F.binary_cross_entropy_with_logits(logits,mask,reduction='none');dims=(1,2,3)
                    fg=(pixel*mask).sum(dims)/mask.sum(dims).clamp_min(1);bg=(pixel*(valid-mask)).sum(dims)/(valid-mask).sum(dims).clamp_min(1)
                    p=logits.sigmoid()*valid;dice=1-(2*(p[:4]*mask[:4]).sum(dims)+1)/(p[:4].sum(dims)+mask[:4].sum(dims)+1)
                    loss=.5*fg[:4].mean()+.5*bg.mean()+.25*dice.mean();assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
                    gradient=gradient or bool(head.net[0].weight.grad.abs().sum()>0);torch.nn.utils.clip_grad_norm_(head.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
                schedule.step()
                if (epoch+1)%3==0:
                    dp=infer(head,x[dev]);ds=image_score(dp);area=auc(y[dev],ds);ap=float(np.mean([mask_ap(p,target[i]) for i,p in zip(dev,dp) if y[i]]));selection=.5*(area+ap)
                    history.append({'epoch':epoch+1,'loss':total/steps,'development_auc':area,'development_coarse_ap':ap,'selection_score':selection})
                    if selection>best:best=selection;saved=snapshot(head);selected_epoch=epoch+1
            head.load_state_dict(saved);threshold=float(torch.quantile(image_score(infer(head,x[heldcal])),.95));prob=infer(head,x[test]);sc=image_score(prob)
            ck=out/(arm+'-'+held+'.pt');torch.save({'state':saved,'threshold':threshold,'category':held,'arm':arm,'can_advance':False},ck)
            change=proof(before,head);assert gradient and change['changed_encoder_tensors']>0
            evidence={'cuda':True,'head_gradients_observed':gradient,'changed_head_tensors':change['changed_encoder_tensors'],'max_head_delta':change['max_encoder_delta'],'changed_backbone_tensors':0,'seconds':time.monotonic()-start}
            folds.append({**{k:template[k] for k in ['held_out','development_category','fit_paths','development_paths','evaluation_paths']},'arm':arm,'selected_epoch':selected_epoch,'history':history,'threshold':threshold,'proof':evidence,'checkpoint_sha256':sha(ck)});dump(out/'folds.json',folds)
            for i,s,p in zip(test,sc,prob):
                pred=restore(p,sizes[i])>.5;truth=full_gt[i].bool();iou=float((pred&truth).sum()/(pred|truth).sum().clamp_min(1)) if y[i] else None
                rows.append({**records[i],'reference':alignments[i]['reference'],'alignment_success':alignments[i]['success'],'score':float(s),'raw_error':bool(s>threshold),'mask_iou_at_half':iou,'coarse_mask_ap':mask_ap(p,target[i]) if y[i] else None})
            dump(out/(arm+'-partial.json'),rows);print('completed',arm,held,'epoch',selected_epoch,flush=True);del head;torch.cuda.empty_cache()
        all_rows[arm]=rows;del x
    old=read(R/'recovery_v5/results/lego/comparison.json');assert sorted((r['path'],r['label']) for r in all_rows['aligned'])==sorted((r['path'],r['label']) for r in old['rows'])
    accepted=[a for a in alignments if a['success']];coverage={'all_images':len(records),'accepted':len(accepted),'evaluation_images':len(all_rows['aligned']),'evaluation_accepted':sum(r['alignment_success'] for r in all_rows['aligned']),'median_matched_error_before_px':float(np.median([a['median_error_before_px'] for a in accepted])) if accepted else None,'median_matched_error_after_px':float(np.median([a['median_error_after_px'] for a in accepted])) if accepted else None,'warning':'fitted feature-match residual, not independent 3D pose accuracy'}
    report={'task':'2D affine aligned reference and spatial neighborhood missing comparison','previous':{'v3':old['previous_v3'],'v4':old['previous_v4'],'v5':old['current']},'arms':{arm:{'full_raw':aggregate(rows),'aligned_subset_raw':aggregate([r for r in rows if r['alignment_success']]),'mean_missing_iou':float(np.mean([r['mask_iou_at_half'] for r in rows if r['label']])),'mean_missing_coarse_ap':float(np.mean([r['coarse_mask_ap'] for r in rows if r['label']]))} for arm,rows in all_rows.items()},'alignment':coverage,'encoder_sha256':sha(enc_ck),'rows':all_rows,'evaluation_reused':True,'identity_fallback_in_full_raw_metrics':True,'can_advance':False}
    dump(out/'comparison.json',report)
if __name__=='__main__':main()

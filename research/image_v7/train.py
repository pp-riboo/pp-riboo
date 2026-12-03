"""Nested cross-fitting and image-level supervision; untouched v6 localization."""
from common import *
from geometry import rgb,crop_box
from model import SpatialHead,infer,auc
from aggregation import feature_vector,support_mask,condition,ImageHead,classify,FEATURE_NAMES
import math,time,shutil

def aggregate(rows):
    if not rows:return None
    ans=binary(torch.tensor([r['label'] for r in rows]),torch.tensor([r['raw_error'] for r in rows]))
    per=[]
    for cat in sorted({r['category'] for r in rows}):
        rs=[r for r in rows if r['category']==cat]
        if len({r['label'] for r in rs})==2:per.append(auc([r['label'] for r in rs],[r['score'] for r in rs]))
    ans['category_mean_auc']=float(np.mean(per)) if per else None
    return ans

def weights(labels,groups):
    w=torch.zeros(len(labels))
    for label in [0,1]:
        cats=sorted(set(g for g,y in zip(groups,labels) if int(y)==label))
        for cat in cats:
            mask=torch.tensor([g==cat and int(y)==label for g,y in zip(groups,labels)])
            w[mask]=1/(2*len(cats)*int(mask.sum()))
    assert abs(float(w.sum())-1)<1e-5
    return w

def pixel_fit(x,target,y,ids):
    seed();head=SpatialHead().cuda();before=snapshot(head);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,6,eta_min=.00001);scaler=torch.amp.GradScaler('cuda')
    pos=ids[y[ids]==1];neg=ids[y[ids]==0];gradient=False;history=[]
    for epoch in range(6):
        head.train();total=0.;steps=math.ceil(len(ids)/8)
        for _ in range(steps):
            ix=torch.cat((pos[torch.randint(len(pos),(4,))],neg[torch.randint(len(neg),(4,))]));inp=x[ix].cuda().float();valid=inp[:,-1:];mask=target[ix].cuda()*valid;opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):logit=head(inp)
            logit=logit.float();bce=F.binary_cross_entropy_with_logits(logit,mask,reduction='none');dims=(1,2,3)
            fg=(bce*mask).sum(dims)/mask.sum(dims).clamp_min(1);bg=(bce*(valid-mask)).sum(dims)/(valid-mask).sum(dims).clamp_min(1)
            p=logit.sigmoid()*valid;dice=1-(2*(p[:4]*mask[:4]).sum(dims)+1)/(p[:4].sum(dims)+mask[:4].sum(dims)+1)
            loss=.5*fg[:4].mean()+.5*bg.mean()+.25*dice.mean();assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt);gradient=gradient or bool(head.net[0].weight.grad.abs().sum()>0)
            torch.nn.utils.clip_grad_norm_(head.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
        scheduler.step();history.append(total/steps)
    delta=proof(before,head);assert gradient and delta['changed_encoder_tensors']>0
    return head,{'cuda':True,'gradients_observed':gradient,'changed_head_tensors':delta['changed_encoder_tensors'],'max_head_delta':delta['max_encoder_delta'],'epochs':6,'loss_history':history}

def extract(head,ids,x,ux,supports,alignments):
    p=infer(head,x[ids]);u=infer(head,ux[ids])
    return torch.stack([feature_vector(a,b,x[i],supports[i],alignments[i]) for i,a,b in zip(ids.tolist(),p[:,0].numpy(),u[:,0].numpy())])

def image_fit(train_x,train_y,groups,dev_x,dev_y):
    center=train_x.mean(0);scale=train_x.std(0).clamp_min(.1)
    tx=((train_x-center)/scale).clamp(-8,8).cuda();dx=((dev_x-center)/scale).clamp(-8,8).cuda();ty=train_y.float().cuda();dy=dev_y.float().cuda()
    tw=weights(train_y,groups).cuda();dw=weights(dev_y,['dev']*len(dev_y)).cuda();best=(-1.,float('-inf'));selected=None;histories=[]
    for kind in ['linear','mlp16']:
        seed();model=ImageHead(kind).cuda();before=snapshot(model);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.1);gradient=False
        for epoch in range(300):
            model.train();opt.zero_grad(set_to_none=True);logit=model(tx)
            loss=(F.binary_cross_entropy_with_logits(logit,ty,reduction='none')*tw).sum()+.01*sum(v.square().mean() for v in model.parameters());assert torch.isfinite(loss)
            loss.backward();gradient=gradient or any(bool(p.grad.abs().sum()>0) for p in model.parameters());opt.step()
            if (epoch+1)%25==0:
                model.eval()
                with torch.no_grad():dp=model(dx);bce=float((F.binary_cross_entropy_with_logits(dp,dy,reduction='none')*dw).sum());area=auc(dev_y,dp.sigmoid().cpu())
                histories.append({'kind':kind,'epoch':epoch+1,'train_loss':float(loss.detach()),'development_auc':area,'development_balanced_bce':bce})
                if (area,-bce)>best:
                    best=(area,-bce);change=proof(before,model);selected={'kind':kind,'state':snapshot(model),'training_center':center,'training_scale':scale,'selected_epoch':epoch+1,'development_auc':area,'development_balanced_bce':bce,'proof':{'cuda':True,'gradients_observed':gradient,'changed_head_tensors':change['changed_encoder_tensors'],'max_head_delta':change['max_encoder_delta']}}
        del model
    assert selected['proof']['gradients_observed'] and selected['proof']['changed_head_tensors']>0
    return selected,histories

def main():
    start=time.monotonic();out=begin('lego',Path(__file__));prior=R/'pose_v6';records=read(prior/'results/lego/records.json');alignments=read(prior/'results/lego/alignments.json')
    templates=[f for f in read(prior/'results/lego/folds.json') if f['arm']=='aligned'];old=read(prior/'results/lego/comparison.json');oldrows={r['path']:r for r in old['rows']['aligned']}
    started=read(out/'started.json');started.update({name+'_sha256':sha(ROOT/name) for name in ['aggregation.py','model.py','geometry.py']});started['torch']=str(torch.__version__);started['numpy']=np.__version__;dump(out/'started.json',started)
    locks=list((prior/'results/lego').glob('*.pt'))+[prior/'results/lego/comparison.json',prior/'results/lego/folds.json',prior/'cache/aligned.pt',prior/'cache/unaligned.pt',R.parent/'dist/pose-v6-release.zip']
    dump(out/'previous-lock.json',{str(p.relative_to(R.parent)):sha(p) for p in locks})
    for name in ['records.json','alignments.json','encoder.pt']:shutil.copyfile(prior/'results/lego'/name,out/name)
    y=torch.tensor([r['label'] for r in records]);lookup={r['path']:i for i,r in enumerate(records)};supports=[];targets=[]
    for r,a in zip(records,alignments):
        assert r['path']==a['path'] and sha(R/r['path'])==r['sha256'];reference,_=rgb(R/a['reference']);supports.append(support_mask(reference,a))
        if r['label']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:
                crop=torch.from_numpy((np.array(im.convert('L').crop(crop_box(im.size)).resize((192,192),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None]
                targets.append(F.max_pool2d(crop,4)[0])
        else:targets.append(torch.zeros(1,48,48))
    target=torch.stack(targets);x=torch.load(prior/'cache/aligned.pt',weights_only=True);ux=torch.load(prior/'cache/unaligned.pt',weights_only=True)
    assert len(x)==len(records)==460;rows=[];folds=[];inner_ledgers=[];categories=sorted({r['category'] for r in records})
    print('prepared',len(records),'photos; GPU nested image training',flush=True)
    for template in templates:
        held=template['held_out'];devcat=template['development_category'];source=[c for c in categories if c not in [held,devcat]];train_feats=[];train_labels=[];groups=[];meta_paths=[]
        for category in source:
            fit=torch.tensor([i for i,r in enumerate(records) if r['role']=='fit' or (r['role']=='test' and r['category'] in source and r['category']!=category)])
            ids=torch.tensor([i for i,r in enumerate(records) if r['category']==category and r['role']=='test']);cal=torch.tensor([i for i,r in enumerate(records) if r['category']==category and r['role']=='calibration'])
            forbidden={lookup[p] for p in template['development_paths']+template['evaluation_paths']}|set(ids.tolist())|set(cal.tolist());assert not(set(fit.tolist())&forbidden)
            head,evidence=pixel_fit(x,target,y,fit);raw=extract(head,ids,x,ux,supports,alignments);calraw=extract(head,cal,x,ux,supports,alignments)
            train_feats.extend([condition(raw,calraw),condition(calraw,calraw,True)]);train_labels.extend([y[ids],y[cal]]);groups.extend([category]*(len(ids)+len(cal)));meta_paths.extend([records[i]['path'] for i in ids.tolist()+cal.tolist()])
            ck=out/f'inner-{held}-{category}.pt';torch.save({'state':snapshot(head),'outer_held':held,'crossfit_category':category,'can_advance':False},ck)
            inner_ledgers.append({'outer_held':held,'outer_development':devcat,'crossfit_category':category,'fit_paths':[records[i]['path'] for i in fit.tolist()],'prediction_paths':[records[i]['path'] for i in ids.tolist()+cal.tolist()],'proof':evidence,'checkpoint_sha256':sha(ck)})
            dump(out/'inner-folds.json',inner_ledgers);print('crossfit',held,category,'completed',flush=True);del head;torch.cuda.empty_cache()
        train_x=torch.cat(train_feats);train_y=torch.cat(train_labels)
        dev=torch.tensor([lookup[p] for p in template['development_paths']]);devcal=torch.tensor([i for i,r in enumerate(records) if r['category']==devcat and r['role']=='calibration'])
        ck=prior/'results/lego'/f'aligned-{held}.pt';assert sha(ck)==template['checkpoint_sha256'];shutil.copyfile(ck,out/f'localizer-{held}.pt')
        outer=SpatialHead().cuda().eval();outer.load_state_dict(torch.load(ck,weights_only=True)['state'])
        devraw=extract(outer,dev,x,ux,supports,alignments);devcalraw=extract(outer,devcal,x,ux,supports,alignments)
        selected,history=image_fit(train_x,train_y,groups,condition(devraw,devcalraw),y[dev])
        # Save the selection before any held test feature or score is calculated.
        selection={'held_out':held,'development_category':devcat,'kind':selected['kind'],'selected_epoch':selected['selected_epoch'],'development_auc':selected['development_auc'],'development_balanced_bce':selected['development_balanced_bce'],'history':history}
        dump(out/f'selection-{held}.json',selection)
        heldcal=torch.tensor([i for i,r in enumerate(records) if r['category']==held and r['role']=='calibration']);calraw=extract(outer,heldcal,x,ux,supports,alignments)
        selected.update({'normal_features':calraw,'category':held,'can_advance':False,'feature_names':FEATURE_NAMES,'localizer_sha256':sha(ck)})
        scores=classify(selected,calraw,leave_one_out=True);selected['threshold']=float(torch.quantile(scores,.95));classifier=out/f'image-{held}.pt';torch.save(selected,classifier)
        test=torch.tensor([lookup[p] for p in template['evaluation_paths']]);raw=extract(outer,test,x,ux,supports,alignments);scores=classify(selected,raw)
        torch.save({'training_features':train_x,'training_labels':train_y,'groups':groups,'meta_paths':meta_paths,'development_raw':devraw,'development_calibration_raw':devcalraw,'development_labels':y[dev],'held_calibration_raw':calraw,'test_raw':raw,'test_paths':template['evaluation_paths']},out/f'features-{held}.pt')
        folds.append({**{k:template[k] for k in ['held_out','development_category','fit_paths','development_paths','evaluation_paths']},'meta_training_paths':meta_paths,'kind':selected['kind'],'selected_epoch':selected['selected_epoch'],'development_auc':selected['development_auc'],'threshold':selected['threshold'],'proof':selected['proof'],'classifier_sha256':sha(classifier),'localizer_sha256':sha(ck),'selection_sha256':sha(out/f'selection-{held}.json')})
        for i,s in zip(test.tolist(),scores):rows.append({**oldrows[records[i]['path']],'previous_v6_score':oldrows[records[i]['path']]['score'],'score':float(s),'raw_error':bool(s>selected['threshold'])})
        dump(out/'folds.json',folds);dump(out/'partial.json',rows);print('image classifier',held,'selected',selected['kind'],selected['selected_epoch'],'dev AUC',selected['development_auc'],flush=True);del outer;torch.cuda.empty_cache()
    assert sorted(r['path'] for r in rows)==sorted(oldrows)
    result={'current':{'full_raw':aggregate(rows),'aligned_subset_raw':aggregate([r for r in rows if r['alignment_success']]),'mean_missing_iou':old['arms']['aligned']['mean_missing_iou'],'mean_missing_coarse_ap':old['arms']['aligned']['mean_missing_coarse_ap']},'previous':{**old['previous'],'v6':old['arms']['aligned']},'rows':rows,'alignment':old['alignment'],'encoder_sha256':sha(out/'encoder.pt'),'evaluation_reused':True,'identity_fallback_in_full_raw_metrics':True,'localization_unchanged':True,'seconds':time.monotonic()-start,'inner_models':len(inner_ledgers),'image_candidates_trained':12,'can_advance':False}
    dump(out/'comparison.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','previous']},indent=2),flush=True)
if __name__=='__main__':main()

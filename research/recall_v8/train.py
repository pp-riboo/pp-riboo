"""Train stable recall-oriented classifiers; lock thresholds before held evaluation."""
from common import *
from aggregation import FEATURE_NAMES,classify as old_score
from decision import stable_condition,DecisionHead,group_weights,choose_threshold,score,aggregate
from model import auc
import time,shutil

def prepare_train(features,records):
    raw=features['training_features'][:,:len(FEATURE_NAMES)];paths=features['meta_paths'];y=features['training_labels'];groups=features['groups']
    calids=torch.tensor([i for i,p in enumerate(paths) if records[p]['role']=='calibration']);pool=raw[calids]
    assert len(pool)==40
    pooled=(torch.quantile(pool,.75,dim=0)-torch.quantile(pool,.25,dim=0))/1.349
    output=torch.zeros(len(raw),len(FEATURE_NAMES)*2)
    for category in sorted(set(groups)):
        ids=torch.tensor([i for i,g in enumerate(groups) if g==category]);ci=torch.tensor([i for i in ids.tolist() if records[paths[i]]['role']=='calibration']);other=torch.tensor([i for i in ids.tolist() if records[paths[i]]['role']!='calibration'])
        assert len(ci)==10
        output[ci]=stable_condition(raw[ci],raw[ci],pooled,True);output[other]=stable_condition(raw[other],raw[ci],pooled)
    return output,y,groups,pooled

def fit(tx,y,groups,dx,dy):
    center=tx.mean(0);scale=tx.std(0).clamp_min(.2);tx=((tx-center)/scale).clamp(-6,6).cuda();dx=((dx-center)/scale).clamp(-6,6).cuda()
    tw=group_weights(y,groups).cuda();dw=group_weights(dy,['dev']*len(dy)).cuda();ty=y.float().cuda();dtarget=dy.float().cuda();tw=tw*torch.where(ty>0,1.5,1.);tw=tw/tw.sum()
    pairs=[]
    for c in sorted(set(groups)):
        pos=torch.tensor([i for i,g in enumerate(groups) if g==c and y[i]],device='cuda');neg=torch.tensor([i for i,g in enumerate(groups) if g==c and not y[i]],device='cuda');pairs.append((pos,neg))
    best=None;saved=None;history=[];candidate_proofs=[]
    for kind in ['linear','mlp8']:
        seed();model=DecisionHead(kind).cuda();before=snapshot(model);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.15);gradient=False
        for epoch in range(300):
            model.train();opt.zero_grad(set_to_none=True);logits=model(tx);bce=(F.binary_cross_entropy_with_logits(logits,.025+.95*ty,reduction='none')*tw).sum()
            ranking=torch.stack([F.softplus(1-logits[pos,None]+logits[neg][None,:]).mean() for pos,neg in pairs]).mean()
            loss=bce+.2*ranking+.03*sum(p.square().mean() for p in model.parameters());assert torch.isfinite(loss);loss.backward();gradient=gradient or any(bool(p.grad.abs().sum()>0) for p in model.parameters());opt.step()
            if (epoch+1)%25==0:
                model.eval()
                with torch.no_grad():devlogits=model(dx);ds=devlogits.sigmoid().cpu();devbce=float((F.binary_cross_entropy_with_logits(devlogits,dtarget,reduction='none')*dw).sum())
                operating=choose_threshold(dy,ds);area=auc(dy,ds);key=(operating['f2'],-operating['false_positive_rate'],area,-devbce)
                history.append({'kind':kind,'epoch':epoch+1,'loss':float(loss.detach()),'development_auc':area,'development_bce':devbce,'operating':operating})
                if best is None or key>best:
                    best=key;change=proof(before,model);saved={'kind':kind,'state':snapshot(model),'training_center':center,'training_scale':scale,'selected_epoch':epoch+1,'threshold':operating['threshold'],'development_operating':operating,'development_auc':area,'development_bce':devbce,'proof':{'cuda':True,'gradients_observed':gradient,'changed_head_tensors':change['changed_encoder_tensors'],'max_head_delta':change['max_encoder_delta']}}
        change=proof(before,model);candidate_proofs.append({'kind':kind,'cuda':True,'epochs':300,'gradients_observed':gradient,'changed_head_tensors':change['changed_encoder_tensors'],'max_head_delta':change['max_encoder_delta']})
    assert saved['proof']['gradients_observed']
    return saved,history,candidate_proofs

def main():
    start=time.monotonic();out=begin('lego',Path(__file__));prior=R/'image_v7/results/lego';old=read(prior/'comparison.json');templates=read(prior/'folds.json');records_list=read(prior/'records.json');records={r['path']:r for r in records_list};folds=[]
    started=read(out/'started.json');started.update({n+'_sha256':sha(ROOT/n) for n in ['decision.py','aggregation.py','geometry.py','model.py']});started.update(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),numpy=np.__version__);dump(out/'started.json',started)
    locks=list(prior.glob('*.pt'))+[prior/'folds.json',prior/'inner-folds.json',prior/'comparison.json',R/'target_errors_v3/results/lego/comparison.json',R.parent/'dist/image-v7-release.zip']
    dump(out/'previous-lock.json',{str(p.relative_to(R.parent)):sha(p) for p in locks})
    for name in ['records.json','alignments.json','inner-folds.json','encoder.pt']:shutil.copyfile(prior/name,out/name)
    # Phase1: no test_raw or held labels are accessed for any candidate or threshold selection.
    for template in templates:
        held=template['held_out'];features=torch.load(prior/f'features-{held}.pt',weights_only=True);tx,y,groups,pool=prepare_train(features,records)
        devraw=features['development_raw'];devcal=features['development_calibration_raw'];dy=torch.cat((features['development_labels'],torch.zeros(len(devcal),dtype=torch.long)))
        dx=torch.cat((stable_condition(devraw,devcal,pool),stable_condition(devcal,devcal,pool,True)))
        bundle,history,proofs=fit(tx,y,groups,dx,dy)
        oldbundle=torch.load(prior/f'image-{held}.pt',weights_only=True);oldbundle['normal_features']=devcal
        olddev=torch.cat((old_score(oldbundle,devraw),old_score(oldbundle,devcal,leave_one_out=True)));oldoperating=choose_threshold(dy,olddev)
        bundle.update(normal_features=features['held_calibration_raw'],pooled_normal_scale=pool,category=held,feature_names=FEATURE_NAMES,can_advance=False,localizer_sha256=template['localizer_sha256'])
        hc=score(bundle,bundle['normal_features'],leave_one_out=True);bundle['p95_control_threshold']=float(torch.quantile(hc,.95));ck=out/f'image-{held}.pt';torch.save(bundle,ck)
        for original,dest in [(f'localizer-{held}.pt',f'localizer-{held}.pt'),(f'image-{held}.pt',f'v7-{held}.pt')]:shutil.copyfile(prior/original,out/dest)
        devpaths=template['development_paths']+[r['path'] for r in records_list if r['category']==template['development_category'] and r['role']=='calibration']
        assert not(set(devpaths)&set(template['meta_training_paths']))
        selection={'held_out':held,'development_category':template['development_category'],'selected_kind':bundle['kind'],'selected_epoch':bundle['selected_epoch'],'threshold':bundle['threshold'],'p95_control_threshold':bundle['p95_control_threshold'],'v7_threshold_only_operating':oldoperating,'v8_development_operating':bundle['development_operating'],'history':history,'all_candidate_gradient_proofs':proofs,'threshold_fit_paths':devpaths,'held_labels_used_for_selection':False}
        dump(out/f'selection-{held}.json',selection)
        folds.append({**template,'kind':bundle['kind'],'selected_epoch':bundle['selected_epoch'],'development_auc':bundle['development_auc'],'threshold':bundle['threshold'],'p95_control_threshold':bundle['p95_control_threshold'],'v7_threshold_only':oldoperating['threshold'],'proof':bundle['proof'],'classifier_sha256':sha(ck),'v7_classifier_sha256':sha(out/f'v7-{held}.pt'),'selection_sha256':sha(out/f'selection-{held}.json'),'threshold_fit_paths':devpaths})
        torch.save({'training_features':tx,'training_labels':y,'groups':groups,'development_features':dx,'development_labels':dy,'development_v7_scores':olddev},out/f'audit-{held}.pt')
        print('trained and selected',held,bundle['kind'],bundle['selected_epoch'],'development F2',round(bundle['development_operating']['f2'],4),flush=True)
    dump(out/'folds.json',folds);dump(out/'selection-lock.json',{'all_six_models_frozen_before_held_inference':True,'files':{p.name:sha(p) for p in list(out.glob('image-*.pt'))+list(out.glob('selection-*.json'))},'folds_sha256':sha(out/'folds.json')})
    # Phase2: fixed models/operating points evaluated once on the reused held benchmark.
    arms={name:[] for name in ['v7_original','v7_development_threshold_only','v8_retrained_development_threshold','v8_retrained_normal_p95_control']};oldrows={r['path']:r for r in old['rows']}
    for f in folds:
        held=f['held_out'];features=torch.load(prior/f'features-{held}.pt',weights_only=True);bundle=torch.load(out/f'image-{held}.pt',weights_only=True);scores=score(bundle,features['test_raw']);torch.save({'raw':features['test_raw'],'paths':features['test_paths']},out/f'evaluation-{held}.pt')
        for path,s in zip(features['test_paths'],scores):
            r=oldrows[path];arms['v7_original'].append(r);arms['v7_development_threshold_only'].append({**r,'raw_error':r['score']>f['v7_threshold_only']})
            for name,t in [('v8_retrained_development_threshold',bundle['threshold']),('v8_retrained_normal_p95_control',bundle['p95_control_threshold'])]:arms[name].append({**r,'score':float(s),'raw_error':bool(s>t),'threshold':t})
    report={'arms':{name:{'full_raw':aggregate(rows),'aligned_subset_raw':aggregate([r for r in rows if r['alignment_success']])} for name,rows in arms.items()},'previous_v3':old['previous']['v3'],'rows':arms,'localization':{k:old['current'][k] for k in ['mean_missing_iou','mean_missing_coarse_ap']},'alignment':old['alignment'],'encoder_sha256':sha(out/'encoder.pt'),'evaluation_reused':True,'identity_fallback_in_full_raw_metrics':True,'can_advance':False,'seconds':time.monotonic()-start,'trained_image_candidates':12,'reused_nested_pixel_models':24}
    dump(out/'comparison.json',report);print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':main()

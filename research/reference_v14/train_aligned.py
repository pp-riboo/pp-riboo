import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from model import auc
import time
ARMS14=['roi_support']

def main():
    setup();out=ROOT/'results/aligned';out.mkdir(exist_ok=True);start=time.monotonic()
    if (out/'started.json').exists():raise RuntimeError('Existing training preserved')
    c=Cache();by={r['path']:i for i,r in enumerate(c.rows)}
    for r in read(ROOT/'results/aligned-records.json'):
        c.align[by[r['path']]]={**c.align[by[r['path']]],'original_success':r['new_success'],'anchor_reference':r['reference'],'matched_reference':r['reference']}
    features=torch.load(ROOT/'cache/aligned-features.pt',weights_only=True);dump(out/'started.json',{'cuda':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'protocol_sha256':sha(ROOT/'alignment-protocol.json'),'source_sha256':sha(Path(__file__)),'roi_sha256':sha(ROOT/'roi.py'),'feature_cache_sha256':sha(ROOT/'cache/aligned-features.pt'),'segmentation_sha256':sha(ROOT/'results/segmentation.pt')});selection={};folds=[]
    for arm in ARMS14:
        raw=features['all' if arm=='all_centered' else 'roi']
        for k,held in enumerate(c.cats):
            dev=c.cats[(k+1)%6];ri=[i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test'] and c.align[i]['original_success']];cal=[i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role']=='calibration'];pool=(torch.quantile(raw[cal],.75,dim=0)-torch.quantile(raw[cal],.25,dim=0))/1.349;trainids=ri+cal if arm=='roi_support' else ri;groups=[c.rows[i]['category'] for i in trainids];inputs=[]
            for i in trainids:
                support=c.ids(c.rows[i]['category'],'calibration');support=[j for j in support if j!=i];inputs.append(centered(raw[i:i+1],raw[support],pool)[0])
            tx=torch.stack(inputs);scale=tx.square().mean(0).sqrt().clamp_min(.2);tx=(tx/scale).clamp(-6,6).cuda().double();ty=c.y[trainids].cuda().double();tw=group_weights(ty.cpu(),groups).cuda().double();vi=c.ids(dev,'test');dc=c.ids(dev,'calibration');dev_ids=vi+dc if arm=='roi_support' else vi;dx=torch.stack([centered(raw[i:i+1],raw[[j for j in dc if j!=i]],pool)[0] for i in dev_ids]);dx=(dx/scale).clamp(-6,6).cuda().double();dy=c.y[dev_ids].cuda().double();dw=group_weights(dy.cpu(),['dev']*len(dy)).cuda().double();pairs=[]
            for cat in sorted(set(groups)):
                pos=[i for i,g in enumerate(groups) if g==cat and ty[i]>0];neg=[i for i,g in enumerate(groups) if g==cat and ty[i]==0];pairs.append((pos,neg))
            folds.append({'arm':arm,'held':held,'development':dev,'training_paths':[c.rows[i]['path'] for i in trainids],'training_support_paths':[c.rows[i]['path'] for i in cal],'development_paths':[c.rows[i]['path'] for i in dev_ids]})
            for sv in SEEDS:
                best=None;hist=[]
                for reg in [.01,.1,1.]:
                    torch.manual_seed(sv);m=torch.nn.Linear(tx.shape[1],1).cuda().double();initial=snapshot(m);opt=torch.optim.LBFGS(m.parameters(),lr=1.,max_iter=400,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');calls=[0]
                    def closure():
                        opt.zero_grad();logits=m(tx).flatten();bce=(F.binary_cross_entropy_with_logits(logits,ty,reduction='none')*tw).sum();rank=torch.stack([F.softplus(1-logits[p,None]+logits[n][None,:]).mean() for p,n in pairs]).mean();loss=bce+.2*rank+reg/2*sum(p.square().sum() for p in m.parameters());loss.backward();calls[0]+=1;return loss
                    initial_loss=float(closure().detach());opt.step(closure);final_loss=float(closure().detach());grad=max(float(p.grad.abs().max()) for p in m.parameters())
                    with torch.no_grad():ds=m(dx).flatten().sigmoid().float().cpu();devbce=float((F.binary_cross_entropy_with_logits(m(dx).flatten(),dy,reduction='none')*dw).sum())
                    area=auc(dy.cpu(),ds);met=choose_recall(dy.cpu(),ds);name=f'{arm}-{held}-{sv}-{reg}.pt';b={'weight':m.weight.detach().cpu().flatten(),'bias':m.bias.detach().cpu().reshape(()),'arm':arm,'held':held,'development':dev,'seed':sv,'lambda':reg,'normal_features':raw[c.ids(held,'calibration')],'pooled_scale':pool,'scale':scale,'threshold':met['threshold'],'development_metrics':met,'development_auc':area,'development_bce':devbce,'training_paths':[c.rows[i]['path'] for i in trainids],'normal_support_paths':[c.rows[i]['path'] for i in c.ids(held,'calibration')],'parameters':tx.shape[1]+1,'max_weight_delta':max(float((v.detach().cpu()-initial[n]).abs().max()) for n,v in m.state_dict().items()),'initial_objective':initial_loss,'final_objective':final_loss,'gradient_max':grad,'closure_calls':calls[0],'can_advance':False};torch.save(b,out/name);hist.append({k:b[k] for k in ['lambda','development_metrics','development_auc','development_bce','initial_objective','final_objective','gradient_max','closure_calls']});key=(-met['false_positive_rate'],met['f1'],area,-devbce,reg)
                    if best is None or key>best:best=key;selected=name
                selection.setdefault(arm,{}).setdefault(str(sv),{})[held]={'checkpoint':selected,'sha256':sha(out/selected)};dump(out/f'{arm}-{held}-{sv}-history.json',hist);print('selected',arm,held,sv,selected,flush=True)
    dump(out/'folds.json',folds);dump(out/'selection.json',selection);decisions={}
    # Every threshold uses development only, including ensembles; all locked before held scoring.
    for arm in ARMS14:
        raw=features['all' if arm=='all_centered' else 'roi']
        for k,held in enumerate(c.cats):
            dev=c.cats[(k+1)%6];dc=c.ids(dev,'calibration');vi=c.ids(dev,'test')+(dc if arm=='roi_support' else []);dv=[]
            for sv in SEEDS:
                b=torch.load(out/selection[arm][str(sv)][held]['checkpoint'],weights_only=True);dv.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in dc if j!=i]]) for i in vi]))
            for index,name in [(i,str(s)) for i,s in enumerate(SEEDS)]+[(None,'ensemble')]:
                score=(dv[index] if index is not None else torch.stack(dv).mean(0)).sigmoid().float();met=choose_recall(c.y[vi],score);route=f'{arm}-{name}';decisions.setdefault(route,{})[held]={'threshold':met['threshold'],'development_metrics':met,'members':[selection[arm][str(s)][held] for s in SEEDS] if index is None else [selection[arm][str(SEEDS[index])][held]],'can_advance':False}
    dump(out/'decisions.json',decisions);results={};predictions={};loc={r['path']:r for r in read(R/'stability_v13/results/baseline-ensemble-original-predictions.json')}
    for route,bycat in decisions.items():
        arm=route.rsplit('-',1)[0];raw=features['all' if arm=='all_centered' else 'roi'];pred=[]
        for held,s in bycat.items():
            ids=c.ids(held,'test');logits=[]
            for member in s['members']:b=torch.load(out/member['checkpoint'],weights_only=True);logits.append(classify(b,raw[ids]))
            scores=torch.stack(logits).mean(0).sigmoid()
            for i,score in zip(ids,scores):pred.append({'path':c.rows[i]['path'],'category':held,'label':c.rows[i]['label'],'score':float(score),'threshold':s['threshold'],'raw_error':bool(score>s['threshold']),'registration_success':c.align[i]['original_success'],'iou':loc[c.rows[i]['path']]['iou'],'can_advance':False})
        results[route]=summarize(pred);predictions[route]=pred;dump(out/f'{route}-predictions.json',pred);m=results[route];print('RESULT',route,m['hits'],m['false_alarms'],'Pig',m['by_category']['Pig']['hits'],m['by_category']['Pig']['false_alarms'],'Elephant',m['by_category']['Elephant']['hits'],m['by_category']['Elephant']['false_alarms'],flush=True)
    variance={}
    for arm in ARMS14:
        pp=[predictions[f'{arm}-{sv}'] for sv in SEEDS];ss=np.array([[r['score'] for r in p] for p in pp]);dd=np.array([[r['raw_error'] for r in p] for p in pp]);variance[arm]={'mean_score_std':float(ss.std(0).mean()),'disagreement_images':int(np.any(dd!=dd[0],axis=0).sum())}
    dump(out/'metrics.json',results);dump(out/'variance.json',variance);dump(out/'complete.json',{'classifiers':54,'seconds':round(time.monotonic()-start,2),'all_candidates_and_decisions_locked_before_held_scoring':True})
if __name__=='__main__':main()

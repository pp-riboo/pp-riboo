import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *

def main():
    setup();c=Cache()
    for task,cache,arms in [('classifiers','features.pt',['all_centered','roi_centered','roi_support']),('aligned','aligned-features.pt',['roi_support'])]:
        out=ROOT/'results'/task;data=torch.load(ROOT/'cache'/cache,weights_only=True);selection={};decisions={}
        if (out/'matched-decisions.json').exists():raise RuntimeError('Existing matched-policy comparison preserved')
        for arm in arms:
            raw=data['all' if arm=='all_centered' else 'roi']
            for k,held in enumerate(c.cats):
                dev=c.cats[(k+1)%6];dc=c.ids(dev,'calibration');vi=c.ids(dev,'test')+(dc if arm=='roi_support' else []);logits=[];members=[]
                for sv in SEEDS:
                    hist=read(out/f'{arm}-{held}-{sv}-history.json');best=max(hist,key=lambda r:(r['development_auc'],-r['development_bce'],r['lambda']));name=f"{arm}-{held}-{sv}-{best['lambda']}.pt";b=torch.load(out/name,weights_only=True);members.append({'checkpoint':name,'sha256':sha(out/name)});logits.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in dc if j!=i]]) for i in vi]))
                for index,name in [(i,str(s)) for i,s in enumerate(SEEDS)]+[(None,'ensemble')]:
                    score=(logits[index] if index is not None else torch.stack(logits).mean(0)).sigmoid().float();met=choose(c.y[vi],score);route=f'{arm}-{name}';decisions.setdefault(route,{})[held]={'threshold':met['threshold'],'development_metrics':met,'members':members if index is None else [members[index]],'can_advance':False}
        dump(out/'matched-decisions.json',decisions);results={};predictions={};loc={r['path']:r for r in read(R/'stability_v13/results/baseline-ensemble-original-predictions.json')};newreg={r['path']:r['new_success'] for r in read(ROOT/'results/aligned-records.json')}
        for route,bycat in decisions.items():
            arm=route.rsplit('-',1)[0];raw=data['all' if arm=='all_centered' else 'roi'];pred=[]
            for held,s in bycat.items():
                ids=c.ids(held,'test');logits=[classify(torch.load(out/m['checkpoint'],weights_only=True),raw[ids]) for m in s['members']];score=torch.stack(logits).mean(0).sigmoid()
                for i,p in zip(ids,score):r=c.rows[i];pred.append({'path':r['path'],'category':held,'label':r['label'],'score':float(p),'threshold':s['threshold'],'raw_error':bool(p>s['threshold']),'registration_success':newreg[r['path']] if task=='aligned' else c.align[i]['original_success'],'iou':loc[r['path']]['iou'],'can_advance':False})
            results[route]=summarize(pred);predictions[route]=pred;dump(out/f'{route}-matched-predictions.json',pred);m=results[route]
            if route.endswith('ensemble'):print('MATCHED POLICY',task,route,m['hits'],m['false_alarms'],'Pig',m['by_category']['Pig']['hits'],m['by_category']['Pig']['false_alarms'],'Elephant',m['by_category']['Elephant']['hits'],m['by_category']['Elephant']['false_alarms'],flush=True)
        dump(out/'matched-metrics.json',results);variances={}
        for arm in arms:
            ps=[predictions[f'{arm}-{s}'] for s in SEEDS];sc=np.array([[r['score'] for r in p] for p in ps]);dd=np.array([[r['raw_error'] for r in p] for p in ps]);variances[arm]={'mean_score_std':float(sc.std(0).mean()),'disagreement_images':int(np.any(dd!=dd[0],axis=0).sum())}
        dump(out/'matched-variance.json',variances)
    dump(ROOT/'results/matched-policy-provenance.json',{'protocol_sha256':sha(ROOT/'matched-policy-protocol.json'),'source_sha256':sha(Path(__file__)),'no_weight_updates':True})
if __name__=='__main__':main()

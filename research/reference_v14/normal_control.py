import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *

def main():
    setup();c=Cache();allresults={};audit=[]
    for task,cache in [('classifiers','features.pt'),('aligned','aligned-features.pt')]:
        out=ROOT/'results'/task;data=torch.load(ROOT/'cache'/cache,weights_only=True);decisions=read(out/'decisions.json');controls={};results={}
        if (out/'normal90-decisions.json').exists():raise RuntimeError('Existing normal control preserved')
        for route,bycat in decisions.items():
            arm=route.rsplit('-',1)[0];raw=data['all' if arm=='all_centered' else 'roi'];controls[route]={}
            for k,held in enumerate(c.cats):
                dev=c.cats[(k+1)%6];hc=c.ids(held,'calibration');dc=c.ids(dev,'calibration');vi=c.ids(dev,'test')+(dc if arm=='roi_support' else []);hlog=[];dlog=[];vlog=[]
                for member in bycat[held]['members']:
                    b=torch.load(out/member['checkpoint'],weights_only=True);hlog.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in hc if j!=i]]) for i in hc]));dlog.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in dc if j!=i]]) for i in dc]));vlog.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in dc if j!=i]]) for i in vi]))
                hs=torch.stack(hlog).mean(0).sigmoid().float();ds=torch.stack(dlog).mean(0).sigmoid().float();scores=torch.stack(vlog).mean(0).sigmoid().float();devthreshold=max(bycat[held]['threshold'],float(torch.quantile(ds,.9)));threshold=max(devthreshold,float(torch.quantile(hs,.9)));met=metrics(c.y[vi],scores,devthreshold);controls[route][held]={'threshold':threshold,'development_threshold':devthreshold,'held_normal_loo_scores':hs.tolist(),'development_normal_loo_scores':ds.tolist(),'development_metrics':met,'development_recall_target_met':met['recall']>=.7,'members':bycat[held]['members'],'can_advance':False}
        dump(out/'normal90-decisions.json',controls)
        for route,bycat in controls.items():
            pred=read(out/f'{route}-predictions.json');pred=[{**r,'threshold':bycat[r['category']]['threshold'],'raw_error':r['score']>bycat[r['category']]['threshold']} for r in pred];results[route]=summarize(pred);dump(out/f'{route}-normal90-predictions.json',pred);m=results[route]
            if route.endswith('ensemble'):print('NORMAL90',task,route,m['hits'],m['false_alarms'],'Pig',m['by_category']['Pig']['hits'],m['by_category']['Pig']['false_alarms'],'Elephant',m['by_category']['Elephant']['hits'],m['by_category']['Elephant']['false_alarms'],flush=True)
        dump(out/'normal90-metrics.json',results);allresults[task]=results
    dump(ROOT/'results/normal90-provenance.json',{'protocol_sha256':sha(ROOT/'control-protocol.json'),'source_sha256':sha(Path(__file__)),'no_weight_updates':True})
if __name__=='__main__':main()

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from experiment import *

def main():
    setup();c=Cache();out=ROOT/'results';models=out/'models';assert read(models/'complete.json')['models']==54
    if (out/'selection.json').exists():raise RuntimeError('Existing evaluation preserved')
    selections={};support_dump={}
    # Lock every route's support, checkpoint hashes and development threshold first.
    for arm in ARMS:
        for k,held in enumerate(c.cats):
            dev=c.cats[(k+1)%6];vi=c.ids(dev,'test');ci=c.ids(dev,'calibration');hi=c.ids(held,'calibration');maps=[];dm=[];hm=[];hashes=[]
            for sv in SEEDS:
                path=models/f'{arm}-{held}-{sv}.pt';m,b=load_model(path);maps.append(evaluate(m,c,vi)[1]);dm.append(evaluate(m,c,ci)[1]);hm.append(evaluate(m,c,hi)[1]);hashes.append(sha(path))
            for index,name in [(i,str(s)) for i,s in enumerate(SEEDS)]+[(None,'ensemble')]:
                vp=maps[index] if index is not None else torch.stack(maps).mean(0);dp=dm[index] if index is not None else torch.stack(dm).mean(0);hp=hm[index] if index is not None else torch.stack(hm).mean(0);raw=image_score(vp);support=image_score(dp);hs=image_score(hp);scores,dc,ds=calibrated(raw,support);_,hc,hscale=calibrated(hs,hs)
                for floored in [False,True]:
                    route=f'{arm}-{name}-'+('floor' if floored else 'original');devfloor=floor_value(support,dc,ds) if floored else 0.;met=choose(c.y[vi],scores,devfloor);hf=floor_value(hs,hc,hscale) if floored else 0.;selected={'held':held,'development':dev,'arm':arm,'seed':None if index is None else SEEDS[index],'ensemble':index is None,'normal_floor':floored,'development_metrics':met,'development_floor':devfloor,'development_threshold':met['threshold'],'threshold':max(met['threshold'],hf),'held_support_floor':hf,'center':hc,'scale':hscale,'support_scores':hs.tolist(),'support_paths':[c.rows[i]['path'] for i in hi],'checkpoint_names':[f'{arm}-{held}-{sv}.pt' for sv in SEEDS] if index is None else [f'{arm}-{held}-{SEEDS[index]}.pt'],'checkpoint_sha256':hashes if index is None else [hashes[index]],'can_advance':False}
                    selections.setdefault(route,{})[held]=selected
    dump(out/'selection.json',selections);predictions={r:[] for r in selections};cache=ROOT/'cache';cache.mkdir(exist_ok=True)
    for arm in ARMS:
        for held in c.cats:
            ids=c.ids(held,'test');maps=[]
            for sv in SEEDS:m,_=load_model(models/f'{arm}-{held}-{sv}.pt');maps.append(evaluate(m,c,ids)[1])
            for index,name in [(i,str(s)) for i,s in enumerate(SEEDS)]+[(None,'ensemble')]:
                pp=maps[index] if index is not None else torch.stack(maps).mean(0);raw=image_score(pp);torch.save({'paths':[c.rows[i]['path'] for i in ids],'maps':pp},cache/f'{arm}-{held}-{name}.pt')
                for floored in [False,True]:
                    route=f'{arm}-{name}-'+('floor' if floored else 'original');b=selections[route][held];scores=((raw-b['center'])/b['scale']).sigmoid()
                    for i,s,rr,p in zip(ids,scores,raw,pp):predictions[route].append({'path':c.rows[i]['path'],'category':held,'label':c.rows[i]['label'],'score':float(s),'raw_map_score':float(rr),'threshold':b['threshold'],'raw_error':bool(s>b['threshold']),'registration_success':c.align[i]['original_success'],'iou':iou(c,i,p) if c.rows[i]['label'] else None,'can_advance':False})
    results={};dispersion={}
    for route,pred in predictions.items():
        results[route]=summarize(pred);dump(out/f'{route}-predictions.json',pred);m=results[route];print(route,m['hits'],m['false_alarms'],round(m['positive_iou'],4),'Pig',m['by_category']['Pig']['hits'],m['by_category']['Pig']['false_alarms'],flush=True)
    for arm in ARMS:
        dispersion[arm]={}
        for rule in ['original','floor']:
            pred=[predictions[f'{arm}-{s}-{rule}'] for s in SEEDS];score=np.array([[r['score'] for r in p] for p in pred]);raw=np.array([[r['raw_map_score'] for r in p] for p in pred]);d=np.array([[r['raw_error'] for r in p] for p in pred]);cats=[r['category'] for r in pred[0]]
            dispersion[arm][rule]={'mean_raw_std':float(raw.std(0).mean()),'mean_score_std':float(score.std(0).mean()),'disagreement_images':int(np.any(d!=d[0],axis=0).sum()),'by_category':{cat:{'mean_score_std':float(score[:,np.array(cats)==cat].std(0).mean()),'disagreement_images':int(np.any(d[:,np.array(cats)==cat]!=d[0,np.array(cats)==cat],axis=0).sum()),'hits':[results[f'{arm}-{s}-{rule}']['by_category'][cat]['hits'] for s in SEEDS],'false_alarms':[results[f'{arm}-{s}-{rule}']['by_category'][cat]['false_alarms'] for s in SEEDS]} for cat in c.cats}}
    dump(out/'metrics.json',results);dump(out/'initialization-variance.json',dispersion)
if __name__=='__main__':main()

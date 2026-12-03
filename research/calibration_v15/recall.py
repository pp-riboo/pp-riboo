import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *
import time

def recall_point(rows):
    y=torch.tensor([r['label'] for r in rows]);s=torch.tensor([r['score'] for r in rows],dtype=torch.double);cats=sorted({r['category'] for r in rows});best=None
    for threshold in sorted(set([0.,1.]+s.tolist())):
        met=metrics(y,s,threshold);per={cat:metrics(y[[r['category']==cat for r in rows]],s[[r['category']==cat for r in rows]],threshold) for cat in cats}
        if met['false_positive_rate']>.2+1e-9 or max(v['false_positive_rate'] for v in per.values())>.4+1e-9:continue
        value=float(np.mean([v['f2'] for v in per.values()]));key=(value,-met['false_positive_rate'],threshold)
        if best is None or key>best[0]:best=(key,{**met,'mean_work_f2':value,'by_category':per})
    assert best is not None
    return best

def main():
    setup();start=time.monotonic();out=ROOT/'results/recall';out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing run preserved')
    c=Cache();raw=torch.load(ROOT/'cache/aligned-features.pt',weights_only=True)['roi'];registry={r['path']:r for r in read(ROOT/'results/aligned-records.json')};registered={i:registry[r['path']]['new_success'] for i,r in enumerate(c.rows) if r['domain']=='real'};history=read(ROOT/'results/expanded/selection-history.json');original=read(ROOT/'results/expanded/decisions.json');dump(out/'started.json',{'protocol_sha256':sha(ROOT/'recall-protocol.json'),'source_sha256':sha(Path(__file__)),'crossfit_sha256':sha(ROOT/'crossfit.py'),'oof_history_sha256':sha(ROOT/'results/expanded/selection-history.json'),'cuda':True,'device':torch.cuda.get_device_name()});decisions={}
    for held,d in original.items():
        candidates=[(recall_point(r['oof'])[0]+(r['lambda'],),r['lambda'],recall_point(r['oof'])[1]) for r in history[held]];_,reg,met=max(candidates);members=[]
        for seed in SEEDS:
            b=fit(c,raw,registered,d['training_works'],reg,seed);b.update(held=held,reserved=d['reserved'],normal_features=raw[c.ids(held,'calibration')],normal_support_paths=[c.rows[i]['path'] for i in c.ids(held,'calibration')],threshold=met['threshold']);name=f'outer-{held}-{seed}.pt';torch.save(b,out/name);members.append({'checkpoint':name,'sha256':sha(out/name)})
        decisions[held]={'members':members,'threshold':met['threshold'],'lambda':reg,'inner_oof_metrics':met,'held':held,'reserved':d['reserved'],'training_works':d['training_works'],'can_advance':False};print('recall selected',held,reg,round(met['threshold'],4),flush=True)
    dump(out/'decisions.json',decisions);dump(out/'locked.json',{'decisions_sha256':sha(out/'decisions.json')});routes={str(seed):[] for seed in SEEDS};routes['ensemble']=[]
    for held,d in decisions.items():
        ids=c.ids(held,'test');zz=[normalized_logits(torch.load(out/m['checkpoint'],weights_only=True),raw[ids]) for m in d['members']]
        for key,z in list(zip(map(str,SEEDS),zz))+[('ensemble',torch.stack(zz).mean(0))]:
            for i,score in zip(ids,z.sigmoid()):routes[key].append({'path':c.rows[i]['path'],'category':held,'label':c.rows[i]['label'],'score':float(score),'threshold':d['threshold'],'raw_error':bool(score>d['threshold']),'registration_success':registered[i],'can_advance':False})
    for key,pred in routes.items():dump(out/f'{key}-predictions.json',pred)
    result={key:summarize15(pred) for key,pred in routes.items()};dump(out/'metrics.json',result);ss=np.array([[r['score'] for r in routes[str(seed)]] for seed in SEEDS]);dd=np.array([[r['raw_error'] for r in routes[str(seed)]] for seed in SEEDS]);dump(out/'variance.json',{'mean_score_std':float(ss.std(0).mean()),'disagreement_images':int(np.any(dd!=dd[0],axis=0).sum())});dump(out/'complete.json',{'models':18,'seconds':round(time.monotonic()-start,2),'selection_locked_before_held_scoring':True});print('RECALL RESULT',json.dumps(result['ensemble']),flush=True)
if __name__=='__main__':main()

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *
import argparse,time

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['context','color_roi','multiscale'],required=True);args=p.parse_args();arm=args.arm;setup();start=time.monotonic();out=ROOT/'results'/arm;out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing run preserved')
    source=R/'calibration_v15' if arm=='context' else ROOT;c=Cache();f=torch.load(source/'cache/aligned-features.pt',weights_only=True);raw=f['roi'] if arm=='color_roi' else torch.cat([f['all'],f['roi']]+([f['small']] if arm=='multiscale' else []),1);registry={r['path']:r for r in read(source/'results/aligned-records.json')};registered={i:registry[r['path']]['new_success'] for i,r in enumerate(c.rows) if r['domain']=='real'}
    dump(out/'started.json',{'arm':arm,'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':sha(Path(__file__)),'crossfit_sha256':sha(ROOT/'crossfit.py'),'features_sha256':sha(source/'cache/aligned-features.pt'),'cuda':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__});decisions={};histories={};count=0
    for k,held in enumerate(c.cats):
        reserved=c.cats[(k+1)%len(c.cats)];works=[w for w in c.cats if w not in [held,reserved]];best=None;history=[]
        for reg in [.01,.1,1.]:
            oof=[]
            for inner in works:
                trainworks=[w for w in works if w!=inner];b=fit(c,raw,registered,trainworks,reg,SEEDS[0]);b.update(held=held,reserved=reserved,inner=inner);name=f'inner-{held}-{inner}-{reg}.pt';torch.save(b,out/name);count+=1;ids=c.ids(inner,'test');s=normalized_logits(b,raw[ids],raw[c.ids(inner,'calibration')]).sigmoid()
                for i,v in zip(ids,s):oof.append({'path':c.rows[i]['path'],'category':inner,'label':c.rows[i]['label'],'score':float(v)})
            key,met=operating_point(oof);history.append({'lambda':reg,'metrics':met,'oof':oof});key=key+(reg,)
            if best is None or key>best:best=key;chosen=(reg,met)
        reg,met=chosen;members=[]
        for seed in SEEDS:
            b=fit(c,raw,registered,works,reg,seed);b.update(held=held,reserved=reserved,normal_features=raw[c.ids(held,'calibration')],normal_support_paths=[c.rows[i]['path'] for i in c.ids(held,'calibration')],threshold=met['threshold']);name=f'outer-{held}-{seed}.pt';torch.save(b,out/name);count+=1;members.append({'checkpoint':name,'sha256':sha(out/name)})
        decisions[held]={'members':members,'threshold':met['threshold'],'lambda':reg,'inner_oof_metrics':met,'held':held,'reserved':reserved,'training_works':works,'can_advance':False};histories[held]=history;dump(out/'selection-history.json',histories);dump(out/'decisions.json',decisions);print('crossfit selected',arm,held,reg,round(met['threshold'],4),flush=True)
    # All model and operating-point decisions are saved before any held scoring.
    dump(out/'locked.json',{'decisions_sha256':sha(out/'decisions.json'),'history_sha256':sha(out/'selection-history.json')});routes={str(seed):[] for seed in SEEDS};routes['ensemble']=[]
    for held,d in decisions.items():
        ids=c.ids(held,'test');zz=[normalized_logits(torch.load(out/m['checkpoint'],weights_only=True),raw[ids]) for m in d['members']]
        for key,z in list(zip(map(str,SEEDS),zz))+[('ensemble',torch.stack(zz).mean(0))]:
            for i,score in zip(ids,z.sigmoid()):routes[key].append({'path':c.rows[i]['path'],'category':held,'label':c.rows[i]['label'],'score':float(score),'threshold':d['threshold'],'raw_error':bool(score>d['threshold']),'registration_success':registered[i],'can_advance':False})
    result={}
    for key,pred in routes.items():result[key]=summarize15(pred);dump(out/f'{key}-predictions.json',pred)
    ss=np.array([[r['score'] for r in routes[str(seed)]] for seed in SEEDS]);dd=np.array([[r['raw_error'] for r in routes[str(seed)]] for seed in SEEDS]);dump(out/'variance.json',{'mean_score_std':float(ss.std(0).mean()),'disagreement_images':int(np.any(dd!=dd[0],axis=0).sum())});dump(out/'metrics.json',result);dump(out/'complete.json',{'models':count,'seconds':round(time.monotonic()-start,2),'selection_locked_before_held_scoring':True});print('RESULT',arm,json.dumps(result['ensemble']),flush=True)
if __name__=='__main__':main()

"""GPU training and selection only. Never computes outer held test predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *
import argparse,time

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['v15','v16'],required=True);family=p.parse_args().family;setup();start=time.monotonic();out=ROOT/'results'/family;out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing run preserved')
    c=Cache();source,raw,registry=feature_source(family);registered={i:registry[r['path']]['new_success'] for i,r in enumerate(c.rows) if r['domain']=='real'};dump(out/'started.json',{'family':family,'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':sha(Path(__file__)),'crossfit_sha256':sha(ROOT/'crossfit.py'),'calibration_sha256':sha(ROOT/'calibration.py'),'features_sha256':sha(source/'cache/aligned-features.pt'),'cuda':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__});decisions={policy:{} for policy in POLICIES};histories={};count=0
    for k,held in enumerate(c.cats):
        reserved=c.cats[(k+1)%len(c.cats)];works=[w for w in c.cats if w not in [held,reserved]];history=[];best={};chosen={}
        for reg in [.01,.1,1.]:
            oof={policy:[] for policy in POLICIES}
            for inner in works:
                b=fit(c,raw,registered,[w for w in works if w!=inner],reg,SEEDS[0],robust=family=='v16');b.update(held=held,reserved=reserved,inner=inner,family=family);attach_support(b,c,raw,registry,inner);name=f'inner-{held}-{inner}-{reg}.pt';torch.save(b,out/name);count+=1;ids=c.ids(inner,'test')
                for policy in POLICIES:
                    for i,s in zip(ids,scores([b],raw[ids],policy)):oof[policy].append({'path':c.rows[i]['path'],'category':inner,'label':c.rows[i]['label'],'score':float(s)})
            entry={'lambda':reg,'policies':{}}
            for policy in POLICIES:
                key,met=(operating_point if policy=='standard' else choose_rank)(oof[policy]);entry['policies'][policy]={'oof':oof[policy],'metrics':met};key=key+(reg,)
                if policy not in best or key>best[policy]:best[policy]=key;chosen[policy]=(reg,met)
            history.append(entry)
        outer={}
        for reg in sorted({v[0] for v in chosen.values()}):
            outer[reg]=[]
            for seed in SEEDS:
                b=fit(c,raw,registered,works,reg,seed,robust=family=='v16');b.update(held=held,reserved=reserved,family=family);attach_support(b,c,raw,registry,held);name=f'outer-{held}-{reg}-{seed}.pt';torch.save(b,out/name);count+=1;outer[reg].append({'checkpoint':name,'sha256':sha(out/name)})
        for policy,(reg,met) in chosen.items():decisions[policy][held]={'members':outer[reg],'threshold':met['threshold'],'lambda':reg,'inner_oof_metrics':met,'held':held,'reserved':reserved,'training_works':works,'can_advance':False}
        histories[held]=history;dump(out/'selection-history.json',histories);dump(out/'decisions.json',decisions);print('selected',family,held,{p:round(v['threshold'],4) for p,v in ((p,decisions[p][held]) for p in POLICIES)},flush=True)
    dump(out/'locked.json',{'decisions_sha256':sha(out/'decisions.json'),'history_sha256':sha(out/'selection-history.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'checkpoints':{p.name:sha(p) for p in out.glob('*.pt')}});dump(out/'complete.json',{'models':count,'seconds':round(time.monotonic()-start,2),'outer_test_predictions_computed':False});print('training locked',family,count,flush=True)
if __name__=='__main__':main()

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *
import zipfile

def privacy(paths):
    values=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];values=[v for v in values if len(v)>1]
    for p in paths:
        if p.suffix in ['.pt','.pth']:
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        assert not any(v.encode('utf-8') in data or v.encode('utf-16le') in data for v in values),'Known local identifier in artifact'
    return {'known_identifier_matches':0,'files_scanned':len(paths),'personal_images_used':False,'uploads':False,'scope':'Known local identifiers in text/checkpoint metadata, not exhaustive PII detection'}

def main():
    setup();out=ROOT/'results';c=Cache();by={r['path']:i for i,r in enumerate(c.rows)};counts={'gpu_trained_heads':0,'oof_scores':0,'held_scores':0,'photo_cli':0};evalstart=read(out/'evaluation-started.json');assert evalstart['source_sha256']==sha(ROOT/'evaluate.py')
    for r in c.rows:
        if r['domain']=='real':assert sha(R/r['path'])==r['sha256']
    for cat in c.cats:
        hashes={role:{c.rows[i]['sha256'] for i in c.ids(cat,role)} for role in ['fit','calibration','test']};assert not(hashes['test']&(hashes['fit']|hashes['calibration'])) and not(hashes['fit']&hashes['calibration'])
    assert sha(out/'segmentation.pt')==sha(R/'calibration_v15/results/segmentation.pt') and sha(out/'segmentation-v16.pt')==sha(R/'robust_v16/results/segmentation.pt')
    bank_counts={};baseline_replay={}
    for family in ['v15','v16']:
        folder=out/family;source,raw,registry=feature_source(family);start=read(folder/'started.json');assert start['source_sha256']==sha(ROOT/'train.py') and start['crossfit_sha256']==sha(ROOT/'crossfit.py') and start['calibration_sha256']==sha(ROOT/'calibration.py') and start['protocol_sha256']==sha(ROOT/'protocol.json') and start['features_sha256']==sha(source/'cache/aligned-features.pt');lock=read(folder/'locked.json');assert evalstart['training_locks'][family]==sha(folder/'locked.json') and lock['decisions_sha256']==sha(folder/'decisions.json') and lock['history_sha256']==sha(folder/'selection-history.json');decisions=read(folder/'decisions.json');history=read(folder/'selection-history.json');bank_counts[family]={cat:len(bank_ids(c,registry,cat)) for cat in c.cats}
        for name,value in lock['checkpoints'].items():
            path=folder/name;assert sha(path)==value;b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and b['final_objective']<b['initial_objective'] and b['gradient_max']<1e-4;exclude=[b['held'],b['reserved']]+([b['inner']] if 'inner' in b else []);assert len(b['training_works'])==(3 if 'inner' in b else 4)
            for p in b['training_paths']:assert c.rows[by[p]]['category'] not in exclude
            supportcat=b.get('inner',b['held']);assert b['bank_paths']==[c.rows[i]['path'] for i in bank_ids(c,registry,supportcat)]
            for p in b['bank_paths']:r=c.rows[by[p]];assert r['role']=='fit' and r['label']==0 and r['category']==supportcat
            for p in b['normal_support_paths']:assert c.rows[by[p]]['role']=='calibration' and c.rows[by[p]]['category']==supportcat
            assert torch.equal(b['bank_features'],raw[[by[p] for p in b['bank_paths']]]) and torch.equal(b['normal_features'],raw[[by[p] for p in b['normal_support_paths']]])
            torch.manual_seed(b['seed']);initial=torch.nn.Linear(len(b['weight']),1).cuda().double();delta=max(float((initial.weight.detach().cpu().flatten()-b['weight']).abs().max()),float((initial.bias.detach().cpu().reshape(())-b['bias']).abs()));assert delta==b['max_weight_delta'];counts['gpu_trained_heads']+=1
        for held,hist in history.items():
            candidates={policy:[] for policy in POLICIES}
            for entry in hist:
                for inner in decisions['standard'][held]['training_works']:
                    b=torch.load(folder/f"inner-{held}-{inner}-{entry['lambda']}.pt",weights_only=True);ids=c.ids(inner,'test')
                    for policy in POLICIES:
                        saved={r['path']:r for r in entry['policies'][policy]['oof'] if r['category']==inner};ss=scores([b],raw[ids],policy)
                        for i,s in zip(ids,ss):assert abs(float(s)-saved[c.rows[i]['path']]['score'])<1e-10;counts['oof_scores']+=1
                for policy in POLICIES:
                    key,met=(operating_point if policy=='standard' else choose_rank)(entry['policies'][policy]['oof']);assert met==entry['policies'][policy]['metrics'];candidates[policy].append((key+(entry['lambda'],),entry['lambda'],met))
            for policy in POLICIES:
                d=decisions[policy][held];_,reg,met=max(candidates[policy]);assert d['lambda']==reg and d['threshold']==met['threshold'] and d['inner_oof_metrics']==met;ids=c.ids(held,'test');members=[]
                for item in d['members']:assert sha(folder/item['checkpoint'])==item['sha256'];members.append(torch.load(folder/item['checkpoint'],weights_only=True))
                for key,models in [(str(seed),[b]) for seed,b in zip(SEEDS,members)]+[('ensemble',members)]:
                    pred={r['path']:r for r in read(folder/f'{policy}-{key}-predictions.json')};ss=scores(models,raw[ids],policy);zz=torch.stack([logits(b,raw[ids],b['normal_features']) for b in models]).mean(0)
                    for i,s,z in zip(ids,ss,zz):r=pred[c.rows[i]['path']];assert abs(float(s)-r['score'])<1e-10 and abs(float(z)-r['raw_logit'])<1e-10 and r['raw_error']==bool(s>d['threshold']) and not r['can_advance'];counts['held_scores']+=1
        for policy in POLICIES:
            for key in list(map(str,SEEDS))+['ensemble']:assert summarize17(read(folder/f'{policy}-{key}-predictions.json'))==read(folder/'metrics.json')[f'{policy}-{key}']
        oldfile=R/('calibration_v15/results/expanded/ensemble-predictions.json' if family=='v15' else 'robust_v16/results/multiscale/ensemble-predictions.json');old={r['path']:r for r in read(oldfile)};current=read(folder/'standard-ensemble-predictions.json');difference=max(abs(r['score']-old[r['path']]['score']) for r in current);assert difference<1e-5 and all(r['raw_error']==old[r['path']]['raw_error'] for r in current);baseline_replay[family]={'max_score_difference':difference,'identical_decisions':154};print('verified',family,flush=True)
    # Independent rank/tie check; no external probability guarantee is asserted.
    assert torch.allclose(rank_score(torch.tensor([0.,1.,2.,3.]),torch.tensor([1.,2.])),torch.tensor([0.,0.,1/3,2/3],dtype=torch.double),rtol=0,atol=1e-12)
    paths=['results/segmentation.pt','results/segmentation-v16.pt','results/aligned-normalization.json','results/normalization-v16.json','results/v15/decisions.json','results/v16/decisions.json'];dump(out/'runtime.json',{'files':{p:sha(ROOT/p) for p in paths},'can_advance':False})
    from predict import infer
    original=read(R/'pose_v6/results/lego/alignments.json');cases=[]
    for family in ['v15','v16']:
        for policy in POLICIES:
            pred={r['path']:r for r in read(out/family/f'{policy}-ensemble-predictions.json')};chosen=[]
            for cat in (c.cats if family=='v16' and policy=='reference_bank' else ['Pig']):
                for label in [0,1]:chosen.append(next(i for i in c.ids(cat,'test') if c.rows[i]['label']==label))
            for success in [True,False]:chosen.append(next(i for cat in c.cats for i in c.ids(cat,'test') if pred[c.rows[i]['path']]['registration_success']==success))
            for i in sorted(set(chosen)):
                r=c.rows[i];refs=list(dict.fromkeys([original[i]['reference']]+original[i]['candidate_references']));actual=infer(R/r['path'],[R/p for p in refs],r['category'],family,policy);expected=pred[r['path']];assert abs(actual['model_score']-expected['score'])<.01 and actual['registration_success']==expected['registration_success'];assert actual['status']=='uncertain' and not actual['can_advance'] and actual['missing_candidate']==(expected['raw_error'] if expected['registration_success'] else None);cases.append({'family':family,'policy':policy,'path':r['path'],'score_difference':abs(actual['model_score']-expected['score']),'registration_success':actual['registration_success'],'passed':True});counts['photo_cli']+=1
    hashes={'calibration-v15-release.zip':'7473a0d182e96a9988731ccc799892f014b14d340e40612a158117b2d05a56c5','robust-v16-release.zip':'25a0eb7e487d1e285399f97702b13343dab6e54557017a97ce746cf696f7e973'}
    for name,value in hashes.items():assert sha(R.parent/'dist'/name)==value
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.md','.json']]+[p for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.pt']];report={'passed':True,**counts,'photo_cases':cases,'bank_sizes':bank_counts,'baseline_reproduction':baseline_replay,'encoders_unchanged':True,'privacy':privacy(files),'prior_archives_unchanged':hashes};dump(out/'verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='photo_cases'}),flush=True)
if __name__=='__main__':main()

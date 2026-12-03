import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *
from segment import Segment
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
    setup();out=ROOT/'results';c=Cache();by={r['path']:i for i,r in enumerate(c.rows)};counts={'models':0,'scores':0,'photo_cli':0,'oof_scores':0}
    for r in read(ROOT/'acquisition.json')['records']:assert sha(R/r['path'])==r['sha256']
    for r in c.rows:
        if r['domain']=='real':assert sha(R/r['path'])==r['sha256']
    ss=read(out/'seg-started.json');assert sha(ROOT/'protocol.json')==ss['protocol_sha256'] and sha(ROOT/'train_seg.py')==ss['source_sha256'];assert not(set(ss['train'])&set(ss['validation'])) and not(set(ss['train'])&set(ss['test']));b=torch.load(out/'segmentation.pt',weights_only=True);old=torch.load(R/'reference_v14/results/segmentation.pt',weights_only=True);delta=max(float((v-old['state'][n]).abs().max()) for n,v in b['state'].items() if n.startswith(('stem','layer')) and v.is_floating_point());assert delta==b['max_encoder_delta'] and delta>0;assert b['epoch']==max(read(out/'seg-history.json'),key=lambda r:r['validation_iou'])['epoch'];m=Segment().cuda();m.load_state_dict(b['state']);m.eval();sdg=torch.load(ROOT/'cache/sdg.pt',weights_only=True)
    with torch.inference_mode():
        for src in ['v2','v3']:
            ids=[i for i,(key,split) in enumerate(zip(sdg['keys'],sdg['splits'])) if key.startswith(src) and split=='test'];inter=union=0
            for j in range(0,len(ids),16):ii=ids[j:j+16];p=m(sdg['images'][ii].cuda().float()).sigmoid()>.5;gt=sdg['masks'][ii].cuda()>.5;inter+=int((p&gt).sum());union+=int((p|gt).sum())
            assert abs(inter/union-read(out/'seg-metrics.json')['after_test_iou'][src])<1e-7
    counts['models']+=1;del m,sdg,old
    assert read(ROOT/'cache/aligned-prepared.json')['high_residual_pixels_moved']==0
    for arm in ['control','expanded']:
        folder=out/arm;source=R/'reference_v14' if arm=='control' else ROOT;raw=torch.load(source/'cache/aligned-features.pt',weights_only=True)['roi'];start=read(folder/'started.json');assert start['source_sha256']==sha(ROOT/'train.py') and start['crossfit_sha256']==sha(ROOT/'crossfit.py') and start['protocol_sha256']==sha(ROOT/'protocol.json') and start['features_sha256']==sha(source/'cache/aligned-features.pt');locked=read(folder/'locked.json');assert locked['decisions_sha256']==sha(folder/'decisions.json') and locked['history_sha256']==sha(folder/'selection-history.json');decisions=read(folder/'decisions.json');history=read(folder/'selection-history.json')
        for path in folder.glob('*.pt'):
            b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and b['final_objective']<b['initial_objective'] and b['gradient_max']<1e-4;exclude=[b['held'],b['reserved']]+([b['inner']] if 'inner' in b else []);assert len(b['training_works'])==(3 if 'inner' in b else 4)
            for p in b['training_paths']:assert c.rows[by[p]]['category'] not in exclude
            torch.manual_seed(b['seed']);initial=torch.nn.Linear(len(b['weight']),1).cuda().double();delta=max(float((initial.weight.detach().cpu().flatten()-b['weight']).abs().max()),float((initial.bias.detach().cpu().reshape(())-b['bias']).abs()));assert delta==b['max_weight_delta'];counts['models']+=1
        for held,d in decisions.items():
            candidates=[]
            for row in history[held]:
                for inner in d['training_works']:
                    b=torch.load(folder/f"inner-{held}-{inner}-{row['lambda']}.pt",weights_only=True);ids=c.ids(inner,'test');ss=normalized_logits(b,raw[ids],raw[c.ids(inner,'calibration')]).sigmoid();saved={r['path']:r for r in row['oof'] if r['category']==inner}
                    for i,s in zip(ids,ss):assert abs(float(s)-saved[c.rows[i]['path']]['score'])<1e-10;counts['oof_scores']+=1
                key,met=operating_point(row['oof']);assert met==row['metrics'];candidates.append((key+(row['lambda'],),row['lambda'],met['threshold']))
            selected=max(candidates);assert d['lambda']==selected[1] and d['threshold']==selected[2];ids=c.ids(held,'test');zz=[]
            for member in d['members']:assert sha(folder/member['checkpoint'])==member['sha256'];zz.append(normalized_logits(torch.load(folder/member['checkpoint'],weights_only=True),raw[ids]))
            for key,z in list(zip(map(str,SEEDS),zz))+[('ensemble',torch.stack(zz).mean(0))]:
                pred={r['path']:r for r in read(folder/f'{key}-predictions.json')}
                for i,s in zip(ids,z.sigmoid()):r=pred[c.rows[i]['path']];assert abs(float(s)-r['score'])<1e-10 and r['raw_error']==bool(s>d['threshold']) and not r['can_advance'];counts['scores']+=1
        for key in list(map(str,SEEDS))+['ensemble']:assert summarize15(read(folder/f'{key}-predictions.json'))==read(folder/'metrics.json')[key]
        print('verified',arm,flush=True)
    from recall import recall_point
    folder=out/'recall';start=read(folder/'started.json');assert start['protocol_sha256']==sha(ROOT/'recall-protocol.json') and start['source_sha256']==sha(ROOT/'recall.py') and start['crossfit_sha256']==sha(ROOT/'crossfit.py') and start['oof_history_sha256']==sha(out/'expanded/selection-history.json');assert read(folder/'locked.json')['decisions_sha256']==sha(folder/'decisions.json');raw=torch.load(ROOT/'cache/aligned-features.pt',weights_only=True)['roi'];history=read(out/'expanded/selection-history.json')
    for held,d in read(folder/'decisions.json').items():
        candidates=[(recall_point(r['oof'])[0]+(r['lambda'],),r['lambda'],recall_point(r['oof'])[1]) for r in history[held]];_,reg,met=max(candidates);assert d['lambda']==reg and d['threshold']==met['threshold'] and d['inner_oof_metrics']==met;ids=c.ids(held,'test');zz=[]
        for member in d['members']:
            path=folder/member['checkpoint'];assert sha(path)==member['sha256'];b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and b['final_objective']<b['initial_objective'] and b['gradient_max']<1e-4 and len(b['training_works'])==4
            for p in b['training_paths']:assert c.rows[by[p]]['category'] not in [held,b['reserved']]
            torch.manual_seed(b['seed']);initial=torch.nn.Linear(len(b['weight']),1).cuda().double();delta=max(float((initial.weight.detach().cpu().flatten()-b['weight']).abs().max()),float((initial.bias.detach().cpu().reshape(())-b['bias']).abs()));assert delta==b['max_weight_delta'];counts['models']+=1;zz.append(normalized_logits(b,raw[ids]))
        for key,z in list(zip(map(str,SEEDS),zz))+[('ensemble',torch.stack(zz).mean(0))]:
            pred={r['path']:r for r in read(folder/f'{key}-predictions.json')}
            for i,s in zip(ids,z.sigmoid()):r=pred[c.rows[i]['path']];assert abs(float(s)-r['score'])<1e-10 and r['raw_error']==bool(s>d['threshold']) and not r['can_advance'];counts['scores']+=1
    for key in list(map(str,SEEDS))+['ensemble']:assert summarize15(read(folder/f'{key}-predictions.json'))==read(folder/'metrics.json')[key]
    print('verified exploratory recall policy',flush=True)
    runtime={'files':{p:sha(ROOT/p) for p in ['results/segmentation.pt','results/aligned-normalization.json','results/expanded/decisions.json']},'can_advance':False};dump(out/'runtime.json',runtime)
    from predict import infer
    original=read(R/'pose_v6/results/lego/alignments.json');pred={r['path']:r for r in read(out/'expanded/ensemble-predictions.json')};cases=[];chosen=[]
    for cat in c.cats:
        for label in [0,1]:chosen.append(next(i for i in c.ids(cat,'test') if c.rows[i]['label']==label))
    for success in [True,False]:chosen.append(next(i for cat in c.cats for i in c.ids(cat,'test') if pred[c.rows[i]['path']]['registration_success']==success))
    for i in sorted(set(chosen)):
        r=c.rows[i];refs=list(dict.fromkeys([original[i]['reference']]+original[i]['candidate_references']));actual=infer(R/r['path'],[R/p for p in refs],r['category']);expected=pred[r['path']];assert abs(actual['model_score']-expected['score'])<.01 and actual['registration_success']==expected['registration_success'];assert actual['status']=='uncertain' and not actual['can_advance'] and (actual['registration_success'] or actual['missing_candidate'] is None);assert actual['missing_candidate']==(expected['raw_error'] if expected['registration_success'] else None);cases.append({'path':r['path'],'score_difference':abs(actual['model_score']-expected['score']),'registration_success':actual['registration_success'],'passed':True});counts['photo_cli']+=1
    hashes={'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','stability-v13-release.zip':'86f23355c20be271410db5fd593aef6f12f561efbbad9097eb80f9e78b3992b9','reference-v14-release.zip':'1898ae96e05459952df52e9f659e826ccff780dbffb6752ea28d11cf8e7ad976'}
    for name,value in hashes.items():assert sha(R.parent/'dist'/name)==value
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.md','.json']]+[p for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.pt']];report={'passed':True,**counts,'photo_cases':cases,'privacy':privacy(files),'prior_archive_hashes_unchanged':hashes};dump(out/'verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='photo_cases'}),flush=True)
if __name__=='__main__':main()

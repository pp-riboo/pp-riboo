import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *
from segment import Segment
from train_seg import recolor
import zipfile

def privacy(paths):
    values=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];values=[v for v in values if len(v)>1]
    for p in paths:
        if p.suffix in ['.pt','.pth']:
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        assert not any(v.encode('utf-8') in data or v.encode('utf-16le') in data for v in values),'Known local identifier in artifact'
    return {'known_identifier_matches':0,'files_scanned':len(paths),'personal_images_used':False,'uploads':False,'scope':'Known local identifier strings, not exhaustive PII detection'}

def raw_features(arm):
    source=R/'calibration_v15' if arm=='context' else ROOT;f=torch.load(source/'cache/aligned-features.pt',weights_only=True);raw=f['roi'] if arm=='color_roi' else torch.cat([f['all'],f['roi']]+([f['small']] if arm in ['multiscale','fivework'] else []),1);return source,raw

def main():
    setup();out=ROOT/'results';c=Cache();by={r['path']:i for i,r in enumerate(c.rows)};counts={'trained_models':0,'held_scores':0,'oof_scores':0,'photo_cli':0};provenance=[]
    for folder in ['reference_v14','calibration_v15']:
        manifest=read(R/folder/'acquisition.json')
        for r in manifest['records']:assert sha(R/r['path'])==r['sha256']
        provenance.append({'manifest':folder+'/acquisition.json','sha256':sha(R/folder/'acquisition.json'),'images':len(manifest['records'])})
    for r in c.rows:
        if r['domain']=='real':assert sha(R/r['path'])==r['sha256']
    ss=read(out/'seg-started.json');assert ss['protocol_sha256']==sha(ROOT/'protocol.json') and ss['source_sha256']==sha(ROOT/'train_seg.py');assert not(set(ss['train'])&set(ss['validation'])) and not(set(ss['train'])&set(ss['test']));assert ss['data_cache_sha256']==sha(R/'calibration_v15/cache/sdg.pt');b=torch.load(out/'segmentation.pt',weights_only=True);old=torch.load(out/'v15-segmentation.pt',weights_only=True);assert sha(out/'v15-segmentation.pt')==ss['initial_checkpoint_sha256'];delta=max(float((v-old['state'][n]).abs().max()) for n,v in b['state'].items() if n.startswith(('stem','layer')) and v.is_floating_point());assert delta==b['max_encoder_delta'] and delta>0;assert b['epoch']==max(read(out/'seg-history.json'),key=lambda r:r['selection_score'])['epoch'];sdg=torch.load(R/'calibration_v15/cache/sdg.pt',weights_only=True);ids=[i for i,s in enumerate(sdg['splits']) if s=='test'];m=Segment().cuda();met=read(out/'seg-metrics.json')
    with torch.inference_mode():
        for checkpoint,field in [(old,'before_test_iou'),(b,'after_test_iou')]:
            m.load_state_dict(checkpoint['state']);m.eval()
            for stress in [False,True]:
                inter=union=0;g=torch.Generator().manual_seed(1600)
                for j in range(0,len(ids),16):ii=ids[j:j+16];xx=sdg['images'][ii].cuda().float();tt=sdg['masks'][ii].cuda().float();xx=recolor(xx,tt,g,True) if stress else xx;p=m(xx).sigmoid()>.5;gt=tt>.5;inter+=int((p&gt).sum());union+=int((p|gt).sum())
                assert abs(inter/union-met[field]['stress' if stress else 'clean'])<1e-7
    counts['trained_models']+=1;del m,sdg,old
    prepared=read(ROOT/'cache/aligned-prepared.json');assert prepared['high_residual_pixels_moved']==0 and prepared['source_sha256']==sha(ROOT/'prepare_aligned.py') and prepared['features_sha256']==sha(ROOT/'cache/aligned-features.pt')
    for arm in ['context','color_roi','multiscale','fivework']:
        folder=out/arm;source,raw=raw_features(arm);start=read(folder/'started.json');assert start['source_sha256']==sha(ROOT/('fivework.py' if arm=='fivework' else 'train.py')) and start['crossfit_sha256']==sha(ROOT/'crossfit.py') and start['protocol_sha256']==sha(ROOT/('fivework-protocol.json' if arm=='fivework' else 'protocol.json')) and start['features_sha256']==sha(source/'cache/aligned-features.pt');locked=read(folder/'locked.json');assert locked['decisions_sha256']==sha(folder/'decisions.json') and locked['history_sha256']==sha(folder/'selection-history.json');decisions=read(folder/'decisions.json');history=read(folder/'selection-history.json')
        for path in folder.glob('*.pt'):
            b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and b['final_objective']<b['initial_objective'] and b['gradient_max']<1e-4;exclude=[b['held'],b['reserved']]+([b['inner']] if 'inner' in b else []);assert len(b['training_works'])==(3 if 'inner' in b else 4)+(1 if arm=='fivework' else 0)
            for p in b['training_paths']:assert c.rows[by[p]]['category'] not in exclude
            torch.manual_seed(b['seed']);initial=torch.nn.Linear(len(b['weight']),1).cuda().double();delta=max(float((initial.weight.detach().cpu().flatten()-b['weight']).abs().max()),float((initial.bias.detach().cpu().reshape(())-b['bias']).abs()));assert delta==b['max_weight_delta'];counts['trained_models']+=1
        for held,d in decisions.items():
            candidates=[]
            for row in history[held]:
                for inner in d['training_works']:
                    b=torch.load(folder/f"inner-{held}-{inner}-{row['lambda']}.pt",weights_only=True);ids=c.ids(inner,'test');ss=normalized_logits(b,raw[ids],raw[c.ids(inner,'calibration')]).sigmoid();saved={r['path']:r for r in row['oof'] if r['category']==inner}
                    for i,s in zip(ids,ss):assert abs(float(s)-saved[c.rows[i]['path']]['score'])<1e-10;counts['oof_scores']+=1
                key,met=operating_point(row['oof']);assert met==row['metrics'];candidates.append((key+(row['lambda'],),row['lambda'],met['threshold']))
            chosen=max(candidates);assert d['lambda']==chosen[1] and d['threshold']==chosen[2];ids=c.ids(held,'test');zz=[]
            for member in d['members']:assert sha(folder/member['checkpoint'])==member['sha256'];zz.append(normalized_logits(torch.load(folder/member['checkpoint'],weights_only=True),raw[ids]))
            for key,z in list(zip(map(str,SEEDS),zz))+[('ensemble',torch.stack(zz).mean(0))]:
                pred={r['path']:r for r in read(folder/f'{key}-predictions.json')}
                for i,s in zip(ids,z.sigmoid()):r=pred[c.rows[i]['path']];assert abs(float(s)-r['score'])<1e-10 and r['raw_error']==bool(s>d['threshold']) and not r['can_advance'];counts['held_scores']+=1
        for key in list(map(str,SEEDS))+['ensemble']:assert summarize15(read(folder/f'{key}-predictions.json'))==read(folder/'metrics.json')[key]
        print('verified',arm,flush=True)
    paths=['results/segmentation.pt','results/v15-segmentation.pt','results/aligned-normalization.json','results/context-normalization.json']+[f'results/{arm}/decisions.json' for arm in ['context','color_roi','multiscale','fivework']];dump(out/'runtime.json',{'files':{p:sha(ROOT/p) for p in paths},'can_advance':False})
    from predict import infer
    original=read(R/'pose_v6/results/lego/alignments.json');cases=[]
    for arm in ['context','color_roi','multiscale','fivework']:
        pred={r['path']:r for r in read(out/arm/'ensemble-predictions.json')};chosen=[]
        for cat in (c.cats if arm in ['multiscale','fivework'] else ['Pig']):
            for label in [0,1]:chosen.append(next(i for i in c.ids(cat,'test') if c.rows[i]['label']==label))
        for success in [True,False]:chosen.append(next(i for cat in c.cats for i in c.ids(cat,'test') if pred[c.rows[i]['path']]['registration_success']==success))
        for i in sorted(set(chosen)):
            r=c.rows[i];refs=list(dict.fromkeys([original[i]['reference']]+original[i]['candidate_references']));actual=infer(R/r['path'],[R/p for p in refs],r['category'],arm);expected=pred[r['path']];assert abs(actual['model_score']-expected['score'])<.01 and actual['registration_success']==expected['registration_success'];assert actual['status']=='uncertain' and not actual['can_advance'] and actual['missing_candidate']==(expected['raw_error'] if expected['registration_success'] else None);cases.append({'arm':arm,'path':r['path'],'score_difference':abs(actual['model_score']-expected['score']),'registration_success':actual['registration_success'],'passed':True});counts['photo_cli']+=1
    hashes={'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','reference-v14-release.zip':'1898ae96e05459952df52e9f659e826ccff780dbffb6752ea28d11cf8e7ad976','calibration-v15-release.zip':'7473a0d182e96a9988731ccc799892f014b14d340e40612a158117b2d05a56c5'}
    for name,value in hashes.items():assert sha(R.parent/'dist'/name)==value
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.md','.json']]+[p for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.pt']];report={'passed':True,**counts,'photo_cases':cases,'data_manifests':provenance,'privacy':privacy(files),'prior_archive_hashes_unchanged':hashes};dump(out/'verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='photo_cases'}),flush=True)
if __name__=='__main__':main()

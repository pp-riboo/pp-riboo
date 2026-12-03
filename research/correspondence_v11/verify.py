"""Recompute held scores/masks and development choices, audit split and vision training."""
from common import *
from network import backbone,Detector,calibrated
from train import Cache,evaluate,iou,ARMS
from decision import choose_threshold
import subprocess,zipfile

def privacy(paths):
    values=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];values=[v for v in values if len(v)>1]
    for p in paths:
        if p.suffix in ['.pt','.pth']:
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        assert not any(v.encode('utf-8') in data or v.encode('utf-16le') in data for v in values),'Local identity string found'
    return {'files_scanned':len(paths),'known_local_identity_matches':0,'user_images_used':False,'uploads':False,'scope':'Known local identifiers in text and checkpoint metadata; not an exhaustive PII detector'}

def main():
    setup();out=ROOT/'results/lego';c=Cache();rows=read(ROOT/'cache/records.json');by={r['path']:i for i,r in enumerate(rows)};aligns=read(ROOT/'cache/alignments.json');base=backbone();folds=read(out/'folds.json');prov=read(out/'provenance.json');assert prov['protocol_sha256']==sha(ROOT/'protocol.json')
    for name,digest in prov['source_sha256'].items():assert sha(ROOT/name)==digest,name
    prepared=read(ROOT/'cache/prepared.json')
    for name,digest in prepared['cache_hashes'].items():assert sha(ROOT/'cache'/name)==digest
    assert all(r['category'] not in ['Bird','Elephant','Parrot','Pig','Scorpion','Unicorn'] for r in rows if r['domain']=='synthetic')
    for r in rows:
        assert sha(R/r['path'])==r['sha256']
        if r['mask']:assert sha(R/r['mask'])==r['mask_sha256']
    count={'models':0,'scores':0,'positive_masks':0,'cli':0};proof=[];used_sim=set()
    for f in folds:
        exclude={f['held'],f['development']};assert all(rows[by[p]]['category'] not in exclude for p in f['real_fit_paths']+f['synthetic_fit_paths'])
        for path in f['real_fit_paths']+f['synthetic_fit_paths']:
            a=aligns[by[path]]
            for k in ['anchor_reference','matched_reference']:assert rows[by[a[k]]]['category'] not in exclude
        for arm in ARMS:
            b=torch.load(out/f"{arm}-{f['held']}.pt",weights_only=True);m=Detector(base).cuda();m.load_state_dict(b['state']);initial=base.layer2.state_dict();delta={k:float((v.detach().cpu()-initial[k]).abs().max()) for k,v in m.context.state_dict().items() if v.is_floating_point()};assert max(delta.values())>0;assert all(abs(v-b['context_delta'][k])<1e-7 for k,v in delta.items());assert all(v==0 for k,v in delta.items() if 'running_' in k)
            assert all(rows[by[p]]['category'] not in exclude for p in b['seen_training_paths']);assert arm=='matched_plus_sim' or all(rows[by[p]]['domain']=='real' for p in b['seen_training_paths']);used_sim.update(p for p in b['seen_training_paths'] if rows[by[p]]['domain']=='synthetic')
            history=read(out/f"{arm}-{f['held']}-history.json");best=max(history,key=lambda r:(r['development']['f2'],-r['development']['false_positive_rate'],r['development_iou'],r['development_auc']));assert best['epoch']==b['epoch']
            vi=[by[p] for p in f['development_paths']];ci=[by[p] for p in f['calibration_paths']];raw,_=evaluate(m,c,vi,arm);support,_=evaluate(m,c,ci,arm);scores,_,_=calibrated(raw,support);threshold=choose_threshold([rows[i]['label'] for i in vi],scores)['threshold'];assert abs(threshold-b['threshold'])<1e-6
            saved=[r for r in read(out/f'{arm}-predictions.json') if r['category']==f['held']];ids=[by[r['path']] for r in saved];ci=[i for i,r in enumerate(rows) if r['category']==f['held'] and r['role']=='calibration'];raw,maps=evaluate(m,c,ids,arm);support,_=evaluate(m,c,ci,arm);scores,_,_=calibrated(raw,support)
            for i,r,p,s,rr in zip(ids,saved,maps,scores,raw):
                assert abs(r['score']-float(s))<1e-6 and abs(r['raw_map_score']-float(rr))<1e-6;assert r['raw_error']==bool(s>b['threshold']);assert r['registration_success']==aligns[i]['original_success'];assert r['can_advance'] is False;count['scores']+=1
                if r['label']:assert abs(r['iou']-iou(c,i,p))<1e-7;count['positive_masks']+=1
            proof.append({'arm':arm,'held':f['held'],'parameters':b['trainable_parameters'],'changed_context_tensors':sum(v>0 for v in delta.values()),'max_context_delta':max(delta.values()),'batchnorm_running_statistics_unchanged':True,'seen_training_images_at_selected_epoch':len(b['seen_training_paths'])});count['models']+=1;del m;torch.cuda.empty_cache()
    old=read(R/'pose_v6/results/lego/alignments.json')
    for arm in ARMS:
        predictions={r['path']:r for r in read(out/f'{arm}-predictions.json')}
        cases=[next(i for i,r in enumerate(rows) if r['domain']=='real' and r['category']=='Pig' and r['role']=='test' and r['label']==1),next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and r['label']==0 and aligns[i]['original_success']),next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and not aligns[i]['original_success'])]
        for i in cases:
            r=rows[i];cmd=[sys.executable,str(ROOT/'run.py'),'predict',str(R/r['path']),'--checkpoint',str(out/f"{arm}-{r['category']}.pt"),'--support',str(out/f'{arm}-normal-support.json')]
            for path in dict.fromkeys([old[i]['reference']]+old[i]['candidate_references']):cmd+=['--reference',str(R/path)]
            process=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert process.returncode==0,'CLI failed';o=json.loads(process.stdout);assert abs(o['raw_map_score']-predictions[r['path']]['raw_map_score'])<.003;assert abs(o['normal_standardized_score']-predictions[r['path']]['score'])<.01;assert o['can_advance'] is False and o['requires_retake']==(not aligns[i]['original_success']);assert aligns[i]['original_success'] or o['missing_candidate'] is None;count['cli']+=1
    oldsha={'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','generalization-v10-release.zip':'0d79b72253144a47b65f7420ce4b72b545a96a97a562838dfe898a6895cccaf5'}
    for n,digest in oldsha.items():assert sha(R.parent/'dist'/n)==digest
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.pt','.py','.json']];scan=privacy(paths)
    report={'passed':True,**count,'strict_work_exclusion':True,'original_archives_unchanged':True,'unique_synthetic_images_seen_across_selected_models':len(used_sim),'synthetic_eligible':896,'vision_training_proof':proof,'privacy':scan};dump(ROOT/'results/verification.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()

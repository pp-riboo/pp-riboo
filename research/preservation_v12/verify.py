from common import *
from network import Head,gradient_mix,calibrated
from train import Cache,evaluate,select_threshold,iou,ARMS
from train_cycle import CycleCache,evaluate as evaluate_cycle,ARMS as CYCLE_ARMS
import zipfile,subprocess

def privacy(paths):
    values=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];values=[v for v in values if len(v)>1]
    for p in paths:
        if p.suffix in ['.pt','.pth']:
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        assert not any(v.encode('utf-8') in data or v.encode('utf-16le') in data for v in values),'Known local identity in artifact'
    return {'known_identity_matches':0,'files_scanned':len(paths),'user_images_used':False,'uploads':False,'scope':'Known local identifiers in text and checkpoint metadata, not an exhaustive PII detector'}

def main():
    setup();rows=read(ROOT/'cache/records.json');by={r['path']:i for i,r in enumerate(rows)};alignment=read(ROOT/'cache/alignments.json');oldalign=read(R/'pose_v6/results/lego/alignments.json');count={'models':0,'scores':0,'positive_masks':0,'cli':0};proof=[];prov=read(ROOT/'results/lego/provenance.json');assert prov['protocol_sha256']==sha(ROOT/'protocol.json')
    for n,digest in prov['source_sha256'].items():assert sha(ROOT/n)==digest,n
    for n,d in read(ROOT/'cache/prepared.json')['cache_hashes'].items():assert sha(ROOT/'cache'/n)==d
    assert read(ROOT/'cache/cycle/prepared.json')['protocol_sha256']==sha(ROOT/'cycle-protocol.json');assert read(ROOT/'cache/cycle/prepared.json')['source_sha256']==sha(ROOT/'cycle.py')
    for n,d in read(ROOT/'cache/cycle/prepared.json')['cache_hashes'].items():assert sha(ROOT/'cache/cycle'/n)==d
    start=read(ROOT/'results/cycle/started.json');assert start['source_sha256']==sha(ROOT/'train_cycle.py') and start['network_sha256']==sha(ROOT/'network.py')
    for r in rows:
        assert sha(R/r['path'])==r['sha256']
        if r['mask']:assert sha(R/r['mask'])==r['mask_sha256']
    # Independent numerical guard cases: opposed, compatible, and oversized synthetic gradients.
    for gs in [torch.tensor([-2.,0.]),torch.tensor([2.,0.]),torch.tensor([0.,100.])]:
        gr=torch.tensor([1.,0.]);mixed,info=gradient_mix([gr],[gs],True);effective=(mixed[0]-gr)/.25;assert float(gr@effective)>=-1e-6 and float(effective.norm())<=1.00001
    assert all(r['high_residual_pixels_moved']==0 for r in read(ROOT/'results/cycle-input-audit.json'));assert all(r['protected_below_anchor_pixels']==0 for r in read(ROOT/'results/input-audit.json')['by_category'].values())
    caches=[Cache(),CycleCache()]
    for task,arms,c,evalfn in [('lego',ARMS,caches[0],evaluate),('cycle',CYCLE_ARMS,caches[1],evaluate_cycle)]:
        out=ROOT/'results'/task
        for arm in arms:
            predictions=read(out/f'{arm}-predictions.json')
            for held in sorted({r['category'] for r in predictions}):
                b=torch.load(out/f'{arm}-{held}.pt',weights_only=True);assert b['max_weight_delta']>0 and b['backbone_frozen'] and b['can_advance'] is False;exclude={held,b['development']};assert all(rows[by[p]]['category'] not in exclude for p in b['seen_training_paths'])
                for path in b['seen_training_paths']:
                    i=by[path]
                    for k in ['anchor_reference','matched_reference']:assert rows[by[alignment[i][k]]]['category'] not in exclude
                    if arm in ['preserve_filter_sim','preserve_guard_sim','cycle_guard_sim'] and rows[i]['domain']=='synthetic':assert alignment[i]['original_success'] and (not rows[i]['label'] or bool(c.t['mask'][i].any()))
                    if task=='cycle':assert alignment[i]['original_success']
                history=read(out/f'{arm}-{held}-history.json');best=max(history,key=lambda r:(r['objective'],-r['development']['false_positive_rate'],r['development']['f1']));assert best['epoch']==b['epoch'];m=Head().cuda();m.load_state_dict(b['state']);vi=[i for i,r in enumerate(rows) if r['category']==b['development'] and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==b['development'] and r['role']=='calibration'];raw,_=evalfn(m,c,vi,arm);support,_=evalfn(m,c,ci,arm);scores,_,_=calibrated(raw,support);assert abs(select_threshold([rows[i]['label'] for i in vi],scores)['threshold']-b['threshold'])<1e-6
                saved=[r for r in predictions if r['category']==held];ids=[by[r['path']] for r in saved];ci=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='calibration'];raw,maps=evalfn(m,c,ids,arm);support,_=evalfn(m,c,ci,arm);scores,_,_=calibrated(raw,support)
                for i,r,rr,s,p in zip(ids,saved,raw,scores,maps):
                    assert abs(float(rr)-r['raw_map_score'])<1e-6 and abs(float(s)-r['score'])<1e-6;assert r['raw_error']==bool(s>b['threshold']);assert r['registration_success']==alignment[i]['original_success'];count['scores']+=1
                    if r['label']:assert abs(iou(c,i,p)-r['iou'])<1e-7;count['positive_masks']+=1
                if 'guard' in arm:
                    grads=read(out/f'{arm}-{held}-gradient.json');assert all(r['dot_after']>=-1e-5*(1+r['real_norm']**2) for r in grads)
                proof.append({'arm':arm,'held':held,'parameters':b['parameters'],'max_weight_delta':b['max_weight_delta'],'selected_epoch':b['epoch'],'backbone_frozen':True});count['models']+=1
            cases=[next(i for i,r in enumerate(rows) if r['domain']=='real' and r['category']=='Pig' and r['role']=='test' and r['label']),next(i for i,r in enumerate(rows) if r['domain']=='real' and r['category']=='Pig' and r['role']=='test' and not r['label']),next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and not alignment[i]['original_success'])]
            for i in cases:
                r=rows[i];cmd=[sys.executable,str(ROOT/'run.py'),'predict'] if task=='lego' else [sys.executable,str(ROOT/'predict_cycle.py')];cmd += [str(R/r['path']),'--checkpoint',str(out/f"{arm}-{r['category']}.pt"),'--support',str(out/f'{arm}-normal-support.json'),'--normalization',str(ROOT/'results'/('normalization.json' if task=='lego' else 'cycle-normalization.json'))]
                refs=list(dict.fromkeys([oldalign[i]['reference']]+oldalign[i]['candidate_references'])) if task=='lego' else [oldalign[i]['reference']]
                for path in refs:cmd+=['--reference',str(R/path)]
                proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'CLI failed';o=json.loads(proc.stdout);p=next(p for p in predictions if p['path']==r['path']);assert abs(o['raw_map_score']-p['raw_map_score'])<.003 and abs(o['normal_standardized_score']-p['score'])<.01;assert o['can_advance'] is False and o['requires_retake']==(not alignment[i]['original_success']);assert alignment[i]['original_success'] or o['missing_candidate'] is None;count['cli']+=1
    # All arms share each fold's fixed plan; audit counts and eligibility independently.
    for p in (ROOT/'results/lego').glob('plans-*.json'):
        for plan in read(p):assert sum(map(len,plan['real']))==192 and sum(map(len,plan['sim']))==48 and sum(map(len,plan['filtered']))==48
    for n,d in {'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','generalization-v10-release.zip':'0d79b72253144a47b65f7420ce4b72b545a96a97a562838dfe898a6895cccaf5','correspondence-v11-release.zip':'a745be425ff8e38185bd31b2135a691b0e5434ab96f7f278f05b8615869326a9'}.items():assert sha(R.parent/'dist'/n)==d
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in (ROOT/'results').rglob('*') if p.is_file()];report={'passed':True,**count,'strict_work_gradient_exclusion':True,'source_exposure_and_gradient_guard_checked':True,'cycle_high_residual_points_never_moved':True,'raw_max_preservation_checked':True,'previous_archives_unchanged':True,'training_proof':proof,'privacy':privacy(paths)};dump(ROOT/'results/verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='training_proof'}),flush=True)
if __name__=='__main__':main()

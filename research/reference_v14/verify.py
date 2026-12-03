import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from segment import Segment,segmentation_loss
from model import auc
import zipfile,subprocess

def privacy(paths):
    values=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];values=[v for v in values if len(v)>1]
    for p in paths:
        if p.suffix in ['.pt','.pth']:
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        assert not any(v.encode('utf-8') in data or v.encode('utf-16le') in data for v in values),'Known local identifier in artifact'
    return {'known_identifier_matches':0,'files_scanned':len(paths),'personal_images_used':False,'uploads':False,'scope':'Known local identifiers in text/checkpoint metadata, not exhaustive PII detection'}

def main():
    setup();out=ROOT/'results';c=Cache();by={r['path']:i for i,r in enumerate(c.rows)};count={'models':0,'scores':0,'photo_cli':0};proof=[]
    for r in read(ROOT/'acquisition.json')['records']:assert sha(R/r['path'])==r['sha256']
    for r in c.rows:
        if r['domain']=='real':assert sha(R/r['path'])==r['sha256']
    segstart=read(out/'seg-started.json');assert sha(ROOT/'seg-protocol.json')==segstart['protocol_sha256'] and sha(ROOT/'train_seg.py')==segstart['source_sha256'] and sha(ROOT/'segment.py')==segstart['model_sha256'];assert not(set(segstart['training_ids'])&set(segstart['validation_ids'])) and not(set(segstart['training_ids'])&set(segstart['test_ids']));b=torch.load(out/'segmentation.pt',weights_only=True);hist=read(out/'seg-history.json');assert b['epoch']==max(hist,key=lambda r:(r['validation']['foreground_iou'],-r['validation']['loss']))['epoch'];m=Segment(True).cuda();initial=snapshot(m);m.load_state_dict(b['state']);m.eval();delta=max(float((v.detach().cpu()-initial[n]).abs().max()) for n,v in m.state_dict().items() if n.startswith(('stem','layer')) and v.is_floating_point());assert delta==b['max_encoder_delta'] and delta>0;sdg=torch.load(ROOT/'cache/sdg.pt',weights_only=True);test=[i for i,s in enumerate(sdg['ids']) if s%10==9];intersection=union=0
    with torch.inference_mode():
        for j in range(0,len(test),16):ids=test[j:j+16];p=m(sdg['images'][ids].cuda().float()).sigmoid()>.5;gt=sdg['masks'][ids].cuda()>.5;intersection+=int((p&gt).sum());union+=int((p|gt).sum())
    assert abs(intersection/union-read(out/'seg-metrics.json')['test']['foreground_iou'])<1e-7;count['models']+=1;del m,sdg
    first=read(ROOT/'cache/prepared.json');second=read(ROOT/'cache/aligned-prepared.json');assert sha(ROOT/'cache/features.pt')==first['features_sha256'] and sha(ROOT/'cache/aligned-features.pt')==second['features_sha256'];assert sha(ROOT/'protocol.json')==first['protocol_sha256'] and sha(ROOT/'alignment-protocol.json')==second['protocol_sha256'];assert second['high_residual_pixels_moved']==0;aligned=read(out/'aligned-records.json');newreg={r['path']:r['new_success'] for r in aligned};refmap={r['path']:r['reference'] for r in aligned}
    for task,cache,protocol,source in [('classifiers','features.pt','protocol.json','train.py'),('aligned','aligned-features.pt','alignment-protocol.json','train_aligned.py')]:
        folder=out/task;start=read(folder/'started.json');assert start['source_sha256']==sha(ROOT/source) and start['protocol_sha256']==sha(ROOT/protocol) and start['roi_sha256']==sha(ROOT/'roi.py');features=torch.load(ROOT/'cache'/cache,weights_only=True)
        for path in folder.glob('*.pt'):
            b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and b['final_objective']<b['initial_objective'] and b['gradient_max']<1e-4;exclude=[b['held'],b['development']]
            for p in b['training_paths']:
                i=by[p];assert c.rows[i]['category'] not in exclude;ref=refmap[p] if task=='aligned' else c.align[i]['anchor_reference'];assert c.rows[by[ref]]['category'] not in exclude
            count['models']+=1;proof.append({'task':task,'checkpoint':path.name,'parameters':b['parameters'],'max_delta':b['max_weight_delta'],'gradient_max':b['gradient_max']})
        for policy,file,suffix in [('original','decisions.json',''),('normal90','normal90-decisions.json','-normal90'),('matched','matched-decisions.json','-matched')]:
            decisions=read(folder/file)
            for route,bycat in decisions.items():
                arm=route.rsplit('-',1)[0];raw=features['all' if arm=='all_centered' else 'roi'];saved={r['path']:r for r in read(folder/f'{route}{suffix}-predictions.json')}
                for k,held in enumerate(c.cats):
                    dev=c.cats[(k+1)%6];dc=c.ids(dev,'calibration');hc=c.ids(held,'calibration');vi=c.ids(dev,'test')+(dc if arm=='roi_support' else []);ids=c.ids(held,'test');s=bycat[held];testlog=[];devlog=[];hlog=[];dlog=[]
                    for member in s['members']:
                        path=folder/member['checkpoint'];assert sha(path)==member['sha256'];b=torch.load(path,weights_only=True);hist=read(folder/f"{arm}-{held}-{b['seed']}-history.json");key=(lambda r:(r['development_auc'],-r['development_bce'],r['lambda'])) if policy=='matched' else (lambda r:(-r['development_metrics']['false_positive_rate'],r['development_metrics']['f1'],r['development_auc'],-r['development_bce'],r['lambda']));assert max(hist,key=key)['lambda']==b['lambda'];testlog.append(classify(b,raw[ids]));devlog.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in dc if j!=i]]) for i in vi]))
                        if policy=='normal90':
                            hlog.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in hc if j!=i]]) for i in hc]));dlog.append(torch.cat([classify(b,raw[i:i+1],raw[[j for j in dc if j!=i]]) for i in dc]))
                    ds=torch.stack(devlog).mean(0).sigmoid().float();met=(choose if policy=='matched' else choose_recall)(c.y[vi],ds);threshold=met['threshold']
                    if policy=='normal90':threshold=max(threshold,float(torch.quantile(torch.stack(hlog).mean(0).sigmoid().float(),.9)),float(torch.quantile(torch.stack(dlog).mean(0).sigmoid().float(),.9)))
                    assert abs(threshold-s['threshold'])<1e-6;score=torch.stack(testlog).mean(0).sigmoid()
                    for i,z in zip(ids,score):r=saved[c.rows[i]['path']];assert abs(float(z)-r['score'])<1e-6 and bool(z>threshold)==r['raw_error'];assert r['registration_success']==(newreg[r['path']] if task=='aligned' else c.align[i]['original_success']);count['scores']+=1
    alignment=read(R/'pose_v6/results/lego/alignments.json')
    for task,arms in [('classifiers',['all_centered','roi_centered','roi_support']),('aligned',['roi_support'])]:
        success=lambda i:newreg[c.rows[i]['path']] if task=='aligned' else c.align[i]['original_success']
        cases=[next(i for i in c.ids('Pig','test') if c.rows[i]['label']),next(i for i in c.ids('Pig','test') if not c.rows[i]['label']),next(i for i in c.ids('Elephant','test') if not c.rows[i]['label']),next(i for i,r in enumerate(c.rows) if r['domain']=='real' and r['role']=='test' and not success(i))]
        for arm in arms:
            route=arm+'-ensemble'
            for policy,suffix in [('original',''),('normal90','-normal90'),('matched','-matched')]:
                saved={r['path']:r for r in read(out/task/f'{route}{suffix}-predictions.json')}
                for i in cases:
                    r=c.rows[i];cmd=[sys.executable,str(ROOT/'predict.py'),str(R/r['path']),'--work',r['category'],'--experiment',task,'--route',route,'--policy',policy]
                    refs=list(dict.fromkeys([alignment[i]['reference']]+alignment[i]['candidate_references'])) if task=='aligned' else [alignment[i]['reference']]
                    for ref in refs:cmd+=['--reference',str(R/ref)]
                    proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'Actual-photo CLI failed';o=json.loads(proc.stdout);assert abs(o['model_score']-saved[r['path']]['score'])<.01 and o['registration_success']==success(i);assert o['status']=='uncertain' and not o['can_advance'] and o['requires_retake']==(not success(i));assert success(i) or o['missing_candidate'] is None;count['photo_cli']+=1
                print('verified photo CLI',task,arm,policy,flush=True)
    archives={'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','preservation-v12-release.zip':'c4e8e900dbf31b52e5b06073265bc58409e553be484467b0c1bd950483effd2e','stability-v13-release.zip':'86f23355c20be271410db5fd593aef6f12f561efbbad9097eb80f9e78b3992b9'}
    for n,d in archives.items():assert sha(R.parent/'dist'/n)==d
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in out.rglob('*') if p.is_file()];report={'passed':True,**count,'synthetic_test_iou_recomputed':intersection/union,'encoder_weights_changed':delta,'strict_held_dev_gradient_exclusion':True,'selection_and_thresholds_replayed':True,'previous_archives_unchanged':True,'privacy':privacy(paths),'training_proof':proof};dump(out/'verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='training_proof'}),flush=True)
if __name__=='__main__':main()

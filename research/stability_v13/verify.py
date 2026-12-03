import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from image_decision import *
from model import auc
import zipfile,subprocess

def privacy(paths):
    values=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];values=[v for v in values if len(v)>1]
    for p in paths:
        if p.suffix in ['.pt','.pth']:
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        assert not any(v.encode('utf-8') in data or v.encode('utf-16le') in data for v in values),'Known local identifier in artifact'
    return {'known_identifier_matches':0,'files_scanned':len(paths),'personal_images':False,'uploads':False,'scope':'Known local identifiers in text/checkpoint metadata; not exhaustive PII detection'}

def main():
    setup();c=Cache();out=ROOT/'results';by={r['path']:i for i,r in enumerate(c.rows)};count={'models':0,'scores':0,'positive_masks':0,'cli':0};proof=[];prov=read(out/'models/provenance.json');assert sha(ROOT/'protocol.json')==prov['protocol_sha256']
    for n,d in prov['source_sha256'].items():assert sha(ROOT/n)==d,n
    for n,d in prov['input_hashes'].items():assert sha(V12/n)==d,n
    for r in c.rows:
        assert sha(R/r['path'])==r['sha256']
        if r['mask']:assert sha(R/r['mask'])==r['mask_sha256']
    selections=read(out/'selection.json')
    for path in (out/'models').glob('*.pt'):
        b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and not b['can_advance'] and b['backbone_frozen'];assert all(c.rows[by[p]]['category'] not in [b['held'],b['development']] for p in b['seen_training_paths'])
        for p in b['seen_training_paths']:
            i=by[p];assert c.align[i]['original_success'];assert all(c.rows[by[c.align[i][k]]]['category'] not in [b['held'],b['development']] for k in ['anchor_reference','matched_reference'])
        hist=read(path.with_name(path.stem+'-history.json'))
        if b['arm']=='baseline':
            best=max(hist,key=lambda r:(r['objective'],-r['development']['false_positive_rate'],r['development']['f1']));assert b['epoch']==best['epoch']
            if b['seed']==SEEDS[0]:
                old=torch.load(V12/'results/cycle'/f"cycle_guard_sim-{b['held']}.pt",weights_only=True);assert b['epoch']==old['epoch']
        elif b['arm']=='convex':assert hist[0]['final_objective']<hist[0]['initial_objective'] and hist[0]['gradient_max']<1e-4
        else:assert len(hist)==32 and b['epoch']==32
        count['models']+=1;proof.append({'checkpoint':path.name,'parameters':b['parameters'],'max_delta':b['max_weight_delta']})
    for arm in ARMS:
        for held in c.cats:
            ids=c.ids(held,'test');dev=c.cats[(c.cats.index(held)+1)%6];vi=c.ids(dev,'test');ci=c.ids(dev,'calibration');hi=c.ids(held,'calibration');maps=[];dm=[];cm=[];hm=[]
            for sv in SEEDS:
                m,_=load_model(out/'models'/f'{arm}-{held}-{sv}.pt');maps.append(evaluate(m,c,ids)[1]);dm.append(evaluate(m,c,vi)[1]);cm.append(evaluate(m,c,ci)[1]);hm.append(evaluate(m,c,hi)[1])
            for index,name in [(i,str(s)) for i,s in enumerate(SEEDS)]+[(None,'ensemble')]:
                p=maps[index] if index is not None else torch.stack(maps).mean(0);dp=dm[index] if index is not None else torch.stack(dm).mean(0);cp=cm[index] if index is not None else torch.stack(cm).mean(0);hp=hm[index] if index is not None else torch.stack(hm).mean(0);raw=image_score(p);hs=image_score(hp);dr=image_score(dp);cs=image_score(cp);ds,dc,dscale=calibrated(dr,cs)
                for rule in ['original','floor']:
                    route=f'{arm}-{name}-{rule}';b=selections[route][held];selected=choose(c.y[vi],ds,floor_value(cs,dc,dscale) if rule=='floor' else 0.);assert abs(selected['threshold']-b['development_threshold'])<1e-6;score,center,scale=calibrated(raw,hs);assert abs(center-b['center'])<1e-6 and abs(scale-b['scale'])<1e-6;assert abs(b['threshold']-max(selected['threshold'],floor_value(hs,center,scale) if rule=='floor' else 0.))<1e-6;saved={r['path']:r for r in read(out/f'{route}-predictions.json')}
                    for i,s,rr,mask in zip(ids,score,raw,p):
                        r=saved[c.rows[i]['path']];assert abs(float(s)-r['score'])<1e-6 and abs(float(rr)-r['raw_map_score'])<1e-6 and bool(s>b['threshold'])==r['raw_error'];count['scores']+=1
                        if rule=='original' and r['label']:assert abs(iou(c,i,mask)-r['iou'])<1e-7;count['positive_masks']+=1
    raw=torch.load(ROOT/'cache/image-features.pt',weights_only=True);start=read(out/'image/started.json');assert sha(ROOT/'image-protocol.json')==start['protocol_sha256'] and sha(ROOT/'train_image.py')==start['source_sha256'] and sha(ROOT/'image_decision.py')==start['features_sha256'];image_selection=read(out/'image/selection.json')
    for path in (out/'image').glob('*.pt'):
        b=torch.load(path,weights_only=True);assert b['max_weight_delta']>0 and b['final_objective']<b['initial_objective'] and b['gradient_max']<1e-4;assert all(c.rows[by[p]]['category'] not in [b['held'],b['development']] for p in b['training_paths']);count['models']+=1;proof.append({'checkpoint':path.name,'parameters':109,'max_delta':b['max_weight_delta']})
        vi=c.ids(b['development'],'test');dev=dict(b);dev['normal_features']=raw[c.ids(b['development'],'calibration')];score=predict_image(dev,raw[vi]).sigmoid().float();assert abs(auc(c.y[vi],score)-b['development_auc'])<1e-6
    for sv,bycat in image_selection.items():
        for held,s in bycat.items():
            hist=read(out/'image'/f'{held}-{sv}-history.json');best=max(hist,key=lambda x:(x['development_auc'],-x['development_bce'],x['lambda']));assert s['checkpoint']==f"{held}-{sv}-{best['lambda']}.pt" and sha(out/'image'/s['checkpoint'])==s['sha256']
    for route,bycat in read(out/'image/decisions.json').items():
        saved={r['path']:r for r in read(out/'image'/f'{route}-predictions.json')}
        for held,s in bycat.items():
            ids=c.ids(held,'test');vi=c.ids(c.cats[(c.cats.index(held)+1)%6],'test');dc=c.ids(c.cats[(c.cats.index(held)+1)%6],'calibration');hc=c.ids(held,'calibration');ls=[];dv=[];ds=[];hs=[]
            for member in s['members']:
                b=torch.load(out/'image'/member['checkpoint'],weights_only=True);ls.append(predict_image(b,raw[ids]));hs.append(predict_image(b,raw[hc]));b['normal_features']=raw[dc];dv.append(predict_image(b,raw[vi]));ds.append(predict_image(b,raw[dc]))
            test=torch.stack(ls).mean(0).sigmoid();devscore=torch.stack(dv).mean(0).sigmoid().float();devsupport=torch.stack(ds).mean(0).sigmoid().float();heldsupport=torch.stack(hs).mean(0).sigmoid().float();floor=route.endswith('floor');met=choose(c.y[vi],devscore,float(torch.quantile(devsupport,.9)) if floor else 0.);threshold=max(met['threshold'],float(torch.quantile(heldsupport,.9))) if floor else met['threshold'];assert abs(threshold-s['threshold'])<1e-6
            for i,score in zip(ids,test):r=saved[c.rows[i]['path']];assert abs(float(score)-r['score'])<1e-6 and bool(score>threshold)==r['raw_error'];count['scores']+=1
    alignment=read(R/'pose_v6/results/lego/alignments.json');cases=[next(i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category']=='Pig' and r['role']=='test' and r['label']),next(i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category']=='Pig' and r['role']=='test' and not r['label']),next(i for i,r in enumerate(c.rows) if r['domain']=='real' and r['role']=='test' and not c.align[i]['original_success'])]
    for route in [f'{a}-ensemble-{rule}' for a in ARMS for rule in ['original','floor']]+['image-ensemble-original','image-ensemble-floor']:
        image_route=route.startswith('image-');saved={r['path']:r for r in read(out/('image' if image_route else '')/f'{route}-predictions.json')}
        for i in cases:
            r=c.rows[i];cmd=[sys.executable,str(ROOT/('predict_image.py' if image_route else 'predict.py')),str(R/r['path']),'--reference',str(R/alignment[i]['reference']),'--work',r['category'],'--route',route];proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'Photo CLI failed';o=json.loads(proc.stdout);s=o['model_score' if image_route else 'normal_standardized_score'];assert abs(s-saved[r['path']]['score'])<.01 and not o['can_advance'] and o['status']=='uncertain' and o['requires_retake']==(not c.align[i]['original_success']);assert c.align[i]['original_success'] or o['missing_candidate'] is None;count['cli']+=1
    for n,d in {'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','preservation-v12-release.zip':'c4e8e900dbf31b52e5b06073265bc58409e553be484467b0c1bd950483effd2e'}.items():assert sha(R.parent/'dist'/n)==d
    old={r['path']:r for r in read(V12/'results/cycle/cycle_guard_sim-predictions.json')};new=read(out/'baseline-20261128-original-predictions.json');reproduction={'decision_disagreements':sum(r['raw_error']!=old[r['path']]['raw_error'] for r in new),'max_score_delta':max(abs(r['score']-old[r['path']]['score']) for r in new),'max_positive_iou_delta':max(abs(r['iou']-old[r['path']]['iou']) for r in new if r['label']),'note':'Same algorithm and seeds, not bitwise GPU reproduction. Numerical drift measured rather than claimed absent.'};assert reproduction['decision_disagreements']==0
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in out.rglob('*') if p.is_file()];report={'passed':True,**count,'baseline_v12_reproduction':reproduction,'held_dev_gradient_exclusion':True,'development_selection_replayed':True,'previous_archives_unchanged':True,'privacy':privacy(paths),'training_proof':proof};dump(out/'verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='training_proof'}),flush=True)
if __name__=='__main__':main()

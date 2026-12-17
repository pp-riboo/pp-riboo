"""V3.2 matched-angle pilot, frozen DINOv3. No query GT as model input."""
import argparse, hashlib, json, csv, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from train_v31_pilot import (CLASSES, MODEL_ID, REVISION, read, safe, extract,
    folds, metrics, balanced_weights, block_scale, ridge_fit, auc, target_mask, GRID, PATCH, N, SIZE)
CAPS=(0,5,10,30)
FRACTIONS=(1.,.25,.5,.75)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def load(root,canonical,explicit=None,check_files=True):
    c=read(canonical); h=c.pop('canonical_sha256'); require(digest(c)==h and c['status']=='PASS','Canonical hash/status mismatch')
    targets={v['stage_id']:set(v['target_instance_ids']) for v in c['approved_views']}
    require(len(targets)==8 and sum(map(len,targets.values()))==45,'Wrong canonical scope')
    paths=[explicit.resolve()] if explicit else sorted((root/'manifests').glob('matched_samples_*.json'))
    valid=[]
    for p in paths:
        rp=root/'reports'/('render_'+p.stem.removeprefix('matched_samples_')+'.json')
        if not rp.is_file(): continue
        r=read(rp)
        if (r.get('status')=='PASS' and r.get('manifest_complete') is True and r.get('full_approved_scope') is True and r.get('dataset_version')=='v3.2' and r.get('resolution')==512 and r.get('quartets_per_stage')==4 and r.get('canonical_sha256')==h and r.get('plan_sha256')==c['plan_sha256'] and r.get('angle_caps')==list(CAPS)):
            valid.append((p,r))
    require(len(valid)==1,'Expected one complete 8-stage V3.2 matched manifest; '+str(paths))
    p,r=valid[0]; rows=read(p); groups=defaultdict(dict); normals={}
    require(rows and len({x['sample_id'] for x in rows})==len(rows),'Duplicate/empty samples')
    require(len({x['query_dir'] for x in rows})==len(rows),'Duplicate query paths')
    for x in rows:
        stage=x['stage_id']; require(stage in targets and stage.split('/')[0]==str(x['product_id']),'Unexpected stage/product')
        cap=x['condition_deg']; name=x['view_id'].rsplit('/',1)[-1]; m=re.fullmatch(r'a(\d{2})_v(\d{4})',name)
        require(m is not None and x['view_id']==stage+'/'+name and int(m[1])==cap and cap in CAPS and 0<=int(m[2])<4,'Invalid view ID')
        i=int(m[2]); state=x['sample_id'].rsplit('/',1)[-1]; key=f'{stage}/v{i:04d}/{state}'
        require(x['matched_id']==key and x['sample_id']==x['view_id']+'/'+state and x['label'] in CLASSES,'Invalid matched ID')
        require(abs(x['pair_angle_deg']-cap*FRACTIONS[i])<1e-5,'Unexpected angle')
        require(cap not in groups[key],'Duplicate condition'); groups[key][cap]=x
        if x['label']=='normal': require(state=='normal_query' and x['view_id'] not in normals,'Duplicate normal'); normals[x['view_id']]=x
        if check_files:
            for k in ('query_dir','reference_dir'):
                require((safe(root,x[k])/'rgb.png').is_file(),'Missing RGB '+x[k])
            for f in ('annotation.json','instance_mask.png'):
                require((safe(root,x['reference_dir'])/f).is_file(),'Missing reference '+f)
            if x['label']!='normal': require(safe(root,x['correction_mask_path']).is_file(),'Missing correction mask')
    require(len(normals)==128,'Expected 128 unique normal samples')
    for key,g in groups.items():
        require(set(g)==set(CAPS),'Incomplete quartet '+key)
        require(len({(x['stage_id'],x['label'],x.get('target_is_new')) for x in g.values()})==1,'Matched label mismatch')
        for x in g.values():
            n=normals[x['view_id']]; require(n['reference_dir']==x['reference_dir'],'Normal/error reference mismatch')
    require(set(x['stage_id'] for x in rows)==set(targets),'Missing stage')
    ordered={cap:[groups[k][cap] for k in sorted(groups)] for cap in CAPS}
    for cap,rs in ordered.items():
        require(Counter(x['label'] for x in rs)==Counter(r['matched_class_samples_by_condition'][str(cap)]),'Report counts mismatch')
    require(len(groups)-32==r['matched_full_error_groups'],'Matched error count mismatch')
    return p,r,targets,ordered

def ref_roi(root,r,targets):
    d=safe(root,r['reference_dir']); a=read(d/'annotation.json')
    require(a['stage_id']==r['stage_id'] and a['variant']=='reference','Wrong reference annotation')
    ids={p['instance_id']:int(p['mask_id']) for p in a['parts']}; require(targets<=ids.keys(),'Missing new reference instance')
    with Image.open(d/'instance_mask.png') as im: mask=np.asarray(im)
    require(mask.shape==(SIZE,SIZE),'Reference mask size mismatch')
    roi=np.isin(mask,[ids[k] for k in targets]).reshape(GRID,PATCH,GRID,PATCH).any((1,3))
    # Pad two patches to accommodate slight misalignment and neighboring attachment sites.
    pad=np.pad(roi,2); roi=np.logical_or.reduce([pad[i:i+GRID,j:j+GRID] for i in range(5) for j in range(5)])
    require(roi.any(),'Empty reference ROI '+r['reference_dir'])
    return roi.ravel()

def summary(m):
    return np.concatenate([m.mean(0),m.std(0),np.quantile(m,[.5,.9,.95,.99],axis=0).ravel(),np.sort(m,axis=0)[-min(32,len(m)):].mean(0)])

def features(root,rows,targets,cache,device):
    import torch
    import torch.nn.functional as F
    xy=torch.stack([torch.arange(N,device=device)//GRID,torch.arange(N,device=device)%GRID],-1)
    near=(xy[:,None]-xy[None,:]).abs().amax(-1)<=2
    base=[];ref=[];roi=[];maps=[]; scores=[]; masks={}
    with torch.inference_mode():
        for r in rows:
            qc,q=cache[r['query_dir']];rc,p=cache[r['reference_dir']]
            q=F.normalize(q.to(device).float(),dim=-1);p=F.normalize(p.to(device).float(),dim=-1)
            sim=(q@p.T).clamp(-1,1);local=sim.masked_fill(~near,-float('inf'))
            d=1-sim.diag(); a=1-local.max(1).values; b=1-local.max(0).values
            m=torch.stack([d,a,b],-1).cpu().numpy(); maps.append(m[:,:2])
            base.append(np.concatenate([qc.numpy(),q.mean(0).cpu().numpy()]))
            ref.append(np.concatenate([(qc-rc).abs().numpy(),(q-p).abs().mean(0).cpu().numpy(),summary(m)]))
            k=r['reference_dir']
            if k not in masks:masks[k]=ref_roi(root,r,targets[r['stage_id']])
            rm=m[masks[k]];roi.append(summary(rm));scores.append(np.quantile(rm[:,:2],.95,axis=0))
    return tuple(np.stack(x) for x in (base,ref,roi,maps,scores))

def ridge(x,y,tr,te):
    a,b=block_scale(x[tr],x[te]); coef,bias=ridge_fit(a,np.eye(4)[y[tr]],balanced_weights(y[tr]),alpha=1.)
    return (a@coef+bias).argmax(1),(b@coef+bias).argmax(1)

def ridge_blocks(blocks,y,tr,te):
    ab=[block_scale(x[tr],x[te]) for x in blocks];a=np.concatenate([x[0] for x in ab],1);b=np.concatenate([x[1] for x in ab],1)
    coef,bias=ridge_fit(a,np.eye(4)[y[tr]],balanced_weights(y[tr]),alpha=1.)
    return (a@coef+bias).argmax(1),(b@coef+bias).argmax(1)

def evaluate(rows,arr,root,a,splits):
    import torch
    from train_v31_epochs import fit,features as mlp_features
    base,ref,roi,maps,scores=arr;y=np.array([CLASSES.index(r['label']) for r in rows]); methods={'ridge_query':[base],'ridge_reference':[base,ref],'ridge_roi':[roi]}
    if not a.ridge_only: methods.update(mlp_query=None,mlp_reference=None)
    pred={k:np.full(len(rows),-1) for k in methods};fs=[]
    for product,outer,te,tr,va in splits:
        f={'product':product,'train_stages':sorted({rows[i]['stage_id'] for i in tr}),'validation_stages':sorted({rows[i]['stage_id'] for i in va}),'test_stages':sorted({rows[i]['stage_id'] for i in te}),'methods':{}}
        for name,blocks in methods.items():
            if blocks is not None:
                p,v=ridge_blocks(blocks,y,tr,va);pt,q=ridge_blocks(blocks,y,outer,te)
                m={'train':metrics(y[tr],p),'validation':metrics(y[va],v),'refit_train':metrics(y[outer],pt),'test':metrics(y[te],q)}
            else:
                method='query_only' if name=='mlp_query' else 'reference_aware'; x,z=mlp_features(base,ref,tr,va,method)
                args=(128,.1,.001,.01,a.seed);ep,h,_,_=fit(x,torch.tensor(y[tr]),z,torch.tensor(y[va]),a.epochs,*args,verbose=True)
                x,z=mlp_features(base,ref,outer,te,method);_,_,final,q=fit(x,torch.tensor(y[outer]),z,torch.tensor(y[te]),ep,*args,select=False)
                m={'selected_epoch':ep,'train':h[ep-1]['train'],'validation':h[ep-1]['validation'],'last_epoch':h[-1],'refit_train':final['train'],'test':final['test'],'history':h}
            pred[name][te]=q;f['methods'][name]=m
            print('[FOLD]',rows[0]['condition_deg'],product,name,'test',m['test']['accuracy'],m['test']['macro_f1'],flush=True)
        fs.append(f)
    require(all((v>=0).all() for v in pred.values()),'Incomplete test predictions')
    # No classifier training: matched normal/error ranking using only reference-derived ROI.
    normals={r['view_id']:i for i,r in enumerate(rows) if r['label']=='normal'};ei=np.flatnonzero(y!=0);ni=np.flatnonzero(y==0)
    ranking={};loc={}; details=[]
    for j,name in enumerate(('direct','local')):
        diff=np.array([scores[i,j]-scores[normals[rows[i]['view_id']],j] for i in ei]); ranking[name]={'pair_win':float(np.mean((diff>0)+.5*(diff==0))) if len(diff) else None,'image_auc':auc(scores[:,j],y!=0),'error_count':len(ei)}
        vals=[auc(maps[i,:,j],target_mask(root,rows[i])) for i in ei];vals=[v for v in vals if v is not None];loc[name]={'mean_patch_auc':float(np.mean(vals)) if vals else None,'count':len(vals)}
    # Secondary: unseen capture quartet, same known states/stages (not independent errors).
    seen={k:np.full(len(rows),-1) for k in methods if methods[k] is not None}
    for i in range(4):
        te=np.array([j for j,r in enumerate(rows) if r['view_id'].endswith(f'_v{i:04d}')]);tr=np.setdiff1d(np.arange(len(rows)),te)
        if not len(te) or len(set(y[tr]))!=4: continue
        for k in seen:_,seen[k][te]=ridge_blocks(methods[k],y,tr,te)
    capture={k:metrics(y,v) if (v>=0).all() else None for k,v in seen.items()}
    for i,r in enumerate(rows):details.append({'matched_id':r['matched_id'],'label':r['label'],'stage_id':r['stage_id'],'product_id':r['product_id'],'predictions':{k:CLASSES[v[i]] for k,v in pred.items()},'roi_direct_score':float(scores[i,0]),'roi_local_score':float(scores[i,1])})
    return {'folds':fs,'pooled_out_of_fold':{k:metrics(y,v) for k,v in pred.items()},'roi_ranking':ranking,'localization':loc,'known_stage_capture_holdout':capture,'details':details}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('dataset/v3_render/pilot_v32'));p.add_argument('--canonical',type=Path,default=Path('results/v32_canonical/pilot_v32_canonical.json'));p.add_argument('--manifest',type=Path);p.add_argument('--output',type=Path,default=Path('results/v32_pilot/report.json'));p.add_argument('--batch-size',type=int,default=4);p.add_argument('--epochs',type=int,default=100);p.add_argument('--seed',type=int,default=42);p.add_argument('--validate-only',action='store_true');p.add_argument('--ridge-only',action='store_true');a=p.parse_args()
    require(a.epochs>0 and a.batch_size>0,'Invalid options');root=a.root.resolve();path,report,targets,ordered=load(root,a.canonical,a.manifest)
    print('[MANIFEST]',path,flush=True);print(json.dumps({k:report[k] for k in ('planned_images','matched_full_error_groups','matched_class_samples_by_condition','quality_by_condition')},indent=2),flush=True)
    # Validate reference ROI before GPU work.
    checked=set()
    for rs in ordered.values():
        for r in rs:
            if r['reference_dir'] not in checked:ref_roi(root,r,targets[r['stage_id']]);checked.add(r['reference_dir'])
    if a.validate_only:print('[PREFLIGHT PASS]',len(checked),'reference views');return
    import torch
    from train_v31_epochs import inner_split
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    first=ordered[0];splits=[]
    for product,outer,te in folds(first):
        tr,va=inner_split(first,outer);splits.append((product,outer,te,tr,va))
    for cap,rs in ordered.items():
        for product,outer,te,tr,va in splits:
            require(not ({rs[i]['product_id'] for i in outer}&{rs[i]['product_id'] for i in te}),'Product leak')
            require(not ({rs[i]['stage_id'] for i in tr}&{rs[i]['stage_id'] for i in va}),'Stage leak')
    allrows=[r for rs in ordered.values() for r in rs];cache,device=extract(root,allrows,a.batch_size)
    out={'status':'PASS','model_id':MODEL_ID,'revision':REVISION,'manifest_sha256':sha(path),'canonical_file_sha256':sha(a.canonical),'epochs':a.epochs,'seed':a.seed,'render_report':report,'conditions':{},'note':'Matched observable subset; product holdout exploratory, not final real-photo test. Known-stage capture split shares error states; ROI uses only normal reference mask and stage targets, not query GT. Correction mask only for localization evaluation. ROI ranking is not classification.'}
    for cap,rs in ordered.items():
        print('[CONDITION]',cap,flush=True);arr=features(root,rs,targets,cache,device);out['conditions'][str(cap)]=evaluate(rs,arr,root,a,splits)
    a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    with a.output.with_name('summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['condition_deg','method','samples','accuracy','macro_f1','false_normal_rate','false_error_rate']);
        for cap,result in out['conditions'].items():
            for k,m in result['pooled_out_of_fold'].items():w.writerow([cap,k,*[m[x] for x in ('samples','accuracy','macro_f1','false_normal_rate','false_error_rate')]])
    print(json.dumps({cap:{k:v for k,v in result.items() if k in ('pooled_out_of_fold','roi_ranking','localization','known_stage_capture_holdout')} for cap,result in out['conditions'].items()},indent=2));print('[PASS]',a.output,flush=True)

if __name__=='__main__':main()

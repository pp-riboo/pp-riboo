"""V3.1 pilot: frozen DINOv3, product-held-out weighted linear probes, no test tuning."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
REVISION = '5931719e67bbdb9737e363e781fb0c67687896bc'
CLASSES = ('normal', 'missing', 'wrong_position', 'wrong_rotation')
SIZE, PATCH, GRID = 512, 16, 32
N = GRID * GRID


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def safe(root, rel):
    p = (root / rel).resolve()
    if root not in p.parents:
        raise ValueError('Path outside dataset: ' + str(p))
    return p


def choose_manifest(root, explicit=None):
    paths = [explicit.resolve()] if explicit else sorted((root/'manifests').glob('judgement_samples_*.json'))
    valid = []
    for p in paths:
        key = p.stem.removeprefix('judgement_samples_')
        report_path = root/'reports'/('render_'+key+'.json')
        if not report_path.is_file():
            continue
        report = read(report_path)
        if (report.get('status') == 'PASS' and report.get('manifest_complete') is True
                and report.get('dataset_version') == 'v3.1' and report.get('resolution') == SIZE
                and len(report.get('stages', [])) == 9 and report.get('planned_images') == 180
                and report.get('max_pair_angle_deg', 999) <= 30.000001
                and report.get('max_relative_rotation_deg', 999) <= 30.000001):
            valid.append((p, report))
    if len(valid) != 1:
        raise ValueError('Expected exactly one complete nine-stage V3.1 pilot manifest; candidates: '+str(paths))
    p, report = valid[0]
    rows = sorted(read(p), key=lambda r:r['sample_id'])
    if not rows or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate sample IDs')
    if Counter(r['label'] for r in rows) != Counter(report['four_class_samples']):
        raise ValueError('Report/manifest label count mismatch')
    if len({r['stage_id'] for r in rows}) != 9 or len({r['product_id'] for r in rows}) != 3:
        raise ValueError('Not the complete pilot')
    if len({r['query_dir'] for r in rows}) != len(rows):
        raise ValueError('Duplicate query image')
    normals = {r['view_id']:r for r in rows if r['label']=='normal'}
    if len(normals) != 36:
        raise ValueError('Expected 36 normal views')
    for r in rows:
        if r['label'] not in CLASSES or not 0 <= r['pair_angle_deg'] <= 30.000001:
            raise ValueError('Invalid label or angle')
        n = normals[r['view_id']]
        for k in ('product_id','stage_id','reference_dir','angle_bin'):
            if n[k] != r[k]:
                raise ValueError('Mismatched normal/error view: '+r['sample_id'])
        for k in ('reference_dir','query_dir'):
            if not (safe(root,r[k])/'rgb.png').is_file():
                raise ValueError('Missing RGB: '+r[k])
        if r['label'] != 'normal' and not safe(root,r['correction_mask_path']).is_file():
            raise ValueError('Missing correction mask')
    return p, rows


def folds(rows):
    products = np.array([str(r['product_id']) for r in rows])
    labels = np.array([CLASSES.index(r['label']) for r in rows])
    for product in sorted(set(products)):
        tr, te = np.flatnonzero(products!=product), np.flatnonzero(products==product)
        if set(labels[tr]) != set(range(4)):
            raise ValueError('Training fold lacks a class: '+product)
        # No query/reference image path can be shared across products.
        def paths(ix):
            return {rows[i][k] for i in ix for k in ('query_dir','reference_dir')}
        if paths(tr)&paths(te):
            raise ValueError('Cross-product image leakage')
        yield product,tr,te


def balanced_weights(y):
    _, inv, counts = np.unique(y,return_inverse=True,return_counts=True)
    w = 1./counts[inv]
    return w/w.mean()


def block_scale(train, test):
    # Fit transforms on training only; each block has comparable total variance.
    mu = train.mean(0)
    z = train-mu
    scale = max(float(np.sqrt(np.mean(np.sum(z*z,axis=1)))),1e-8)
    return z/scale,(test-mu)/scale


def ridge_fit(x,y,w,alpha=1.):
    """Weighted squared-loss linear head, unpenalized intercept; dual for small N."""
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    w=np.asarray(w,dtype=np.float64); w=w/w.mean()
    mu=np.average(x,axis=0,weights=w); my=np.average(y,axis=0,weights=w)
    xx=(x-mu)*np.sqrt(w)[:,None]; yy=(y-my)*np.sqrt(w)[:,None]
    if len(x)<x.shape[1]:
        coef=xx.T@np.linalg.solve(xx@xx.T+alpha*np.eye(len(x)),yy)
    else:
        coef=np.linalg.solve(xx.T@xx+alpha*np.eye(x.shape[1]),xx.T@yy)
    return coef,my-mu@coef


def metrics(y,p):
    c=np.zeros((4,4),dtype=int);np.add.at(c,(y,p),1)
    tp=np.diag(c);n=c.sum(1);pred=c.sum(0)
    f1=np.divide(2*tp,n+pred,out=np.zeros(4),where=(n+pred)>0)
    return {'samples':int(c.sum()),'accuracy':float(tp.sum()/c.sum()),
            'macro_f1':float(f1[n>0].mean()),'class_f1':{k:float(v) if n[i] else None for i,(k,v) in enumerate(zip(CLASSES,f1))},
            'false_normal_rate':float(c[1:,0].sum()/n[1:].sum()) if n[1:].sum() else None,
            'false_error_rate':float(c[0,1:].sum()/n[0]) if n[0] else None,
            'confusion_matrix':c.tolist(),'class_support':dict(zip(CLASSES,n.tolist()))}


def auc(scores,target):
    pos=scores[target]; neg=np.sort(scores[~target])
    if not len(pos) or not len(neg):return None
    return float((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).mean()/(2*len(neg)))


def target_mask(root,row):
    if row['label']=='normal':return np.zeros(N,dtype=bool)
    with Image.open(safe(root,row['correction_mask_path'])) as im:m=np.asarray(im)>0
    if m.shape!=(SIZE,SIZE):raise ValueError('Mask resolution mismatch')
    return m.reshape(GRID,PATCH,GRID,PATCH).any((1,3)).ravel()


def extract(root,rows,batch_size):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Run source scripts/setup_gpu.sh first (exactly one visible GPU).')
    device=torch.device('cuda:0')
    model=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(device)
    cfg=model.config
    if int(cfg.patch_size)!=PATCH or int(cfg.hidden_size)!=768:raise ValueError('Unexpected model configuration')
    paths=sorted({r[k] for r in rows for k in ('query_dir','reference_dir')})
    mu=torch.tensor([.485,.456,.406],device=device)[None,:,None,None];sd=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    cache={}
    with torch.inference_mode():
        for start in range(0,len(paths),batch_size):
            batch=paths[start:start+batch_size]; images=[]
            for p in batch:
                with Image.open(safe(root,p)/'rgb.png') as im:arr=np.array(im.convert('RGB'))
                if arr.shape!=(SIZE,SIZE,3):raise ValueError('RGB resolution mismatch: '+p)
                images.append(arr)
            x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(device).float()/255
            with torch.autocast('cuda',dtype=torch.float16):h=model(pixel_values=(x-mu)/sd).last_hidden_state
            if h.shape[1:]!=(1+int(cfg.num_register_tokens)+N,768):raise ValueError('Unexpected tokens')
            for p,cls,patch in zip(batch,F.normalize(h[:,0].float(),dim=-1).cpu(),F.normalize(h[:,-N:].float(),dim=-1).half().cpu()):cache[p]=(cls,patch)
            print('[FEATURES]',min(start+batch_size,len(paths)), '/',len(paths),flush=True)
    del model;torch.cuda.empty_cache()
    return cache,device


def make_features(rows,cache,device):
    import torch
    import torch.nn.functional as F
    xy=torch.stack([torch.arange(N,device=device)//GRID,torch.arange(N,device=device)%GRID],-1)
    near=(xy[:,None]-xy[None,:]).abs().amax(-1)<=2
    base=[];ref=[];patches=[]
    with torch.inference_mode():
        for r in rows:
            qc,q=cache[r['query_dir']];rc,p=cache[r['reference_dir']]
            q=F.normalize(q.to(device).float(),dim=-1);p=F.normalize(p.to(device).float(),dim=-1)
            sim=(q@p.T).clamp(-1,1);local=sim.masked_fill(~near,-float('inf'))
            d=1-sim.diag();a=1-local.max(1).values;b=1-local.max(0).values
            # All image patches, no error location, query mask, or query depth inputs.
            maps=torch.stack([d,a,b],-1).cpu().numpy()
            base.append(np.concatenate([qc.numpy(),q.mean(0).cpu().numpy()]))
            summary=np.concatenate([maps.mean(0),maps.std(0),np.quantile(maps,[.5,.9,.95,.99],axis=0).ravel(),np.sort(maps,axis=0)[-32:].mean(0)])
            ref.append(np.concatenate([(qc-rc).abs().numpy(),(q-p).abs().mean(0).cpu().numpy(),summary]))
            patches.append(maps)
    return np.stack(base),np.stack(ref),np.stack(patches)


def patch_fit(maps,masks,tr):
    # Each image has equal total weight; within an error image balance positive/negative patches.
    x=maps[tr].reshape(-1,maps.shape[-1]);y=masks[tr].reshape(-1)
    w=np.concatenate([balanced_weights(masks[i].astype(int)) for i in tr])
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-6)
    coef,bias=ridge_fit((x-mu)/sd,y[:,None],w,alpha=1.)
    return ((maps-mu)/sd@coef+bias)[...,0]


def run_probes(rows,base,ref,maps,masks):
    y=np.array([CLASSES.index(r['label']) for r in rows]);truth=np.eye(4)[y]
    pred={m:np.full(len(rows),-1) for m in ('query_only','reference_aware')};results=[];details=[]
    for product,tr,te in folds(rows):
        a,b=block_scale(base[tr],base[te]);c,d=block_scale(ref[tr],ref[te]);weights=balanced_weights(y[tr])
        result={'held_out_product':product,'train_count':len(tr),'test_count':len(te),'train_labels':dict(Counter(rows[i]['label'] for i in tr)),'methods':{}}
        for name,x,z in [('query_only',a,b),('reference_aware',np.concatenate([a,c],1),np.concatenate([b,d],1))]:
            coef,bias=ridge_fit(x,truth[tr],weights,alpha=1.)
            pred[name][te]=(z@coef+bias).argmax(1)
            result['methods'][name]=metrics(y[te],pred[name][te])
        scores=patch_fit(maps,masks,tr)
        for i in te:
            p=scores[i]>=.5;t=masks[i];union=(p|t).sum()
            details.append({'sample_id':rows[i]['sample_id'],'product_id':product,'label':rows[i]['label'],
                'direct_auc':auc(maps[i,:,0],t),'local_auc':auc(maps[i,:,1],t),'trained_auc':auc(scores[i],t),
                'patch_iou':float((p&t).sum()/union) if t.any() and union else None,
                'normal_alarm':bool(p.any()) if not t.any() and y[i]==0 else None,
                'predictions':{k:CLASSES[v[i]] for k,v in pred.items()}})
        print('[FOLD]',product,json.dumps(result['methods']),flush=True);results.append(result)
    if any((p<0).any() for p in pred.values()):raise RuntimeError('Incomplete held-out predictions')
    def mean(k):
        a=[r[k] for r in details if r[k] is not None];return {'mean':float(np.mean(a)) if a else None,'count':len(a)}
    return {'folds':results,'pooled_out_of_fold':{k:metrics(y,p) for k,p in pred.items()},
            'localization_full_grid':{k:mean(k) for k in ('direct_auc','local_auc','trained_auc','patch_iou','normal_alarm')},'details':details}


def main():
    import torch
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('dataset/v3_render/pilot_v31'));ap.add_argument('--manifest',type=Path);ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--output',type=Path,default=Path('results/v31_pilot/report.json'));a=ap.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    root=a.root.resolve();path,rows=choose_manifest(root,a.manifest)
    print('[MANIFEST]',path,dict(Counter(r['label'] for r in rows)),flush=True)
    list(folds(rows));cache,device=extract(root,rows,a.batch_size)
    base,ref,maps=make_features(rows,cache,device);del cache
    masks=np.stack([target_mask(root,r) for r in rows]);report=run_probes(rows,base,ref,maps,masks)
    report.update({'status':'PASS','model_id':MODEL_ID,'revision':REVISION,'manifest':str(path),'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'labels':list(CLASSES),'sample_count':len(rows),'head':'class-weighted ridge, fixed alpha=1, train-fold-only scaling','note':'Exploratory product-held-out pilot, not final test or matched V2 benchmark. RGB-only inference; correction masks are training targets/evaluation only. Patch IoU is thresholded at 0.5 on ridge scores, not calibrated probabilities.'})
    a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    print(json.dumps({k:v for k,v in report.items() if k not in ('details','folds')},indent=2),flush=True)

if __name__=='__main__':main()

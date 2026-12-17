"""Controlled small-angle diagnostic using existing pilot queries and new normal references."""
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from diagnose_v3_matching import (MODEL_ID, REVISION, GRID, PATCH, SIZE, N, read, mask, geometry, patch_any, correspondence, auc, top_score, angle, score_maps, summarize, ratio)

ROOT=Path(__file__).resolve().parents[1]

def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path);p.add_argument('--run-id',default='pilot_v3');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--output',type=Path,default=ROOT/'results/v3_matching/pose_probe_report.json');a=p.parse_args()
    candidates=sorted((ROOT/'dataset/v3_pose_probe'/a.run_id).glob('probe_manifest_*.json'))
    if a.manifest is None and len(candidates)!=1:raise RuntimeError(f'Select --manifest: {candidates}')
    path=a.manifest or candidates[0];rows=read(path)
    if not rows or len({(r['pair_id'],r['requested_angle_deg']) for r in rows})!=len(rows):raise ValueError('Empty or duplicate probe rows')
    bypair=defaultdict(set)
    for r in rows:bypair[r['pair_id']].add(r['requested_angle_deg'])
    angles=sorted(set.union(*bypair.values()))
    if 0 not in angles or any(s!=set(angles) for s in bypair.values()):raise ValueError('Unbalanced angle experiment')
    if a.batch_size<=0:raise ValueError('Invalid batch size')
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('source scripts/setup_gpu.sh first')
    dev=torch.device('cuda:0');model=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(dev);cfg=model.config
    if int(cfg.patch_size)!=PATCH or int(cfg.hidden_size)!=768:raise ValueError('Unexpected DINOv3 configuration')
    paths=sorted({r[k] for r in rows for k in ('normal_query_dir','error_query_dir','reference_dir')});cache={}
    mu=torch.tensor([.485,.456,.406],device=dev)[None,:,None,None];sd=torch.tensor([.229,.224,.225],device=dev)[None,:,None,None]
    with torch.inference_mode():
        for start in range(0,len(paths),a.batch_size):
            batch=paths[start:start+a.batch_size];images=[]
            for s in batch:
                with Image.open(ROOT/s/'rgb.png') as im:arr=np.array(im.convert('RGB'))
                if arr.shape!=(SIZE,SIZE,3):raise ValueError('Invalid RGB: '+s)
                images.append(arr)
            x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(dev).float()/255
            with torch.autocast('cuda',dtype=torch.float16):hidden=model(pixel_values=(x-mu)/sd).last_hidden_state
            if hidden.shape[1:]!=(1+int(cfg.num_register_tokens)+N,768):raise ValueError('Unexpected tokens')
            feats=F.normalize(hidden[:,-N:,:].float(),dim=-1).half().cpu();cache.update(zip(batch,feats));print('[FEATURES]',min(start+a.batch_size,len(paths)),len(paths),flush=True)
    del model;torch.cuda.empty_cache()
    def feature(p):return F.normalize(cache[p].to(dev).float(),dim=-1)
    axis=torch.arange(N,device=dev);xy=torch.stack([axis//GRID,axis%GRID],dim=-1);local=(xy[:,None,:]-xy[None,:,:]).abs().amax(-1)<=2
    details=[];groups=defaultdict(list)
    for r in rows:groups[(r['normal_query_dir'],r['reference_dir'])].append(r)
    with torch.inference_mode():
        for (nq,rp),group in sorted(groups.items()):
            qg=geometry(ROOT/nq);rg=geometry(ROOT/rp);mapping=correspondence(qg,rg);support=mapping[-1];fg=patch_any(qg[0]>0);rf=feature(rp);nscores=score_maps(feature(nq),rf,mapping,local);observed=angle(qg[-1],rg[-1]);requested=group[0]['requested_angle_deg']
            if abs(observed-requested)>.001:raise ValueError(f'Angle mismatch {observed} {requested}')
            for r in group:
                if r['requested_angle_deg']!=requested:raise ValueError('Angle metadata mismatch')
                escores=score_maps(feature(r['error_query_dir']),rf,mapping,local);target=patch_any(mask(ROOT/r['correction_mask_path'])>0);expected=patch_any(mask(ROOT/r['expected_mask_path'])>0);actual=patch_any(mask(ROOT/r['actual_mask_path'])>0);methods={}
                for m in nscores:
                    ns,es=top_score(nscores[m],support),top_score(escores[m],support);win=None if ns is None or es is None else float(es>ns)+.5*float(es==ns)
                    methods[m]={'auc':auc(escores[m],target,support),'pair_win':win,'normal_score':ns,'error_score':es}
                details.append({'pair_id':r['pair_id'],'stage_id':r['stage_id'],'type':r['error_type'],'requested_angle_deg':requested,'angle_deg':observed,'reference_view':r['reference_view'],'query_view':r['view_id'],'support_fraction':ratio(support.sum(),fg.sum()),'target_coverage':ratio((support&target).sum(),target.sum()),'expected_coverage':ratio((support&expected).sum(),expected.sum()),'actual_coverage':ratio((support&actual).sum(),actual.sum()),'methods':methods})
    byangle={str(x):summarize([r for r in details if r['requested_angle_deg']==x]) for x in angles}
    # Evaluate the same error pairs at every angle on the subset with defined AUC at all angles.
    valid={r['pair_id'] for r in details if r['requested_angle_deg']==0 and r['methods']['geometry']['auc'] is not None}
    for x in angles:valid&={r['pair_id'] for r in details if r['requested_angle_deg']==x and r['methods']['geometry']['auc'] is not None}
    common={str(x):summarize([r for r in details if r['requested_angle_deg']==x and r['pair_id'] in valid]) for x in angles}
    margins={}
    for x in angles:
        margins[str(x)]={}
        for m in ('direct','local_r2','geometry'):
            vals=[r['methods'][m] for r in details if r['requested_angle_deg']==x and r['methods'][m]['normal_score'] is not None and r['methods'][m]['error_score'] is not None]
            margins[str(x)][m]={'median_normal_score':float(np.median([v['normal_score'] for v in vals])) if vals else None,'median_error_minus_normal':float(np.median([v['error_score']-v['normal_score'] for v in vals])) if vals else None}
    report={'manifest':str(path),'model_id':MODEL_ID,'revision':REVISION,'unique_pairs':len(bypair),'unique_rgb_features':len(paths),'by_angle':byangle,'common_valid_pairs':len(valid),'common_valid_by_angle':common,'score_margins':margins,'note':'Controlled orbit offset only; same pilot query and reference environment, oracle normal CAD geometry at both views. Not real pose estimator accuracy. Masks of errors used only for evaluation. Same pair repeated over angles.','details':details}
    a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(a.output);print(json.dumps({k:v for k,v in report.items() if k!='details'},indent=2,allow_nan=False));print('Saved:',a.output)
if __name__=='__main__':main()

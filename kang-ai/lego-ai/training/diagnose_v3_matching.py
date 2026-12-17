"""Frozen DINOv3 diagnostic on V3 pilot. No training; normal CAD geometry only for matching."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
REVISION = '5931719e67bbdb9737e363e781fb0c67687896bc'
GRID, PATCH, SIZE = 32, 16, 512
N = GRID * GRID


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mask(path):
    with Image.open(path) as im:
        return np.array(im)


def geometry(path):
    cam = read(path / 'annotation.json')['camera']
    seg = mask(path / 'instance_mask.png')
    depth = np.load(path / 'depth.npy', allow_pickle=False)
    if seg.shape != (SIZE, SIZE) or depth.shape != seg.shape:
        raise ValueError(f'Bad geometry shape: {path}')
    if not np.isfinite(depth[seg > 0]).all() or not (depth[seg > 0] > 0).all():
        raise ValueError(f'Invalid foreground depth: {path}')
    return seg, depth, np.asarray(cam['intrinsic_matrix'], dtype=float), np.asarray(cam['world_to_camera_opencv'], dtype=float), cam


def patch_any(m):
    return m.reshape(GRID, PATCH, GRID, PATCH).any(axis=(1, 3)).ravel()


def correspondence(query_normal, reference, min_pixels=8):
    """Backward projection from expected normal surface at query pose to reference.
    Never read actual query depth or actual instance IDs here.
    """
    qs, qz, qk, qw, _ = query_normal
    rs, rz, rk, rw, _ = reference
    inside = np.zeros(qs.shape, bool)
    c = qs[1:-1, 1:-1]
    inside[1:-1, 1:-1] = (c > 0) & (c == qs[:-2, 1:-1]) & (c == qs[2:, 1:-1]) & (c == qs[1:-1, :-2]) & (c == qs[1:-1, 2:])
    y, x = np.where(inside)
    xyz = (np.linalg.solve(qk, np.stack([x, y, np.ones(len(x))])) * qz[y, x]).T
    rel = rw @ np.linalg.inv(qw)
    xyz = xyz @ rel[:3, :3].T + rel[:3, 3]
    front = xyz[:, 2] > 0
    p = xyz[front] @ rk.T
    uv = np.rint(p[:, :2] / p[:, 2:3]).astype(np.int64)
    i = np.flatnonzero(front)
    u, v = uv.T
    ok = (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
    i, u, v = i[ok], u[ok], v[ok]
    z = xyz[i, 2]
    # Both masks/depths are rendered from the normal CAD model, not the error query.
    ok = (rs[v, u] == qs[y[i], x[i]]) & np.isfinite(rz[v, u]) & (np.abs(z - rz[v, u]) <= np.maximum(.0008, .005*z))
    i, u, v = i[ok], u[ok], v[ok]
    q = (y[i] // PATCH) * GRID + x[i] // PATCH
    r = (v // PATCH) * GRID + u // PATCH
    ids, weights = np.unique(q * N + r, return_counts=True)
    qi, ri = ids // N, ids % N
    counts = np.bincount(qi, weights=weights, minlength=N)
    support = counts >= min_pixels
    return qi, ri, weights, counts, support


def auc(scores, target, support):
    pos = scores[support & target]
    neg = np.sort(scores[support & ~target])
    if not len(pos) or not len(neg):
        return None
    lo = np.searchsorted(neg, pos, side='left')
    hi = np.searchsorted(neg, pos, side='right')
    return float(((lo+hi)*.5).mean()/len(neg))


def top_score(scores, support):
    v = scores[support]
    if not len(v):
        return None
    k = min(32, len(v))
    return float(np.partition(v, len(v)-k)[-k:].mean())


def angle(a, b):
    va = np.asarray(a['location']) - np.asarray(a['target'])
    vb = np.asarray(b['location']) - np.asarray(b['target'])
    return math.degrees(math.acos(float(np.clip(np.dot(va, vb)/np.linalg.norm(va)/np.linalg.norm(vb), -1, 1))))


def score_maps(query, ref, mapping, local_mask):
    import torch
    # DINO vectors already L2-normalized. Distance in [0,2].
    sim = (query @ ref.T).clamp(-1, 1)
    direct = (1 - sim.diag()).cpu().numpy()
    local = (1 - sim.masked_fill(~local_mask, -float('inf')).max(dim=1).values).cpu().numpy()
    qi, ri, weight, counts, _ = mapping
    dev = sim.device
    d = (1 - sim[torch.as_tensor(qi, device=dev), torch.as_tensor(ri, device=dev)]).cpu().numpy()
    geom = np.bincount(qi, weights=d * weight, minlength=N) / np.maximum(counts, 1)
    return {'direct': direct, 'local_r2': local, 'geometry': geom}


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(rows):
    return {'comparisons': len(rows), 'expected_foreground_patch_coverage': mean([r['support_fraction'] for r in rows]),
            'correction_patch_coverage': mean([r['target_coverage'] for r in rows]), 'expected_patch_coverage': mean([r['expected_coverage'] for r in rows]),
            'actual_patch_coverage': mean([r['actual_coverage'] for r in rows]),
            'methods': {m: {'auc_common_support': mean([r['methods'][m]['auc'] for r in rows]),
                            'auc_valid_comparisons': sum(r['methods'][m]['auc'] is not None for r in rows),
                            'pair_win_rate': mean([r['methods'][m]['pair_win'] for r in rows]),
                            'pair_win_valid_comparisons': sum(r['methods'][m]['pair_win'] is not None for r in rows)} for m in ('direct','local_r2','geometry')}}


def ratio(n, d):
    return float(n/d) if d else None


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('dataset/v3_render/pilot_v3'))
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--include-review', action='store_true')
    ap.add_argument('--output', type=Path, default=Path('results/v3_matching/pilot_report.json'))
    a = ap.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Run after source scripts/setup_gpu.sh (one visible GPU).')
    device = torch.device('cuda:0')
    root = a.root.resolve()
    files = sorted((root/'manifests').glob('pairs_*.json'))
    if a.manifest is None and len(files) != 1:
        raise RuntimeError(f'Expected one manifest; choose --manifest: {files}')
    path = a.manifest or files[0]
    rows = read(path)
    if not rows or len({r['pair_id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate pairs')
    views = defaultdict(dict)
    for r in rows:
        key = r['view_id']; val = (r['reference_dir'], r['normal_query_dir'])
        if key in views[r['stage_id']] and views[r['stage_id']][key] != val:
            raise ValueError('Conflicting normal view')
        views[r['stage_id']][key] = val
    rows = [r for r in rows if a.include_review or r['quality_status'] == 'usable_candidate']
    if not rows:
        raise ValueError('No pairs selected')
    paths = sorted({p for r in rows for p in (r['normal_query_dir'], r['error_query_dir'])} | {p for vv in views.values() for p,_ in vv.values()})
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True).eval().to(device)
    config = model.config
    if int(config.patch_size) != PATCH or int(config.hidden_size) != 768:
        raise ValueError('Unexpected DINOv3 config')
    mu = torch.tensor([.485,.456,.406], device=device)[None,:,None,None]
    sd = torch.tensor([.229,.224,.225], device=device)[None,:,None,None]
    cache = {}
    with torch.inference_mode():
        for start in range(0, len(paths), a.batch_size):
            batch = paths[start:start+a.batch_size]
            images = []
            for p in batch:
                with Image.open(root/p/'rgb.png') as im:
                    arr = np.array(im.convert('RGB'))
                if arr.shape != (SIZE,SIZE,3):
                    raise ValueError('Expected 512 RGB: '+p)
                images.append(arr)
            x = torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(device).float()/255
            with torch.autocast('cuda',dtype=torch.float16):
                hidden = model(pixel_values=(x-mu)/sd).last_hidden_state
            expected = 1+int(config.num_register_tokens)+N
            if hidden.shape[1:] != (expected,768):
                raise ValueError(f'Unexpected DINO tokens {hidden.shape}')
            patches = F.normalize(hidden[:,-N:,:].float(),dim=-1).half().cpu()
            for p,f in zip(batch,patches):
                cache[p]=f
            print(f'[FEATURES] {min(start+a.batch_size,len(paths))}/{len(paths)}',flush=True)
    del model
    torch.cuda.empty_cache()
    axis = torch.arange(N,device=device)
    xy = torch.stack([axis//GRID,axis%GRID],dim=-1)
    local_mask=(xy[:,None,:]-xy[None,:,:]).abs().amax(-1)<=2
    details=[]
    with torch.inference_mode():
        for stage in sorted(views):
            vs=views[stage]
            stage_rows=[r for r in rows if r['stage_id']==stage]
            if not stage_rows: continue
            normal_geo={v:geometry(root/nq) for v,(_,nq) in vs.items()}
            ref_geo={v:geometry(root/rp) for v,(rp,_) in vs.items()}
            maps={}
            def feature(p): return F.normalize(cache[p].to(device).float(),dim=-1)
            for qv in sorted({r['view_id'] for r in stage_rows}):
                _,nq=vs[qv];qg=normal_geo[qv];normal=feature(nq);fg=patch_any(qg[0]>0)
                for rv,(rp,_) in sorted(vs.items()):
                    rg=ref_geo[rv];mapping=correspondence(qg,rg);support=mapping[-1]
                    rf=feature(rp);norm_scores=score_maps(normal,rf,mapping,local_mask)
                    for row in [r for r in stage_rows if r['view_id']==qv]:
                        # Only metrics below use error masks. They never affect the correspondence or predicted score.
                        err_scores=score_maps(feature(row['error_query_dir']),rf,mapping,local_mask)
                        target=patch_any(mask(root/row['correction_mask_path'])>0)
                        expected=patch_any(mask(root/row['expected_mask_path'])>0)
                        actual=patch_any(mask(root/row['actual_mask_path'])>0)
                        methods={}
                        for m in norm_scores:
                            ns,es=top_score(norm_scores[m],support),top_score(err_scores[m],support)
                            win=None if ns is None or es is None else float(es>ns)+.5*float(es==ns)
                            methods[m]={'auc':auc(err_scores[m],target,support),'pair_win':win,'normal_score':ns,'error_score':es}
                        details.append({'pair_id':row['pair_id'],'stage_id':stage,'type':row['error_type'],'reference_view':rv,'query_view':qv,'mode':'same_view' if rv==qv else 'different_view','angle_deg':angle(qg[-1],rg[-1]),'support_fraction':ratio(support.sum(),fg.sum()),'target_coverage':ratio((support&target).sum(),target.sum()),'expected_coverage':ratio((support&expected).sum(),expected.sum()),'actual_coverage':ratio((support&actual).sum(),actual.sum()),'methods':methods})
            print('[MATCH]',stage,flush=True)
    modes={m:summarize([r for r in details if r['mode']==m]) for m in ('same_view','different_view')}
    buckets=[(0,5),(5,10),(10,15),(15,181)]
    diff=[r for r in details if r['mode']=='different_view']
    byangle={f'{lo}-{hi}':summarize([r for r in diff if lo<=r['angle_deg']<hi]) for lo,hi in buckets}
    bytype={t:summarize([r for r in diff if r['type']==t]) for t in ('missing','wrong_position','wrong_rotation')}
    report={'model_id':MODEL_ID,'revision':REVISION,'manifest':str(path),'selected_pairs':len(rows),'unique_rgb_features':len(cache),'include_review':a.include_review,'metrics':modes,'different_view_by_angle':byangle,'different_view_by_type':bytype,'note':'Oracle camera pose and normal CAD depth at both views. No actual query depth/instance input. All methods evaluated on identical geometry-supported patches only; AUC excludes cases without supported positive/negative patches. Unsupported new/shifted surfaces are not detected by this experiment. Pilot diagnostic, not test accuracy.','details':details}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    print(json.dumps({k:v for k,v in report.items() if k!='details'},indent=2,allow_nan=False));print('Saved:',a.output)

if __name__=='__main__':
    main()

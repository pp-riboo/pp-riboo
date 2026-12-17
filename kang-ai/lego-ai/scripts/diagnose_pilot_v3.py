"""Read-only diagnostics of V3 render outputs; no Blender or model inference."""
import argparse, json, itertools
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def load_frame(p):
    ann=read(p/'annotation.json')
    with Image.open(p/'instance_mask.png') as im:
        seg=np.asarray(im).copy()
    z=np.load(p/'depth.npy',allow_pickle=False)
    if z.shape!=seg.shape or not np.isfinite(z[seg>0]).all():
        raise ValueError(f'Invalid depth: {p}')
    cam=ann['camera']
    return seg,z,np.asarray(cam['intrinsic_matrix'],float),np.asarray(cam['world_to_camera_opencv'],float)


def reproject(src,dst):
    seg,z,k,w=src; ds,dz,dk,dw=dst
    # Restrict source to interior pixels to reduce rasterization edge ambiguity.
    inside=np.zeros(seg.shape,bool)
    c=seg[1:-1,1:-1]
    inside[1:-1,1:-1]=(c>0)&(c==seg[:-2,1:-1])&(c==seg[2:,1:-1])&(c==seg[1:-1,:-2])&(c==seg[1:-1,2:])
    y,x=np.where(inside); count=len(x)
    if not count: raise ValueError('No interior foreground pixels')
    pix=np.stack([x,y,np.ones(count)],axis=0)
    xyz=(np.linalg.solve(k,pix)*z[y,x]).T
    rel=dw@np.linalg.inv(w)
    xyz=xyz@rel[:3,:3].T+rel[:3,3]
    front=xyz[:,2]>0
    uv=np.full((count,2),-1.,float)
    p=xyz[front]@dk.T;uv[front]=p[:,:2]/p[:,2:3]
    ix,iy=np.rint(uv).astype(int).T
    valid=front&(ix>=0)&(ix<ds.shape[1])&(iy>=0)&(iy<ds.shape[0])
    i=np.flatnonzero(valid); a,b=iy[i],ix[i]
    zz=xyz[i,2]; target_z=dz[a,b]; target_id=ds[a,b]
    fg=(target_id>0)&np.isfinite(target_z)
    tol=np.maximum(.0008,.005*zz)
    diff=zz-target_z
    consistent=fg&(np.abs(diff)<=tol)
    occluded=fg&(diff>tol)
    mismatch=fg&(diff< -tol)
    ids=seg[y[i],x[i]]
    correct=consistent&(target_id==ids)
    return dict(source_pixels=count,in_frame=int(valid.sum()),target_background=int((~fg).sum()),occluded=int(occluded.sum()),in_front_of_surface=int(mismatch.sum()),depth_consistent=int(consistent.sum()),same_instance=int(correct.sum()))


def reason(row):
    e,a=int(row['expected_pixels']),int(row['actual_pixels']); mae=float(row['local_mae'])
    visible=e if row['error_type']=='missing' else min(e,a)
    return ('both' if visible<100 and mae<2 else 'small_or_hidden' if visible<100 else 'low_rgb_change' if mae<2 else 'usable_candidate')


def summarize(items):
    c=Counter(reason(r) for r in items)
    return {'pairs':len(items),**{k:c[k] for k in ('usable_candidate','small_or_hidden','low_rgb_change','both')}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('dataset/v3_render/pilot_v3'))
    ap.add_argument('--manifest',type=Path)
    a=ap.parse_args();root=a.root.resolve()
    files=sorted((root/'manifests').glob('pairs_*.json'))
    if a.manifest: path=a.manifest
    elif len(files)==1:path=files[0]
    else: raise SystemExit(f'Expected one manifest, found {len(files)}. Use --manifest: {files}')
    rows=read(path)
    if not rows or len({r['pair_id'] for r in rows})!=len(rows):raise ValueError('Empty or duplicate pairs')
    bytype=defaultdict(list); bystage=defaultdict(list); bystate=defaultdict(list); frames=defaultdict(dict)
    for r in rows:
        expected='usable_candidate' if reason(r)=='usable_candidate' else 'review_visibility'
        if expected!=r['quality_status']:raise ValueError('Manifest quality mismatch: '+r['pair_id'])
        bytype[r['error_type']].append(r);bystage[r['stage_id']].append(r)
        state=r['pair_id'].rsplit('/',1)[-1];bystate[(r['stage_id'],state)].append(r)
        frames[r['stage_id']][r['view_id']]=(r['reference_dir'],r['normal_query_dir'])
    zero=[{'stage_id':s,'case':c,'views':len(rs),'error_type':rs[0]['error_type']} for (s,c),rs in sorted(bystate.items()) if not any(reason(r)=='usable_candidate' for r in rs)]
    print('QUALITY',json.dumps(summarize(rows)),flush=True)
    for k,v in sorted(bytype.items()): print(k,json.dumps(summarize(v)),flush=True)
    print('States without any usable view:',len(zero),flush=True)
    stats={'same_view':Counter(),'different_view':Counter()}; detail=[]
    for stage,views in sorted(frames.items()):
        loaded={k:(load_frame(root/r),load_frame(root/n)) for k,(r,n) in sorted(views.items())}
        for s,t in itertools.product(loaded,repeat=2):
            mode='same_view' if s==t else 'different_view'
            src,dst=loaded[s][0],loaded[t][1]
            q=reproject(src,dst);stats[mode].update(q)
            detail.append({'stage_id':stage,'reference_view':s,'query_view':t,'mode':mode,**q})
        print('[GEOMETRY]',stage,len(loaded),'views',flush=True)
    geom={}
    for mode,c in stats.items():
        geom[mode]={**c,'comparisons':sum(d['mode']==mode for d in detail),'valid_surface_coverage':c['depth_consistent']/max(c['source_pixels'],1),'instance_agreement_on_depth_consistent':c['same_instance']/max(c['depth_consistent'],1)}
    report={'manifest':str(path),'quality':summarize(rows),'by_type':{k:summarize(v) for k,v in sorted(bytype.items())},'by_stage':{k:summarize(v) for k,v in sorted(bystage.items())},'states_without_usable_view':zero,'geometry':geom,'geometry_details':detail,'depth_tolerance':'max(0.0008 m, 0.005 * projected z)','note':'Known synthetic camera poses and normal depth only; no DINO features or real-photo evaluation. Quality uses existing renderer thresholds; background/occlusion are not automatically errors.'}
    out=root/'reports'/'pilot_diagnostic.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='geometry_details'},indent=2));print('Saved:',out)

if __name__=='__main__':main()

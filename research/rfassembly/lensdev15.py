"""Validate the camera model on predesignated development examples. Positions expressed in bounding-box diagonals."""
from lens15 import *
LENDEV15=S15/'camera-dev.json'
STRATEGY15=['zero_init','ray_init','mean_init','ray_fit','mean_fit']
def world15(v):
    return (v.min(0)+v.max(0))*.5,np.linalg.norm(np.ptp(v,axis=0))
def observed15(x,world,cameras,truth,pred):
    center,diag=world
    out=[]
    pts=x[::13]
    for i,(e,k) in enumerate(cameras):
        gt=e[:3,:3]
        obs=(center-e[:3,3])@gt/diag
        r=pred['rot'][i];t=pred['t'][i];m=pred['map'][i]>.5
        b=truth[i].astype(bool)
        angle=np.degrees(np.arccos(np.clip(.5*(np.sum(gt*r)-1),-1,1)))
        uv,v=project15(pts,r,t,K15())
        ref,u=project15(pts,gt,obs,k)
        assert u[:,2].min()>0
        reproj=np.linalg.norm(uv-ref,axis=1).mean()
        add=np.linalg.norm(v-u,axis=1).mean()
        iou=(m&b).sum()/max(1,(m|b).sum())
        out.append(dict(angle=angle,iou=iou,trans=np.linalg.norm(t-obs),add=add,reproj=reproj,
               offset=np.linalg.norm(obs[:2])/obs[2],size=b.sum(),distance=obs[2]))
    return {s:np.float64([q[s]for q in out])for s in out[0]}
def unite15(rows):
    return {k:np.concatenate([z[k]for z in rows])for k in rows[0]}
def scorecam15(m):
    a,iou,add,err=m['angle'],m['iou'],m['add'],m['reproj']
    ready=(a<15)&(iou>=.75)
    small=(err<8)
    return dict(n=len(a),iou=float(iou.mean()),iou_med=float(np.median(iou)),deg=float(np.median(a)),
        below_50=int((iou<.50).sum()),above_75=int((iou>=.75).sum()),within_15=int((a<15).sum()),
        within_30=int((a<30).sum()),both=int(ready.sum()),px=float(np.median(err)),px8=int(small.sum()),
        px4=int((err<4).sum()),px20=int((err<20).sum()),add=float(np.median(add)),add10=int((add<.1).sum()),
        hard=int((small&ready).sum()),utility=float(.40*ready.mean()+.20*small.mean()+.15*iou.mean()+.15*(add<.1).mean()+.10*np.exp(-err/10).mean()))
def devcam15():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert not LOCK15.exists()
    tag=dict(files={s:sha09(A/s)for s in ('lens15.py','lensdev15.py','freepose15.py')},
             from_development=sha09(S15/'pose_dev/scores.json'),intrinsics=sha09(LENS15),
             choice='One rule for the target-conditioned free view selected by combined utility on development only. Other image heads are comparisons with that same camera rule.')
    d,meta=join15('dev')
    obs,groups=state_maps15(d,meta)
    scores={};start=perf_counter()
    for i,n in enumerate(verified15()['development']['dev']):
        m=mesh15('dev',i)
        v,_,_=scan(n);x=footprint15(m)
        camera=[pose_for_grading(n,s)for s in frame_names(n)]
        truth=d['mask'][torch.as_tensor((meta['condition']=='photo')&(meta['group']==i),device='cuda')].cpu().numpy()>=128
        path=S15/'pose_dev'/(n+'.npz')
        assert sha09(path)==read09(S15/'pose_dev/scores.json')['sources'][i]
        with np.load(path)as f:
            for branch in ('target','previous','image'):
                fg=obs[branch][groups==i].detach().cpu().numpy()
                ps=f[branch+'_free__pose']
                for method in STRATEGY15:
                    if branch!='target'and method.startswith('zero'):continue
                    resp=solve15(x,K15(),ps,fg,method)
                    measured=observed15(x,world15(v),camera,truth,resp)
                    scores.setdefault(branch+'_'+method,[]).append(measured)
        print(i,n,round(perf_counter()-start,1),flush=True)
    report={k:scorecam15(unite15(r))for k,r in scores.items()}
    chosen=max(STRATEGY15,key=lambda s:report['target_'+s]['utility'])
    frozen_file(LENDEV15,dict(plan=tag,metrics=report,chosen=chosen))
    for k,r in report.items():print(k,*[round(r[a],4)for a in ('iou','deg','both','px','px8','add10','hard','utility')])
    print('chosen',chosen)
if __name__=='__main__':devcam15()

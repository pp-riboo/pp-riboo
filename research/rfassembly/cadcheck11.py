"""Fit CAD scale and origin to 150 clean catalogue silhouettes. Hold 60/210 aside for technical diagnostics."""
from cad11 import *
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
import generate as gr
def catalogue11(cat):
    rgb,sil,meta,fov=normal_views(cat)
    r=meta[:,:3,:3].astype('d');tan=np.tan(fov*.5)
    return rgb,sil,r,tan
def transform11(cat,rows=None):
    items=animal(cat)if rows is None else rows
    clouds=[];triangles=[];ids=[]
    for i,item in enumerate(items,1):
        x,t=local(item['design'])
        q=x.astype('d')@np.float64(item['rot']).reshape(3,3).T+item['center']
        v=q[:,[0,2,1]]*[-1,-1,-1] if cat=='Unicorn' else q[:,[2,0,1]]*[-1,1,-1]
        clouds.append(v);triangles.append(v[t]);ids.append(np.full(len(t),i,'u1'))
    return np.vstack(clouds),np.vstack(triangles),np.concatenate(ids)
def project11(points,rot,tan):
    projected=points@rot
    d=1./np.maximum(.2,1.-projected[...,2])
    q=projected[...,:2]*np.float64([1,-1])*d[...,None]/tan
    return q,d
def fit_cad(cat,rows=None):
    v,tri,ids=transform11(cat,rows)
    v=v[ConvexHull(v).vertices]
    rgb,sil,rot,tan=catalogue11(cat)
    boxes=[]
    for s in sil:
        y,x=np.where(s);boxes.append([x.min(),y.min(),x.max()+1,y.max()+1])
    box=np.float64(boxes)/128.-1
    idx=np.random.default_rng(PLAN11['seed']).permutation(len(rot))[:150]
    def res(x):
        q,_=project11((v+x[1:])*x[0]*.001,rot[idx],tan)
        return ((np.column_stack([q.min(1),q.max(1)])-box[idx])*128).flatten()
    x=least_squares(res,np.r_[3.,-.5*(v.min(0)+v.max(0))],loss='soft_l1',f_scale=2.,max_nfev=50).x
    return x,np.abs(res(x)).mean()
def project_ids(cat,indices,rows=None,size=256,fit=None):
    if rows is None:rows=animal(cat)
    if fit is None:fit=fit_cad(cat,rows)[0]
    v,tri,ids=transform11(cat,rows)
    rgb,sil,rot,tan=catalogue11(cat)
    tri=(tri+fit[1:])*fit[0]*.001
    pix=[]
    for i in indices:
        q,d=project11(tri,rot[i],tan)
        im=gr.depth.render(size,np.float32((q+1.)*size*.5),d.astype('f'),np.repeat(ids[:,None],3,1),0)
        pix.append(im[:,:,0].copy())
    return np.stack(pix)
def review_cad(cat,indices):
    modes=animal(cat)
    rgb,sil,rot,tan=catalogue11(cat)
    frames=project_ids(cat,indices)
    c=np.uint8([[248]*3]+[library()[2][str(r['color'])]for r in modes])
    rows=[]
    for i,ids in zip(indices,frames):
        im=c[ids]
        edges=(cv2.dilate(ids,np.ones((3,3),'u1'))!=ids)&(ids>0)
        im[edges]=im[edges]//2
        gt=sil[i]>0;pred=ids>0
        diff=np.full_like(im,241)
        diff[pred&gt]=[180,189,198]
        diff[pred&~gt]=[234,36,65];diff[gt&~pred]=[22,112,248]
        y,x=np.where(gt|pred)
        top=max(y.min()-6,0);bottom=min(y.max()+7,256)
        left=max(x.min()-6,0);right=min(x.max()+7,256)
        rows.append(np.hstack([a[top:bottom,left:right]for a in [rgb[i],im,diff]]))
    def resized(im):
        view=np.full((182,546,3),255,'u1')
        f=min(182/len(im),546/im.shape[1])
        im=cv2.resize(im,None,fx=f,fy=f,interpolation=3)
        view[:len(im),:im.shape[1]]=im
        return view
    return np.vstack(list(map(resized,rows)))
def holdout(cat):
    x,res=fit_cad(cat)
    rgb,sil,rot,tan=catalogue11(cat)
    ix=np.random.default_rng(PLAN11['seed']).permutation(len(rot))[150:]
    ids=project_ids(cat,ix,fit=x)
    a=ids>0;b=sil[ix]>0
    values=(a&b).sum((1,2))/(a|b).sum((1,2))
    return dict(camera_count=len(ix),median=float(np.median(values)),avg=float(np.mean(values)),min=float(values.min()),
           max=float(values.max()),centering=x.tolist(),bounds_training_mean_abs=res,instances=len(animal(cat)))
def commit():
    info={k:holdout(k)for k in DEMO}
    for n,d in info.items():print(n,d,flush=True)
    state=dict(notes='Unofficial hypotheses, built only from intact design views. 60 angle diagnostics per shape. No assertion of official physical identity or seating.',
        code={k:sha09(A/k)for k in ['cad11.py','cadcheck11.py','partplan11.json','omrshape10.py']},
        library=sha09(LIB),inputs={k:sha09(D9/(k+'-intact.npz'))for k in DEMO},
        stats=info,prototype={k:animal(k)for k in DEMO})
    frozen_file(Z11/'reference.json',state)
def verify11():
    f=Z11/'reference.json';s=read09(f)
    assert s['prototype']=={k:animal(k)for k in DEMO}and all(sha09(A/k)==h for k,h in s['code'].items())
    assert all(sha09(D9/(k+'-intact.npz'))==h for k,h in s['inputs'].items())
    assert s['library']==sha09(LIB)
    return sha09(f)
if __name__=='__main__':
    if '--commit'in sys.argv:commit()
    else:
        for k in DEMO:
            x,err=fit_cad(k)
            print(k,x.round(4),round(err,3))

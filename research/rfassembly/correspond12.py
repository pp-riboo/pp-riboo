"""Estimate camera geometry from RGB. Public ground truth never enters this path."""
from finepose12 import fine12
from scopeprep11 import *
from madpose11 import observe,screen,VisibleViews,panel_for
from register09 import visible_fit
from peel09 import layers9
from pixref12 import HOME12
from time import perf_counter
def neutral12(geo,rows):
    clr=np.float32(library()[2]['71'])
    g,mid,diag,h=geo
    return ([(i,name,part,x,t,clr)for i,name,part,x,t,c in g],mid,diag,h),[dict(r,color=71)for r in rows]
def detail12(top,rows):
    pal=np.float32([[0,0,0]]+[library()[2][str(x['color'])]for x in rows])
    idx=top[:,:,:,0]
    rgb=pal[idx]*(top[:,:,:,1:2].astype('f')/206.)+top[:,:,:,2:3].astype('f')*.2
    return idx.copy(),np.uint8(rgb.clip(0,255))
def view12(net,key,m,ref,ims,obs,c,pose,layers,qual,rows,added,known):
    cap=panel_for(key,net,obs,c,pose,layers,qual)
    q=all_sites11(cap,ims,rows,added)
    y,z=detail12(cap['top'],rows)
    q.update(hi=y,ref=z,cam=pose[:,0].cpu().numpy(),quality=qual.cpu().numpy(),
        fg=np.uint8((obs[:,0].cpu().numpy()*255.).clip(0,255)),rgb_known=np.full(len(ims),known,dtype=bool))
    return q
@torch.no_grad()
def observe12(net,head,oc,key,geo,rows,added,images,known=True,baseline=False):
    q=[];raw=[]
    if not known:geo,rows=neutral12(geo,rows)
    with adapted(key,geo):
        model=VisibleViews(key)
        if not known:model.rgb_weight=0.
        for j in range(0,len(images),24):
            ims=list(images[j:j+24])
            obs=observe(net,head,ims)
            cover=screen(oc,obs)
            l,p,v,_=visible_fit(model,obs,cover)
            if baseline:
                b=view12(net,key,model,geo,ims,obs,cover,p,l,v,rows,added,known)
                raw.append(b)
            opt,progress=fine12(key,obs,cover,ims,p,known)
            refined=l.clone()
            refined[:,0]=model.render(opt[:,0],96,1.)
            out=view12(net,key,model,geo,ims,obs,cover,opt,refined,v,rows,added,known)
            out['edge_summary']=progress[0][1].cpu().numpy()
            if not baseline:out['before']=p[:,0].cpu().numpy()
            q.append(out)
    data=concat11(q)
    return (data,concat11(raw))if baseline else data
def olddev12(net,head,oc,row,i):
    geo=handed11(mesh_of(row['part'],row['geometry']))
    im,_,_=frames11(row,'dev',i,geo)
    assert hashlib.sha256(b''.join(v.tobytes()for v in im)).hexdigest()==read09(FULLD/'dev'/f'{i:03}.json')['rgb']
    key='full11-'+row['id']
    output=observe12(net,head,oc,key,geo,row['part'],row['add'],im)
    return output
def note12():
    return dict(base=sha09(FULL/'lock.json'),source=sha09(FULLD/'dev.json'),sources={f:sha09(A/f)for f in ['finepose12.py','correspond12.py']},
        design='Test contour refinement on v11 development only. Same photo, nominal CAD and initial RF observations. No labels in the refiner.')
ALIGN12=HOME12/'alignment'
def development12():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    net,head=load9();oc=load_oc()
    frozen_file(ALIGN12/'source.json',note12())
    out=[]
    start=perf_counter()
    for i,row in enumerate(scope_catalog()['dev']):
        stamp=ALIGN12/f'{i:03}.json'
        f=ALIGN12/f'{i:03}.npz'
        if not stamp.exists():
            data=olddev12(net,head,oc,row,i)
            with f.open('xb')as w:np.savez(w,**data)
            frozen_file(stamp,dict(id=row['id'],file=sha09(f),source=sha09(ALIGN12/'source.json')))
        out.append(sha09(stamp))
        if i%5==0:print('fine',i+1,'of 40',round(perf_counter()-start,1),flush=True)
    frozen_file(ALIGN12/'dev.json',dict(items=out,code=note12()))
    print('development poses ready',len(out),flush=True)
def oldcase12(i):
    row=scope_catalog()['dev'][i]
    mark=ALIGN12/f'{i:03}.json'
    link=read09(mark)
    assert link['source']==sha09(ALIGN12/'source.json')and link['id']==row['id']
    p=ALIGN12/f'{i:03}.npz'
    assert sha09(p)==link['file']
    with np.load(p,allow_pickle=False)as a:return dict(a)
if __name__=='__main__':development12()

"""Transfer the RGB/geometry head to the historic public defect photos, with unchanged v12 defect decisions."""
from predict15 import *
from real12 import public12,TRAINFIELDS12,select_keys12,to_gpu,concat11,propose12,read_real12
from correspond12 import neutral12,adapted,fine12,view12
def tri15(geo):
    shapes,mid,diag,digest=geo
    return np.concatenate([((v-mid)/diag)[face][:,:,[0,2,1]]for i,n,p,v,face,c in shapes]).astype('f'),None,None
def geomask15(models,geo,images):
    shape=tri15(geo)
    grey=np.stack([view15(shape,ang,144)[:,:,0]for ang in VIEW15])
    request=reference_features15(models[0],grey)
    d={k:torch.as_tensor(v[None],device='cuda')for k,v in request.items()}
    feed=combine15(d,models,np.stack(images),np.arange(len(images)),np.zeros(len(images),'i'))
    return {k:predict15(asset15(k),feed)for k in METHOD15}
def with_mask15(net,oc,key,geo,rows,images,known,fg,full):
    rowsout=[]
    if not known:geo,rows=neutral12(geo,rows)
    with adapted(key,geo):
        model=VisibleViews(key)
        if not known:model.rgb_weight=0.
        if full:model=Free15(model,shape=not known)
        for j in range(0,len(images),24):
            ims=list(images[j:j+24])
            obs=radio15(fg[j:j+24],ims)
            cover=screen(oc,obs)
            l,p,v,_=visible_fit(model,obs,cover)
            opt,progress=fine12(key,obs,cover,ims,p,known)
            refined=l.clone()
            refined[:,0]=model.render(opt[:,0],96,1.)
            out=view12(net,key,model,geo,ims,obs,cover,opt,refined,v,rows,[],known)
            out['edge_summary']=progress[0][1].cpu().numpy()
            rowsout.append(select_keys12(out,TRAINFIELDS12))
    return concat11(rowsout)
@torch.no_grad()
def replay15():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    cfg=locked15()
    assert not PRED15.exists()
    which=cfg['transfer']['mode']
    models=encoders15();net,h,info=load12(which);oc=load_oc()
    start=perf_counter()
    for name in FAMILIES12:
        tag='object-'+name
        if cached15(tag):continue
        geo,rows,images,known=public12(name)
        guide=geomask15(models,geo,images)
        report={}
        original=read_real12(name)[0]['im']
        for variant in REPLAY15:
            key,view=variant.split('_')
            hits=with_mask15(models[2],oc,'nominal12-'+name,geo,rows,images,known,guide[key],view=='free')
            assert np.array_equal(hits['im'],original)and not hits['new'].any()
            res=propose12(net,h,to_gpu(hits))
            for k in ['hi','cam','fg']:report[variant+'__'+k]=hits[k]
            report.update({variant+'__prediction__'+k:v for k,v in res.items()})
            print(name,variant,len(images),round(perf_counter()-start,1),flush=True)
        keep15(tag,report)
if __name__=='__main__':replay15()

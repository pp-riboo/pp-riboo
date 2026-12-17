"""Slot and pixel forecasts on anonymous photos and precommitted generated examples. Never load labels."""
from register18 import *
from align09 import observe
from scopecam11 import handed11
from bank12 import mesh_of
def init_inspection18(mode):
    models=initmodels18()
    _,h,_=load12('joint')
    return models,h,ranker18(mode)
def onepose18(obs,occ,ims,raw,model,net,key,geo,rows,add,known,ix):
    # Keep both hypotheses within the selected branch just as for v12. The 2nd is not a source of truth.
    q=np.stack([ix,ix^1],1)
    take=(np.arange(len(q))[:,None],q)
    p=torch15(raw['pose'][take]);v=torch15(raw['fit'][take])
    opt,progress=fine12(key,obs,occ,ims,p,known)
    layer=model.render(opt.reshape(-1,6),96,1.).view(len(opt),2,4,96,96)
    out=view12(net,key,model,geo,ims,obs,occ,opt,layer,v,rows,add,known)
    out['edge_summary']=progress[0][1].cpu().numpy()
    return select_keys12(out,TRAINFIELDS12)
@torch.no_grad()
def inspect18(engine,mode,key,geo,rows,added,images,known):
    models,h,ranker=engine
    enc,oc,_,_=models
    images=np.stack(images)
    rgb=colmesh18(geo,known)
    if not known:geo,rows=neutral12(geo,rows)
    out={};panels={'v12':[],'v18':[]}
    with adapted(key,geo):
        base=VisibleViews(key)
        if not known:base.rgb_weight=0.
        pred=proposals18(models,images,rgb,np.full(len(images),known),external=base)
        logits=rank18(ranker,pred,mode)
        chosen=logits.argmax(1)
        out.update(choice=chosen,logits=logits,stability=indicator18(pred['pose'],logits))
        for j in range(0,len(images),24):
            subset=slice(j,j+24);ims=list(images[subset])
            obs=observe(enc[2],enc[1],ims);cover=screen(oc,obs)
            raw={k:pred[k][subset]for k in ('pose','fit')}
            for version,win in [('v12',np.zeros(len(ims),'i')),('v18',chosen[subset])]:
                r=onepose18(obs,cover,ims,raw,base,enc[2],key,geo,rows,added,known,win)
                panels[version].append(r)
    for k,blocks in panels.items():
        part=concat11(blocks)
        current=propose12(enc[0],h,to_gpu(part))
        out.update({k+'__'+n:z for n,z in current.items()})
        if not known:out.update({k+'-align__'+n:part[n]for n in ['hi','cam','fg']})
    return out
def real_and_novel18(which):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    mode=sealed18()['winner'];tic=perf_counter()
    assert not INFER18.exists()and not (IM18/'truth.json').exists()
    engine=init_inspection18(mode)
    if 'real'in which:
        for name in FAMILIES12:
            tag='real-'+name
            if saved18(tag):continue
            geo,rows,images,known=public12(name)
            output=inspect18(engine,mode,'nominal12-'+name,geo,rows,[],images,known)
            keep18(tag,output)
            print('historical',name,len(images),round(perf_counter()-tic,2),flush=True)
    if 'novel'in which:
        for i,row in enumerate(novel18()):
            tag=f'new-{i:02}'
            if saved18(tag):continue
            images=rgb18(i)
            geo=handed11(mesh_of(row['part'],row['geometry']))
            out=inspect18(engine,mode,'paired18-'+str(i),geo,row['part'],row['add'],images,True)
            keep18(tag,out)
            if i==0 or (i+1)%6==0:print('simulated',i+1,round(perf_counter()-tic,1),flush=True)
if __name__=='__main__':real_and_novel18(sys.argv[1:])

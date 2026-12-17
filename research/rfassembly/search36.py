"""Multi-stage / multi-object retrieval. No file names, no calibrated camera. Shared 3D evidence and unknown viewing angle."""
from pilot29 import *
from pose32 import CAM32
from collect36 import RESERVE36,IMAGES36,S36,STORE36,FINAL36
from predict30 import save30,load30
SEARCH36=dict(directions=388,rolls=18,n=15000,width=32,extent=1.29,initial_distance=2.1,keep=8,separation=24.,normal=.58,edge=.09,
             paint=.41,group=14,focus=FOCAL29,zoom=27,
             method='Retrieve in a gallery of expected 3D placements. Compare predicted silhouettes and unit normals in unknown pose. Compare normalized chroma and lighting separately using only foreground. All placements are candidates for every photo.')
def pigment36(x):
    y=x.mean(1,keepdim=True)
    chroma=(x-y)/(.19+y)
    radiance=(y-.43)*2.
    # A bounded per-pixel material vector. Dark, gray and white references retain lightness cues.
    u=torch.cat([1.24*chroma,radiance,.40*torch.ones_like(y)],1)
    return u/(u.norm(dim=1,keepdim=True)+.00001)
def lib36(sampler,config=SEARCH36):
    rot=rotations29(config['directions'],config['rolls'])
    s=config['width'];distance=config['initial_distance']
    bucket=[]
    for r in rot.split(72):
        offset=f29([0.,0.,distance]).expand(len(r),3)
        uv,h=project29(sampler.hull,r,offset)
        b=square29(uv);b[:,2]*=config['extent']
        layers=zbuffer29(sampler,r,offset,b,s,config['n'],paint=True)
        m,n,e=fields29(layers[:,:5])
        a=pigment36(layers[:,5:])*m
        arrays=[m,n,e,a]
        bucket.append([v.flatten(1).half()for v in arrays])
    mask,normal,edge,paint=[torch.cat(a)for a in zip(*bucket,strict=True)]
    return NS(mask=mask,normal=normal,edge=edge,paint=paint,rotation=rot,config=config,source=sampler)
def imagefields36(images,d,config=SEARCH36):
    # RGB material is sampled independently of the neural surface map.
    xy=damp29(f29(d['box']))
    field=f29(d['combined'])
    rgb=f29(images).permute(0,3,1,2)/255.
    s=config['width'];moves=motions29()
    ctr=xy[:,None,:2]+xy[:,None,2:]*moves[None,:,:2]
    rad=xy[:,None,2:]*moves[None,:,2:]
    lens=rad*config['extent']
    boxes=torch.cat([ctr,rad],2)
    grid=ctr[:,:,None,None]+plane28(s)[None,None]*lens[:,:,None,None]
    def patch(v):
        q=grid28(v,grid.flatten(1,2))
        return q.view(len(field),v.shape[1],len(moves),s,s).transpose(1,2).reshape(-1,v.shape[1],s,s)
    read=obs29(patch(field));foreground=obs29(field)
    pix=patch(F.avg_pool2d(rgb,3,1,1))
    local=local_norm29(read.norm,tilt29(ctr.reshape(-1,2),config['focus']))
    colored=pigment36(pix)*read.quality
    area=foreground.mask.sum((1,2,3))[:,None]*(s/field.shape[-1])**2/lens[:,:,0].square()
    edge=read.edge-.36*read.mask
    cost=.011*moves[None,:,2].log().abs()+.024*moves[None,:,:2].norm(dim=2)
    return NS(boxes=boxes,mask=read.mask,cover=read.coverage,quality=read.quality,norm=local*read.quality,
              paint=colored,area=area,edge=edge,cost=cost)
def match36(bank,im):
    def dot(x,y):return (x.flatten(1).half()@y.T).float()
    cfg=bank.config
    hit=dot(im.mask,bank.mask)
    cover=dot(im.cover,bank.mask)
    weight=dot(im.quality,bank.mask)
    mass=bank.mask.float().sum(1)[None]
    agreement=2.*hit/(im.area.reshape(-1,1)+mass-.28*cover+.001)
    normal=(dot(im.norm,bank.normal)-.64*weight)/(hit+.13*mass+4.)
    edges=dot(im.edge,bank.edge)/(hit+6.)
    # Color cannot compensate for a region that is far away from the observed foreground.
    pigment=(dot(im.paint,bank.paint)-.37*weight)/(hit+.10*mass+4.)
    rank=agreement+cfg['normal']*normal+cfg['edge']*edges
    def maxgrid(q):return (q.view(len(im.boxes),im.boxes.shape[1],-1)-im.cost[:,:,None]).max(1)
    geo,place=maxgrid(rank)
    cue,idx=maxgrid(rank+cfg['paint']*pigment)
    count=cfg['keep']
    # Keep geometric and material hypotheses distinct for diagnostic comparisons.
    chosen=diverse29(cue,bank.rotation,count,cfg['separation'])
    first=geo.max(1)
    top=torch.cat([chosen,first.indices[:,None]],1)
    move=torch.cat([idx.gather(1,chosen),place.gather(1,first.indices[:,None])],1)
    box=im.boxes.gather(1,move[:,:,None].expand(-1,-1,3))
    rays=tilt29(box[:,:,:2],cfg['focus'])
    r=bank.rotation[top]@rays
    t=translation29(bank.source.hull,r,box,cfg['focus'])
    return NS(rot=r,t=t,score=torch.cat([cue.gather(1,chosen),first.values[:,None]],1),box=box)
@torch.inference_mode()
def rough36(g,images,d,config=SEARCH36):
    sampler=samples29(g)
    bank=lib36(sampler,config)
    results=[]
    for i in range(0,len(images),config['group']):
        sl=slice(i,i+config['group'])
        grouped={key:d[key][sl] for key in ['box','combined']}
        im=imagefields36(images[sl],grouped,config)
        out=match36(bank,im)
        results.append(tensors29(out))
    output={k:np.concatenate([v[k]for v in results])for k in results[0]}
    assert np.all(np.isfinite(output['score']))and np.allclose(np.linalg.det(output['rot']),1.,atol=1e-4)
    return output
def mobile_mesh36(n):
    x,t,c=scan(n)
    colors=np.clip(c[t].mean(1)*255.,0.,255.)
    return normalized29(x,t,None,colors)
def projects36(z):
    assert z in ['dev','new']
    return list(manifest24()['names']['dev'if z=='dev'else'audit'])
def intake36(z):
    if z=='dev':
        for n in projects36(z):
            for k,rgb in enumerate(square_camera29('dev',n)):yield n,k,rgb
    else:
        assert z=='new'
        source=read09(IMAGES36)
        assert source['selection']==sha09(RESERVE36)
        for n,group in read09(RESERVE36)['names'].items():
            for k in group:
                f=STORE36/n/'image'/(k+'.png')
                assert sha09(f)==source['hashes']['train/'+n+'/image/'+k+'.jpg']
                a=cv2.imread(str(f),cv2.IMREAD_COLOR)[:,:,::-1].copy()
                assert a.shape==(576,768,3)
                yield n,k,a
def masked36(z,with_key=False):
    frames=[]
    for n,k,im in intake36(z):
        arr=canvas28(im)[0]
        fp=hashlib.sha256(arr.tobytes()).hexdigest()
        frames.append((fp,n,k,arr,im))
    assert len(frames)==len(set(x[0]for x in frames))
    frames.sort(key=lambda f:f[0])
    if with_key:return [(x[1],x[2])for x in frames]
    return np.stack([x[3]for x in frames])
def smoke36():
    seed25(SEED29)
    tic=perf_counter();p=projects36('dev')[0]
    images=np.stack([canvas28(im)[0]for im in square_camera29('dev',p)])
    d=observation29('dev',p)
    print('inputs',images.shape,d['combined'].shape,flush=True)
    out=rough36(mobile_mesh36(p),images,d)
    print('per object',out['score'].shape,np.percentile(out['score'][:,0],[0,50,100]).round(3),round(perf_counter()-tic,2),'s',flush=True)
if __name__=='__main__':smoke36()

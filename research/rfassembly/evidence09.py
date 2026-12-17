"""Spatial comparison. Query features come from RGB, normal projection from a known complete model only."""
from align09 import *
from occlusion09 import load_meta
from parts09 import load_group
from rf09 import runback
from hull09 import F
from pathlib import Path
def difference(a,b):
    # Per-position association with nearby DINOv2-backed features. No design number is fed into the learner.
    dot=(a*b).sum(1)
    sim=a.flatten(2).transpose(1,2)@b.flatten(2)
    line=torch.arange(1024,device='cuda')
    def local(w):
        x=F.max_pool2d(w.view(-1,1024,32,32),3,1,1)
        return 1-x.flatten(2)[:,line,line].reshape(-1,32,32)
    return F.interpolate(torch.stack([1-dot,local(sim),local(sim.transpose(1,2)),
                    1-sim.amax(2).view(-1,32,32),1-sim.amax(1).view(-1,32,32)],1),48,mode='bilinear',align_corners=False)
@torch.no_grad()
def dense9(net,obs,layers,fit):
    # Layers: 2 independently aligned, expected projections from the intact shape. Their agreement estimates ambiguity.
    m=obs[:,:1];rgb=obs[:,1:]
    h=layers[:,0,:1];t=layers[:,0,1:]
    v=layers[:,1,:1]
    t=t*h+.5*(1-h);q=m*rgb+.5*(1-m)
    obj=torch.cat([q,t])
    x=(obj-gpu9([.485,.456,.406])[None,:,None,None])/gpu9([.229,.224,.225])[None,:,None,None]
    x=F.interpolate(x,384,mode='bilinear',align_corners=False)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a,b=F.normalize(runback(net,x).float(),dim=1).chunk(2)
    diff=difference(a,b)
    f=[m,h,h-m,h*(1-m),(1-h)*m,v,(v-h).abs(),torch.minimum(h,v)*(1-m)]
    def pool(z,k):return F.max_pool2d(z,k,1,k//2)
    for k in (3,7,13):
        f.extend([h*(1-pool(m,k)),m*(1-pool(h,k)),pool(m,k)-1+pool(1-m,k),pool(h,k)-1+pool(1-h,k)])
    def stretch(x,mask):
        scale=(mask*x).sum((1,2,3),keepdim=True)/(3*mask.sum((1,2,3),keepdim=True)+1)
        return x*(.48/scale.clamp(.2,.85)).sqrt()
    qx=stretch(rgb,m);tx=stretch(t,h)
    gray=lambda img:img.mean(1,keepdim=True)
    grad=lambda img:(pool(gray(img),3)+pool(-gray(img),3))
    chrom=lambda img:img.amax(1,keepdim=True)-img.amin(1,keepdim=True)
    f.extend([gray((qx-tx).abs())*h,gray((qx-tx).abs())*h*m,
              (chrom(qx)-chrom(tx))*h,grad(rgb),grad(q),grad(t),chrom(rgb),
              (grad(rgb)-grad(t))*h,gray(rgb),gray(rgb.square())-gray(rgb).square(),
              gray((rgb-F.avg_pool2d(rgb,5,1,2)).abs())])
    z=F.avg_pool2d(torch.cat(f,1),2)
    expected=z[:,1:2];vis=z[:,:1]
    # Distance is meaningful only near an observed or an expected surface.
    return torch.cat([z,diff*expected,diff*vis,diff*(1-vis)*expected,
                expected*fit[:,0,None,None,None],expected*(fit[:,0]-fit[:,1])[:,None,None,None]],1)
@torch.no_grad()
def encode9(net,obs,layers,v):
    return torch.cat([dense9(net,o,l,w) for o,l,w in zip(obs.split(12),layers.split(12),v.split(12))])
def metadata(name):
    if name.startswith('parts-') or name.endswith('-partial'):
        return load_meta(name)
    ims,rows=scenes(name)
    info=[];gt=[];block=[]
    for j,(i,refs,y,cat,m) in enumerate(rows):
        z=np.zeros((96,96),'f')
        if m is not None:z=cv2.resize(m.astype('f')/255,(96,96),interpolation=3)
        gt.append(z if y==1 else np.zeros_like(z));block.append(z if y==2 else np.zeros_like(z))
        info.append(dict(category=cat,kind='covered' if y==2 else 'clear',visible=1.,label=int(y),pair=j,source='camera' if y!=2 else 'real_derived'))
    return info,np.array(gt),np.array(block),np.array(gt)
def geo_pack(name):
    with np.load(D9/f'{name}-pose.npz',allow_pickle=False) as a:
        o,l,v=[gpu9(a[k]) for k in ('obs','layers','v')]
    if not (name.startswith('parts-') or name.endswith('-partial')):
        ims,rows=scenes(name)
        ix=[r[0] for r in rows]
        o,l,v=o[ix],l[ix],v[ix]
    return o,l,v
def aligned_intact(split,index):
    # Conditional study: intact projection at a provided camera pose. Never an input to unknown-pose evaluation.
    from occlusion09 import intervention
    good,bad,ids,record=load_group(split,index)
    name=f'parts-{split}-{index:02}'
    meta,_,_,_=load_meta(name)
    out=[];expected=[]
    for pos,item in enumerate(meta):
        j=item['pair']
        rgb=good[j];idmap=ids[j]
        if item['kind']=='crop':
            # Identical camera window on BOTH sides of every pair; a special known-pose upper bound.
            seed=50200+index*246+j*8+([r['kind'] for r in meta if r['pair']==j][::2].index('crop'))
            marks=np.repeat(idmap[:,:,None],3,axis=2)
            region=idmap==record['rows'][j]['target']
            # Only window geometry is used. Determine sampling grid by warping a coordinate field.
            a=np.indices(idmap.shape).transpose(1,2,0).astype('f')
            a=np.dstack([a,a[:,:,0]])
            aa=intervention([a,a],region,'crop',seed)[0][0]
            rgb=cv2.remap(rgb,aa[:,:,1].copy(),aa[:,:,0].copy(),cv2.INTER_LINEAR)
            idmap=cv2.remap(idmap,aa[:,:,1].copy(),aa[:,:,0].copy(),cv2.INTER_NEAREST)
        mask=idmap>0
        data=np.concatenate([mask[:,:,None],rgb*(mask[:,:,None].astype('f')/255)],axis=2)
        out.append(cv2.resize(data,(96,96),interpolation=3).transpose(2,0,1))
        expected.append(cv2.resize(idmap,(96,96),interpolation=0))
    layer=gpu9(np.stack(out))
    return torch.stack([layer,layer],1),np.stack(expected)
def save_feature(name,x,ids=None):
    assert torch.isfinite(x).all() and x.shape[1:]==(48,48,48),x.shape
    f=D9/f'{name}-feat.npz'
    if f.exists():return
    with f.open('xb') as file:
        np.savez(file,x=x.cpu().numpy().astype('f2'),ids=np.array([],dtype=np.uint8) if ids is None else ids)
def encode_sets(net,split):
    if split=='test':assert (D9/'sealed.json').exists()
    names=[split,split+'-partial']
    if split!='test':names+=[split+'plus']
    for name in names:
        if not (D9/f'{name}-feat.npz').exists():
            save_feature(name,encode9(net,*geo_pack(name)))
        print(name,'extracted',flush=True)
    for i,item in enumerate(read09(D9/f'mesh-{split}.json')):
        name=f'parts-{split}-{i:02}'
        if (D9/f'{name}-feat.npz').exists() and (D9/f'{name}-fixed-feat.npz').exists():continue
        o,l,v=geo_pack(name)
        if not (D9/f'{name}-feat.npz').exists():
            with np.load(D9/f'{name}-pose.npz') as a:save_feature(name,encode9(net,o,l,v),a['ids'])
        fixed,ids=aligned_intact(split,i)
        save_feature(name+'-fixed',encode9(net,o,fixed,torch.ones_like(v)),ids)
        if i%10==0:print(split,'mesh',i,flush=True)
if __name__=='__main__':
    net,head=load9()
    for s in ['dev','train']:encode_sets(net,s)

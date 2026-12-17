"""A purposefully matched change generator for physical OMR placements, with equal controls."""
from omrchoose10 import *
from render10 import card,backgrounds,independent,intervention
import generate as gr
KINDS=['clear']*8+['partial']*5+['crop']*4+['pigment']*4+['shift']*3+['prior']*3+['covered']*3
def sensor(items,rng):
    parts,origin,scale,digest=items
    ids=[];xyz=[];colour=[[0,0,0]]
    for n,_,_,v,t,c in parts:
        xyz.append((v[t]-origin)/scale)
        ids.append(np.full(len(t),n,'u1'))
        colour.append(c)
    return np.concatenate(xyz),np.concatenate(ids),np.float32(colour),float(scale)
def render(mesh,rng,target,mode):
    vert,ids,colour,size=mesh
    for attempt in range(4):
        yaw,elev,roll=np.deg2rad([rng.uniform(-180,180),rng.uniform(8,76),rng.uniform(-17,17)])
        m=np.float32([[np.cos(yaw),0,-np.sin(yaw)],[-np.sin(yaw)*np.sin(elev),-np.cos(elev),-np.cos(yaw)*np.sin(elev)],[-np.sin(yaw)*np.cos(elev),np.sin(elev),-np.cos(yaw)*np.cos(elev)]])
        m[:2]=np.float32([[np.cos(roll),-np.sin(roll)],[np.sin(roll),np.cos(roll)]])@m[:2]
        v=vert@m.T
        norm=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
        norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(1e-10)
        norm[norm[:,2]<0]*=-1.
        light=np.float32([rng.uniform(-.6,.28),rng.uniform(-.78,-.3),rng.uniform(.52,.8)])
        shade=norm@light
        tint=np.stack([ids,np.clip(155+shade*94,62,245),np.clip(228*np.maximum(shade,0)**16,0,240)],1).astype('uint8')
        dist=rng.uniform(2.25,3.45)
        z=1./(dist-v[:,:,2]);q=v[:,:,:2]*z[:,:,None]
        low=q.min((0,1));high=q.max((0,1));scale=rng.uniform(.60,.91)*384/np.max(high-low)
        center=np.float32(384*(.5+rng.uniform(-.048,.048,2))-.5*(high+low)*scale)
        pix=q*scale+center
        whole=gr.depth.render(384,pix,z,tint,0)
        if (whole[:,:,0]==target).sum()>=192:break
    visible=whole[:,:,0]==target
    palette=colour.copy()
    select=ids!=target
    if mode=='pigment':
        bank=np.float32([[34,57,171],[208,52,27],[230,163,17],[20,140,70],[31,32,29],[237,236,224]])
        pick=rng.choice(np.flatnonzero(np.linalg.norm(bank-colour[target],axis=1)>=135))
        palette[target]=bank[pick];modified=whole
    elif mode=='shift':
        # A virtual one-stud displacement. Mechanically feasible seating is not asserted.
        shift=np.float32(rng.choice([[1,0,0],[-1,0,0],[0,0,1],[0,0,-1]]))*.008/size
        w=v.copy();w[~select]+=shift@m.T
        zw=1./(dist-w[:,:,2]);qw=w[:,:,:2]*zw[:,:,None]
        modified=gr.depth.render(384,qw*scale+center,zw,tint,0)
    else:
        modified=gr.depth.render(384,pix[select],z[select],tint[select],0)
        assert np.array_equal(whole[:,:,0]!=modified[:,:,0],visible)
    return whole,modified,visible,palette
def rgb_pair(data,mesh,rng,split,index,i,seed):
    mode=KINDS[i]
    if mode=='prior':target=int(rng.integers(1,data['add'][0]))
    else:target=int(data['add'][(index+i)%len(data['add'])])
    intact,changed,mask,colors=render(mesh,rng,target,mode)
    if i%4 in (2,3):
        bgset=backgrounds(split)
        bg=cv2.resize(bgset[int(rng.integers(len(bgset)))].astype('f'),(384,384),interpolation=3)
    else:bg=cv2.resize(rng.normal(0,14,(7,7,3)).astype('f'),(384,384))+rng.uniform(74,220,(1,1,3))
    noise=rng.normal(0,rng.uniform(1,6),(384,384,3)).astype('f')
    lamp=rng.uniform(.78,1.23,3).astype('f')
    a=card(intact,mesh[2],noise,bg,lamp);b=card(changed,colors,noise,bg,lamp)
    oc=np.zeros_like(mask,dtype='u1');visible=np.uint8(mask);frac=float(mask.any());orig=mask.sum()
    extra=[int((intact[:,:,0]==j).sum())for j in data['add']]
    effective=extra
    kind='hidden'if mode=='covered'else mode
    if kind in ('partial','crop','hidden') and mask.any():
        # Keep the color control and normal truly paired. No camera or occluder hints go into inference.
        (a,b),visible,oc,frac=intervention([a,b],mask,kind,seed)
        if kind=='crop':
            labels=intact[:,:,0]
            (projected,_),_,_,_=intervention([np.repeat(labels[:,:,None],3,2)]*2,mask,kind,seed)
            effective=[int((projected[:,:,0]==j).sum())for j in data['add']]
        else:effective=[int(((intact[:,:,0]==j)&(oc==0)).sum())for j in data['add']]
    if kind=='hidden':assert np.array_equal(a,b)
    # Apply identical exposure and mild blur to an intact frame and its changed counterpart.
    gamma=rng.uniform(.84,1.22);blur=rng.uniform(.1,1.2)
    lookup=np.round(255*(np.arange(256)/255)**gamma).astype('u1')
    a,b=[cv2.GaussianBlur(cv2.LUT(q,lookup),(5,5),blur)for q in (a,b)]
    same=bool(np.array_equal(a,b))
    npos=int(visible.sum())
    if mode not in ('shift','pigment') and not mask.any():assert same
    above=bool(orig and (changed[:,:,0][mask]>0).mean()>.5)
    row=dict(mode=mode,target=target,design=data['part'][target-1]['design'],equal=same,total=int(orig),visible=npos,fraction=float(frac),
             same_color=any(p['color']==data['part'][target-1]['color']for j,p in enumerate(data['part'],1)if j!=target),
             above_another=above,step_pixels=effective,step_original=extra)
    return a,b,visible,row
def scene_set(data,mesh_data,split,index):
    assert split in OPT['size']
    seed=OPT['seed']+1000*index+dict(train=23,dev=500000,test=900000)[split]
    rng=np.random.default_rng(seed)
    mesh=sensor(mesh_data,rng)
    moments=[];labels=[];masks=[]
    for i in range(len(KINDS)):
        a,b,area,row=rgb_pair(data,mesh,rng,split,index,i,seed+i*7)
        moments.extend([a,b]);labels.append(row);masks.append(np.packbits(area,axis=1))
    return moments,labels,np.stack(masks)
if __name__=='__main__':
    cv2.setNumThreads(1)
    r=segments()['train'][0]
    geo=mesh_of(r['part'],r['geometry'])
    ims,labs,masks=scene_set(r,geo,'train',0)
    print('train only',len(ims),len(labs),masks.shape,'equal',sum(t['equal']for t in labs),'per-label conditional visibility',Counter(r['mode']for r in labs if r['visible']<10))

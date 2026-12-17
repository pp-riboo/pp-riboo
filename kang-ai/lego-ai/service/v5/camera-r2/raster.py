"""Portable CPU triangle z-buffer, pixel centers at half-integers, reciprocal depth."""
import numpy as np
def faces(size,xy,z,owner=None,ignore=None):
    xy=np.asarray(xy,np.float32);z=np.asarray(z,np.float32)
    if not (0<size<=2048 and 0<len(xy)<=500000 and xy.shape==(len(z),3,2) and np.isfinite(xy).all() and np.isfinite(z).all()):raise ValueError('invalid mesh')
    lo=np.floor(xy.min(1)).clip(0,size).astype('i')
    hi=np.ceil(xy.max(1)).clip(-1,size-1).astype('i')
    wh=np.maximum(hi-lo+1,0)
    counts=wh[:,0]*wh[:,1]
    end=counts.cumsum(dtype='int64')
    if end[-1]>150000000:raise ValueError('projection too large')
    best=np.full(size*size,-np.inf,'f')
    ids=np.full(size*size,-1,'i')
    left=0
    while left<len(xy):
        offset=end[left-1] if left else 0
        right=max(left+1,int(np.searchsorted(end,offset+300000,side='right')))
        i=np.repeat(np.arange(left,right),counts[left:right])
        left=right
        if not i.size:continue
        k=np.arange(len(i))+offset-end[i]+counts[i]
        ix=lo[i,0]+k%wh[i,0];iy=lo[i,1]+k//wh[i,0]
        x=ix.astype('f')+.5;y=iy.astype('f')+.5
        (a,b),(c,d),(e,f)=xy[i].transpose(1,2,0)
        area=(c-a)*(f-b)-(d-b)*(e-a)
        with np.errstate(divide='ignore',invalid='ignore'):
            u=((e-c)*(y-d)-(f-d)*(x-c))/area
            v=((a-e)*(y-f)-(b-f)*(x-e))/area
            w=1-u-v
            depth=u*z[i,0]+v*z[i,1]+w*z[i,2]
        addr=iy*size+ix
        ok=(abs(area)>=(1e-5 if owner is None else 1e-8))&(np.minimum(np.minimum(u,v),w)>=-.000015)&(depth>best[addr])
        if ignore is not None:ok&=owner[i]!=ignore[addr]
        addr=addr[ok];i=i[ok];depth=depth[ok]
        np.maximum.at(best,addr,depth)
        win=best[addr]==depth
        dest,first=np.unique(addr[win],return_index=True)
        ids[dest]=i[win][first]
    return ids.reshape(size,size),best.reshape(size,size)

def render(size,xy,z,rgb,bg):
    ids,_=faces(size,xy,z)
    img=np.asarray(rgb,dtype='u1')[ids]
    img[ids<0]=bg
    return img

def project(g,R,T,f,size=384):
    xyz=g.x@R+T
    if xyz[:,2].min()<=.006:raise ValueError('mesh behind camera')
    uv=(1+f*xyz[:,:2]/xyz[:,2:])*size*.5
    ids,inv=faces(size,uv[g.t],1/xyz[g.t,2])
    valid=ids>=0
    depth=np.divide(1,inv,out=np.zeros_like(inv),where=valid)
    light=.55+.45*abs(g.norm@R[:,2])
    ink=np.clip(g.color*light[:,None],0,255).astype('u1')
    img=ink[ids];img[~valid]=242
    return img,np.where(valid,g.owner[ids],0),depth

def peel(xyz,owner,size):
    xy=xyz[:,:,:2];z=xyz[:,:,2]
    front,_=faces(size,xy,z,owner)
    ignore=np.where(front<0,0,owner[front]).ravel()
    back,_=faces(size,xy,z,owner,ignore)
    return np.stack([front,back])

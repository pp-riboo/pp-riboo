"""Reference-only framing and correction previews. Never composite a guessed highlight into someone's photograph."""
from links41 import *
from geometry29 import raster29
from ribbon30 import reference30,projection30
from types import SimpleNamespace as Space41
PREVIEW41=S41/'views'
def orient41(stage,ids,previous=None):
    g=model37(stage);grid=angle40(stage)
    if previous is None:return choose40(grid,ids)
    r,t,f=previous
    visible,contrast=evidence40(g,r,t,f,PROTOCOL40['size'])
    return choose40(grid,ids,old=(r,visible,contrast))
def edges41(ids):
    return (ids!=cv2.dilate(ids,None))|(ids!=cv2.erode(ids,None))
def render41(stage,ids,angle,size=512):
    # This function accepts fixed geometry only. No observations are carried into the 3D image.
    g=model37(stage)
    assert all(1<=int(j)<=g.count for j in ids)and 0<=angle<len(VIEWS40)
    side=2*size
    r,t,f=camera40(g,*VIEWS40[angle])
    q=Space41(side=side,fx=f*side*.5,pp=np.float64([side*.5]*2))
    p=projection30(reference30(g),q,r,t)
    base=p.mask.astype('f')
    mark=np.isin(p.ids,np.int32(ids))
    n=p.norm.copy()
    k1=np.float32([-.45,-.73,.53]);k1/=np.linalg.norm(k1)
    k2=np.float32([.80,-.24,.32]);k2/=np.linalg.norm(k2)
    k3=np.float32([.27,.94,-.14])
    a=(n@k1).clip(0.,1.);b=(n@k2).clip(0.,1.)
    h=k1+np.float32([0.,0.,1.]);h/=np.linalg.norm(h)
    gloss=42.*np.maximum(0.,n@h)**20+14.*np.maximum(0.,n@k2)**8
    light=.62+.39*a+.21*b-.095*np.maximum(0.,n@k3)
    tone=g.palette[p.ids].astype('f')
    if ids:
        medium=tone.mean(2)
        tone=.67*tone+.23*medium[:,:,None]+np.float32([9.,11.,13.])
        tone[mark]=np.float32([255,157,42])
    seams=cv2.GaussianBlur(edges41(p.ids.astype('u2')).astype('f'),(3,3),.69)
    # Crease response comes from the 3D depth and normal maps, never the photo.
    near=np.where(p.mask,p.depth,p.depth.max()+4.)
    scale=side/1024.
    relief=np.zeros_like(base)
    for width,level in [(3,.24),(9,.12),(21,.085)]:
        raised=cv2.erode(near,np.ones((width,width),'u1'))
        relief+=np.minimum((near-raised).clip(0.,.04)*70./width,1.)*level
    parts=(tone*light[:,:,None]+gloss[:,:,None])*(1.-.29*seams-relief)[:,:,None]
    uv=np.linspace(-1,1,side,dtype='f');radius=uv[:,None]**2+.86*uv[None,:]**2
    back=np.float32([247.,250.,252.])-radius[:,:,None]*6.
    shadow=cv2.warpAffine(base,np.float32([[1.,0.,4.*scale],[0.,1.,11.*scale]]),(side,side))
    back=back*(1.-.17*cv2.GaussianBlur(shadow,(0,0),7.5*scale))[:,:,None]
    arr=np.where(p.mask[:,:,None],parts,back)
    if np.any(mark):
        binary=mark.astype('u1')
        thick=cv2.dilate(binary,np.ones((9,9),'u1'))>0
        line=cv2.dilate(binary,np.ones((5,5),'u1'))>0
        arr[thick&~line]=np.float32([255.,253.,241.])
        arr[line&~mark]=np.float32([199.,72.,6.])
    screen=cv2.resize(arr.clip(0.,255.).astype('u1'),(size,size),interpolation=cv2.INTER_AREA)
    return screen,round(float(mark.sum())*(384./side)**2,2)
def image41(stage,ids,angle):
    order=sorted(set(map(int,ids)));g=model37(stage)
    if order==sorted(map(int,g.added)):scope='added'
    elif len(order)==1:scope=g.rows[order[0]-1]['uid']
    else:scope=hashlib.sha256(np.int32(order).tobytes()).hexdigest()[:16]
    signature=sha09(A/'target41.py')[:10]
    title='%s-%s-%02d-%s.png'%(stage,scope,angle,signature)
    img,area=render41(stage,order,angle)
    okay,data=cv2.imencode('.png',img[:,:,::-1]);assert okay
    p=write_asset41(PREVIEW41,title,data.tobytes())
    return dict(photo_guide=p.relative_to(A).as_posix(),azimuth=VIEWS40[angle][0],elevation=VIEWS40[angle][1],visible_pixels=area,source='expected_3d')
def return41(stage,number,direction=None,preview=True):
    part=follow41(stage,number)
    request=orient41(stage,[number],direction)
    card=image41(stage,[number],request)if preview else dict(azimuth=VIEWS40[request][0],elevation=VIEWS40[request][1])
    info={k:v for k,v in part.items()if k not in ['digest','animation_sha','recommended','slot_at_installation']}
    info['reference_view']=card
    return info
def gallery41():
    cv2.setNumThreads(1)
    records={}
    for key in book37('build'):
        v=references41()['stages'][key]
        g=model37(key)
        records[key]=image41(key,g.added,v['recommended'])
        assert 0<=records[key]['visible_pixels']<384*384
    frozen_file(S41/'camera-cards.json',dict(algorithm=sha09(A/'target41.py'),stages=records))
    print('prepared',len(records),'reference camera previews',flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['all']:gallery41()
    else:
        for stage,i in [('truck-11',25),('truck-40',113),('helicopter-33',261)]:
            row=follow41(stage,i);v=orient41(stage,[i])
            print(stage,row['uid'],image41(stage,[i],v),flush=True)

"""Compare adjacent constructions using a single camera fitted to their common support.
The observed step and the step the builder was trying to reach are different variables.
"""
from focus37 import *
from pose32 import chroma32
from geometry29 import raster29
from ribbon30 import blur30
DIFF37=S37/'adjacent'
MOTION37=DIFF37/'algorithm.json'
DESIGN37=dict(length=256,support=.63,shortlist=9,neighbors=2,views=2,
      alternatives='Original pose-ranking, fine pose, full projected consistency and same-perspective changes. Compare only nested rigid states of the same printed subassembly. Keep all stages in the initial search, even if transfers are not possible.')
def option37():
    assert read09(SOLVE37)==recipe37()
    return dict(basis=sha09(SOLVE37),terms=DESIGN37,sources=codes24('neighbors37 focus37 reader37 books37 geometry29 pose32'))
@lru_cache(140)
def stable37(key):
    rows=layout37(key)['rows']
    return frozenset((q['uid'],q['design'],q['color'],tuple(np.round(q['center'],3)),tuple(np.round(q['rot'],4))) for q in rows)
@lru_cache(20000)
def compatible37(a,b):
    if a.split('-')[0]!=b.split('-')[0]:return False
    x,y=stable37(a),stable37(b)
    return bool((x.issubset(y)or y.issubset(x))and min(len(x),len(y))>=DESIGN37['support']*max(len(x),len(y)))
@lru_cache(16)
def partbook37(key):
    return model37(key)
def shift37(origin,replacement,rot,t):
    return ((replacement.origin-origin.origin)@rot+np.asarray(t)*origin.diameter)/replacement.diameter
def edge37(q,divisor):
    x=blur30(np.float32(q),.72)
    a=cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3,scale=.125)
    b=cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3,scale=.125)
    h=a*a+b*b
    h=np.sum(h,axis=2)if h.ndim==3 else h
    return np.minimum(np.sqrt(h)/divisor,1.).astype('f')
def glass37(pic,fields,size=DESIGN37['length']):
    raw=cv2.resize(pic,(size,size),interpolation=cv2.INTER_AREA).astype('f')/255.
    maps=np.stack([cv2.resize(np.float32(x),(size,size))for x in fields],2)
    v,all_fg,cover,line,quality=maps[:,:,:5].transpose(2,0,1)
    cover=np.clip(cover,0.,1.)
    foreground=np.clip(.59*v+.41*all_fg,0.,1.)
    material=chroma32(raw)
    edges=edge37(material,.095)
    edge=.80*blur30(edges,.85)+.20*np.clip(line,0.,1.)
    return NS(visibility=(1.-.97*cover),chroma=material,normal=vector30(maps[:,:,5:]),fg=foreground,edge=edge,raw=raw,
           mass=float(np.sum(foreground)),norm_weight=np.clip(quality,.2,1.),size=size)
def evidence37(g,rot,t,focal,w):
    face=raster29(g,rot,t,w.size,focal)
    active=face>=0
    palette=chroma32(g.palette[:,None,:]/255.)[:,0,:]
    colors=palette[np.where(active,g.owner[face],0)]
    center=active&(w.fg>.55)&(w.visibility>.6)
    shift=np.float32([0.]*4)
    if int(center.sum())>45:shift=np.median((colors-w.chroma)[center][::3],axis=0).clip(-.19,.19)*.72
    normals=g.norm@np.float32(rot)
    normals[normals[:,2]>0.]*=-1.;normals[:,2]*=-1.
    n=normals[face];n[~active]=0.
    delta=np.sqrt(np.sum((w.chroma-colors+shift)**2,axis=2))
    norm=(np.sum(w.normal*n,axis=2)-.53)*w.norm_weight
    pigment=(np.exp(-delta*3.)-.40)*w.fg
    edge=np.maximum(edge37(colors,.143),np.maximum(edge37(active,.10),edge37(n,.265)))
    e=blur30(edge,.76)
    q=w.visibility
    # Ignore fine edges at the sensor rim and avoid explaining them with newly added parts.
    support=q*(.55*(2.*w.fg-1.)+.53*norm+.81*pigment)*active
    line=q*(w.edge-.29)*e
    raw=support+.82*line
    a=active.sum()
    return NS(s=support,l=line,raw=raw,face=face,ids=np.where(active,g.owner[face],0),e=e,
             rank=float(raw.sum()/max(.68*w.mass+.32*a,18.)),count=int(a))
def contest37(ga,a,gb,b,w):
    lookup={v['uid']:i+1 for i,v in enumerate(ga.rows)}
    codes=np.int32([0]+[lookup.get(v['uid'],1000+j)for j,v in enumerate(gb.rows,1)])
    changed=a.ids!=codes[b.ids]
    positions=cv2.dilate(changed.astype('u1'),np.ones((5,5),'u1')).astype(bool)
    n=float(np.sum(w.visibility[changed]))
    if n<2:return np.zeros(6,'f')
    photo=float(np.sum((b.s-a.s)[changed])/(n+35.))
    shape=float(np.sum((b.l-a.l)[positions])/(np.sum(np.abs(b.e-a.e)[positions])+12.))
    weight=min(1.,np.sqrt(n/275.))
    gain=float(np.sum((b.raw-a.raw)[positions])/(n+52.))
    # Dimly supported changes receive less weight. Equal projected states stay indistinguishable.
    return np.float32([n,photo,shape,gain,weight,b.rank-a.rank])
def neighborhood37(z,p,ordering,info=DESIGN37):
    names=book37(z);out=[]
    for anchor in ordering[:info['views']]:
        key=names[p[anchor]]
        short=[v for v in p if v!=p[anchor]]
        for step in range(-info['neighbors'],info['neighbors']+1):
            j=int(p[anchor])+step
            if step and 0<=j<len(names)and j not in short:short.append(j)
        out.append([j for j in short if compatible37(key,names[j])])
    return out
def row37(z,pic,fields,chosen,proposals,params=DESIGN37):
    names=book37(z)
    m=len(names)
    indices=proposals['picked']
    assert len(set(indices.tolist()))==len(indices)
    w=glass37(pic,fields)
    anchors=[]
    for h,j in enumerate(indices):
        g=partbook37(names[j])
        r,t,f=(proposals[k][h]for k in ['rot','t','focal'])
        a=evidence37(g,r,t,f,w)
        anchors.append((g,r,t,f,a))
    own=np.float32([a[-1].rank for a in anchors])
    quality=own+.54*proposals['merit']+.17*proposals['primary']
    order=np.argsort(-quality,kind='stable')
    # Begin with the three aligned stages. Remaining stages are brought into the *same* camera.
    short=list(map(int,indices))+[int(j)for j in chosen if j not in indices]
    assert len(short)==len(chosen)
    choices=neighborhood37(z,short,order,params)
    changed=np.zeros((len(indices),m,6),'f')
    ready=np.zeros((len(indices),m),bool)
    for h,more in zip(order,choices):
        g,r,t,f,a=anchors[h]
        ready[h,indices[h]]=True
        for j in more:
            other=partbook37(names[j])
            move=shift37(g,other,r,t)
            if (other.x@np.float32(r[:,2])).min()+move[2]<.018:continue
            b=evidence37(other,r,move,f,w)
            if not b.count:continue
            ready[h,j]=True
            changed[h,j]=contest37(g,a,other,b,w)
    return dict(quality=quality,own=own,changed=changed,ready=ready)
def runs37(z):
    if z=='build':assert LOCK37.exists()
    sig=sha09(OPT37/(z+'.json'));frozen_file(MOTION37,option37())
    rgb=bank37(z);obs=readsignals37(z);primary=readrank37(z);candidate=fitted37(z)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    blocks=[];tic=perf_counter()
    # Process spatially related stages in sequence to bound the mesh cache.
    ids=np.argsort(candidate['picked'][:,0],kind='stable')
    for number,i in enumerate(ids):
        rec=row37(z,rgb[i],obs['combined'][i],primary['choice'][i],{k:v[i]for k,v in candidate.items()})
        blocks.append(rec)
        if number%60==0:print('checked local changes',z,number+1,'/',len(rgb),round(perf_counter()-tic,1),'s',flush=True)
    payload={k:np.stack([r[k]for r in blocks])[np.argsort(ids)]for k in blocks[0]}
    digest=save30(DIFF37/(z+'.npz'),payload,S37)
    frozen_file(DIFF37/(z+'.json'),dict(hash=digest,previous=sig,base=sha09(MOTION37)))
    print('camera-linked comparisons',z,int(payload['ready'].sum()),round(perf_counter()-tic,1),'s',flush=True)
def readchanges37(z):
    q=read09(DIFF37/(z+'.json'))
    assert q['previous']==sha09(OPT37/(z+'.json'))and q['base']==sha09(MOTION37)
    return load30(DIFF37/(z+'.npz'),q['hash'])
if __name__=='__main__':
    for z in sys.argv[1:]:runs37(z)

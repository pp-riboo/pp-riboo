"""Sealed clean, removal and color interventions from entire manual sequences.
Different rasterization, materials and scene construction from v32. Synthetic diagnostic only.
"""
from books37 import *
from peeling35 import sample35,camera32,PEELTEST35
from draw32 import save30,load30,veil32
from scatter21 import material21,COLOR21
from time import perf_counter
import hashlib,math
SIM37=S37/'simulations'
SIMDEF37=SIM37/'scheme.json'
LOCK37=S37/'search-locked.json'
ANSWERS37=S37/'blind-forecasts.json'
SEED37=3716092
POSITIONS37=dict(control=6,build=3)
def generator37():
    assert read09(INDEX37)['method']==manual37()
    return dict(book=sha09(INDEX37),layers=sha09(PEELTEST35),source=codes24('sequence37 books37 peeling35 draw32 scatter21'),
        seed=SEED37,angles=POSITIONS37,scope='Independent 10696 control and 31146 evaluation. Visible state is defined only on clean renderings. On defects the intended stage must be supplied separately. Detectability requires exposed area >=24 and digital change >=8 on >=10 pixels. Record identical controls and engineering proxies separately. RGB photographs of the real set do not participate.')
def lighting37(g,r,t,m,face,seed,change=0,paint=None):
    rng=np.random.default_rng(seed)
    ids=np.where(face>=0,g.owner[face],0).astype('u2')
    uv=np.linspace(-1,1,384,dtype='f')
    mask=face>=0
    normal=g.norm@np.float32(r)
    normal[normal[:,2]>0.]*=-1.;normal[:,2]*=-1.
    color=g.color.copy()
    if change and paint is not None:color[g.owner==change]=paint
    # Blend a broad diffuse sky with a specular key and a cool bounce.
    lamp=np.float32([rng.uniform(-1.,1.),rng.uniform(-1.2,.2),rng.uniform(.45,1.2)])
    lamp/=np.linalg.norm(lamp)
    side=lamp*np.float32([-.8,-.41,.63])
    refl=2.*(normal@lamp)*normal[:,2]-lamp[2]
    diffuse=.54+.10*normal[:,2]-.10*normal[:,1]+.42*np.clip(normal@lamp,0.,1.)+.14*np.clip(normal@side,0.,1.)
    gloss=rng.uniform(42,98)*np.maximum(0.,refl)**rng.uniform(4.,28.)
    albedo=color*(diffuse[:,None]*rng.uniform(.88,1.10,(1,3)))+gloss[:,None]
    penumbra=np.zeros((384,384),'f')
    for length,blur,level in [(2.,2.,.30),(12.,7.,.19),(18.,21.,.12)]:
        offset=np.float32([[1,0,-lamp[0]*length],[0,1,-lamp[1]*length]])
        shade=cv2.warpAffine(mask.astype('f'),offset,(384,384))
        penumbra+=cv2.GaussianBlur(shade,(0,0),blur)*level
    bg=material21(rng,384)*(1.-penumbra[:,:,None])
    support=mask.astype('f')
    ring=cv2.GaussianBlur((cv2.dilate(ids,None)!=cv2.erode(ids,None)).astype('f'),(3,3),.61)
    softness=cv2.GaussianBlur(support,(7,7),1.65)
    ink=albedo[face]*(1.-rng.uniform(.045,.23)*ring-.17*(1.-softness))[:,:,None]
    frame=np.where(mask[:,:,None],ink,bg)
    bias=uv[None,:]*rng.uniform(-.11,.11)+uv[:,None]*rng.uniform(-.11,.11)+rng.uniform(.91,1.12)
    frame=((frame*bias[:,:,None]/255.).clip(0.,1.)**rng.uniform(.80,1.17))*255.
    spread=rng.uniform(.45,1.12)
    rgb=cv2.GaussianBlur(frame.astype('f'),(0,0),spread)
    rgb+=rng.standard_normal(rgb.shape,dtype='f')*rng.uniform(1.,4.)
    return np.uint8(rgb.clip(0.,255.))
def jpg37(x,q):
    ok,body=cv2.imencode('.jpg',x[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])
    assert ok
    return cv2.imdecode(body,cv2.IMREAD_COLOR)[:,:,::-1].copy()
def frames37(g,seed,ix):
    rng=np.random.default_rng(seed)
    # The visibility decision is made after camera sampling. Never pull a camera toward a missing part.
    mode=['front','angled','large','back','clipped','interior'][ix]
    r,t,f=camera32(g,rng,mode)
    mesh=layers35(g,r,t,f)
    a=mesh.face[0];b=mesh.face[1];ids=mesh.ids[0]
    area=np.bincount(ids.ravel(),minlength=g.count+1)
    options=g.added[area[g.added]>=24]
    if not len(options):options=g.added
    chosen=int(rng.choice(options))
    used=ids==chosen
    normal=lighting37(g,r,t,mesh,a,seed+8899)
    cases=[('normal',normal)]
    if g.count>1:
        turned=np.where(used,b,a)
        other=lighting37(g,r,t,mesh,turned,seed+8899)
        assert not ((turned>=0)&(g.owner[turned]==chosen)).any()
        cases.append(('missing',other))
    if ix%3==1:
        swap=np.linalg.norm(COLOR21-g.palette[chosen],axis=1)
        pigment=COLOR21[int(rng.choice(np.argsort(-swap)[:4]))]
        cases.append(('color_change',lighting37(g,r,t,mesh,a,seed+8899,chosen,pigment)))
    cover=np.zeros((384,384),bool)
    if ix%3==2 and used.any()and g.count>1:
        cover=veil32(NS(fg=ids>0),cases[0][1],cases[1][1],used,'center_partial',rng)>0
    quality=int(rng.integers(60,96))
    rendered=[jpg37(rgb,quality)for kind,rgb in cases]
    rows=[];aim=used&~cover
    for (kind,v),rgb in zip(cases,rendered,strict=True):
        changed=kind!='normal'
        difference=np.abs(rendered[0].astype('i2')-rgb.astype('i2')).max(2)
        pixels=int(aim.sum());reactive=int((aim&(difference>=8)).sum())
        rows.append(dict(stage=g.name,slot=chosen if changed else 0,uid=g.rows[chosen-1]['uid']if changed else None,
               changed=changed,category=kind,photo=ix,visible=pixels,detectable=bool(changed and pixels>=24 and reactive>=10),
               identical=bool(changed and not difference.any()),partial=bool(cover.any()),proxy=g.rows[chosen-1]['source']=='proxy',
               rotation=r.tolist(),translation=t.tolist(),focal=f,printed=reactive))
    return rendered,rows,[np.packbits(aim,axis=1)for _ in rows]
def generate37(z):
    if z=='build':assert LOCK37.exists()
    cv2.setNumThreads(1)
    frozen_file(SIMDEF37,generator37())
    registry={};tick=perf_counter()
    size=0
    for i,key in enumerate(book37(z)):
        output=SIM37/z/key
        meta=output/'manifest.json'
        if not meta.exists():
            g=model37(key);frames=[];description=[];targets=[]
            for ix in range(POSITIONS37[z]):
                seed=SEED37+(0 if z=='control'else 670037)+113*i+13*ix
                rgb,row,m=frames37(g,seed,ix)
                frames.extend(rgb);description.extend(row);targets.extend(m)
            pics=save30(output/'pixels.npz',dict(arr=np.stack(frames)),S37)
            evidence=save30(output/'exposed.npz',dict(m=np.stack(targets)),S37)
            frozen_file(output/'score.json',dict(info=description,evidence=evidence))
            frozen_file(meta,dict(setting=sha09(SIMDEF37),images=pics,target=sha09(output/'score.json'),shots=len(frames)))
        card=read09(meta)
        assert card['setting']==sha09(SIMDEF37)and card['images']==sha09(output/'pixels.npz')and card['target']==sha09(output/'score.json')
        registry[key]=sha09(meta);size+=card['shots']
        if (i+1)%12==0:print(z,'stage',i+1,'elapsed',int(perf_counter()-tick),'s',flush=True)
    frozen_file(SIM37/(z+'.json'),dict(plan=sha09(SIMDEF37),rows=registry,images=size))
    print('sealed simulated',z,size,'frames',flush=True)
def bank37(z,answer=False):
    if answer and z=='build':assert ANSWERS37.exists()
    registry=read09(SIM37/(z+'.json'))
    frames=[];references=[]
    for key,h in registry['rows'].items():
        basal=SIM37/z/key
        meta=basal/'manifest.json'
        assert sha09(meta)==h
        src=read09(meta)
        block=load30(basal/'pixels.npz',src['images'])['arr']
        if answer:
            assert src['target']==sha09(basal/'score.json')
            notes=read09(basal/'score.json')
            references.extend(zip(notes['info'],load30(basal/'exposed.npz',notes['evidence'])['m'],strict=True))
        frames.extend(block)
    order=np.random.default_rng(SEED37+391).permutation(len(frames))
    assert len(order)==registry['images']
    if answer:return [references[i]for i in order]
    return np.stack([frames[i]for i in order])
if __name__=='__main__':
    for z in sys.argv[1:]:generate37(z)

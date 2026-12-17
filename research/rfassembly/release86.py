"""A deployable local candidate. Same native model, localization, overlay and decision in host and APK."""
from test86 import *
from engine84 import CPP
from atlas84 import pieces84,NEW,OLD,BOOK
from bench84 import ZONES
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
WARM=Q/'refit/choice.json'
LOCK=M/'phone-locked.json'
PHASES=['HOLD','QUIET','REVIEW','PERSISTS','CLEARED','PARTIAL','CONFLICT','RETAKE']
def plan86():
    best=rd(WARM)['best']
    return dict(selected=best['epoch'],average=bool(best['flip']),cut=best['cut'],
      selection=filehash(WARM),android={a:filehash(M/('android/'+a+'.bytes'))for a in ['Mask84','Selected86']},
      policy='Every added position compared separately. Review threshold frozen on development. All sites visible with score <=.25 and nominal >=.56 for quiet; same site after repair requires nominal >=.63 and no competing review. No automatic approval. Occlusion and uncertain placement require another view. Scope: active step only.',
      stage='Identify within chosen chapter: score the full chapter by color and shape, refine top 8 with nominal 3D, rank by surface fit, require score .54 / shape .69 to display any match. Offer up to 3 for manual selection. Evaluate on every real image and one in five independent pairs.',
      protocol='Freeze before prediction. No stage or class-specific cutoff. Scene and intended chapter supplied for inspection. Real weak fault requires known physical group AND >10% projected slot pixels inside annotated region. Synthetic requires correct candidate and IoU>=.50. Separate corrected-position and complete-evidence results.',
      binding=[filehash(k)for k in [NEW,OLD,BOOK,D/'sealed.json',M/'rehearsal/protocol.json']],
      native={p.name:filehash(p) for p in sorted(CPP.glob('*.cpp'))},
      impl=src('test86','release86','pose84','fine84','engine84','audit86'),
      code={k:filehash(compile('final86',k))for k in ['host','arm64-v8a','x86_64']})
def lock86():
    plan=plan86()
    json84(LOCK,plan)
    print('frozen',plan['selected'],plan['average'],plan['cut'],filehash(LOCK)[:12])
def check86():assert rd(LOCK)==plan86()
@lru_cache(3)
def piece86(key,n):
    scene=shape84(key);globalindex=int(scene.added[n])
    xyz,tri=mesh84(key)
    i=tri[tri[:,3]==globalindex,:3]
    # Map to this occurrence's private vertex buffer, with the exact camera normalization.
    use,flat=np.unique(i.ravel(),return_inverse=True)
    return xyz[use].copy(),np.int32(flat),np.float32(scene.palette[globalindex])
class Preview86(Camera86):
    def __init__(self):
        super().__init__('final86')
        self.check=np.frombuffer((M/'android/Selected86.bytes').read_bytes(),'u1')
        policy=rd(WARM)['best']
        self.average=int(policy['flip']);self.cut=policy['cut']
        for name,args in [('read86',[ptr,integer]*10+[integer]),('verdict86',[ptr,integer]*2+[integer,ct.c_float,ptr,integer]),
             ('guide86',[ptr,integer]*5+[integer,ct.c_float]+[ptr,integer]*3),('follow86',[ptr,integer]*9+[integer])]:
            f=getattr(self.dll,name);f.argtypes=args;f.restype=integer
    def look(self,key,rgb,prior=-1):
        small=source84(rgb,384);slots=signs86(key)
        raw=np.zeros(20+32*len(slots),'f')
        ids=np.zeros((2,384,384),'i')
        rc=self.dll.read86(*mats84(key),*pairs(self.weight,self.check,small,slots,self.scratch,ids,raw),self.average)
        assert rc>=0 and np.isfinite(raw).all(),(key,rc)
        p=NS(raw=raw,p=raw[:20],q=raw[20:].reshape(-1,32),id=ids[0],rear=ids[1],key=key,slots=slots)
        self.decide(p,prior)
        return p
    def decide(self,reading,prior):
        result=np.empty(8,'i')
        rc=self.dll.verdict86(*pairs(reading.raw,reading.slots),int(prior),self.cut,*pairs(result));assert rc==0
        reading.status=PHASES[result[0]]
        reading.focus=int(result[1]);reading.result=result
        return result
    def layer(self,reading,site,progress):
        xyz,tri,color=piece86(reading.key,site)
        rgba=np.zeros((384,384,4),'u1');box=np.zeros(6,'f')
        slot=int(reading.slots[site])
        assert slot>0
        rc=self.dll.guide86(*pairs(xyz,tri,reading.p,reading.id,color),slot,float(progress),*pairs(self.scratch,rgba,box))
        assert rc==int((reading.id==slot).sum())
        return rgba[::-1].copy(),box
    def follow(self,key,frame,previous,refresh=False):
        out=np.zeros(20,'f');ids=np.zeros((2,384,384),'i')
        rc=self.dll.follow86(*mats84(key),*pairs(self.weight,source84(frame,384),previous,self.scratch,ids,out),int(refresh))
        assert rc in (0,1)
        return NS(p=out,id=ids[0],slots=signs86(key),key=key,visible=bool(rc))
    def lookup(self,chapter,rgb,atlases):
        # Candidate selection does not receive the correct step; it only takes a chapter.
        key=chapter+'-01'
        order=self.identify(key,rgb,atlases)
        verified=[]
        for stage,coarse,shape,col in order[:8]:
            p=self.look(stage,rgb).p
            if p[13]>=.54 and p[15]>=.69:verified.append((stage,float(p[13])))
        verified.sort(key=lambda s:-s[1])
        return dict(basic=[k[0]for k in order[:3]],options=[k[0]for k in verified[:3]])
def model86():
    if not hasattr(LOCAL,'final'):LOCAL.final=Preview86()
    return LOCAL.final
def smoke():
    init82();v=Preview86()
    from stress86 import chosen86
    from student85 import torch
    net=chosen86()
    out=Counter();largest=0
    for k,j,ims in inputs84('dev'):
        if j!=1:continue
        for im in ims:
            rec=v.look(k,im)
            q,ids=v.raw(k,im)
            out[rec.status]+=1
            assert np.allclose(q['p'],rec.p,atol=.00004)
            x=torch.from_numpy(q['x']).float().permute(0,3,1,2)/255.
            with torch.no_grad():
                prob=net(x).softmax(1)
                if v.average:
                    for dims in [[2],[3],[2,3]]:prob+=net(x.flip(dims)).softmax(1)
                    prob/=4.
            ok=(rec.q[:,0]>=32)&(rec.q[:,4]>=.015)&(rec.slots>0)
            if ok.any():largest=max(largest,float(np.max(np.abs(prob.numpy()[ok]-rec.q[ok,20:28]))))
            if rec.focus>=0:
                for t in (-1.,0.,.5,1.):
                    layer,box=v.layer(rec,rec.focus,t);assert layer[:,:,3].max()>0
                c=v.follow(k,im,rec.p)
                out['align']+=int(c.visible)
    print('parity',largest,'states',dict(out))
    assert largest<.0002
    blank=v.look('truck-14',np.zeros((384,384,3),'u1'))
    assert blank.status=='HOLD' and blank.focus<0 and not blank.id.any()
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='smoke':smoke()
        if arg=='lock':lock86()

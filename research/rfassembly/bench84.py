"""Phone development inputs. Synthesize a changed view and a verified intact control
with identical imaging conditions; keep all answers away from the runtime code."""
from atlas84 import *
from mobile84 import SPLIT
from render39 import drift35,optics32,lighting37,jpg37,camera32,raster32,save30
from audit82 import save82
from types import SimpleNamespace as NS
B=M/'rehearsal'
ZONES=['train','dev','hold','external']
def zone84(key):
    i=int(key.split('-')[1])
    if key.startswith(('car','comet')):return 'external'
    if key.startswith('helicopter'):return 'dev'if i%5==0 else 'hold'if i%5==3 else 'train'
    return 'dev'if i in SPLIT['dev']else 'hold'if i in SPLIT['hold']else 'train'
def raster_scene84(g,r,t,f,omit=()):
    d=raster32(g,r,t,f,omit)
    if g.count>=256:d.ids=np.where(d.fg,g.owner[d.face],0).astype('u2')
    return d
def build84(g,rng,j):
    suitable=g.added[~g.skip]
    if g.count==1 or not len(suitable):return None
    for k in range(20):
        yaw=rng.uniform(0,360);elev=rng.uniform(-67,70)
        if j%5!=2:elev=rng.uniform(12,72)
        if j%5==0:elev=rng.uniform(-68,-15)
        if j%5==1:elev=rng.uniform(-15,20)
        roll=rng.uniform(-155,155) if j%4==3 else rng.uniform(-25,25)
        r=camera84(yaw,elev)
        a=np.radians(roll)
        r=r@np.float32([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])
        f=rng.uniform(1.8,5.5);u=rng.uniform(.54,.89)
        v=g.x@r
        t=np.float32([0.,0.,max(.75,.5*np.max(np.ptp(v[:,:2],axis=0))*f/u)])
        mid=rng.uniform(-1,1,2)*(1-u)*.65
        for _ in range(6):
            q=(v[:,:2]+t[:2])*f/(v[:,2:]+t[2:])
            lo=q.min(0);hi=q.max(0)
            t[:2]-=(.5*(lo+hi)-mid)*.84*t[2]/f
            t[2]=np.clip(t[2]*(.18+.82*(hi-lo).max()*.5/u),.64,14.)
        a=raster_scene84(g,r,t,f)
        histogram=np.bincount(a.ids.ravel(),minlength=g.count+1)
        options=suitable[histogram[suitable]>=54]
        if not len(options):continue
        n=int(rng.choice(options))
        b=raster_scene84(g,r,t,f,[n])
        if np.count_nonzero(b.ids)<320:continue
        seed=int(rng.integers(1,2**30))
        fn=(lambda fr:optics32(g,fr,seed))if j%2==1 else (lambda fr:lighting37(g,r,t,None,fr.face,seed))
        quality=int(rng.integers(64,97))
        x=jpg37(fn(a),quality);y=jpg37(fn(b),quality)
        mask=(a.ids==n)
        delta=(np.abs(x.astype('i2')-y.astype('i2')).max(2)>9)&mask
        if delta.sum()<max(22,.10*mask.sum()):continue
        return dict(images=np.stack([x,y]),ids=a.ids,observed=b.ids,mask=np.packbits(delta,axis=1),
            p=np.float32([*r.ravel(),*(.5*t[:2]*f/t[2]),.5*f/t[2],1./t[2]]),slot=n,
            occurrence=int(np.where(g.added==n)[0][0]),degrees=np.float32([yaw,elev,roll]))
    return None
def test84(key):
    g=shape84(key);zone=zone84(key)
    out=B/zone/(key+'.npz')
    n=10 if zone=='train'else (6 if zone=='dev'else 5)
    if not out.exists():
        index=stages84().index(key)
        units=[build84(g,np.random.default_rng(851731+index*111+j*5),j) for j in range(n)]
        units=[v for v in units if v is not None]
        data={k:np.stack([a[k]for a in units])for k in units[0]} if units else dict(slot=np.empty(0,'i'))
        save82(out,data)
    with np.load(out,allow_pickle=False)as d:
        return dict(key=key,count=len(d['slot']),checksum=filehash(out))
def inputs84(z):
    assert z in ZONES
    if z in ('hold','external'):assert (M/'phone-locked.json').exists()
    table=rd(B/(z+'.json'))
    for r in table['items']:
        if r['count']==0:continue
        path=B/z/(r['key']+'.npz')
        assert filehash(path)==r['checksum']and zone84(r['key'])==z
        with np.load(path,allow_pickle=False) as d:
            for j,frames in enumerate(d['images']):yield r['key'],j,frames
def truth84(z):
    if z in ('hold','external'):assert (M/('phone-predictions-'+z+'.json')).exists()
    for r in rd(B/(z+'.json'))['items']:
        if r['count']==0:continue
        path=B/z/(r['key']+'.npz')
        assert filehash(path)==r['checksum']
        with np.load(path,allow_pickle=False) as d:
            vals={k:d[k]for k in d.files if k!='images'}
        for j in range(r['count']):yield r['key'],j,NS(**{k:v[j]for k,v in vals.items()})
def go84():
    init82()
    config=dict(code=src('bench84','atlas84'),scope='Nominal and one actual removal render; simulated. Truck hold and development steps excluded from training. Helicopter roles disjoint by phase. Entire car and comet galleries excluded from student fit for transfer checks. Do not interpret as real accuracy.',
          partition={z:[k for k in stages84() if zone84(k)==z]for z in ZONES})
    json84(B/'protocol.json',config)
    with ProcessPoolExecutor(3,initializer=init82)as pool:
        for z in ('dev','train','hold','external'):
            rows=list(pool.map(test84,config['partition'][z]))
            json84(B/(z+'.json'),dict(protocol=filehash(B/'protocol.json'),items=rows))
            print(z,'stages',sum(d['count']>0 for d in rows),'of',len(rows),'pairs',sum(d['count']for d in rows),flush=True)
if __name__=='__main__':go84()

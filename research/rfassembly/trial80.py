"""Trial of the opt-in 31146 inspector. New synthetic camera pairs, no fitting and no test metadata in requests."""
from source67 import *
from draw32 import raster32
from sequence37 import lighting37,jpg37
from books37 import model37,book37
from query37 import initialize37
from test79 import Local47,chosen47,threading,preview72,exchange47,join47,redirect_stdout,redirect_stderr
H=P/'v80/31146'
def settings():
    return dict(seed=80122113,source='31146 manual geometry, synthetic pairs, 384 pixels, identical camera and light. No public or personal images.',
        stages='All 96 stages. Exclude only single-piece assemblies or no visible new part after 6 poses. Choose one new, visible part uniformly (at least 24 pixels).',
        request='This stage only. Original plus another request including corrected pair for every 12th index. No slot, camera or error type sent.',
        metric='Wrong alarms, nominal slot, point in visible removed pixels, correction tracked. No automatic approval.',
        code=src('trial80','parts79','inspect47','source67','books37','sequence37','draw32','guide41'),
        frozen=filehash(P/'v39/model/checkpoints.json'),book=filehash(P/'v37/manual.json'))
def create(g,i):
    if g.count<=1:return None
    for k in range(6):
        seed=80122113+i*100+k
        rng=np.random.default_rng(seed)
        r,t,f=camera(g,rng,i+k)
        base=raster32(g,r,t,f)
        area=np.bincount(base.ids.ravel(),minlength=g.count+1)
        opts=[int(n)for n in g.added if area[n]>=24]
        if not opts:continue
        slot=int(rng.choice(opts))
        missing=raster32(g,r,t,f,omit=[slot])
        jpg=int(rng.integers(78,97))
        pair=np.stack([jpg37(lighting37(g,r,t,None,m.face,seed+75938),jpg)for m in (missing,base)])
        if np.array_equal(pair[0],pair[1]):continue
        return pair,slot,base.ids==slot
    return None
def clean(r):
    out={}
    for k in ('first','again'):
        one=dict(r[k]);ref=one.pop('reference')
        one['overlay']=bool(ref['available']);out[k]=one
    return dict(**out,focus=r['focus'],recheck=r['recheck'])
def run():
    initialize37();save(H/'protocol.json',settings())
    stages=book37('build');assert len(stages)==96
    records={};tic=time.perf_counter()
    with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):e=chosen47()
    with Local47(e,preview=preview72)as s:
        loop=threading.Thread(target=s.serve_forever,daemon=True)
        loop.start()
        try:
            for i,name in enumerate(stages):
                record=H/'output'/(name+'.json')
                if not record.exists():
                    g=model37(name);data=create(g,i)
                    if data is None:save(record,dict(evaluated=False,stage=name))
                    else:
                        rgb,j,mask=data
                        archive(H/'target'/(name+'.npz'),slot=np.int32(j),removed=mask,images=rgb)
                        raw=[cv2.imencode('.png',a[:,:,::-1])[1].tobytes() for a in rgb]
                        changes={'X-Stage':name,'X-Scope':'last','X-Review':'parts'}
                        result=exchange47(s,body=join47(raw[0],b'',raw[1]),patch=changes)
                        assert result['target']==name and not result['automatic']
                        paired=(i%12==1)
                        if paired:
                            single=exchange47(s,body=join47(raw[0]),patch=changes)
                            assert result['first']==single['first']
                        save(record,dict(evaluated=True,stage=name,paired=paired,**clean(result)))
                records[name]=filehash(record)
                if i%6==0:print(i+1,name,round(time.perf_counter()-tic),'s',flush=True)
        finally:s.shutdown();loop.join(5)
    save(H/'sealed.json',dict(frozen=filehash(H/'protocol.json'),results=records))
def grade():
    fixed=rd(H/'sealed.json')
    assert rd(H/'protocol.json')==settings()and fixed['frozen']==filehash(H/'protocol.json')
    idx=rd(P/'v41/index.json')
    rows=[]
    for name,h in fixed['results'].items():
        p=H/'output'/(name+'.json');assert h==filehash(p)
        res=rd(p)
        if not res['evaluated']:continue
        with np.load(H/'target'/(name+'.npz'))as q:
            slot=int(q['slot']);mask=q['removed'];area=int(mask.sum())
            code=idx['stages'][name]['slots'][slot-1]
            info=idx['pieces'][code]
            v=res['first'];w=res['again']
            pos=v['point']
            correct=v['suggested']==code
            inside=bool(pos and mask[int(384*pos[1]),int(384*pos[0])])
            clear=bool(correct and res['recheck']=='SIGNAL_CLEARED_ONLY')
            rows.append(dict(stage=name,slot=code,area=area,part=info['design'],error=v['status'],normal=w['status'],
                correct=correct,inside=inside,both=correct and inside,clear=clear,checked=res['paired'],
                move=bool(info['animation'])and correct,overlay=correct and v['overlay'],recheck=res['recheck']))
    report={}
    for name,g in [('all',rows),('small',[r for r in rows if r['area']<160]),('large',[r for r in rows if r['area']>=160])]:
        report[name]=dict(n=len(g),prior=dict(Counter(r['error']for r in g)),after=dict(Counter(r['normal']for r in g)),**{k:sum(int(q[k])for q in g)for k in ['correct','inside','both','clear','checked','move','overlay']})
    save(H/'results.json',dict(summary=report,rows=rows))
    print(report,flush=True)
if __name__=='__main__':run();grade()

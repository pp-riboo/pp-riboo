"""Does an additional photo along the existing *model-proposed* view help? No retuning, no manual ROI.
Keep the single-shot outcome whenever it already generated a visible warning. Otherwise use one recapture.
"""
from trial80 import *
from view40 import VIEWS40,camera40
Q=H/'rephoto'
def policy():
    return dict(seed=8078009,initial=filehash(H/'protocol.json'),
        request='Only when no part was signalled, take one more view using unmodified orient41 on the same prediction, never the held-out slot. Normal images use a prediction with no target supplied. Both views independently checked. Keep first warning. Same object under independent lighting. Not an automatic approval.',
        camera='Up to 6 degree yaw, 5 degree elevation, 4 degree roll error. Fill 0.70 to 0.89, focal 1.7 to 3.8. No reroll for poor visibility. No selection on results.',
        model=filehash(P/'v39/model/checkpoints.json'),code=src('rephoto80','trial80','parts79','inspect47','target41','view40'))
def inputs(g,seed,choice,j):
    rng=np.random.default_rng(seed)
    a,h=VIEWS40[choice]
    r,t,f=camera40(g,a+rng.uniform(-6,6),h+rng.uniform(-5,5),rng.uniform(-4,4),rng.uniform(1.7,3.8),rng.uniform(.70,.89))
    full=raster32(g,r,t,f)
    pose=raster32(g,r,t,f,omit=[j])if j else full
    pix=jpg37(lighting37(g,r,t,None,pose.face,seed+7),int(rng.integers(78,97)))
    return pix,full.ids==j if j else np.zeros((384,384),bool)
def encode80(rgb):return cv2.imencode('.png',rgb[:,:,::-1])[1].tobytes()
def planone(s,name,i):
    base=rd(H/'output'/(name+'.json'))
    if not base['evaluated']:return dict(evaluated=False)
    settings={'X-Stage':name,'X-Review':'parts','X-Scope':'last'}
    def feed(pixels):
        out=exchange47(s,body=join47(encode80(pixels)),patch=settings)
        assert not out['automatic']and not out['first']['automatic']
        r=dict(out['first']);r.pop('reference')
        return r
    g=model37(name);memo={}
    with np.load(H/'target'/(name+'.npz'))as t:
        for k in ['first','again']:
            initial=base[k].copy()
            if initial.get('tracked'):
                # A corrected recheck may have been scored conditionally. Remove that information in the normal control.
                unique=feed(t['images'][1])
                assert initial['suggested']==unique['suggested'] and initial['point']==unique['point']
                initial=unique
            if initial['suggested']:
                memo[k]=dict(used=False,out=initial)
                continue
            number=initial['view']
            assert 0<=number<len(VIEWS40)
            # This simulator alone knows which slot to omit. The selected view has already been fixed.
            pixels,mask=inputs(g,8078009+i*67,number,int(t['slot'])if k=='first'else 0)
            archive(Q/'targets'/(name+'-'+k+'.npz'),image=pixels,mask=mask)
            memo[k]=dict(used=True,proposal=number,out=feed(pixels))
    return dict(evaluated=True,**memo)
def trial():
    initialize37();save(Q/'protocol.json',policy())
    tic=time.perf_counter()
    with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):e=chosen47()
    stages=book37('build')
    outputs={}
    with Local47(e,preview=preview72)as s:
        thread=threading.Thread(target=s.serve_forever,daemon=True);thread.start()
        try:
            for i,name in enumerate(stages):
                if not (H/'output'/(name+'.json')).exists():break
                f=Q/'claims'/(name+'.json')
                if not f.exists():save(f,planone(s,name,i))
                outputs[name]=filehash(f)
                if i%10==0:print(i+1,name,round(time.perf_counter()-tic),'s',flush=True)
        finally:s.shutdown();thread.join(5)
    if len(outputs)!=96 or not (H/'sealed.json').exists():print('resume',len(outputs));return False
    save(Q/'sealed.json',dict(protocol=filehash(Q/'protocol.json'),initial=filehash(H/'sealed.json'),claims=outputs))
    return True
def score():
    sealed=rd(Q/'sealed.json');assert rd(Q/'protocol.json')==policy()
    assert sealed['protocol']==filehash(Q/'protocol.json') and sealed['initial']==filehash(H/'sealed.json')
    output=[]
    for r in rd(H/'results.json')['rows']:
        name=r['stage'];f=Q/'claims'/(name+'.json');assert filehash(f)==sealed['claims'][name]
        v=rd(f);a=v['first'];b=v['again']
        used=a['used'];correct=a['out']['suggested']==r['slot']
        pos=a['out']['point']
        if used:
            with np.load(Q/'targets'/(name+'-first.npz'))as t:
                area=int(t['mask'].sum());hit=bool(pos and t['mask'][int(pos[1]*384),int(pos[0]*384)])
        else:area=r['area'];hit=r['inside']
        output.append(dict(stage=name,area0=r['area'],area2=area,extra=used,extra_normal=b['used'],
           exact0=r['correct'],exact1=correct,hit0=r['inside'],hit1=hit,all0=r['both'],all1=hit and correct,
           false0=r['normal']=='REVIEW_PART',false1=b['out']['status']=='REVIEW_PART',
           wrong0=r['error']=='REVIEW_PART'and not r['correct'],wrong1=bool(a['out']['suggested'])and not correct))
    report={}
    for k,rr in [('all',output),('small',[r for r in output if r['area0']<160]),('large',[r for r in output if r['area0']>=160])]:
        report[k]=dict(n=len(rr),gained=sum(x['area2']>x['area0']for x in rr),**{col:sum(x[col]for x in rr)for col in output[0] if col not in ('stage','area0','area2')})
    save(Q/'measure.json',dict(summary=report,rows=output));print(report,flush=True)
if __name__=='__main__' and trial():score()

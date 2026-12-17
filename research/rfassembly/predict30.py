"""Make camera hypotheses with contour-based refinement. This module never reads ground-truth masks or poses."""
from fitline30 import *
from pilot29 import checklock29,COARSE29,OBS29
FITROOT30=S30/'ribbons'
FIXED30=S30/'selected.json'
def rules30():
    return dict(settings=FINE30,program=codes24('predict30 ribbon30 fitline30 geometry29 pilot29 observe28'),
         camera=sha09(COARSE29/'dev.json'),observations=sha09(OBS29/'dev.json'),
         details='All RGB observations, reference surface without color or part labels. Up to 4 camera hypotheses with 9 iterations. Keep corrections only when geometric consistency with the same observed image improves. No test metadata. No auto-approval.')
def save30(p,data,base=S30):
    assert p.resolve()==p and p.is_relative_to(base)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.is_file():
        with p.open('xb')as f:np.savez_compressed(f,**data)
    with np.load(p,allow_pickle=False)as z:
        assert set(z.files)==set(data)
        for key,v in data.items():assert np.array_equal(v,z[key])and np.isfinite(v).all()
    return sha09(p)
def load30(p,h):
    assert sha09(p)==h
    with np.load(p,allow_pickle=False)as v:return dict(v)
def combine30(coarse,refined):
    n=refined['rot'].shape[1]
    initial=coarse['score'][:,:n]
    updated=refined['signals'][:,:,0]
    return dict(selected=updated+.40*initial,boundary=updated,rough=initial,first=np.broadcast_to(np.arange(n)[None,:]*-1.,initial.shape))
def propose30(z):
    assert z in ('dev','audit')
    cv2.setNumThreads(1)
    checklock29(z)
    recipe=FITROOT30/'design.json'
    if z=='audit':
        assert read09(FIXED30)['rules']==sha09(recipe)
    frozen_file(recipe,rules30())
    paths={};start=perf_counter()
    for j,n in enumerate(roots29(z)):
        file=FITROOT30/z/(n+'.npz');header=file.with_suffix('.json')
        if not header.is_file():
            obs=observation29(z,n);candidate=initial_read29(z,n)
            frames=square_camera29(z,n)
            g=world29(n)
            table=partial30(g,frames,obs,candidate)
            assert len(table['rot'])==len(frames)
            for label,v in combine30(candidate,table).items():table['score_'+label]=v
            target=save30(file,table)
            frozen_file(header,dict(file=target,settings=sha09(recipe),old=sha09(COARSE29/z/(n+'.json')),frames=len(frames)))
        meta=read09(header)
        assert meta['file']==sha09(file)and meta['settings']==sha09(recipe)
        paths[n]=sha09(header)
        print(z,'RGB refinement',j+1,'of',len(roots29(z)),meta['frames'],'views',round(perf_counter()-start,1),'seconds',flush=True)
    frozen_file(FITROOT30/(z+'.json'),dict(inputs=sha09(COARSE29/(z+'.json')),files=paths,rule=sha09(recipe)))
def outputs30(z,n):
    checklock29(z)
    mark=FITROOT30/(z+'.json');index=read09(mark)
    recipe=FITROOT30/'design.json';assert read09(recipe)==rules30()
    m=FITROOT30/z/(n+'.json')
    assert sha09(m)==index['files'][n]and index['rule']==sha09(recipe)
    assert read09(m)['old']==sha09(COARSE29/z/(n+'.json'))
    return load30(m.with_suffix('.npz'),read09(m)['file'])
def sort30(table,method='selected'):
    score=table['score_'+method]
    ix=np.argsort(-score,axis=1,kind='stable')
    rows=np.arange(len(ix))[:,None]
    return NS(order=ix,score=score[rows,ix],rot=table['rot'][rows,ix],t=table['t'][rows,ix],signals=table['signals'][rows,ix],
              before=table['before_signals'][rows,ix],step=table['step'][rows,ix])
if __name__=='__main__':
    for s in sys.argv[1:]:propose30(s)

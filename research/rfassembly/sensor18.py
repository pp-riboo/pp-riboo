"""Physical pose quality needs a viewing-ray correction. Virtual coordinates remain only for virtual renders."""
from targets18 import *
RAY18=S18/'camera'
def lens18(rec,x):
    n=len(rec['pose'])
    a=rec['scene'][:,[0,0,5,5,7,7,0,0]].astype('f')/255.
    assert a.shape==(n,8,96,96)
    result=ranged15(x,K15(),rec['pose'].reshape(-1,6),a.reshape(-1,96,96),read09(CHOICE15)['chosen'])
    return {k:v.reshape(n,8,*v.shape[1:])for k,v in result.items()}
def coach18(src,ledger):
    rel=ledger['rot']*FLIP15
    angle=np.degrees(np.arccos(np.clip(.5*((rel*src['orientation'][:,None]).sum((2,3))-1.),-1.,1.)))
    obs=ledger['map']>.5;gt=src['truth'][:,None]>=128
    iou=(obs & gt).sum((2,3))/(obs|gt).sum((2,3)).clip(min=1)
    ok=(angle<15.)&(iou>=.75)
    value=.32*np.exp(-(angle/22.)**1.2)+.28*iou+.15*(angle<15)+.25*ok
    return dict(angle=angle.astype('f'),iou=iou.astype('f'),yes=ok.astype('f'),value=value.astype('f'),tag=src['tags'],color=src['color'],edited=src['modified'])
def rule18():
    return dict(source=sha09(A/'sensor18.py'),targets=sha09(A/'targets18.py'),raw=sha09(TEACH18/'design.json'),lens=sha09(CHOICE15),virtual=sha09(S18/'ceilings.json'),
              scope='Use the same perspective solver when supervising camera matches from real training exposures. OMR supervision compares virtual rotations because shapes were already centered at synthesis, not via an actual camera. No correction applied to any image labels. No training label is included in an inference packet.')
def scorepath18(split,i):
    assert split in ['dev','train']
    return RAY18/split/f'{i:03}.npz'
def teacher18(split,i):
    path=scorepath18(split,i)
    q=read09(path.with_suffix('.json'))
    assert q==dict(setting=sha09(RAY18/'rule.json'),data=sha09(cache18(split,i)),reference=sha09(source18(split,i)),file=sha09(path))
    return unpack18(path)
def teach18(split):
    assert not LOCK18.exists()
    frozen_file(RAY18/'rule.json',rule18())
    labels=[];fits=[];since=perf_counter();files=[]
    for i,(domain,n)in enumerate(entities15(split)):
        p=cache18(split,i);stamp=p.with_suffix('.json')
        if not stamp.is_file():
            print('available through',i,flush=True);return
        raw=read09(stamp)
        assert raw['source']==sha09(CAMP18/(split+'.json'))and raw['setting']==sha09(TEACH18/'design.json')and raw['record']==sha09(p)
        path=scorepath18(split,i);path.parent.mkdir(exist_ok=True)
        if not path.with_suffix('.json').exists():
            src=learn18(split,i);r=unpack18(p)
            assert np.array_equal(r['rgb'],src['rgb'])
            if domain=='scan':q=coach18(src,lens18(r,footprint15(mesh15(split,i))))
            else:q=angles18(src,r)
            assert np.isfinite(q['value']).all()
            if path.exists():
                old=unpack18(path)
                for k,v in q.items():assert np.array_equal(v,old[k])
            else:
                with path.open('xb')as f:np.savez(f,**q)
            frozen_file(path.with_suffix('.json'),dict(setting=sha09(RAY18/'rule.json'),data=sha09(p),reference=sha09(source18(split,i)),file=sha09(path)))
        with np.load(p,allow_pickle=False)as vals:fits.append(vals['fit'])
        files.append(sha09(path.with_suffix('.json')))
        labels.append(teacher18(split,i))
        if domain=='scan' or (i+1)%100==0:print('projections',split,i+1,'sec',round(perf_counter()-since,1),flush=True)
    q=benchmark18(joined18(labels),np.concatenate(fits))
    for k,d in q.items():print(k,round(d['utility'],3),*[d['metrics'][s]['selected']for s in ('photo','phone_cover','paint','neutral')],flush=True)
    frozen_file(RAY18/(split+'.json'),dict(source=sha09(TEACH18/(split+'.json')),rule=sha09(RAY18/'rule.json'),labels=files,quality=q))
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    for split in sys.argv[1:]:teach18(split)

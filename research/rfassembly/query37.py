"""Full-manual retrieval. No manual step input. For the historical comparison only preprocessed crops are accepted.
All RGB pixels, embeddings and mappings to prior anonymous keys remain in memory.
"""
from choose37 import *
from source10 import R
from PIL import Image
import re,json
def readchoice37():
    # File round-trips serialize the frozen tuple of model names as an array.
    # Compare every field as JSON, including the unmodified script fingerprints.
    f=read09(LOCK37)
    assert f['algorithm']==json.loads(json.dumps(plan37(),allow_nan=False))
    expected=max(PLANS37,key=lambda k:(f['results'][k]['first'],f['results'][k]['three'],min(f['results'][k]['camera'])))
    assert expected==f['selected'] and f['approval'] is False
    return expected,f['results'][expected]['gap']
PRIVATE37=S37/'past'
RETRO37=PRIVATE37/'schedule.json'
OUTPUT37=PRIVATE37/'predictions.json'
RULEQUERY37=dict(order='Sort by in-memory digest on RGB letterboxes. Pass only raw RGB into the search. Do not write pixels, appearance fields, keys, dates, direct hashes or absolute paths.',
     input='145 pre-existing anonymised historical 31146 crops of single products. No direct access to a ZIP, downloads folder, phone, network, score file or label during ranking. Evaluate only after search is locked. No use as new unseen photos.')
def initialize37():
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
def querydesign37():
    name,gap=readchoice37()
    return dict(code=codes24('query37 choose37 neighbors37 reader37 focus37'),design=sha09(LOCK37),manual=sha09(INDEX37),
            method=name,margin=gap,privacy=RULEQUERY37)
def earlier37(return_keys=False):
    # The original crop folder is a research derivative. Check each name *before* reading.
    rows=[];all_names=set()
    for base,pattern,total in [(R/'truck_real_v60/private',r'n[0-9]{3}[.]png',95),
                     (R/'truck_real_v59/private/photos',r's[0-9]{2}-c[0-9]+-v[0-9]+[.]png',50)]:
        assert base.resolve()==base and base.is_dir()
        files=[x for x in base.glob('*.png')if re.fullmatch(pattern,x.name)]
        assert len(files)==total
        for p in files:
            assert p.resolve()==p and p.is_file()and not p.is_symlink()and p.stem not in all_names
            with Image.open(p,formats=['PNG'])as im:
                assert 0<im.height<=720 and 0<im.width<=720 and not im.info and not im.getexif()and im.mode=='RGB'
                rgb=canvas28(np.asarray(im))[0]
            key=hashlib.sha256(rgb.tobytes()).digest()
            rows.append((key,p.stem,rgb));all_names.add(p.stem)
    assert len(rows)==145
    rows.sort(key=lambda r:r[0])
    if return_keys:
        assert OUTPUT37.is_file()and read09(OUTPUT37)['rule']==sha09(RETRO37)
        return [r[1]for r in rows]
    return np.stack([r[2]for r in rows])
def sweep37(z,pics,obs,quiet=True):
    tic=perf_counter();rows=[]
    for i,key in enumerate(book37(z)):
        rows.append(rough36(model37(key),pics,obs,PRE37))
        if not quiet and (i==0 or (i+1)%16==0):print('3D search',i+1,'/',len(book37(z)),int(perf_counter()-tic),'s',flush=True)
    return expand37(rows)
def check37(z,pics,obs,base,quiet=True):
    tic=perf_counter()
    indices=rank37(base);entries=[]
    for j,stage in enumerate(book37(z)):
        use=np.where((indices==j).any(1))[0]
        if len(use):entries.append((j,solve_entry37(stage,pics,obs,base,j,use)))
    memo=stack37(indices,entries)
    if not quiet:print('local matching finished',int(perf_counter()-tic),'s',flush=True)
    rel,candidates=top37(memo);records=[]
    for i,stage in enumerate(book37(z)):
        x,y=np.where(candidates==i)
        if len(x):
            row=tight37(model37(stage),x,y,rel,memo,pics,obs)
            records.append((i,dict(**row,indices=x,orders=y)))
        if not quiet and (i+1)%20==0:print('focused candidates',i+1,int(perf_counter()-tic),'s',flush=True)
    fitted=combine37(candidates,records)
    visited=np.argsort(candidates[:,0],kind='stable');parts=[]
    for i in visited:
        a=row37(z,pics[i],obs['combined'][i],memo['choice'][i],{k:v[i]for k,v in fitted.items()})
        parts.append(a)
    nearby={k:np.stack([r[k]for r in parts])[np.argsort(visited)]for k in parts[0]}
    return memo,fitted,nearby
def streams37(base,memo,fitted,nearby):
    values=ordered37(memo,fitted,nearby)
    streams=dict(geometry=base['score'][:,:,-1],color=base['score'][:,:,0],**values)
    return streams
def store37(streams):
    data={}
    for name,s in streams.items():
        order,gap=sort37(s)
        data[name+'_order']=order.copy()
        data[name+'_gap']=gap.copy()
        data[name+'_top']=s.max(1).copy()
    return data
def predict37(z,pics,engine=None,quiet=True):
    assert pics.ndim==4 and pics.dtype==np.uint8 and pics.shape[1:]==(384,384,3)
    readchoice37();initialize37()
    obs=see37(pics,engine)
    base=sweep37(z,pics,obs,quiet)
    memo,fitted,nearby=check37(z,pics,obs,base,quiet)
    res=streams37(base,memo,fitted,nearby)
    return NS(scores=res,base=base,memo=memo,fitted=fitted,nearby=nearby,obs=obs)
def prior37():
    frozen_file(RETRO37,querydesign37())
    if OUTPUT37.exists():
        predictions37();print('existing historical predictions checked',flush=True);return
    tic=perf_counter()
    photos=earlier37()
    print('blind historical',len(photos),'inputs, candidate count',len(book37('build')),flush=True)
    q=predict37('build',photos,quiet=False)
    result=store37(q.scores)
    digest=save30(PRIVATE37/'scores.npz',result,S37)
    frozen_file(OUTPUT37,dict(rule=sha09(RETRO37),forecasts=digest,n=len(photos)))
    print('historical forecasts fixed',len(photos),int(perf_counter()-tic),'s',flush=True)
def predictions37():
    data=read09(OUTPUT37)
    assert data['rule']==sha09(RETRO37)and read09(RETRO37)==querydesign37()
    return load30(PRIVATE37/'scores.npz',data['forecasts'])
def check_crops37():
    q=earlier37()
    print('historical hygiene check',q.shape,len(set(hashlib.md5(a.tobytes()).hexdigest()for a in q)),'distinct',flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='check':check_crops37()
        elif cmd=='past':prior37()
        else:raise ValueError('not a supported trial')

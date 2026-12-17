"""Cache research crops per product. Only training labels are retained here. No private photos."""
from crops35 import *
import zipfile,io
REGIONS35=S35/'regions'
RECORD35=REGIONS35/'form.json'
def pack35():
    assert extra_rule35()==read09(DETAIL35)and focus_rule35()==read09(RECIPE35)
    assert read09(PEELTEST35)['compiler']==sha09(BUILD35)and read09(PEELTEST35)['code']==codes24('peeling35 geometry29 ribbon30')
    return dict(settings=REGION35,form=sha09(DETAIL35),focus=sha09(RECIPE35),peel=sha09(PEELTEST35),model=sha09(RESULT28),
       code=codes24('regions35 crops35 peeling35 refocus35 extra35 observe28 predict30'))
def regionfile35(z,i,style):
    return REGIONS35/z/(str(i)+'_'+style+'.npz')
def origin_region35(z,i):
    return asset35(i).with_suffix('.json')if z=='extra'else paths35(z,i).with_suffix('.json')
def write_regions35(f,d):
    assert f.resolve()==f and f.is_relative_to(REGIONS35)
    f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        with zipfile.ZipFile(f,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as archive:
            for k,v in d.items():
                a=io.BytesIO();np.save(a,v,allow_pickle=False)
                archive.writestr(k+'.npy',a.getvalue())
    with np.load(f,allow_pickle=False)as q:
        assert set(q.files)==set(d)and all(np.array_equal(q[key],v)for key,v in d.items())
    return sha09(f)
def region_after35(z,i,style):
    f=regionfile35(z,i,style)
    d=read09(f.with_suffix('.json'))
    assert d['method']==sha09(RECORD35)and d['input']==sha09(origin_region35(z,i))
    a=load30(f,d['hash'])
    assert ('gold'in a)==(z in ('train','extra'))
    return a
def collection35(z):
    return [ (i,kind)for i in scenes35('train'if z=='extra'else z)for kind in (['color']if z in ('extra','train')else kinds34(z,i)) ]
def regions35(z,partial):
    assert z in ('dev','extra','train','next','bird','unicorn')
    if z in ('next',):assert (S35/'published.json').is_file()
    seed25(SEED29)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    frozen_file(RECORD35,pack35())
    model=latest28()if z in ('dev','extra','next')else None
    registry={};stats=Counter();tic=perf_counter();keys=collection35(z)
    for idx,(i,style)in enumerate(keys):
        source=origin_region35(z,i)
        if partial and not source.exists():break
        f=regionfile35(z,i,style);file=f.with_suffix('.json')
        if not file.exists():
            q=buildcrop35(z,i,model,style)
            train=z in ('train','extra')
            assert train==('gold'in q)
            count={'photos':len(q['lengths']),'sites':len(q['box']),'small':int(np.sum(q['area']<=256))}
            if train:count.update(positive=int(q['positive'].sum()),use=int(np.sum(q['weight']>0)),small_pos=int(np.sum((q['area']<=256)&(q['positive']>0))))
            h=write_regions35(f,q)
            frozen_file(file,dict(input=sha09(source),method=sha09(RECORD35),hash=h,ledger=count))
        note=read09(file)
        assert note['method']==sha09(RECORD35)and note['input']==sha09(source)and note['hash']==sha09(f)
        registry[f.stem]=sha09(file)
        stats.update(note['ledger'])
        if idx==0 or (idx+1)%24==0:print(z,'files',idx+1,'of',len(keys),'sites',stats['sites'],int(perf_counter()-tic),'s',flush=True)
    if len(registry)==len(keys):
        frozen_file(REGIONS35/(z+'.json'),dict(images=registry,summary=dict(stats),setup=sha09(RECORD35)))
    print('regions',z,len(registry),dict(stats),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:regions35(k.split(':')[0],':'in k)

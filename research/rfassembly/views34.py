"""Forecast preparation with no access to the evaluation instance masks or pair indices."""
from maps33 import *
S34=P/'v34'
VIEWS34=S34/'views'
RENDER34=VIEWS34/'configuration.json'
CONTROL34=dict(keep=3,field='Rank initial focal/rotation hypotheses with and without the nominal surface colors. Retain three. Attach neither ground truth nor focal metadata to the comparator.',
    precision='Old 384x384 queries and new 384x384 CAD pairs. Each 192x192 sample is the center of the corresponding 2x2 square. Reference is rendered independently.')
def config34():
    assert read09(RULE33)==plans33()and read09(POSE32)==settings32()
    return dict(control=CONTROL34,source=sha09(RULE33),real=sha09(POSE32),
                programs=codes24('views34 cameras33 maps33 pose32 draw32 geometry29 ribbon30'))
def camera_keys34(q,k,known):
    quality=q['quality']
    if not known:quality=quality-CAM32['color_weight']*q['color']
    # Independent reordering of all the same physical cameras, not a change in estimated poses.
    rank=np.argsort(-quality,axis=1,kind='stable')[:,:k]
    rows=np.arange(len(rank))[:,None]
    sample={name:q[name][rows,rank]for name in ('rot','t','focal','rank','signals','color','initial')}
    sample.update(original=rank,quality=quality[rows,rank])
    return sample
def compose34(g,q,style):
    assert style in ('color','plain')
    keep=CONTROL34['keep']
    a=camera_keys34(q,keep,style=='color')
    collected=[]
    for j in range(len(a['rot'])):
        subset=[]
        for i in range(keep):
            u=fields33(g,a['rot'][j,i],a['t'][j,i],a['focal'][j,i])
            if style=='plain':u[:,:,3:6]=0
            subset.append(u)
        collected.append(np.stack(subset))
    return dict(**a,features=np.stack(collected))
def known34(n):return n not in FAMILIES12[:4]
def lesson34(z):
    if z in ('dev','next'):return list(range(len(reserve25()[z])))
    return SPLITS32[z] if z=='history'else SPLITS32[{'bird':'train','unicorn':'dev'}[z]]
def views34(z,i):
    if z in ('dev','next'):
        q=readcam33(z,i)
        g=assembly32(reserve25()[z][i])
        return g,q,public32(z,i)
    else:
        region={'history':'history','bird':'train','unicorn':'dev'}[z]
        q=real_read32(region,i,['rot','t','focal','signals','initial','quality','color','rank'])
        g=geom32(i)
        return g,q,real_frames32(i)
def source34(z):
    if z in ('dev','next'):return sha09(CAMS33/(z+'.json'))
    role={'history':'history','bird':'train','unicorn':'dev'}[z]
    return sha09(REAL32/(role+'.json'))
def kinds34(z,i):
    if z=='history':return ['color']if known34(i)else['plain']
    return ['plain','color']
def folders34(z,key,how):
    return VIEWS34/z/(str(key)+'-'+how+'.npz')
def shoot34(z):
    assert z in ('history','bird','unicorn','dev','next')
    if z=='next':assert (S32/'allow-held-out.json').is_file()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(RENDER34,config34())
    digest=source34(z)
    tic=perf_counter();collection={};total=0
    for ix,i in enumerate(lesson34(z)):
        entry={};raw=None
        for how in kinds34(z,i):
            output=folders34(z,i,how);meta=output.with_suffix('.json')
            if not meta.exists():
                if raw is None:raw=views34(z,i)
                g,details,photos=raw
                assert len(photos)==len(details['rot'])
                block=compose34(g,details,how)
                photo=hashlib.sha256(np.stack(photos).tobytes()).hexdigest()
                filename=save30(output,block,S34)
                frozen_file(meta,dict(source=digest,program=sha09(RENDER34),hash=filename,images=photo,size=len(photos),mode=how))
            info=read09(meta)
            assert info['source']==digest and info['program']==sha09(RENDER34)and info['hash']==sha09(output)
            entry[how]=sha09(meta);total+=info['size']
        collection[str(i)]=entry
        if ix==0 or (ix+1)%8==0:print('prepared',z,ix+1,'/',len(lesson34(z)),total,'mode-views',int(perf_counter()-tic),'s',flush=True)
    frozen_file(VIEWS34/(z+'.json'),dict(setting=sha09(RENDER34),source=digest,files=collection))
    print('views saved',z,len(collection),total,flush=True)
def pull34(z,i,mode):
    index=read09(VIEWS34/(z+'.json'))
    assert index['setting']==sha09(RENDER34)and index['source']==source34(z)
    p=folders34(z,i,mode);meta=p.with_suffix('.json')
    assert index['files'][str(i)][mode]==sha09(meta)
    label=read09(meta)
    images=public32(z,i)if z in ('dev','next')else np.stack(real_frames32(i))
    assert hashlib.sha256(images.tobytes()).hexdigest()==label['images']
    return images,load30(p,label['hash'])
if __name__=='__main__':
    for z in sys.argv[1:]:shoot34(z)

"""Find one camera per anonymous RGB for development and the held-out products. Ignore the randomized pair order."""
from pose32 import *
from draw32 import COUNT32,BOOK32,public32,reserve25,PAIRS32,plan32
S33=P/'v33'
CAMS33=S33/'cameras'
RULE33=CAMS33/'recipe.json'
def plans33():
    assert read09(BOOK32)==plan32()and read09(POSE32)==settings32()
    return dict(scene=sha09(BOOK32),angles=sha09(POSE32),module=codes24('cameras33 pose32 draw32'),
        source='Only RGB and nominal geometry/color. Unknown lenses and surface appearance. A photo is never paired with a second view or a labelled pose during prediction.')
def shoot33(z):
    assert z in ('dev','next')
    if z=='next':assert (S32/'allow-held-out.json').is_file()
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(RULE33,plans33())
    subjects={};model=latest28();started=perf_counter()
    for i,row in enumerate(reserve25()[z]):
        f=CAMS33/z/('%03d.npz'%i);meta=f.with_suffix('.json')
        if not meta.is_file():
            g=assembly32(row)
            rgb=public32(z,i)
            obs=many28(model,rgb)
            a=guess29(g,obs,CAM32['base'])
            estimate=multilens32(g,rgb,obs,a)
            h=save30(f,dict(**estimate,zoom=obs['zoom'],box=obs['box'],stable=obs['stable']),S33)
            frozen_file(meta,dict(code=sha09(RULE33),hash=h,photo=hashlib.sha256(rgb.tobytes()).hexdigest(),reference=row['geometry']))
        q=read09(meta)
        assert q['code']==sha09(RULE33) and q['hash']==sha09(f)and q['reference']==row['geometry']
        subjects[str(i)]=sha09(meta)
        if i==0 or (i+1)%3==0:print(z,i+1,len(reserve25()[z]),'products',2*(i+1)*COUNT32[z],int(perf_counter()-started),'seconds',flush=True)
    frozen_file(CAMS33/(z+'.json'),dict(products=subjects,orig=sha09(PAIRS32/(z+'.json')),version=sha09(RULE33)))
def readcam33(z,i):
    assert z in ('dev','next')
    entry=read09(CAMS33/(z+'.json'))
    p=CAMS33/z/('%03d.json'%i)
    assert entry['version']==sha09(RULE33)and entry['products'][str(i)]==sha09(p)
    return load30(p.with_suffix('.npz'),read09(p)['hash'])
if __name__=='__main__':
    for d in sys.argv[1:]:shoot33(d)

"""Supply RF-DETR/DINOv2 surface predictions, nominal 3D and the two geometrical layers to the same local verifier.
Development and test cameras come from RGB estimates. The altered assembly never enters the reference path.
"""
from render39 import *
from expected38 import fit38,subset38
from surface38 import init38,details38,latest28
from observe28 import many28
from crops35 import packcrop35,poolcrop35,cropgrid35
from regions35 import RECORD35
from palette35 import colors35
import io,zipfile
BASE39=S39/'regions'
RULE39=BASE39/'schema.json'
PATCHES39=dict(target=48,view=384,exercised='For training only, apply the same perturbed nominal pose to both exposures. The detector sees the actual RGB and its RF/DINOv2 predictions. Regress altered evidence inside the intended location. Weight out non-visible targets, model a moved obstruction as coverage on its neighbor. Train a single general verifier with no known action or outcome features.',
  comparison='On validation and evaluation, estimate pose independently for each shuffled RGB, from the unedited expected assembly. No paired photographs, filenames, labels, part IDs, known camera or action are given to the network.')
def regionplan39():
    assert protocol39()==read09(CONFIG39)
    return dict(parameters=PATCHES39,pairs=sha09(CONFIG39),older=sha09(RECORD35),
          components=codes24('regions39 render39 expected38 surface38 crops35 peeling35 pilot29 pose32 refocus35 palette35'))
def teaching39(item,q,i):
    column=q.order[i];j=column//2
    info=q.rows[j];bad=column%2==1
    gap=np.unpackbits(q.delta[j],axis=1)>0
    occlusion=np.unpackbits(q.cover[j],axis=1)>0
    obstruction=np.unpackbits(q.blocked[j],axis=1)>0
    assert gap.sum()==info['signal']
    grid=cropgrid35(item['box'])
    x,y=grid.clip(0,383).astype('i').transpose(3,0,1,2)
    subject=item['pixels'][:,:,:,27]>0
    num=item['number'][:,None,None]
    slot=info['slot']
    focus=(num==slot)&bool(bad)
    present=(q.truth[j,y,x]==num)
    occluded=occlusion[y,x]|(bool(bad)&~focus&obstruction[y,x])
    # If a shifted part still covers its original position, supervise only the evidence of change.
    impacted=(np.ones_like(subject)if info['kind']=='missing'else gap[y,x])&focus
    labels=np.where(subject,np.where(occluded,3,np.where(present,np.where(impacted,2,1),4)),0).astype('u1')
    evidence=(labels==2).sum((1,2))
    active=focus[:,0,0]&(evidence>0)&info['measurable']
    confidence=np.ones(len(labels),'f');confidence[focus[:,0,0]&~active]=0.
    peak=evidence/(subject.sum((1,2))+.01)
    confidence[active]=.52+.48*np.minimum(1.,peak[active]/.15)
    assert int(active.sum())<=1 and not (not bad and (labels==2).any())
    return dict(gold=labels,positive=active.astype('u1'),weight=confidence)
def learned39(row,items,data,fields):
    g=assembly32(row);results=[]
    for j,rgb in enumerate(items):
        index=data.order[j]//2
        g.palette=data.ref_color[index];g.color=g.palette[g.owner]
        pose=[a[index]for a in [data.perturbed,data.moved,data.initial]]
        crop=packcrop35(g,rgb,fields[j],*pose)
        crop.update(teaching39(crop,data,j));results.append(crop)
    stacked=poolcrop35(results)
    stacked['paired']=np.argsort(data.order).reshape(-1,2)
    assert len(stacked['gold'])==len(stacked['pixels'])and np.all(np.isfinite(stacked['weight']))
    return stacked
def encode39(path,record):
    assert path.resolve()==path and path.is_relative_to(BASE39)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as handle:
            for key,val in record.items():
                f=io.BytesIO();np.save(f,val,allow_pickle=False);handle.writestr(key+'.npy',f.getvalue())
    with np.load(path,allow_pickle=False)as data:
        assert set(data.files)==set(record)
        for k,v in record.items():assert np.array_equal(data[k],v)
    return sha09(path)
def centers39(d,index=0):
    return BASE39/d/('%04d.npz'%index)
def create39(z):
    assert z in ['train','dev','test']
    if z=='test':assert EXAM39.is_file()
    init38();frozen_file(RULE39,regionplan39())
    start=perf_counter();model=latest28();registry={};counts=Counter()
    table=choices39()[z]
    source=sha09(FRAME39/(z+'.json'))
    for i,row in enumerate(table):
        target=centers39(z,i);report=target.with_suffix('.json')
        if not report.is_file():
            rgb=pictures39(z,i);obs=many28(model,rgb)
            pose_hash=None
            if z=='train':
                train=answers39(z,i)
                data=learned39(row,rgb,train,obs['combined'])
            else:
                g=assembly32(row)
                pose=fit38(g,rgb,obs)
                data=details38(g,rgb,obs['combined'],pose)
                assert 'gold'not in data and 'positive'not in data and 'weight'not in data and 'paired'not in data
                cam=BASE39/'pose'/z/('%04d.npz'%i)
                pose_hash=encode39(cam,pose)
            stats=dict(images=len(rgb),slots=len(data['area']),max_count=int(data['lengths'].max()),small=int((data['area']<256).sum()))
            if z=='train':stats.update(positive=int(data['positive'].sum()),usable=int((data['weight']>0.).sum()))
            checksum=encode39(target,data)
            frozen_file(report,dict(rule=sha09(RULE39),input=source,hash=checksum,camera=pose_hash,counts=stats))
        d=read09(report)
        assert d['input']==source and d['rule']==sha09(RULE39)and sha09(target)==d['hash']
        if z!='train':assert sha09(BASE39/'pose'/z/('%04d.npz'%i))==d['camera']
        counts.update({k:v for k,v in d['counts'].items()if k!='max_count'})
        counts['max_count']=max(counts['max_count'],d['counts']['max_count'])
        registry[str(i)]=sha09(report)
        if not i or(i+1)%(25 if z=='train'else 6)==0:print('projection',z,i+1,len(table),counts['slots'],'sites',int(perf_counter()-start),'s',flush=True)
    frozen_file(BASE39/(z+'.json'),dict(setup=sha09(RULE39),source=source,files=registry,counts=dict(counts)))
    print(z,dict(counts),int(perf_counter()-start),'s',flush=True)
def fetch39(z,i):
    p=centers39(z,i);q=p.with_suffix('.json')
    meta=read09(BASE39/(z+'.json'))
    assert sha09(q)==meta['files'][str(i)]and meta['setup']==sha09(RULE39)
    record=read09(q)
    a=load30(p,record['hash'])
    assert ('gold'in a)==('paired'in a)==(z=='train')
    return a
def cameras39(z,i):
    assert z in ['dev','test']
    note=centers39(z,i).with_suffix('.json')
    assert sha09(note)==read09(BASE39/(z+'.json'))['files'][str(i)]
    return load30(BASE39/'pose'/z/('%04d.npz'%i),read09(note)['camera'])
if __name__=='__main__':
    for z in sys.argv[1:]:create39(z)

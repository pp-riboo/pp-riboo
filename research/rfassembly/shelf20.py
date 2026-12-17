"""Isolate the research testing sets before generating any piece supervision."""
from bank12 import *
from source10 import A,R,P,sha09,read09,frozen_file
from manual19 import BODY19,guide19,STAGE19
from pathlib import Path
from collections import Counter,defaultdict
import re,json,hashlib
S20=P/'v20'
TASK20=read09(A/'protocol20.json')
SEED20=TASK20['seed']
SOURCES20=S20/'protocol.json'
FREEZE20=S20/'frozen.json'
BLIND20=S20/'forecasts.json'
TECH20=R/'brickognize_check58/inventory.json'
PLAN20=BODY19/'plan.json'
PHOTO20=BODY19/'photos.json'
OLD20=R/'parts_v47/manifest.json'
EXT20=BODY19/'public-expansion'
def numeric20(name):
    m=re.fullmatch(r'(\d+)[a-z]{0,3}',name)
    if not m:raise ValueError('not a part number')
    return m[1]
def identities20():
    meta=read09(TECH20)
    keys=sorted({q['name'].split('_')[0]for p in meta['files']for q in p['categories']})
    assert len(keys)==71 and all(numeric20(k)for k in keys)
    return keys
def uniform20():
    return sorted(read09(BODY19/'meshes.json')['parts'])
def physical20():
    # Only keep the old name-free input IDs in the new data ledger.
    photos=read09(PHOTO20);plan=read09(PLAN20)
    assert len(photos)==len(plan)==3017
    ids=uniform20();by=[]
    for field in ('session','pixel_sha256','id'):
        check=defaultdict(set)
        for r in photos:check[r[field]].add(r['split'])
        assert all(len(v)==1 for v in check.values())
    assert len(set(r['pixel_sha256']for r in photos))==3017
    assert all(r['part']in ids for r in photos)
    active={s:[r['id']for r in photos if r['split']==s]for s in ('train','dev','test')}
    assert list(map(len,active.values()))==[1342,610,1065]
    return active
def other20(known,tech):
    prior=np.sort([r['time']for r in read09(PLAN20)])
    candidates=[];conflict=Counter()
    excluded=set(map(numeric20,known+tech))
    for idx,r in enumerate(read09(OLD20)):
        if r['domain']!='photo'or r['split']not in ('dev','test'):continue
        part=r['part_id'];family=numeric20(part)
        if family in excluded:conflict['overlap']+=1;continue
        time=int(r['original_group'].split(':')[-1])
        if np.min(abs(time-prior))<=120000:conflict['within_two_minutes']+=1;continue
        try:local(part+'.dat')
        except (ValueError,KeyError):conflict['no_geometry']+=1;continue
        candidates.append((r['split'],part,time,idx))
    def slots(role):
        return [(k,part,ts,i)for k,part,ts,i in candidates if k==role]
    # Exclude neighbouring test exposures on the dev/test boundary as well.
    dev=slots('dev');test=[]
    for row in slots('test'):
        if any(abs(row[2]-d[2])<=120000 for d in dev):
            conflict['near_development']+=1;continue
        test.append(row)
    assert dev and test
    assert not {numeric20(r[1])for r in dev}&{numeric20(r[1])for r in test}
    return dict(dev=[r[-1]for r in dev],test=[r[-1]for r in test],excluded=dict(conflict))
def accepted20(k):
    try:
        vertices,faces=local(k+'.dat')
        return len(faces)>=18 and len(faces)<6800 and np.min(np.ptp(vertices,0))>2 and np.max(np.ptp(vertices,0))<420
    except (KeyError,ValueError,RecursionError,UnicodeError):return False
def sources20():
    base=uniform20();unknown=identities20();old=read09(OLD20)
    active=physical20()
    known=set(map(numeric20,base));bidden=set(map(numeric20,unknown))
    assert len(base)==87 and not known&bidden
    hold=other20(base,unknown);groups={}
    for s in ('dev','test'):groups[s]=sorted({old[j]['part_id']for j in hold[s]})
    forbidden=set(map(numeric20,base+unknown+groups['dev']+groups['test']))
    rows=read09(BK12)['members']['train']+segments()['train']
    assert len(rows)==240
    freq=Counter(p['design'][:-4]for v in rows for p in v['part'])
    clean=[k for k in freq if re.fullmatch(r'\d+[a-z]{0,2}',k)and numeric20(k)not in forbidden]
    order=sorted(clean,key=lambda k:(-min(freq[k],4),hashlib.sha256((str(SEED20)+k).encode()).hexdigest()))
    extra=[]
    for k in order:
        if numeric20(k)in forbidden or not accepted20(k):continue
        extra.append(k);forbidden.add(numeric20(k))
        if len(extra)==169:break
    assert len(extra)>=120
    actual={numeric20(s)for s in base+extra}
    assert not actual&bidden
    historic_overlap=len({numeric20(k)for k in freq if re.fullmatch(r'\d+[a-z]{0,3}',k)}&bidden)
    return dict(input=sha09(A/'protocol20.json'),code=sha09(A/'shelf20.py'),controller=sha09(A/'checks18.json'),library=sha09(LIB),
           archive=sha09(BK12),old=sha09(OLD20),private_crops=sha09(PHOTO20),source_plan=sha09(PLAN20),inventory=sha09(TECH20),
           supervised=base,other=sorted(extra),additional=groups,independent=unknown,control=hold,split=active,
           protocol='Training or selection cannot see the 71-design photos. Technic designs identified from the published answer vocabulary only. Hashes identify the exact old manifests. No unknown class appears among the training part identifiers.',
           prior_shapes_in_assembly_corpus=historic_overlap,prior='Some original RF pretraining, assembly footage or previously learned assemblies can contain a target shape. No guarantee of unseen visual concepts outside this retrieval training.')
@lru_cache(1)
def shelf20():
    q=read09(SOURCES20)
    assert q['input']==sha09(A/'protocol20.json')and q['code']==sha09(A/'shelf20.py')
    assert q['old']==sha09(OLD20)and q['private_crops']==sha09(PHOTO20)and q['inventory']==sha09(TECH20)
    assert q['controller']==sha09(A/'checks18.json')and q['library']==sha09(LIB)
    return q
def roster20(mode):
    q=shelf20()
    if mode=='train':return q['supervised']+q['other']
    if mode=='base':return q['supervised']
    if mode in ('dev','test'):return q['additional'][mode]
    if mode=='independent':return q['independent']
    raise ValueError('role')
if __name__=='__main__':
    frozen_file(SOURCES20,sources20())
    print('class sets',[(k,len(roster20(k)))for k in ['base','train','dev','test','independent']])
    print('auxiliary records',[(k,len(shelf20()['control'][k]))for k in ('dev','test')],shelf20()['control']['excluded'])
    print('shape families in older assembly corpus',shelf20()['prior_shapes_in_assembly_corpus'])

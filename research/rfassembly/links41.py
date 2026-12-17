"""A local 3D guide indexed by physical occurrence. No model activations or photograph data stored in assets."""
from view40 import *
from assembly23 import package23,asset23,checkasset23,GEOMETRY23,S23,ARCHIVE23
from motion23 import MOVES23,paths_locked23
import hashlib,re
S41=P/'v41'
LINKS41=S41/'index.json'
HINTS41=S41/'parts'
RULE41=S41/'method.json'
def catalogue41():
    assert read09(POLICY40)==design40()
    return dict(book=sha09(GEOMETRY23),moves=sha09(MOVES23),view=sha09(FINAL40),scripts=codes24('links41 assembly23 motion23 view40 scene14'),
        policy='One physical occurrence has one placement step even if it is joined to other units later. A motion is offered only for an existing verified direction at the placement step. No authenticated photographs. A geometric proposal cannot verify physical fit.')
def write_asset41(folder,filename,body):
    p=folder/filename
    if not folder.is_relative_to(S41)or p.parent!=folder or p.resolve()!=p or p.is_symlink():raise ValueError('invalid reference path')
    folder.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open('xb')as dst:dst.write(body)
    assert sha09(p)==hashlib.sha256(body).hexdigest()
    return p
def index41():
    frozen_file(RULE41,catalogue41())
    builds=book37('build');ui=read09(FINAL40)['stages']
    doc=read09(GEOMETRY23)['stages'];paths=paths_locked23()['paths']
    motions=read09(MOVES23)['results']
    stages={};spots={};start=perf_counter()
    for i,stage in enumerate(builds):
        c=package23(stage)
        src=doc[stage];ids=src['slots']
        assert c.ids==ids
        base=ARCHIVE23/(stage+'.glb')
        checkasset23(base.read_bytes(),c)
        folder={}
        for movement in motions.get(stage,[]):
            f=A/movement['file']
            assert f.is_relative_to(S23/'motion')and f.resolve()==f and sha09(f)==movement['sha256']
            for part in movement['moving']:
                assert part not in folder
                folder[part]=movement
        stages[stage]=dict(stage=stage,pages=src['pages'],assembly=base.relative_to(A).as_posix(),integrity=sha09(base),
            focus=src['active'],slots=ids,recommended=ui[stage]['choice']['first'],next_view=ui[stage]['choice']['after_first'])
        for idx,entry in enumerate(c.rows,1):
            if entry['key']!=stage:continue
            uid=entry['uid']
            assert uid not in spots and uid in src['active']and ids[idx-1]==uid
            assert re.fullmatch('[TH][0-9]{3}',uid)
            view=ui[stage]['choice']['by_slot'][uid]
            marked=asset23(c,idx)
            checkasset23(marked,c,idx)
            file=write_asset41(HINTS41,uid+'.glb',marked)
            motion=folder.get(uid)
            if motion:
                assert any(p['mode']=='approach'and p['slots']==motion['moving']for p in paths[stage])
            spots[uid]=dict(uid=uid,design=entry['part'],element=entry['element'],material_code=entry['color'],source=entry['source'],
                 installed_at=stage,slot_at_installation=idx,pages=src['pages'],recommended=view,correct=file.relative_to(A).as_posix(),
                 digest=sha09(file),animation=motion['file']if motion else None,animated_slots=motion['moving']if motion else [],
                 period=motion['ending']if motion else None,animation_sha=motion['sha256']if motion else None)
        if (i+1)%16==0:print('3D guide links',i+1,len(spots),round(perf_counter()-start,1),'s',flush=True)
    assert len(spots)==270 and len(stages)==96
    stamp=dict(source=sha09(RULE41),stages=stages,pieces=spots,automatic=False)
    frozen_file(LINKS41,stamp)
    verify41()
@lru_cache(1)
def references41():
    m=read09(LINKS41)
    assert read09(RULE41)==catalogue41()and m['source']==sha09(RULE41)and not m['automatic']
    return m
def follow41(stage,number):
    links=references41()
    s=links['stages'][stage]
    if not 0<number<=len(s['slots']):raise ValueError('out-of-range part')
    uid=s['slots'][number-1];ref=links['pieces'][uid]
    row=layout37(stage)['rows'][number-1]
    assert uid==row['uid']and ref['element']==row['element']and row['key']==ref['installed_at']
    assert links['stages'][ref['installed_at']]['slots'][ref['slot_at_installation']-1]==uid
    return ref
def verify41():
    a=references41();n=0;dynamic=0
    for stage,item in a['stages'].items():
        assert sha09(A/item['assembly'])==item['integrity']
        for i in range(1,len(item['slots'])+1):follow41(stage,i);n+=1
    for uid,entry in a['pieces'].items():
        p=A/entry['correct']
        assert p.resolve()==p and p.is_relative_to(HINTS41)and sha09(p)==entry['digest']
        if entry['animation']:
            f=A/entry['animation'];assert sha09(f)==entry['animation_sha']and uid in entry['animated_slots']
            dynamic+=1
    count=dict(stages=len(a['stages']),unique=len(a['pieces']),lookups=n,motion=dynamic,
       groups=len({d['animation']for d in a['pieces'].values()if d['animation']}),static_only=len(a['pieces'])-dynamic,
       fallback=sum(int(d['source']=='proxy')for d in a['pieces'].values()))
    frozen_file(S41/'confirmed.json',dict(index=sha09(LINKS41),counts=count))
    print('verified',count,flush=True)
if __name__=='__main__':
    if LINKS41.exists():verify41()
    else:index41()

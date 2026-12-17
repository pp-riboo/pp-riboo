"""Registered part positions for 31146 and 10696. No footage and no predicted state are used to build the manual."""
from peeling35 import full35,layers35,NS,normalized29
from assembly23 import stage23,keys23,emphasis23,GEOMETRY23
from bestie10 import steps as robotsteps37,recipe as robot37,BOT as ROBOT37
from source10 import A,P,read09,frozen_file,sha09
from atlas24 import codes24
from functools import lru_cache
from pathlib import Path
import numpy as np,sys,cv2
S37=P/'v37'
INDEX37=S37/'manual.json'
def book37(name):
    if name=='control':return ['robot-%02d'%x for x in range(1,19)]
    if name=='build':return keys23()
    raise ValueError('only 10696 or 31146')
def identify37(stage):
    if stage in book37('control'):return 'control'
    if stage in book37('build'):return 'build'
    raise ValueError('unknown booklet stage')
@lru_cache(150)
def layout37(key):
    name=identify37(key)
    if name=='control':
        step=int(key.split('-')[1])
        rec=robotsteps37()[step-1];rows=[]
        for j,k in enumerate(rec['active'],1):
            piece=robot37()[k-1]
            rows.append(dict(index=j,uid='B%02d'%k,step=piece['step'],key='robot-%02d'%piece['step'],element=None,
                    design=piece['file'],part=piece['file'][:-4],color=piece['color'],rot=piece['rotation'],center=piece['position'],
                    module=piece['section'],source='ldraw'))
        focus=[q['index']for q in rows if q['step']==step or step==18 and q['module']=='head']
        pages=[rec['page']]
    else:
        rows=stage23(key);focus=emphasis23(key,rows)
        rec=read09(GEOMETRY23)['stages'][key]
        assert rec['slots']==[q['uid']for q in rows]
        assert rec['active']==[rows[i-1]['uid']for i in focus]or rec['active']==focus
        pages=rec['pages']
    assert len(focus)>0 and 0<min(focus)<=max(focus)<=len(rows)
    return dict(name=key,book=name,total=len(rows),added=focus,pages=pages,rows=rows)
@lru_cache(4)
def model37(key):
    d=layout37(key)
    g=full35(d['rows'])
    assert g.count==d['total']and max(g.owner)==g.count and min(g.owner)==1
    g.rows=d['rows'];g.added=np.int32(d['added']);g.name=key
    return g
def manual37():
    return dict(assembly=sha09(GEOMETRY23),bot=sha09(ROBOT37/'steps.json'),stages={n:book37(n)for n in ['control','build']},
       logic=codes24('books37 peeling35 truck23 helicopter23 layout23 assembly23 bestie10 look23 geometry29'),
       notes='Full 3D instructions were manually transcribed. Robot head pose fixed in final frame, vehicle and skids have a fixed resting pose. Includes 67687 proxy from v23. Never treat printed steps of unrelated products as known.')
def validate37():
    catalog={}
    for name in ['control','build']:
        entries={}
        for key in book37(name):
            g=model37(key)
            assert np.isfinite(g.x).all()and len(g.t)<500000
            entries[key]=dict(faces=len(g.t),parts=g.count,change=list(map(int,g.added)),unreliable=[v['uid']for v in g.rows if v['source']=='proxy'])
        print(name,len(entries),'stages',max(v['faces'] for v in entries.values()),'faces max',flush=True)
        catalog[name]=entries
    frozen_file(INDEX37,dict(method=manual37(),validation=catalog,automatic=False))
if __name__=='__main__':validate37()

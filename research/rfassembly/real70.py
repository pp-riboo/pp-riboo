"""Separate CAD evidence from scoring masks on previously held public real captures."""
from source67 import *
from madpack11 import packet11
from cad11 import animal
from peeling35 import full35
from reader37 import see37
from expected38 import fit38
from surface38 import details38,confidence34,direct38,colors35
from inspect47 import chosen47
from query37 import initialize37
from verify38 import guard38
R70=P/'v70'
AUX=R70/'camera'
ROLES={'Bird':'train','Unicorn':'dev','Pig':'legacy-test','Elephant':'legacy-test'}
def protocol70():
    return dict(source=src('real70','cad11','inspect47','surface38','expected38','reader37'),
       data={k:filehash(P/'v66/mad'/(k+'-input.json'))for k in ROLES},roles=ROLES,
       separation='Only original camera RGB enters projection and feature calculation, no masks, exact camera, removal index or normal partner. Repeated products. Labels on train/dev attached later and on regressions after freezing. No personal captures or 31146 observations.',
       model=filehash(P/'v39/model/checkpoints.json'),automatic=False)
def geom70(name):
    rows=animal(name);g=full35(rows);g.rows=rows;g.name=name;g.added=np.arange(1,g.count+1);return g
def capture70():
    initialize37();save(AUX/'method.json',protocol70())
    engine=chosen47();tic=time.perf_counter()
    for k in ROLES:
        source=rd(P/'v66/mad'/(k+'-input.json'))
        g=geom70(k)
        images=packet11(k)[source['indices']]
        assert [sha(im.tobytes())for im in images]==source['photos']
        meta=[]
        for start in range(0,len(images),6):
            p=AUX/k/f'{start:03}.npz'
            if not p.exists():
                batch=images[start:start+6]
                obs=see37(batch,engine.vision)
                pose=fit38(g,batch,obs)
                crops=details38(g,batch,obs['combined'],pose)
                support=confidence34(pose)
                context=colors35(crops,256);old=direct38(engine.model,True,context,crops,256)['neighbor']
                risk=dict(**{key:old[key]for key in ['area','obstruction','wrong']},agreement=context['agreement'])
                guard=guard38(g,engine.tag,old['confidence'],risk,support,old['x'],old['y'],engine.gate,False)
                archive(p,**crops,support=support,rot=pose['rot'][:,0],translation=pose['t'][:,0],lens=pose['focal'][:,0],
                    first=guard['number'][:,0],xx=guard['x'][:,0],yy=guard['y'][:,0],mark=guard['marked'],alert=guard['alert'])
            meta.append(dict(file=p.name,sha=filehash(p)))
            if start%24==0:print(k,start,len(images),round(time.perf_counter()-tic),'s',flush=True)
        save(AUX/(k+'.json'),dict(method=filehash(AUX/'method.json'),parts=meta,n=len(images)))
    print('public RGB complete',flush=True)
def regions70(k):
    meta=rd(AUX/(k+'.json'));assert meta['method']==filehash(AUX/'method.json')
    rows=defaultdict(list);start=0
    for v in meta['parts']:
        p=AUX/k/v['file'];assert filehash(p)==v['sha']
        with np.load(p)as q:
            for key in q.files:rows[key].append(q[key]+start if key=='index'else q[key])
            start+=len(q['lengths'])
    assert start==meta['n']
    return {name:np.concatenate(arr)for name,arr in rows.items()}
def reproduce70():
    summary={}
    for name in ROLES:
        ref=rd(P/'v66/mad'/(name+'-out.json'))
        z=regions70(name)
        result={x:int(np.count_nonzero(z[x]==np.array([r[y]for r in ref])))for x,y in [('first','number'),('xx','x'),('yy','y'),('mark','marked'),('alert','alert')]}
        summary[name]=dict(n=len(ref),match=result)
        assert all(a==len(ref)for a in result.values())
    save(AUX/'verified.json',summary);print(summary,flush=True)
if __name__=='__main__':capture70();reproduce70()

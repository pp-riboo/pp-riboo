"""Projected evidence samples for an offline, step-conditioned mobile check.
The camera, part selector and renderer never read the known correct or incorrect status."""
from fine84 import *
from student85 import down85
from grade38 import MATCH38
from mobile84 import src,new84,json84,sha,rd,init82
from audit82 import save82,load30
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import threading
F=P/'v85/phone'
LOCAL=threading.local()
class Phone85(Fine84):
    def __init__(self,source='site85'):
        super().__init__(source)
        self.dll.crop85.argtypes=[ptr,integer]*4+[integer]+[ptr,integer]*2
        self.dll.crop85.restype=integer
    def crop(self,key,small,ids,fg,slot):
        a=atlas84(key);out=np.zeros((24,24,12),'u1');aux=np.zeros(20,'f')
        assert ids.dtype==np.int32 and small.dtype==np.uint8 and fg.dtype==np.float32
        size=self.dll.crop85(*pairs(a,small,ids,fg),int(slot),*pairs(out,aux))
        assert size>=0 and np.isfinite(aux).all()
        return out,aux
    def raw(self,key,rgb):
        a=shape84(key)
        small=source84(rgb,384)
        fg,coarse=self.solve(key,small)
        final=self.fine(key,small,fg,coarse)
        empty=dict(x=np.zeros((len(a.added),24,24,12),'u1'),aux=np.zeros((len(a.added),20),'f'),p=np.zeros(20,'f'))
        if not len(final):return empty,np.zeros((2,384,384),'i')
        proj=self.project(key,final[0])
        score=final[0].copy()
        score[17]=score[13]-final[1,13] if len(final)>1 else 0
        patches=[];auxes=[]
        for slot in a.added:
            x,aux=self.crop(key,small,proj,fg,slot)
            patches.append(x);auxes.append(aux)
        return dict(x=np.stack(patches),aux=np.stack(auxes),p=score),proj
def thread85():
    if not hasattr(LOCAL,'model'):LOCAL.model=Phone85()
    return LOCAL.model
def case85(sample):
    key,j,photos=sample
    engine=thread85()
    g=shape84(key)
    pred=[];outs=[]
    for x in photos:
        observation,ids=engine.raw(key,x)
        pred.append(observation);outs.append(ids[0])
    return key,j,{k:np.stack([r[k]for r in pred])for k in pred[0]},np.stack(outs)
def mobile_data85(z,root=F):
    assert z in ['train','dev']
    design=dict(inputs=filehash(M/'rehearsal'/(z+'.json')),code=src('phone85','fine84','pose84','atlas84'),
          engine={k:filehash(A/'native84'/(k+'.cpp'))for k in ['align84','core84','part85','fine84','site85']},mask=filehash(M/'android/Mask84.bytes'),
          task='All added parts. No grouping by a predicted type. Synthetic training or development only. Use physical slot IoU>=0.50 for evaluation. CAD-only proxy elements excluded.')
    json84(root/z/'setup.json',design)
    init82();engine=thread85();begin=time.time()
    index=[];vals=Counter();lookup=0
    table={};members=defaultdict(list)
    with ThreadPoolExecutor(max_workers=3)as pool:
        it=pool.map(case85,inputs84(z))
        for (k,j,q,ids),(key,s,t)in zip(it,truth84(z),strict=True):
            assert k==key and j==s
            g=shape84(key)
            visible=np.array([[iou84(idmap==t.slot,t.ids==t.slot)for idmap in ids]])
            assert q['p'].shape==(2,20)
            q.update(iou=visible[0],slot=np.array(t.slot),target=np.array(t.occurrence),skip=g.skip,area=np.array(np.sum(t.ids==t.slot)))
            members[key].append(q)
            vals['normal']+=int(q['iou'][0]>=.5);vals['changed']+=int(q['iou'][1]>=.5)
            lookup+=1
            if lookup%100==0:print('native',z,lookup,dict(vals),'s',int(time.time()-begin),flush=True)
    for key,items in members.items():
        pack={k:np.stack([d[k]for d in items])for k in items[0]}
        table[key]=save82(root/z/(key+'.npz'),pack)
    json84(root/z/'sealed.json',dict(plan=filehash(root/z/'setup.json'),counts=dict(vals),pairs=lookup,entries=table))
    print('native complete',z,lookup,dict(vals),int(time.time()-begin),'s',flush=True)
def pairs85(z):
    assert z in ('train','dev')
    path=F/z
    for key,h in rd(path/'sealed.json')['entries'].items():
        loaded=load30(path/(key+'.npz'),h)
        for j in range(len(loaded['x'])):
            yield key,{k:d[j]for k,d in loaded.items()}
def actual85(z,engine=None):
    assert z in ('train','dev')or (M/'phone-locked.json').exists()
    engine=Phone85()if engine is None else engine
    for s in fetch(z):
        g=shape84(s.stage)
        q,ids=engine.raw(s.stage,s.hi)
        clean=s.truth.kind=='normal'
        m=np.zeros(len(g.added),bool);share=np.zeros(len(g.added),'f')
        if not clean:
            m=np.isin(g.added,MATCH38[s.truth.step,s.truth.case])
            a,b,c,d=np.int32(s.truth.box.clip(0,384))
            for i,n in enumerate(g.added):
                share[i]=(ids[0,b:d,a:c]==n).sum()/max(1,(ids[0]==n).sum())
        q.update(skip=g.skip.copy())
        yield NS(key=s.stage,obs=q,proper=clean,region=share,group=m,kind=s.truth.kind,case=s.truth.case)
def valid85(raw,skip):
    return (raw[:,0]>=32)&(raw[:,4]>=.015)&~skip
def prior85():
    engine=Phone85();values=Counter()
    for key,pair in pairs85('dev'):
        for j in (0,1):
            mask=valid85(pair['aux'][j],pair['skip'])
            pc=np.array([engine.score(x)for x in pair['x'][j]])
            z=pc[:,1:6].sum(1)
            z[~mask]=-1
            n=int(np.argmax(z));target=int(pair['target'])
            values['errors'if j else'normals']+=1
            mark=z[n]>=rd(P/'v85/student/choice.json')['choice']['threshold']
            if j:
                values['best']+=int(n==target)
                values['present']+=int(mask[target])
                values['visible']+=int(pair['iou'][j]>=.5)
                values['strict']+=int(n==target and mark and pair['iou'][j]>=.50)
                values['wrong']+=int(n!=target and mark)
            else:values['false']+=int(mark)
    print('initial native scoring',dict(values))
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='prior':prior85()
        else:mobile_data85(cmd)

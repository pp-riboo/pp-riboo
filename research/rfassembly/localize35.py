"""Decode per-site scores and pixels without access to labels. Aggregate image metrics for development only."""
from expert35 import *
from policy34 import describe34,proposal34,profile34,PLAN34
from concurrent.futures import ThreadPoolExecutor
DEC35=dict(width=256,sampling=144,point='Highest observed change inside the projected part. Every mark resolves to a pixel owned by that instance. A weak score cannot certify a normal assembly.',development=PLAN34)
def serial35(head,region,back,color):
    n=len(region['box'])
    pieces=[]
    for start in range(0,n,DEC35['sampling']):
        items=block35(region,slice(start,min(n,start+DEC35['sampling'])))
        # No private labels, indexed slot or target coordinates are passed to run35.
        items={k:v for k,v in items.items()if k in ('pixels','area','box')}
        result=metric35(*run35(head,items,back,color))
        pieces.append({k:t.cpu().numpy()for k,t in result.items()})
    if not pieces:return {k:np.empty(0,dtype='i'if k=='coord'else'f')for k in ['confidence','coord','prob','peak','mean','obstruction','wrong']}
    return {k:np.concatenate([d[k]for d in pieces])for k in pieces[0]}
def nominate35(score,x,y):
    ok=score>=0.
    top=np.argsort(-score,axis=1,kind='stable')[:,:2]
    frame=np.arange(len(score))[:,None]
    keep=ok[frame,top]
    return dict(confidence=np.where(keep,score[frame,top],-1.),number=np.where(keep,top,0),
                x=np.where(keep,x[frame,top],0),y=np.where(keep,y[frame,top],0),
                available=ok.any(1),score_vector=score)
def map35(r,est,width=256):
    rows=r['index'];ids=r['number']
    assert np.all((ids>0)&(ids<width))
    assert len(ids)==len(est['coord'])==len(np.unique(ids+width*rows))
    y,x=np.divmod(est['coord'],PATCH35)
    assert np.all(r['pixels'][np.arange(len(x)),y,x,27]>0)
    grid=plane35(PATCH35)[y,x]*r['box'][:,2:3]+r['box'][:,:2]
    assert ((grid>=0)&(grid<384)).all()
    def expand(v,fill=-1.):
        a=np.full((len(r['lengths']),width),fill,dtype=v.dtype)
        a[rows,ids]=v
        return a
    result={k:expand(v)for k,v in est.items()if k!='coord'}
    result['x']=expand(grid[:,0].astype('i'),0)
    result['y']=expand(grid[:,1].astype('i'),0)
    result['area']=expand(r['area'].astype('i'),0)
    return result
@torch.inference_mode()
def localize35(head,r,back=True,color=True,width=256):
    head.eval()
    return map35(r,serial35(head,r,back,color),width)
def basic35(record):
    return nominate35(record['confidence'],record['x'],record['y'])
def load_dev35():
    # There is no answer field in these files. The scorer receives a separate table after inference.
    packet={}
    with ThreadPoolExecutor(2)as ex:
        for style in ['color','plain']:
            packet[style]=list(ex.map(lambda i:region_after35('dev',i,style),scenes35('dev')))
    return packet
def labeleval35():
    return [targets32('dev',i)for i in scenes35('dev')]
def evaluate35(net,back,dev,targets):
    rows={}
    for key in ['color','plain']:
        trials=[];h=hashlib.sha256()
        for i,q in enumerate(dev[key]):
            v=localize35(net,q,back,key=='color')
            p=basic35(v)
            for x in ['confidence','x','y']:h.update(v[x].tobytes())
            trials.extend(describe34('dev',i,p,targets[i]))
        stats=proposal34(trials)
        concise={k:p['all']for k,p in stats['development'].items()}
        rows[key]=dict(cuts=stats['cuts'],cv=stats['cv'],merit=stats['merit'],outcomes=concise,digest=h.hexdigest())
    merit=.60*rows['color']['merit']+.40*rows['plain']['merit']
    return dict(metrics=rows,merit=round(merit,7))
def brief35(record):
    return [[k]+[v['outcomes']['ordinary'][s]for s in ['slot_point','partial_correct','small_correct','paired','fp','without_cut']]for k,v in record['metrics'].items()]
def pilot35():
    deterministic33();seed25(SEED35)
    net=Local35(shape35()).cuda().eval()
    g=assembly32(reserve25()['dev'][2])
    for key in ['color','plain']:
        a=refocused35('dev',2,key)
        r=region_after35('dev',2,key)
        p=localize35(net,r,True,key=='color')
        for j in range(len(a['rot'])):
            m=layers35(g,a['rot'][j],a['t'][j],a['focal'][j])
            owner=m.ids[0]
            ids=np.where(p['confidence'][j]>=0)[0]
            assert np.array_equal(ids,owner[p['y'][j,ids],p['x'][j,ids]])
        simple=basic35(p)
        assert simple['number'].shape==(16,2)
        rows=describe34('dev',2,simple,targets32('dev',2))
        print('untrained ownership check only',key,len(r['area']),len(rows),'pairs',flush=True)
if __name__=='__main__':pilot35()

"""Recognition gates, using only allowed training and development catalogs. No image filename features."""
from library26 import *
from fit25 import *
from match20 import independent_scores20,scales20,logits20,devset20,truth20
from distance20 import Identity20,Features20,optimizer_groups,unit20,input20,encode20,prep20
PRIOR26=S26/'reference.json'
def resize26(x):
    assert x.ndim==3
    if x.shape[1:]==(192,192):return x
    return F.interpolate(x.float()[:,None],(192,192),mode='bilinear',align_corners=False)[:,0].round().to(torch.uint8)
def matte26(x,strength=.90):
    a=x[:,0].float()
    alpha=x[:,1].float()/255.
    g=alpha*a+(1.-alpha)*207.
    return ((1.-strength)*a+strength*g).clamp(0.,255.).round().to(torch.uint8)
def look26(wrapper,head,x,turns=4,bs=96):
    # x is grayscale or the two packed planes of an annotated/detected region.
    assert x.ndim in (3,4)
    outs=defaultdict(list)
    for j in range(0,len(x),bs*10):
        if isinstance(x,np.ndarray):datum=torch.as_tensor(np.ascontiguousarray(x[j:j+bs*10]),device='cuda')
        else:datum=x[j:j+bs*10]
        result=encode20(wrapper,head,resize26(datum if x.ndim==3 else matte26(datum)),turns,bs)
        for k,v in result.items():outs[k].append(v)
    return {k:torch.cat(v)for k,v in outs.items()}
def bank26(wrapper,head,keys,mode='all'):
    acc=defaultdict(list)
    for j in range(0,len(keys),24):
        data=np.concatenate([lookup26(k)for k in keys[j:j+24]])
        vals=encode20(wrapper,head,data,1,96)
        for k,v in vals.items():
            if k=='cls'or mode=='value'and k!='value':continue
            acc[k].append(v.reshape(-1,NREF20,v.shape[-1]))
    return {k:torch.cat(v)for k,v in acc.items()}
def subset26(bank,codes,target):
    table={s:i for i,s in enumerate(codes)}
    idx=torch.tensor([table[k]for k in target])
    return {a:b.index_select(0,idx)for a,b in bank.items()}
def ranking26(scores,target):
    if not len(target):return dict(n=0,valid=0,hits=0,first=0.,macro=0.,third=0.,sixth=0.)
    assert scores.shape[1]>=6 and torch.isfinite(scores).all()
    top=scores.argsort(dim=1,descending=True,stable=True)[:,:6]
    labels=torch.as_tensor(target).cpu()
    right=(top==labels[:,None])
    hit=right[:,0].float()
    classes,idx=torch.unique(labels,sorted=True,return_inverse=True)
    per=torch.bincount(idx,weights=hit)/torch.bincount(idx).clip(min=1)
    return dict(n=len(labels),valid=int((labels>=0).sum()),hits=int(hit.sum()),first=round(float(hit.mean()),7),macro=round(float(per.mean()),7),
        third=round(float(right[:,:3].any(1).float().mean()),7),sixth=round(float(right.any(1).float().mean()),7),classes=int((classes>=0).sum()))
def sections26(meta,codes):
    idmap={k:i for i,k in enumerate(codes)}
    trained=set(list26('train'))
    names=[q['symbol']for q in meta]
    tags=torch.tensor([idmap.get(k,-1)for k in names])
    chosen=torch.tensor([k not in trained for k in names])
    area=torch.tensor([r['observed_fraction']for r in meta])
    parts=dict(all=torch.ones(len(meta),dtype=torch.bool),new=chosen,seen=~chosen,
        low=area<.40,moderate=(area>=.4)&(area<.70),most=area>=.70)
    return parts,tags
def reports26(meta,codes,results):
    parts,truth=sections26(meta,codes)
    return {k:{name:ranking26(scores[m],truth[m])for name,m in parts.items()}for k,scores in results.items()}
def old26(w,h,bank,codes):
    x,y,_=load20('dev')
    r=look26(w,h,x)
    k=roster20('base')
    scores=logits20(subset26(bank,codes,k),r,True)
    base=truth20(y,k)
    return {name:ranking26(q,base)for name,q in scores.items()}
@torch.no_grad()
def assess26(w,h,dev=None,detail=True):
    tic=perf_counter();w.net.eval();h.eval()
    if dev is None:dev=study26()
    keys=list26('development');common=list26('common')
    book=bank26(w,h,keys)
    print('descriptors ready',len(keys),round(perf_counter()-tic,1),'s',flush=True)
    legacy=old26(w,h,book,keys)
    probes={}
    for origin,parts in [('mobile',common),('context',keys)]:
        data,targets=dev[origin]
        gallery=book if origin=='context'else subset26(book,keys,parts)
        for use in ('raw','matte'):
            if use=='matte'and not detail and origin=='context':continue
            f=look26(w,h,data[:,0]if use=='raw'else data[:,:2])
            # A closed head score is diagnostic only on 694 trained design IDs. All open scores are CAD comparisons.
            table=logits20(gallery,f)
            if origin=='mobile':
                tags,truth=sections26(targets,list26('train'))
                closed=ranking26(f['cls'].mean(1),truth)
            else:closed=None
            key=origin+'_'+use
            probes[key]=dict(candidates=len(parts),prediction=reports26(targets,parts,table),classifier=closed)
            print(key,'top1',[(n,probes[key]['prediction'][n]['all']['hits'])for n in ('raw','value','match')],round(perf_counter()-tic,1),'s',flush=True)
    return dict(prior=legacy,retrieval=probes)
def study26():
    return {a:loaded_pairs26('dev',a)for a in ['mobile','context']}
def protocol26():
    return dict(codes=codes24('scores26 catalog26 library26 paired26 harvest26 match20 distance20'),spec=sha09(INFO26),classes=sha09(INDEX26),
      ready=sha09(SIGN26),trunk=sha09(REC25),recognizer=sha09(ARM20),
      development={k:sha09(PAIRS26/'dev'/(k+'.json'))for k in ['mobile','context']})
def initial_score26():
    seed25(SEED26)
    assert not PRIOR26.exists()
    wrapper,head=load25()
    report=assess26(wrapper,head)
    frozen_file(PRIOR26,dict(protocol=protocol26(),results=report))
    print('reference checks',report['prior']['known'],flush=True)
if __name__=='__main__':initial_score26()

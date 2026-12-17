"""Evaluate CAD retrieval and a closed 87-design comparison without feeding query labels to the model."""
from distance20 import *
def independent_scores20(bank,query):
    # Reference-centering depends only on the supplied candidate CAD. No query-to-query statistics.
    n,m,d=bank.shape
    ref=bank.view(-1,d).float().cuda()
    center=ref.mean(0,keepdim=True)
    ref=unit20(ref-center)
    mean=unit20(ref.view(n,m,d).mean(1))
    out=[]
    with torch.no_grad():
        for group in query.split(160):
            k,t,_=group.shape
            x=unit20(group.float().cuda().reshape(-1,d)-center)
            align=(x.half()@ref.half().T).float().view(k,t,n,m)
            per_turn=align.topk(3,dim=3).values.mean(3)
            score=.5*per_turn.amax(1)+.33*per_turn.mean(1)+.17*(x@mean.T).view(k,t,n).mean(1)
            assert torch.isfinite(score).all()
            out.append(score.cpu())
    return torch.cat(out)
def scales20(v):
    sd,avg=torch.std_mean(v,dim=1,keepdim=True,unbiased=False)
    return (v-avg)/sd.clamp_min(.02)
def logits20(gallery,query,closed=False):
    table={}
    for field in ('raw','value'):
        if field not in gallery:continue
        table[field]=independent_scores20(gallery[field],query[field])
    if 'value'in table:
        table['match']=.72*scales20(table['value'])+.28*scales20(table['raw'])
        if closed:
            assert table['match'].shape[1]==87
            table['cls']=query['cls'].mean(1)[:,:87]
            table['known']=.48*scales20(table['cls'])+.52*table['match']
    return table
def report20(logits,y):
    assert len(y)==len(logits)and logits.shape[1]>=6 and torch.isfinite(logits).all()
    assert y.min()>=0 and y.max()<logits.shape[1]
    sorted_labels=logits.argsort(dim=1,descending=True,stable=True)
    rank=(sorted_labels==y[:,None]).long().argmax(1)
    result=dict(n=len(rank),classes=logits.shape[1],represented=len(y.unique()))
    for k in [1,3,6]:
        ok=(rank<k)
        result['top'+str(k)]=int(ok.sum())
        result['macro'+str(k)]=float(torch.stack([ok[y==j].float().mean()for j in y.unique()]).mean())
    result['mrr']=float((1./(rank.float()+1.)).mean())
    return result
def mini20(p):return [p['top1'],p['top3'],p['top6'],round(p['macro1'],4)]
def truth20(codes,space):
    ids={k:i for i,k in enumerate(space)}
    assert len(ids)==len(space)
    return torch.tensor([ids[k]for k in codes])
def loads20(roles):
    out=[];labels=[]
    for k in roles:
        for s in keys20(k):
            out.append(getturn20(k,s)[0]);labels.append(s)
    assert len(set(labels))==len(labels)
    return np.concatenate(out),labels
def templates20(wrapper,head,images):
    assert len(images)%NREF20==0
    z=encode20(wrapper,head,images)
    return {k:v.view(-1,NREF20,v.shape[-1])for k,v in z.items()if k!='cls'}
def devset20():
    images,catalog=loads20(['gallery','extension'])
    q,labels,_=load20('dev')
    p,other,_=load20('extra_dev')
    return images,catalog,np.concatenate([q,p]),truth20(labels,catalog[:87]),truth20(other,catalog)
@torch.no_grad()
def grade_dev20(model,head,dev):
    images,parts,combined,base,aux=dev
    assert len(base)==610 and len(aux)==62 and parts[:87]==roster20('base')
    gallery=templates20(model,head,images)
    features=encode20(model,head,combined,4)
    left=logits20({k:t[:87]for k,t in gallery.items()},{k:t[:len(base)]for k,t in features.items()},True)
    right=logits20(gallery,{k:t[len(base):]for k,t in features.items()})
    a={k:report20(z,base)for k,z in left.items()}
    b={k:report20(z,aux)for k,z in right.items()}
    u=a['known'if head is not None else 'raw']
    v=b['match'if head is not None else 'raw']
    score=.32*u['macro1']+.16*u['macro3']+.07*u['top1']/u['n']+.30*v['macro1']+.15*v['macro3']
    return dict(fixed=a,other=b,selection=score)
def line20(record,trained=True):
    return [mini20(record['fixed']['known'if trained else'raw']),mini20(record['other']['match'if trained else'raw']),round(record['selection'],6)]
if __name__=='__main__':
    init20()
    assert not FREEZE20.exists()
    wrapper,model=reference20(True)
    start=time.perf_counter()
    baseline=grade_dev20(wrapper,None,devset20());print('initial CAD',line20(baseline,False),round(time.perf_counter()-start,1))
    frozen_file(FAMILY20/'raw.json',dict(data=sha09(SOURCES20),code=sha09(A/'match20.py'),record=baseline))

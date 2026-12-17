"""Reduce an uncalibrated dense anomaly score to a specific projected part and pixel.
Only observations, a fixed model, and the intact reference are passed to the reducer.
"""
from compare33 import *
READ33=dict(summary='Joint missing probability on the reference. 45% slot mean, 35% strongest supported patch and 20% strongest single pixel. Require three low-resolution pixels for a projected slot. An occluded region cannot serve as proof of removal or presence.',
    score='Use the same formula for uncolored and colored targets. Preserve all candidates so image-level mistakes and selection mistakes are distinguishable.',
    min_area=3,side=192)
def candidates33(prob,ref):
    # Leave absent slots at zero. The 255th slot is used for unassigned scan surfaces only.
    mask=(ref[:,8:9]>0).float()
    ids=ref[:,8].long()
    suspect=prob[:,1:2]*mask
    local=F.avg_pool2d(suspect,5,1,2)/F.avg_pool2d(mask,5,1,2).clamp_min(.12)
    score=(local*.63+suspect*.37)*mask
    means,counts=slot_average33(suspect,ref)
    covers,_=slot_average33(prob[:,2:3]*mask,ref)
    background=torch.arange(256,device=ref.device)[None]==0
    ii=ids.flatten(1)
    def best(value):
        return torch.full_like(means,-1.).scatter_reduce_(1,ii,value.flatten(1),reduce='amax',include_self=True)
    hot=best(score)
    peak=best(suspect)
    active=(counts>=READ33['min_area'])&~background
    combined=(.45*means+.35*hot+.20*peak)*(.75+.25*(counts/14.).clamp(0.,1.)).sqrt()
    combined=torch.where(active,combined,torch.full_like(means,-1.))
    # The first potential mark is a deterministic local maximum inside the selected projected surface.
    n,h,w=ids.shape
    pos=torch.arange(h*w,device=score.device,dtype=torch.long)[None,:].expand(n,-1)
    arg=torch.where(score.flatten(1)==hot.gather(1,ii),pos,h*w)
    best_yx=torch.full_like(counts,h*w,dtype=torch.long).scatter_reduce_(1,ii,arg,reduce='amin',include_self=True)
    out=best_yx.clamp_max(h*w-1)
    valid=(best_yx<h*w)&active
    useful=valid.float()*counts
    return dict(rank=combined,confidence=combined.clamp_min(0.),mean=means,peak=peak.clip(0.,1.),
          local=hot.clip(0.,1.),obstructed=covers,pixels=useful,x=out%w,y=out//w)
def pick33(clues,k=2):
    # A stable tie ordering has no access to the physical label.
    order=torch.argsort(-clues['rank'],dim=1,stable=True)[:,:k]
    out={key:v.gather(1,order)for key,v in clues.items()}
    out['number']=order*(out['pixels']>=READ33['min_area'])
    return out
def cut33(negatives,budget=.05):
    assert 0<=budget<1 and len(negatives)>0
    vals=np.float64(negatives);allowed=int(np.floor(budget*len(vals)))
    floor=np.sort(vals)[::-1][allowed]
    return float(np.nextafter(np.float32(floor),np.float32(np.inf)))
def estimate33(records):
    # Data used explicitly for comparison and model selection on development splits only.
    targets=records['g']
    num=records['number'];rates=records['confidence'][:,0]
    valid=(records['expected']>=5)
    role=records['kind'];on=(targets[:,0]==2)&(num[:,0]>0)
    groups={'synthetic':(role==0,(role==1)&valid),'group':(role==2,(role==3)&valid)}
    rows={}
    for k,(negative,positive)in groups.items():
        covered=(role==1)&~valid if k=='synthetic'else np.zeros(len(role),bool)
        fp=cut33(rates[negative],.05)
        alarm=rates>=fp
        anycorrect=((targets==2)&(num>0)).any(1)
        ok=on&positive
        count=lambda q:int(np.count_nonzero(q))
        total=max(1,count(positive))
        pair=(rates[positive][:,None]>rates[negative][None]).mean()
        util=.32*float(pair)+.24*count(ok)/total+.34*count(ok&alarm)/total+.10*count(positive&anycorrect)/total
        rows[k]=dict(clean=count(negative),changed=count(positive),cut=round(fp,8),alarm=count(alarm&positive),
              fp=count(alarm&negative),point=count(ok&alarm),rank=count(ok),two=count(anycorrect&positive),control=count(covered),
              control_alarm=count(covered&alarm),utility=round(util,7),order=round(float(pair),7))
    return rows
def merge33(rows):
    return {k:np.concatenate([r[k]for r in rows])for k in rows[0]}
@torch.inference_mode()
def development33(model,head,data,batch,condition):
    head.eval()
    torch.manual_seed(SCHEME33['seed']+184)
    rows=[]
    assert data.count%2==0 and batch%2==0
    for i in range(0,data.count,batch):
        index=np.arange(i,min(data.count,i+batch))
        image,raw,targets,kinds,can=sample33(data,index,jitter=condition!='exact',force_neutral=condition=='neutral')
        obs,h=live33(model,image)
        scores=readout33(head,image,raw,can,obs,h)
        info=pick33(candidates33(scores.softmax(1),raw),2)
        idx=torch.arange(len(index),device='cuda')[:,None]
        info['g']=targets[idx,0,info['y'],info['x']]
        info['kind']=kinds;info['expected']=(targets==2).sum((1,2,3))
        rows.append({k:t.cpu().numpy()for k,t in info.items()})
    stats=merge33(rows)
    result=estimate33(stats)
    result['fingerprint']=hashlib.sha256(np.round(stats['confidence'],5).tobytes()+stats['number'].tobytes()).hexdigest()
    return result
def portfolio33(model,head,dev,batch):
    scores={k:development33(model,head,dev,batch,k)for k in ('jitter','neutral')}
    amount=sum((.60 if x=='jitter'else .40)*(.72*q['synthetic']['utility']+.28*q['group']['utility'])for x,q in scores.items())
    return dict(scores=scores,merit=round(amount,7))
def present33(report):
    return [[n,m]+[q[m][k]for k in ('point','rank','changed','fp','clean')]for n,q in report['scores'].items()for m in ['synthetic','group']]

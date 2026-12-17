"""Mobile improvement: robust selective part review under handheld camera nuisances."""
from augment86 import STRESS,handheld86
from refit85 import *
import copy
RUN=P/'v86/refit'
PROTOCOL=dict(seed=864101,epochs=9,updates=154,lr=.00034,
    design='Continue selected v85 without changing its geometry, add extra camera pairs in mobile training roles and explicitly reward separation from hard nominal sites with foil pairs. Retain OMR and MIL on training roles. Optional horizontal/vertical flip averaging applies to every slot.',
    safeguard='Fixed eligibility. Common cutoff for all stages. Require no extra dev normal or wrong/covered reviews on original, zero real normal/wrong alarms, maintain actual weak-group hits, raise missing, maintain structural, and improve independent lighting-development missing. Stress dev simulation <=3% false alarm and <=6% cover. Select by dev only, with no auto approval.')
def matrix86():
    records=[];pairs=[];tally=Counter()
    for key,q,label in chain(candidates85('train'),handheld86('train')):
        active=int(q['target'])
        offsets=[]
        for side in [0,1]:
            offset=-1
            aux=q['aux'][side];ok=valid85(aux,q['skip']);idx=np.flatnonzero(ok)
            for i in idx:
                target=(i==active);hint=(label if side and target else 0)
                if target and q['iou'][side]<.50 and hint!=6:hint=7
                if side and not target:continue
                if target:offset=len(records)
                records.append((q['x'][side,i],hint));tally[TYPES[hint]]+=1
            offsets.append(offset)
        if min(offsets)>=0 and 1<=label<=5 and records[offsets[1]][1]==label and records[offsets[0]][1]==0:pairs.append(offsets)
    xx,yy=zip(*records,strict=True)
    neg=np.flatnonzero(np.array(yy)==0)
    hard=np.flatnonzero(np.array(yy)>=6)
    pr=np.array(pairs)
    w=np.bincount(yy)[np.array(yy)[pr[:,1]]]**-.30
    return NS(x=torch.from_numpy(np.stack(xx)).cuda(),y=torch.LongTensor(yy).cuda(),neg=neg,hard=hard,pairs=pr,prob=w/w.sum(),stats=dict(tally))
def learn86(net,old,new,real,rng):
    xx,yy,soft=batch85(old,rng)
    pr=new.pairs[rng.choice(len(new.pairs),size=38,p=new.prob)]
    ix=torch.LongTensor(np.r_[pr.T.reshape(-1),rng.choice(new.neg,46),rng.choice(new.hard,26)]).cuda()
    cy=new.y[ix];bc=photo85(new.x[ix])
    if rng.random()<.5:bc=bc.flip(2)
    if rng.random()<.5:bc=bc.flip(3)
    groups=[real.groups[j]for j in rng.integers(len(real.groups),size=3)]
    samples=np.concatenate([rng.choice(real.neg,10),*groups])
    im=photo85(real.x[torch.LongTensor(samples).cuda()])
    if rng.random()<.5:im=im.flip(3)
    a,b,c=torch.split(net(torch.cat([xx,bc,im]).contiguous(memory_format=torch.channels_last)),[len(xx),len(ix),len(im)])
    def supervised(v,y,m):
        logit=log85(v)
        binary=loss.binary_cross_entropy_with_logits(logit,((y>0)&(y<6)).float())
        rank=loss.softplus(1.5+logit[:m]-logit[m:2*m]).mean()
        return .66*loss.cross_entropy(v,y)+binary+.25*rank
    previous=supervised(a,yy,28)+.3*loss.binary_cross_entropy_with_logits(log85(a),soft)
    mobile=supervised(b,cy,len(pr))
    # Explicit separation of the most easily confused nominal examples.
    n=log85(b);m=len(pr)
    normal=torch.cat((n[:m],n[2*m:2*m+46]))
    hard=normal.topk(12).values
    positive=n[m:2*m]
    gap=loss.softplus(1.75+hard[:,None]-positive[None]).mean()
    logits=log85(c)
    pos=torch.stack([torch.logsumexp(g,0)-np.log(len(g))for g in logits[10:].split([len(g)for g in groups])])
    neg=logits[:10]
    weak=loss.softplus(.55-pos).mean()+loss.softplus(neg+.9).mean()+.30*loss.softplus(1.5+neg[:,None]-pos[None]).mean()
    return .48*previous+mobile+.30*weak+.18*gap
def make_dev86(stress=False):
    entries=[];tensors=[]
    def register(q,info):
        info['slice']=slice(len(tensors),len(tensors)+len(q['x']))
        info['mask']=supported85(q['x'],q['aux'],q['skip'],q['p'])
        tensors.extend(q['x']);entries.append(info)
    for key,q,label in (handheld86('dev') if stress else candidates85('dev')):
        n=int(q['target'])
        for j in (0,1):
            reg=dict(x=q['x'][j],aux=q['aux'][j],skip=q['skip'],p=q['p'][j])
            register(reg,dict(real=False,role=label if j else 0,on=(np.arange(len(q['skip']))==n)&(q['iou'][j]>=.5),small=q['area']<350))
    for s in ([] if stress else actual85('dev')):
        register(s.obs,dict(real=True,role=0 if s.proper else 2,on=s.group&(s.region>.1),small=False))
    return entries,torch.from_numpy(np.stack(tensors)).cuda()
def scores86(net,inputs,tta):
    rows,tensors=inputs
    predictions=predictions85(net,tensors)
    if tta:
        for dims in [[1],[2],[1,2]]:predictions+=predictions85(net,tensors.flip(dims))
        predictions/=4.
    table=[]
    for q in rows:
        prob=predictions[q['slice']];p=prob[:,1:6].sum(1)
        eligible=q['mask']&(prob[:,6:8].sum(1)<.4)
        score=np.where(eligible,p,-1);i=int(score.argmax())
        table.append(dict(real=q['real'],role=q['role'],small=bool(q['small']),value=float(score[i]),right=bool(q['on'][i]and eligible[i]),
                     typed=int(1+np.argmax(prob[i,1:6])),has=bool(eligible.any()),all=bool(eligible.all())))
    return table

def present(row):
    a=row['stats']
    return [a[k][score]for k,score in [('normal','fp'),('missing','hit'),('missing','wrong'),('structure','hit'),('structure','wrong'),('covered','fp')]]+[a.get('real_error',{}).get('hit',0)]
def meets(row,base):
    a,b=row['dev'],row['extra'];x,y=base['dev'],base['extra']
    ta,tb,tx,ty=map(present,[a,b,x,y])
    return bool(a['allowed']and b['allowed'] and ta[0]<=tx[0]and ta[1]>tx[1]and ta[2]<=tx[2]and ta[3]>=tx[3]and
      ta[4]<=tx[4]and ta[5]<=tx[5]and ta[6]>=tx[6]and tb[1]>ty[1]and row['score']>base['score'])
def run():
    init82();seed25(PROTOCOL['seed']);rng=np.random.default_rng(PROTOCOL['seed'])
    net=mobile85().cuda().to(memory_format=torch.channels_last)
    old=training85();new=matrix86();real=reality85()
    a=make_dev86();b=make_dev86(True)
    json84(RUN/'plan.json',dict(algorithm=PROTOCOL,selection=filehash(S85/'selection.json'),
        code=src('stress86','augment86','refit85','student85'),stress=filehash(STRESS/'train/index.json'),stats=new.stats))
    print('stress',new.stats,len(new.pairs),'dev',len(a[0]),len(b[0]))
    opt=torch.optim.AdamW(net.parameters(),lr=PROTOCOL['lr'],weight_decay=.011)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=PROTOCOL['lr'],total_steps=PROTOCOL['epochs']*PROTOCOL['updates'],pct_start=.15)
    history=[]
    def summarize(tta,e):
        first=scores86(net,a,tta);second=scores86(net,b,tta)
        cut=max(calibrated85(first)['cut'],calibrated85(second)['cut'])
        if e==0 and not tta:cut=rd(S85/'selection.json')['chosen']['cut']
        dev=stats85(first,cut);extra=stats85(second,cut)
        return dict(epoch=e,flip=tta,dev=dev,extra=extra,cut=cut,score=round(.65*dev['merit']+.35*extra['merit'],7))
    for e in range(PROTOCOL['epochs']+1):
        if e:
            net.train()
            for i in range(PROTOCOL['updates']):
                opt.zero_grad(set_to_none=True);val=learn86(net,old,new,real,rng)
                val.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.3,error_if_nonfinite=True)
                opt.step();sch.step()
        net.eval()
        data=save({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()})
        new84(RUN/('epoch-%02d.safetensors'%e),data)
        for tta in (False,True):
            row=summarize(tta,e);row['checksum']=sha(data);row['allowed']=bool(history)and meets(row,history[0]);history.append(row)
            print(e,tta,row['allowed'],round(row['cut'],5),present(row['dev']),present(row['extra']),flush=True)
    best=max([history[0]]+[r for r in history if r['allowed']],key=lambda p:p['score'])
    json84(RUN/'choice.json',dict(plan=filehash(RUN/'plan.json'),history=history,best=best))
    print('selected',best['epoch'],best['flip'],best['cut'])
    if best['epoch']==0:new84(M/'android/Selected86.bytes',(M/'android/Compare85.bytes').read_bytes())
    else:export84(chosen86(),M/'android/Selected86.bytes',b'RBC5')
def chosen86():
    best=rd(RUN/'choice.json')['best']
    data=(RUN/('epoch-%02d.safetensors'%best['epoch'])).read_bytes()
    assert best['checksum']==sha(data)
    net=mobile85();net.load_state_dict(load(data))
    return net.eval()
if __name__=='__main__':run()

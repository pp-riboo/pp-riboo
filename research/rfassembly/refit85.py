"""Mobile-specific fine tuning with matched camera fit errors and calibrated abstention.
Candidate positions are only those visible in the clean manual model of the CURRENT step."""
from more85 import *
from student85 import chosen85,training85,seed25,torch,nn,batch85,log85,save,load,F as loss,predictions85
from mobile84 import export84
from patch85 import TYPES
from itertools import chain
S85=P/'v85/adapted'
SETTINGS=dict(seed=855105,epochs=8,updates=145,lr=.00044,
  method='Fine-tune compact verifier on stage training images after running the mobile camera solver. Auxiliary uncertain/occluded supervision. Same-architecture replay and v81 teacher, real weak group MIL in memory only. No step-specific score. No overrule of an obscured recheck.',
  selection='Dev only. A single threshold >=0.55 that exceeds the highest nominal real stage score. <=3 percent synthetic nominal false reviews and <=6 percent obstructed controls, and zero wrong-location real reviews. Maximize .35 omission, .22 structural hits, .15 small, .18 real group region and .10 paired restoration. Penalize off-slot recommendations. Always manual confirmation.',
  scope='Compare same student with old global crop calibration, step-level recalibration only, and the train-only fine tune. Evaluate held groups once after selection. No historical test choices.')
def candidates85(z):
    for key,q in chain(pairs85(z),extra_pairs85(z)):
        yield key,q,int(q.get('classes',1))
def matrix85():
    records=[];pairs=[];tally=Counter()
    for key,q,label in candidates85('train'):
        active=int(q['target'])
        offsets=[]
        for side in [0,1]:
            offset=-1
            aux=q['aux'][side];ok=valid85(aux,q['skip']);idx=np.flatnonzero(ok)
            for i in idx:
                target=(i==active);hint=(label if side and target else 0)
                if target and q['iou'][side]<.40 and hint!=6:hint=7
                if side and not target and label!=1:continue
                if target:offset=len(records)
                records.append((q['x'][side,i],hint));tally[TYPES[hint]]+=1
            offsets.append(offset)
        if min(offsets)>=0 and 1<=label<=5 and records[offsets[1]][1]==label and records[offsets[0]][1]==0:pairs.append(offsets)
    xx,yy=zip(*records,strict=True)
    neg=np.flatnonzero(np.array(yy)==0)
    hard=np.flatnonzero(np.array(yy)>=6)
    pr=np.array(pairs)
    w=np.bincount(yy)[np.array(yy)[pr[:,1]]]**-.46
    return NS(x=torch.from_numpy(np.stack(xx)).cuda(),y=torch.LongTensor(yy).cuda(),neg=neg,hard=hard,pairs=pr,prob=w/w.sum(),stats=dict(tally))
def reality85():
    groups=[];data=[];labels=[];neg=[]
    for case in actual85('train'):
        q=case.obs
        ok=valid85(q['aux'],q['skip'])
        ids=ok if case.proper else ok&case.group&(case.region>.1)
        if not np.any(ids):continue
        ix=np.arange(len(data),len(data)+int(ids.sum()))
        data.extend(q['x'][ids])
        if case.proper:neg.extend(ix.tolist())
        else:groups.append(ix)
    print('weak bags',len(groups),'clean slots',len(neg))
    return NS(x=torch.from_numpy(np.stack(data)).cuda(),groups=groups,neg=neg)
def photo85(x):
    x=x.float().permute(0,3,1,2)/255.;n=len(x)
    def r(c):return torch.rand(n,c,1,1,device='cuda')
    x[:,:3]=(x[:,:3]*(.85+.29*r(1))*(.92+.16*r(3))+.06*r(1)-.03).clip(0,1)**(.86+.31*r(1))
    x[:,:3]=(x[:,:3]+torch.randn_like(x[:,:3])*.012).clip(0,1)
    return x
def adjust(net,old,new,real,rng):
    xx,yy,soft=batch85(old,rng)
    pr=new.pairs[rng.choice(len(new.pairs),size=24,p=new.prob)]
    ix=torch.LongTensor(np.r_[pr.T.reshape(-1),rng.choice(new.neg,40),rng.choice(new.hard,14)]).cuda()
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
    logits=log85(c)
    pos=torch.stack([torch.logsumexp(g,0)-np.log(len(g))for g in logits[10:].split([len(g)for g in groups])])
    neg=logits[:10]
    weak=loss.softplus(.55-pos).mean()+loss.softplus(neg+.9).mean()+.30*loss.softplus(1.5+neg[:,None]-pos[None]).mean()
    return .67*previous+mobile+.22*weak
def supported85(x,aux,skip,p):
    ok=valid85(aux,skip)&(p[13]>=.54)&(p[15]>=.69)
    return ok
def make_dev():
    entries=[];tensors=[]
    def register(q,info):
        info['slice']=slice(len(tensors),len(tensors)+len(q['x']))
        info['mask']=supported85(q['x'],q['aux'],q['skip'],q['p'])
        tensors.extend(q['x']);entries.append(info)
    for key,q,label in candidates85('dev'):
        n=int(q['target'])
        for j in (0,1):
            reg=dict(x=q['x'][j],aux=q['aux'][j],skip=q['skip'],p=q['p'][j])
            register(reg,dict(real=False,role=label if j else 0,on=(np.arange(len(q['skip']))==n)&(q['iou'][j]>=.5),small=q['area']<350))
    for s in actual85('dev'):
        register(s.obs,dict(real=True,role=0 if s.proper else 2,on=s.group&(s.region>.1),small=False))
    return entries,torch.from_numpy(np.stack(tensors)).cuda()
def score_rows(net,inputs):
    rows,tensors=inputs
    predictions=predictions85(net,tensors)
    table=[]
    for q in rows:
        prob=predictions[q['slice']];p=prob[:,1:6].sum(1)
        eligible=q['mask']&(prob[:,6:8].sum(1)<.4)
        score=np.where(eligible,p,-1);i=int(score.argmax())
        table.append(dict(real=q['real'],role=q['role'],small=bool(q['small']),value=float(score[i]),right=bool(q['on'][i]and eligible[i]),
                     typed=int(1+np.argmax(prob[i,1:6])),has=bool(eligible.any()),all=bool(eligible.all())))
    return table
def stats85(rows,cut):
    m=defaultdict(Counter);prev=None
    for r in rows:
        label=r['role'];good=label==0;covered=label==6;alarm=r['value']>=cut;hit=alarm and r['right']
        if r['real']:
            name='real_normal'if good else'real_error'
            m[name].update(n=1,any=int(alarm),hit=int(hit),wrong=int(alarm and not hit),seen=int(r['has']),all=int(r['all']))
        elif good or covered:
            m['covered'if covered else 'normal'].update(n=1,fp=int(alarm),all=int(r['all']))
            prev=not alarm and r['all']
        else:
            for name in [TYPES[label]]+(['structure']if label!=1 else[])+(['small']if r['small']else[]):
                m[name].update(n=1,hit=int(hit),pair=int(hit and prev),wrong=int(alarm and not hit),kind=int(hit and label==r['typed']))
    def rate(k,t='hit'):return m[k][t]/max(1,m[k]['n'])
    metric=.35*rate('missing')+.22*rate('structure')+.15*rate('small')+.18*rate('real_error')+.10*rate('missing','pair')-.5*(rate('structure','wrong')+rate('missing','wrong'))-.45*rate('normal','fp')
    ok=m['real_normal']['any']==0 and m['real_error']['wrong']==0 and rate('normal','fp')<=.03 and rate('covered','fp')<=.06
    return dict(allowed=bool(ok),cut=round(cut,7),merit=round(metric,6),stats={k:dict(d)for k,d in m.items()})
def calibrated85(rows):
    low=.55
    for r in rows:
        if r['real'] and (r['role']==0 or not r['right']):low=max(low,r['value']+.0005)
    for group,budget in [(0,.03),(6,.06)]:
        samples=sorted([q['value']for q in rows if not q['real']and q['role']==group],reverse=True)
        if samples:low=max(low,samples[int(len(samples)*budget)]+.0005)
    return stats85(rows,low)
def refit85():
    init82();seed25(SETTINGS['seed']);net=chosen85().cuda().to(memory_format=torch.channels_last)
    old=training85();new=matrix85();real=reality85()
    dev=make_dev()
    print('handset train',new.stats,'paired',len(new.pairs),'dev photos',len(dev[0]),flush=True)
    json84(S85/'recipe.json',dict(method=SETTINGS,stats=new.stats,teacher=filehash(P/'v85/student/choice.json'),
           source=src('refit85','student85','patch85','more85','phone85'),data=filehash(EXTRA/'train/index.json')))
    opt=torch.optim.AdamW(net.parameters(),lr=SETTINGS['lr'],weight_decay=.01)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=SETTINGS['lr'],total_steps=SETTINGS['epochs']*SETTINGS['updates'],pct_start=.13)
    rng=np.random.default_rng(SETTINGS['seed']);history=[]
    for epoch in range(SETTINGS['epochs']+1):
        if epoch:
            net.train();values=[]
            for i in range(SETTINGS['updates']):
                opt.zero_grad(set_to_none=True)
                batch=adjust(net,old,new,real,rng)
                batch.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.3,error_if_nonfinite=True)
                opt.step();sch.step();values.append(float(batch.detach()))
        net.eval()
        scores=score_rows(net,dev)
        if not epoch:previous=stats85(scores,rd(P/'v85/student/choice.json')['choice']['threshold'])
        row=calibrated85(scores)
        b=save({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()})
        new84(S85/('student-%02d.safetensors'%epoch),b)
        row.update(epoch=epoch,checksum=sha(b),training_loss=round(float(np.mean(values)),5)if epoch else None)
        history.append(row)
        print(epoch,row['allowed'],row['merit'],round(row['cut'],3),[(k,row['stats'][k])for k in ['missing','real_error']],'normal',row['stats']['normal']['fp'],flush=True)
    best=max((x for x in history if x['allowed']),key=lambda a:a['merit'])
    json84(S85/'selection.json',dict(plan=filehash(S85/'recipe.json'),previous=previous,history=history,chosen=best))
    net=mobile85()
    export84(net,M/'android/Compare85.bytes',b'RBC5')
    print('selected',best['epoch'],best['cut'],flush=True)
def mobile85():
    chosen=rd(S85/'selection.json')['chosen'];net=chosen85()
    b=(S85/('student-%02d.safetensors'%chosen['epoch'])).read_bytes()
    assert chosen['checksum']==sha(b)
    net.load_state_dict(load(b))
    return net.eval()
if __name__=='__main__':refit85()

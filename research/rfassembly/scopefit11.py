"""Locked RF vs same RF with a tuned DINO tail. All candidate selection on training and development only."""
from scopecore11 import *
from safetensors.torch import save_file,load_file
TRIAL11=['new_head','dino_tail']
def counts11(split):return len(scope_catalog()[split])*len(SCENARIOS)*2
def experiment11():
    src=seal_sources11()
    return dict(protocol=src,train=sha09(FULLD/'train.json'),dev=sha09(FULLD/'dev.json'),
        n=counts11('train'),n_dev=counts11('dev'),
        code={p:sha09(A/p)for p in ['scopefit11.py','scopecore11.py']},seed=PLAN_FULL['seed'],
        parent=sha09(SCORE/'locked.json'),init=sealed_omr()['selection'],epochs=6,pairs=10,
        budgets=[.05,.02],use_test=False,approval=False)
def site_peak11(d,heat,m,weight=1.,idx=None):
    if idx is None:idx=torch.arange(m.shape[1],device=m.device)[None].expand(len(m),-1)
    owner=m[torch.arange(len(m),device=m.device)[:,None],idx]
    cover=d['surface'][:,9:10].float()/255.
    seen=owner*(1-cover)
    field=d['field'].float()
    term=.45*field[:,:1]+1.15*field[:,1:2]+weight*heat[:,None].clamp(-6,6)
    response=term+1.85*torch.log(seen.clamp_min(.00001))
    return response.masked_fill(seen<.03,-100.).flatten(2).argmax(2)
def propose11(d,p,heat,style='learned'):
    # First and second installation IDs are requested independently. Same score threshold, no duplicate sites.
    m=masks_for(d)
    allow=eligibility11(d,m)
    valid=(d['ids']>0)&d['valid']&d['usable'][:,None]
    scores=activated11(p).masked_fill(~allow,-60.)
    if style=='old':
        scores=d['old'].masked_fill(~valid,-60.)
    # Preserve the parent's first-maximum tie break, including on identical slots.
    first=scores.max(1,keepdim=True)
    second=scores.scatter(1,first.indices,-100.).max(1,keepdim=True)
    ix=torch.cat((first.indices,second.indices),1)
    s=torch.cat((first.values,second.values),1)
    b=torch.arange(len(s),device=s.device)[:,None]
    calls=d['ids'][b,ix]
    kind=p[b,ix,2:].argmax(2)+2
    if style=='old':
        term=d['field'][:,:1].float()+1.7*d['field'][:,1:].float()
        shown=m[b,ix]*(1-d['surface'][:,9:10].float()/255.)
        coords=(term+1.7*torch.log(shown.clamp_min(.0001))).flatten(2).argmax(2)
        kind=torch.full_like(kind,2)
    else:coords=site_peak11(d,heat,m,.9 if style=='omr'else 1.15,ix)
    ok=s>-55
    return dict(confidence=s,number=calls*ok,peak=coords,type=kind,usable=d['usable'])
def array11(x):return {k:v.detach().cpu().numpy()for k,v in x.items()}
@torch.no_grad()
def score11(net,head,q,reference=False,chunk=30):
    out={}
    def add(k,x):out.setdefault(k,[]).append(array11(x))
    for i in range(0,len(q['ids']),chunk):
        part=batch_select(q,slice(i,i+chunk))
        if reference:
            a,b=nn_input(part,False)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                features=runback(net,a)
                z,h=head(part,b,features)
                current=group_inputs(part)
                zz,j=head(current,b,features)
            add('all10',propose11(part,z,h,'old'))
            add('stage10',propose11(current,zz,j,'omr'))
            add('expanded10',propose11(part,z,h,'omr'))
        else:
            z,h,_=call11(net,head,part,False)
            add('trained',propose11(part,z,h))
    return {k:concat11(v)for k,v in out.items()}
def np_results(p):
    return {k:np.asarray(v)for k,v in p.items()}
def truth11(g,meta):
    t={k:g[k].cpu().numpy()for k in ['edited','visible','known_change']}
    m=meta['modes'];active=t['visible']&t['known_change']
    t['valid']=active.any(1)
    t['mode']=m
    t['expected']=np.where(m=='substitute',5,np.where(m=='shift',4,np.where(m=='color',3,2)))
    t['single']=np.isin(m,['new_clear','new_partial','past_clear','past_partial','random_crop'])
    t['both']=active.sum(1)==2
    t['order']=np.repeat(np.int32([np.pad(r['targets'],(0,2-len(r['targets'])))for r in meta['pairs']]),2,axis=0)
    return t
def compute11(p,t,meta,threshold):
    n=len(t['edited'])
    y=p['confidence']>=threshold
    x=p['peak']%48*8+4;row=p['peak']//48*8+4
    area=meta['regions']
    inside=[]
    for j in range(2):
        bits=area[np.arange(n)[:,None]//2,j,row,x//8]
        match=((((bits>>(7-x%8))&1)>0)&(p['number']==t['order'][:,j:j+1]))
        inside.append(match)
    sm=t['visible'][np.arange(n)[:,None],(p['number']-1).clip(min=0)]&(p['number']>0)
    location=(inside[0]|inside[1])&sm
    exact=y&location
    return dict(alarm=y[:,0],hit=(sm&y)[:,0],both=exact[:,0],typed=(exact&(p['type']==t['expected'][:,None]))[:,0],
            multiple=y[:,1],both_multi=exact.all(1),either=exact.any(1),second_false=y[:,1]&~sm[:,1],
            possible=sm[:,0],peak_possible=location[:,0])
def cutoff11(scores,normal,budget):
    choices=np.sort(scores[normal])
    return max(-1.0,float(choices[-1-int(budget*len(choices))])+.0001)
def development11(p,t,meta,budget=.05,fixed=None):
    norm=~t['edited'];scores=p['confidence'][:,0]
    cut=cutoff11(scores,norm,budget)if fixed is None else float(fixed)
    z=compute11(p,t,meta,cut)
    pos=t['valid'];single=t['single']&pos
    alternative=pos&np.isin(t['mode'],['color','shift','substitute'])
    old=pos&np.isin(t['mode'],['past_clear','past_partial'])
    new=pos&np.isin(t['mode'],['new_clear','new_partial'])
    def frac(s,v):return np.count_nonzero(s&v)/max(np.count_nonzero(s),1)
    util=(.30*frac(single,z['both'])+.13*frac(single,z['hit'])+.10*min(frac(old,z['both']),frac(new,z['both']))+
        .155*frac(alternative,z['both'])+.145*frac(alternative,z['typed'])+.125*frac(t['both'],z['both_multi'])-
        .8*frac(norm,z['alarm'])-.09*frac(single,z['second_false']))
    return dict(threshold=cut,utility=float(util),controls=int(norm.sum()),false=int(z['alarm'][norm].sum()),
        both=int(z['both'][single].sum()),n=int(single.sum()),prev=int(z['both'][old].sum()),now=int(z['both'][new].sum()),
        other=int(z['typed'][alternative].sum()),other_n=int(alternative.sum()),multi=int(z['both_multi'][t['both']].sum()),
        multi_n=int(t['both'].sum()))
def get_model11(key):
    assert key in TRIAL11
    p=RUN11/key
    info=read09(p/'run.json')
    assert info['config']==experiment11()
    fp=p/info['file']
    assert info['sha256']==sha09(fp)
    net,head,_=full_init11(False)
    tensors=load_file(str(fp))
    changes={k:w for k,w in tensors.items()if k.startswith('backbone.')}
    assert len(changes)==(82 if key=='dino_tail'else 0)
    assert sum('encoder.'in name for name in changes)==(56 if changes else 0)
    if changes:assert not net.load_state_dict(changes,strict=False).unexpected_keys
    head.load_state_dict({k[4:]:w for k,w in tensors.items()if k.startswith('aux.')})
    return net.eval(),head.eval(),info
def train11(key,d,g,dev,targets,meta):
    p=RUN11/key;p.mkdir(parents=True,exist_ok=True)
    cfg=experiment11()
    assert key in TRIAL11 and not (FULL/'lock.json').exists()
    if (p/'run.json').exists():
        get_model11(key);return
    tune=key=='dino_tail'
    net,head,groups=full_init11(tune)
    backup={k:w.detach().cpu().clone()for k,w in net.named_parameters()if w.requires_grad}
    before={k:w.detach().cpu().clone()for k,w in head.named_parameters()}
    rates=[.00094,1.9e-6,1.15e-5][:len(groups)]
    opt=torch.optim.AdamW([{'params':q,'lr':rate}for q,rate in zip(groups,rates)],weight_decay=.022)
    pairs=len(g['y'])//2
    per_epoch=math.ceil(pairs/cfg['pairs'])
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=rates,total_steps=cfg['epochs']*per_epoch,pct_start=.14,div_factor=17.,final_div_factor=45.)
    print('begin',key,'pairs',pairs,'updates',per_epoch*cfg['epochs'],flush=True)
    best=None;history=[];start=perf_counter()
    for epoch in range(1,cfg['epochs']+1):
        torch.manual_seed(cfg['seed']+epoch*31)
        head.train()
        losses=[]
        for b,ix in enumerate(torch.randperm(pairs,device='cuda').split(cfg['pairs'])):
            subset=(2*ix[:,None]+torch.arange(2,device='cuda')).flatten()
            inputs=batch_select(d,subset)
            labels=batch_select(g,subset)
            opt.zero_grad(set_to_none=True)
            value=loss11(inputs,labels,call11(net,head,inputs,True))
            value.backward()
            torch.nn.utils.clip_grad_norm_(groups[0],1.35,error_if_nonfinite=True)
            if tune:torch.nn.utils.clip_grad_norm_(groups[1]+groups[2],.35,error_if_nonfinite=True)
            opt.step();schedule.step()
            losses.append(float(value.detach()))
            if (b+1)%200==0:print(key,epoch,b+1,'of',per_epoch,'loss',round(float(np.mean(losses[-125:])),5),flush=True)
        head.eval()
        f=score11(net,head,dev)['trained']
        assert np.isfinite(f['confidence']).all()
        normal,safe=[development11(f,targets,meta,k)for k in cfg['budgets']]
        assert normal['false']<=.05*normal['controls']and safe['false']<=.02*safe['controls']
        changes={k:w.detach().cpu().contiguous().clone()for k,w in net.named_parameters()if k in backup and not torch.equal(backup[k],w.detach().cpu())}
        dino=sum(k.startswith('backbone.0.encoder.')for k in changes)
        assert dino==(56 if tune else 0)and len(changes)==(82 if tune else 0)
        changed=sum(not torch.equal(v.cpu().detach(),before[k])for k,v in head.named_parameters())
        assert changed==len(before)
        record=dict(epoch=epoch,head_changed=changed,dino_changed=dino,backbone_changed=len(changes),dev=normal,conservative=safe,mean_loss=float(np.mean(losses)))
        history.append(record)
        if best is None or normal['utility']>best['dev']['utility']:
            best=record
            fp=p/f'epoch-{epoch}.safetensors'
            result={**changes,**{'aux.'+k:v.detach().cpu().contiguous()for k,v in head.state_dict().items()}}
            if fp.is_file():
                previous=load_file(str(fp));assert all(torch.equal(v,previous[k])for k,v in result.items())
            else:save_file(result,str(fp))
        print('dev',key,epoch,'slot+point',normal['both'],normal['n'],'other',normal['other'],'double',normal['multi'],'fp',normal['false'],'time',round(perf_counter()-start,1),flush=True)
    fp=p/('epoch-'+str(best['epoch'])+'.safetensors')
    frozen_file(p/'run.json',dict(config=cfg,trial=key,file=fp.name,sha256=sha09(fp),selected=best,steps=cfg['epochs']*per_epoch,learning_rates=rates,history=history))
def jobs():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    dev,t,m=load_table11('dev')
    gt=truth11(t,m)
    print('dev loaded',len(dev['ids']),flush=True)
    d,g,_=load_table11('train')
    del _
    print('train loaded',len(d['ids']),flush=True)
    for name in TRIAL11:
        train11(name,d,g,dev,gt,m)
        torch.cuda.empty_cache()
if __name__=='__main__':jobs()

"""Convex GPU learning with work-disjoint OOF operating-point selection."""
from roi import *
from model import auc

def transform(raw,cal,pool,scale=None):
    z=centered(raw,cal,pool)
    return z if scale is None else (z/scale).clamp(-6,6)

def logits(b,raw,cal):
    x=transform(raw,cal,b['pooled_scale'],b['scale'])
    return (x.cuda().double()@b['weight'].cuda()+b['bias'].cuda()).cpu()

def normalized_logits(b,raw,cal=None):
    cal=b['normal_features'] if cal is None else cal
    support=torch.cat([logits(b,cal[i:i+1],torch.cat((cal[:i],cal[i+1:]))) for i in range(len(cal))])
    center=support.median();scale=(.5*support.var(unbiased=False)+.5*b['normal_logit_variance']+.05**2).sqrt()
    return (logits(b,raw,cal)-center)/scale

def fit(c,raw,registered,works,reg,seed,robust=False):
    ids=[i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category'] in works and (r['role']=='calibration' or (r['role'] in ['fit','test'] and registered[i]))]
    cal=[i for i in ids if c.rows[i]['role']=='calibration'];pool=(torch.quantile(raw[cal],.75,dim=0)-torch.quantile(raw[cal],.25,dim=0))/1.349;groups=[c.rows[i]['category'] for i in ids]
    xx=torch.stack([transform(raw[i:i+1],raw[[j for j in c.ids(c.rows[i]['category'],'calibration') if j!=i]],pool)[0] for i in ids]);scale=xx.square().mean(0).sqrt().clamp_min(.2);tx=(xx/scale).clamp(-6,6).cuda().double();ty=c.y[ids].cuda().double();tw=group_weights(ty.cpu(),groups).cuda().double();pairs=[]
    for cat in works:pairs.append(([i for i,g in enumerate(groups) if g==cat and ty[i]>0],[i for i,g in enumerate(groups) if g==cat and ty[i]==0]))
    assert all(p and n for p,n in pairs)
    torch.manual_seed(seed);m=torch.nn.Linear(raw.shape[1],1).cuda().double();initial=snapshot(m);opt=torch.optim.LBFGS(m.parameters(),lr=1.,max_iter=400,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');calls=[0]
    def closure():
        opt.zero_grad();z=m(tx).flatten();each=F.binary_cross_entropy_with_logits(z,ty,reduction='none');bce=(each*tw).sum();rank=torch.stack([F.softplus(1-z[p,None]+z[n][None,:]).mean() for p,n in pairs]).mean()
        if robust:
            workloss=torch.stack([.5*(each[p].mean()+each[n].mean()) for p,n in pairs]);worst=.2*(torch.logsumexp(workloss/.2,0)-np.log(len(pairs)));bce=.75*bce+.25*worst
        loss=bce+.2*rank+reg/2*sum(p.square().sum() for p in m.parameters());loss.backward();calls[0]+=1;return loss
    first=float(closure().detach());opt.step(closure);last=float(closure().detach())
    b={'weight':m.weight.detach().cpu().flatten(),'bias':m.bias.detach().cpu().reshape(()),'pooled_scale':pool,'scale':scale,'lambda':reg,'seed':seed,'training_works':works,'training_paths':[c.rows[i]['path'] for i in ids],'parameters':raw.shape[1]+1,'initial_objective':first,'final_objective':last,'gradient_max':max(float(p.grad.abs().max()) for p in m.parameters()),'closure_calls':calls[0],'max_weight_delta':max(float((v.detach().cpu()-initial[n]).abs().max()) for n,v in m.state_dict().items()),'can_advance':False}
    variances=[]
    for cat in works:
        cc=raw[c.ids(cat,'calibration')];ss=torch.cat([logits(b,cc[i:i+1],torch.cat((cc[:i],cc[i+1:]))) for i in range(len(cc))]);variances.append(ss.var(unbiased=False))
    b['normal_logit_variance']=torch.stack(variances).mean();return b

def operating_point(rows):
    y=torch.tensor([r['label'] for r in rows]);s=torch.tensor([r['score'] for r in rows],dtype=torch.double);cats=sorted({r['category'] for r in rows});best=None
    for threshold in sorted(set([0.,1.]+s.tolist())):
        met=metrics(y,s,threshold);per={cat:metrics(y[[r['category']==cat for r in rows]],s[[r['category']==cat for r in rows]],threshold) for cat in cats}
        if met['false_positive_rate']>.2+1e-9 or max(v['false_positive_rate'] for v in per.values())>.4+1e-9:continue
        f1=float(np.mean([2*v['hits']/max(1,v['hits']+v['missing']+v['false_alarms']) for v in per.values()]));key=(f1,-met['false_positive_rate'],threshold)
        if best is None or key>best[0]:best=(key,{**met,'mean_work_f1':f1,'by_category':per})
    assert best is not None
    return best

def summarize15(pred):
    return {**aggregate(pred),'by_category':{cat:aggregate([r for r in pred if r['category']==cat]) for cat in sorted({r['category'] for r in pred})},'accepted_registration':aggregate([r for r in pred if r['registration_success']])}

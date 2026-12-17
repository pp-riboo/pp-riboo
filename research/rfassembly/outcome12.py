"""Common decoder for 48- and 192-wide predictions. Ground truth used only by training/development or post-lock scoring."""
from paired12 import *
from scopefit11 import cutoff11
def simplify12(v):
    cell=v['peak']
    return dict(confidence=v['confidence'],number=v['number'],type=v['type'],
        x=cell%48*8+4,y=cell//48*8+4,available=v['usable'])
def positions12(d,ids,field):
    # Restrict a suggested correction point to an actually rendered pixel of that installation.
    # The 384x384 image contains 192x192 possible point centres. No true location is available here.
    allowed=d['hi'][:,None]==ids[:,:,None,None]
    oc=d['surface'][:,9:10].float()/255.
    visible=(1.-F.interpolate(oc,192,mode='bilinear',align_corners=False))
    inside=allowed.float()*visible
    middle=F.avg_pool2d(inside,5,1,2)
    plateau=F.avg_pool2d(inside,11,1,5)
    prior=1.95*(middle+.13).log()+.51*(plateau+.14).log()+1.5*(visible+.003).log()
    score=field[:,None]+prior
    cell=score.masked_fill(~allowed,-1e4).flatten(2).argmax(2)
    return cell%192*2+1,cell//192*2+1
def forecast12(d,out):
    s=out['alarm'].float().masked_fill(~out['allow'],-60.)
    first=s.max(1,keepdim=True)
    second=s.scatter(1,first.indices,-120.).max(1,keepdim=True)
    ix=torch.cat([first.indices,second.indices],1)
    score=torch.cat([first.values,second.values],1)
    b=torch.arange(len(s),device=s.device)[:,None]
    ids=d['ids'][b,ix]*(score>-55)
    logits=out['type'][b,ix].float()
    old=d['field'][:,:1].float().clamp(-7,7)*.31+d['field'][:,1:2].float()*1.15+.44*out['prior'][:,None].clamp(-8,8)
    cue=F.interpolate(old,192,mode='bilinear',align_corners=False)[:,0]
    field=.75*out['heat'].clamp(-11,8)+cue
    x,y=positions12(d,ids,field)
    kind=logits.argmax(2)+2
    return {k:v.detach().cpu().numpy()for k,v in dict(confidence=score,number=ids,type=kind,x=x,y=y,available=d['usable']).items()}
@torch.no_grad()
def propose12(net,head,q,chunk=20):
    rows=[]
    for i in range(0,len(q['im']),chunk):
        data=batch_select(q,slice(i,i+chunk))
        out=forward12(net,head,data,False)
        rows.append(forecast12(data,out))
    result=concat11(rows)
    assert np.isfinite(result['confidence']).all()
    return result
@torch.no_grad()
def control12(net,base,q,point_only=False):
    # Reproduce v11's BF16 inference batch shape. A different batch size alters
    # a few borderline decisions even when all inputs and parameters are equal.
    p=score11(net,base,q,chunk=30)['trained']
    baseline=simplify12(p)
    if not point_only:return baseline
    ids=torch.as_tensor(baseline['number'],device='cuda')
    steps=[]
    for i in range(0,len(ids),24):
        v=slice(i,i+24)
        data=batch_select(q,v)
        k=torch.as_tensor(p['peak'][v],device='cuda')
        y0,x0=torch.meshgrid(torch.arange(192,device='cuda'),torch.arange(192,device='cuda'),indexing='ij')
        dx=x0+.5-(k%48*4+2)[:,:,None,None]
        dy=y0+.5-(k//48*4+2)[:,:,None,None]
        cost=(.0625*(dx**2+dy**2)).clamp_max(300.)
        active=data['hi'][:,None]==ids[v,:,None,None]
        cover=F.interpolate(data['surface'][:,9:10].float()/255.,192,mode='bilinear',align_corners=False)
        surface=active.float()*(1.-cover)
        scores=-cost+1.7*(F.avg_pool2d(surface,5,1,2)+.13).log()+1.4*(1.03-cover).log()
        index=scores.masked_fill(~active,-1e4).flatten(2).argmax(2)
        x=torch.where(active.flatten(2).any(2),index%192*2+1,k%48*8+4)
        y=torch.where(active.flatten(2).any(2),index//192*2+1,k//48*8+4)
        steps.append(dict(x=x.cpu().numpy(),y=y.cpu().numpy()))
    return baseline,dict(baseline,**concat11(steps))
def unpack12(answers,regions,known,products,train_designs=None,records=None):
    n=len(answers)*2
    targets=np.int32([q['targets']+[0]*(2-len(q['targets'])) for q in answers])
    visible=np.array([[not t['equal'] and a>0 and b>0 for a,b in zip(t['visible'],t['changed_pixels'])]+[False]*(2-len(t['targets']))for t in answers])
    edit=np.arange(n)%2==1
    true_slot=targets.repeat(2,axis=0)
    usable=visible.repeat(2,axis=0)&edit[:,None]
    modes=np.array([e['mode']for e in answers]).repeat(2)
    kind=np.array([{'color':3,'shift':4,'substitute':5}.get(e['kind'],2)for e in answers]).repeat(2)
    area=np.int32([e['visible'][0]for e in answers]).repeat(2)
    single=(kind==2)&(modes!='double')&(modes!='hidden')
    new=[];same=[]
    if train_designs is not None and records is not None:
        for i,r in enumerate(answers):
            parts=records[products[i*2]]['part']
            a=parts[r['targets'][0]-1]
            new.append(a['design']not in train_designs)
            same.append(sum(t['color']==a['color']for t in parts)>1)
    return dict(edit=edit,targets=true_slot,active=usable,valid=usable.any(1),two=usable.all(1),mode=modes,
        single=single,kind=kind,area=area,known=np.asarray(known,dtype=bool),product=np.asarray(products),
        mask=regions,new_design=np.asarray(new,dtype=bool).repeat(2),same_color=np.asarray(same,dtype=bool).repeat(2))
def assess12(p,t,policy):
    cut=np.where(t['known'],policy['rgb'],policy['neutral'])
    alarm=(p['confidence']>=cut[:,None])&(p['number']>0)
    assert not np.any(alarm[:,1]&~alarm[:,0])
    assert np.all((p['x']>=0)&(p['x']<384)&(p['y']>=0)&(p['y']<384))
    hit=np.zeros_like(alarm);valid=np.zeros_like(alarm)
    for j in range(2):
        site=(p['number']==t['targets'][:,j:j+1])&t['active'][:,j:j+1]
        b=t['mask'][np.arange(len(alarm))[:,None]//2,j,p['y'],p['x']//8]
        pixel=((b>>(7-p['x']%8))&1)>0
        hit|=site
        valid|=site&pixel
    loc=alarm&valid
    exact=alarm&hit
    return dict(alarm=alarm[:,0],site=exact[:,0],both=loc[:,0],typed=(loc&(p['type']==t['kind'][:,None]))[:,0],
        possible=valid[:,0],second=alarm[:,1],multi=loc.all(1),wrong_secondary=alarm[:,1]&~hit[:,1],
        wrong_primary=alarm[:,0]&~hit[:,0],any_location=loc.any(1))
def develop12(p,t,budget=.05,fixed=None):
    norm=~t['edit'];known=t['known']
    if fixed is None:
        fixed={n:cutoff11(p['confidence'][:,0],norm&(known==x),budget)for n,x in [('rgb',True),('neutral',False)]}
    x=assess12(p,t,fixed)
    ok=t['valid']
    single=t['single']&known&ok
    small=single&(t['area']<256)
    neutral=t['single']&~known&ok
    other=ok&known&(t['kind']>=3)
    old=ok&known&np.isin(t['mode'],['past_clear','past_partial'])
    multiple=ok&known&t['two']
    def mean(m,k):return float(x[k][m].mean())if np.any(m)else 0.
    def nr(m,k):return int(x[k][m].sum())
    score=(.32*mean(single,'both')+.15*mean(small,'both')+.18*mean(other,'typed')+
        .12*mean(old,'both')+.08*mean(multiple,'multi')+.15*mean(neutral,'both')
        -.48*mean(norm&known,'alarm')-.20*mean(norm&~known,'alarm')-.09*mean(single,'wrong_secondary'))
    return dict(policy=fixed,utility=score,both=nr(single,'both'),n=int(single.sum()),typed=nr(other,'typed'),
        small=nr(small,'both'),small_n=int(small.sum()),past=nr(old,'both'),multi=nr(multiple,'multi'),
        fp=nr(known&norm,'alarm'),normal=int((known&norm).sum()),neutral=nr(neutral,'both'),
        neutral_n=int(neutral.sum()),neutral_fp=nr(~known&norm,'alarm'),neutral_controls=int((~known&norm).sum()))
def data12(split,truth=True,prior=False,limit=None,device='cuda'):
    if split=='test' and truth:assert PRED12.is_file()
    if split=='train':raise ValueError('use training minibatches')
    x=[];records=[];areas=[];idx=[];avail=[]
    catalog=groups12()[split]
    for j,row in enumerate(catalog[:limit]):
        if truth:
            obs,a,b=item12(split,j,True,prior)
            records+=a;areas.append(b)
        else:obs=item12(split,j,False,prior)
        x.append(obs)
        known=np.arange(len(obs['im']))<len(obs['im'])-2*len(PAIR12)
        if not prior:assert np.array_equal(known,obs['rgb_known'])
        avail.extend(known);idx.extend([j]*len(known))
    cubes={k:torch.as_tensor(np.concatenate([q[k]for q in x]),device=device)for k in x[0]}
    if not truth:return cubes
    return cubes,unpack12(records,np.concatenate(areas),avail,idx,{r['design']for a in groups12()['train']for r in a['part']},catalog)
def development_controls12():
    cfg=verify_scope11();base=cfg['selected']
    old,h,_=get_model11(base)
    q,t=data12('dev',prior=True)
    before=control12(old,h,q)
    del q
    q,t=data12('dev')
    changed,local=control12(old,h,q,True)
    rule=cfg['policies'][base]['threshold']
    fixed=dict(rgb=rule,neutral=rule)
    report={}
    for k,z,b in [('prior11',before,fixed),('fine11',changed,fixed),('fine_pixel11',local,fixed),('calibrated11',before,None),('contour11',changed,None),('pixel11',local,None)]:
        item=develop12(z,t,fixed=b)
        report[k]=item
        print(k,'n',item['n'],'both',item['both'],'fp',item['fp'],'small',item['small'],'type',item['typed'],
              'neutral',item['neutral'],item['neutral_n'],'fp',item['neutral_fp'],'u',round(item['utility'],5),flush=True)
    original=read09(HOME12/'alignment-results12.json')['arms']
    for k,name in [('prior11','prior'),('fine11','fine')]:
        old_score=original[name]['same_cut']
        for field,prop in [('both','both'),('fp','fp'),('small','small_both'),('typed','other_typed')]:
            assert report[k][field]==old_score[prop],(k,field,report[k][field],old_score[prop])
    fp=HOME12/'development-controls12.json'
    frozen_file(fp,dict(dev=sha09(INPUT12/'dev.json'),parent=sha09(FULL/'lock.json'),baseline=report,script=sha09(A/'outcome12.py')))
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    development_controls12()

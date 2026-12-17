from train05 import *
def project(ctl):
    root=W if ctl in roots or ctl=='05' else W/('control'+ctl[:2])
    lock=read(root/'locked.json')
    for k,v in lock['code'].items():assert sha(A/k)==v
    for k,v in lock['data'].items():assert sha(W/k)==v
    assert lock['mad']==sha(W/'mad.json') and lock['pixie']==sha(W/'pixie.json')
    ver='04' if ctl=='05' else ctl[:2]
    if ctl in roots:return None,ver,lock['rules'][ctl]['threshold']
    path=root/'paired-head.safetensors'
    assert sha(path)==lock['head'] and read(roots[ver]/'freeze.json')['sha256']==lock['base']
    head=PairHead()
    head.load_state_dict(load_file(str(path)),strict=True)
    return head.cuda().eval(),ver,lock['rules']['05' if ctl=='05' else 'control']['threshold']
def rank(s,y):
    a=s[y==1];b=s[y==0];diff=a[:,None]-b[None,:]
    return round(float(((diff>0)+.5*(diff==0)).mean()),5)
def score(s,c,y,t):
    result=report(s,c,y,t)
    if not result['tp']+result['fp']:result['precision_clean']=None
    if not result['tp']+result['fp']+result['cover_alerts']:result['precision_with_covers']=None
    return result
@torch.no_grad()
def main():
    seed()
    versions=['01','03','04','01paired','03paired','05']
    models={k:project(k) for k in versions}
    rules={}
    for k,(h,v,t) in models.items():
        d=dataset(v,'dev');s,c=infer(h,d);y=d['y'].cpu().numpy()
        # One dev clean alarm allowed among 15. Lowest cutoff allowing that budget.
        clean=np.where(c,-1.,s)[y==0]
        q=float(np.nextafter(np.sort(clean)[-2],np.float64(2.),dtype=np.float32))
        rules[k]=dict(planned=t,common=q)
    decision=dict(rules=rules,code=sha(A/'evaluate05.py'),lock=sha(W/'locked.json'))
    if (W/'scores-lock.json').exists():assert read(W/'scores-lock.json')==decision
    else:save(W/'scores-lock.json',decision)
    paths=read(R/'assembly_real_v57/manifest.json')
    selected={r['source_hash'] for r in read(V/'manual.json') if r['split']=='test' and any('o' in f for f in r['flags'])}
    natural=[]
    for r in paths:
        if r['split']=='test':
            natural.append(r['sha256'] in selected)
            if not r['label']:natural.append(False)
    assert sum(natural)==4
    summary={}
    for k,(h,v,t) in models.items():
        summary[k]={}
        for split in ['test','pixie']:
            d=dataset(v,split);s,c=infer(h,d);y=d['y'].cpu().numpy()
            groups=np.load(W/f'{v}-{split}.npz',allow_pickle=False)['group']
            out={'auc_clean':rank(s,y)}
            for key,th in rules[k].items():out[key]=score(s,c,y,th)
            if split=='test':
                out['groups']={str(g):score(s[groups==g],c[groups==g],y[groups==g],t) for g in np.unique(groups)}
                out['natural_partial']=score(s[natural],c[natural],y[natural],t)
                maps=(d['nov'] if h is None else h(d['x'])[0][:,0]).flatten(1)
                peak=maps.argmax(1)
                fg=d['gt'].flatten(1).gather(1,peak[:,None]).squeeze(1).cpu().numpy()>0
                out['peak_intersects_gt_when_alerting']=int(((s>=t)&~c&fg&(y==1)).sum())
            summary[k][split]=out
        print(k,summary[k]['test']['planned'],flush=True)
    save(A/'metrics05.json',dict(decision=decision,scores=summary,source=cfg['parent'],scope="MAD real, artificial covers, PIXIE mixed errors",automatic_approval=False))
if __name__=='__main__':main()

"""Train a surface/visibility output, freezing all selected part-detector weights. Compare only on development scenes."""
from dense28 import *
LEARN28=S28/'readout'
BASIS28=LEARN28/'basis.json'
RESULT28=LEARN28/'result.json'
METHOD28=dict(epochs=12,batch=16,peak=.00065,start=.10,seed=SEED28,repeat_camera=2,
   schedule='Shuffle all train OMR and twice all real observations per pass. Random roll/reflection with normals, crop, illumination, optical blur and card. No exposure from evaluation.',
   shared='RF-DETR-Seg Small with the internal DINOv2 and the recognition head from the v26 development winner. All v26 weights fixed. Only surface output layers are updated.',
   choose='0.4 camera, 0.35 camera with cover and 0.25 CAD. 0.32 visible IoU + 0.20 full IoU + 0.25 under-30-degree surface fraction + 0.09 edge IoU + 0.08 recall of inserted cover + 0.06 fraction of correctly uncovered pixels. Earliest in a tie.',
   information='No installed-part approval, no use of target error labels. A missing part is not a hidden normal part.')
def raw28(module):
    return {k:x.detach().cpu().contiguous().clone()for k,x in module.state_dict().items()}
def digest28(module):
    return stampweights20(raw28(module))
def schedule28():
    return dict(settings=METHOD28,model=sha09(CHOSEN26),source=sha09(META28),script=codes24('fit28 dense28 surface28 advance26'),
           groups={z:sha09(FACES28/(z+'.json'))for z in ['dev','train']})
def utility28(detail):
    total=0.
    for key,c in [('camera',.40),('camera_cover',.35),('cad',.25)]:
        q=detail[key]
        total+=c*(.32*q['visible']+.20*q['shape']+.25*q['under30']+.09*q['line']+.08*q['cover_recall']+.06*(1.-q['false_covered']))
    return round(total,7)
@torch.inference_mode()
def eval28(net,head,dev,detail=False):
    head.eval();net.eval();results={};logs={}
    torch.manual_seed(SEED28+61)
    # The same batch shape and random occluders for every checkpoint.
    for role in ['camera','camera_cover','cad']:
        data=dev[role.split('_')[0]]
        scores=defaultdict(list);h=hashlib.sha256()
        for i in range(0,len(data),METHOD28['batch']):
            frames,g=transfer28(data[i:i+METHOD28['batch']],False,role.endswith('cover'))
            p=dense28(net,head,frames)
            stats=score_map28(p,g)
            for k,v in stats.items():scores[k].append(v.float().cpu())
            values=(torch.cat([p[k].sigmoid()for k in ('visible','entire','cover','line')],1)*255.).round().byte()
            h.update(values.cpu().contiguous().numpy().tobytes())
        cols={k:torch.cat(b).numpy()for k,b in scores.items()}
        keep=cols['has_cover']>.5
        r={k:round(float(s.mean()),6)for k,s in cols.items()if k!='has_cover'}
        r.update(n=len(data),covered=int(keep.sum()),cover_recall=round(float(cols['cover_recall'][keep].mean()),6)if keep.any()else 0.,
            pixel_digest=h.hexdigest(),low_visible=round(float(np.quantile(cols['visible'],.1)),6))
        results[role]=r
        if detail:logs[role]={k:v.tolist()for k,v in cols.items()}
    return dict(sets=results,utility=utility28(results),details=logs)
def route28(d,epoch):
    rng=np.random.default_rng(SEED28+433*epoch)
    examples=[('cad',i)for i in range(len(d['cad']))]
    examples.extend([('camera',i)for i in range(len(d['camera']))]*METHOD28['repeat_camera'])
    rng.shuffle(examples)
    return examples
def shorthand28(d):
    return [[k]+[r[s]for s in ['visible','shape','under30','cover_recall','false_covered']]for k,r in d['sets'].items()]
def winner28(rows):return max(rows,key=lambda a:(a['dev']['utility'],-a['epoch']))
def readout28():
    data=read09(RESULT28)
    assert data['schedule']==sha09(BASIS28)and read09(BASIS28)['settings']==schedule28()
    assert data['chosen']==winner28(data['log'])
    assert data['steps']==data['log'][-1]['updates']
    for s in data['log']:
        path=LEARN28/s['file']
        assert s['sha']==sha09(path)and read09(path.with_suffix('.json'))==s
    return data
def train28():
    seed25(SEED28)
    if RESULT28.exists():return readout28()
    cfg=schedule28()
    w,h=reload26()
    net=w.net.requires_grad_(False).eval()
    torch.manual_seed(SEED28)
    branch=Surface28().cuda()
    basis=dict(settings=cfg,encoder=digest28(net),recognition=digest28(h),before=digest28(branch),
             learned=sum(p.numel()for p in branch.parameters()),frozen=sum(p.numel()for p in net.parameters()))
    frozen_file(BASIS28,basis)
    data=open28('train');dev=open28('dev')
    lr=METHOD28['peak'];batch=METHOD28['batch']
    epochs=METHOD28['epochs']
    updates=math.ceil(len(route28(data,1))/batch)*epochs
    opt=torch.optim.AdamW(branch.parameters(),lr=lr,weight_decay=.014)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,pct_start=METHOD28['start'],total_steps=updates,final_div_factor=22.)
    tic=perf_counter();history=[];step=0
    print('new output',basis['learned'],'fixed net',basis['frozen'],'updates',updates,flush=True)
    # If interrupted, replay training deterministically and verify earlier checkpoint tensors instead of replacing them.
    for ep in range(1,epochs+1):
        branch.train();torch.manual_seed(SEED28+11591*ep)
        rows=route28(data,ep)
        total=torch.zeros(8,device='cuda')
        for j in range(0,len(rows),batch):
            block=rows[j:j+batch];inp=np.stack([data[k][i]for k,i in block])
            opt.zero_grad(set_to_none=True)
            x,target=transfer28(inp,True)
            out=dense28(net,branch,x)
            loss,stats=objective28(out,target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(branch.parameters(),1.1,error_if_nonfinite=True)
            opt.step();scheduler.step();step+=1
            total+=stats*len(block)
            if j==0 and ep==1:
                assert all(p.grad is None for p in net.parameters())and all(p.grad is not None for p in branch.parameters())
            if step%220==1:print('surface',ep,step,updates,total[0].item()/min(j+batch,len(rows)),int(perf_counter()-tic),'s',flush=True)
        assert digest28(net)==basis['encoder']and digest28(h)==basis['recognition']
        metrics=eval28(net,branch,dev)
        path=LEARN28/f'surface-{ep:02}.safetensors'
        keys=raw28(branch)
        assert stampweights20(keys)!=basis['before']and all(torch.isfinite(x).all()for x in keys.values())
        if not path.is_file():save_file(keys,str(path))
        else:
            frozen=load_file(str(path));assert set(frozen)==set(keys)and all(torch.equal(keys[k],frozen[k])for k in keys)
        q=dict(epoch=ep,file=path.name,sha=sha09(path),examples=len(rows),updates=step,
           order=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),loss=(total/len(rows)).tolist(),dev=metrics)
        frozen_file(path.with_suffix('.json'),q);history.append(q)
        print('dev',ep,metrics['utility'],shorthand28(metrics),int(perf_counter()-tic),'s',flush=True)
    assert updates==step
    frozen_file(RESULT28,dict(schedule=sha09(BASIS28),steps=step,log=history,chosen=winner28(history),auto=False))
    print('winner',readout28()['chosen']['epoch'],flush=True)
def latest28():
    cfg=readout28()
    chosen=cfg['chosen'];base=read09(BASIS28)
    w,h=reload26()
    assert digest28(w.net)==base['encoder']and digest28(h)==base['recognition']
    head=Surface28().cuda()
    head.load_state_dict(load_file(str(LEARN28/chosen['file'])))
    return NS(backbone=w,net=w.net.eval(),identity=h.eval(),branch=head.eval(),epoch=chosen['epoch'])
def check28():
    seed25(SEED28)
    m=latest28();res=eval28(m.net,m.branch,open28('dev'))
    assert res==readout28()['chosen']['dev']
    frozen_file(LEARN28/'reload.json',dict(source=sha09(RESULT28),epoch=m.epoch,reproduction=res,checks='exact visible/occluder/edge pixel digests and all development scores'))
    print('new output verified',m.epoch,res['utility'],flush=True)
if __name__=='__main__':
    for command in sys.argv[1:]:
        if command=='train':train28()
        elif command=='check':check28()
        else:raise ValueError('unknown action')

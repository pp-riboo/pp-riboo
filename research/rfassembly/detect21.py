"""Refit RF-DETR's native instance output on the identity trunk while keeping every part-lookup feature fixed."""
from choice20 import *
from scatter21 import S21,SET21,SEAL21,PAPER21,SEED21,sceneplan21,packs21
from detector08 import get08,J as START21
from train04 import samples02,prior_samples
import train as rf21
import random
EXPERIMENT21=S21/'segment'
SETTINGS21=dict(epochs=3,batch=4,rate=.00014,cut=[.20,.30,.35,.40,.50,.60,.70,.80],seed=SEED21,
 objective='0.55 synthetic tabletop mask F1 + .20 hand-segmented assembly F1 + .15 old synthetic set F1 + .10 geometry F1. All development only. Keep original 08 at .35 as a second reference, also tune 08 cut under same protocol. No test feedback.',
 policy='Use one v20 internal DINOv2 trunk, RF neck and identity representation without updating their parameters or buffers. Train only remaining native detection and instance-mask weights starting at the v20 lineage. Compare the combined detector against a separate 08 baseline. No approval.')
def new21(role):
    cfg=sceneplan21()
    spec=read09(PAPER21/(role+'.json'))
    assert spec['program']==sha09(SET21)
    seq=[]
    for dest,h in zip(packs21(role),spec['hashes'],strict=True):
        assert sha09(dest)==h
        with np.load(dest,allow_pickle=False)as z:
            for x,inst,meta in zip(z['rgb'],z['ids'],z['labels'],strict=True):
                which=meta[meta[:,4]>=cfg['min_pixels'],0].astype(np.int64)
                assert np.array_equal(np.bincount(inst.ravel(),minlength=40)[which],meta[meta[:,4]>=cfg['min_pixels'],4])
                b=[]
                for i in which:
                    y,u,w,z0=cv2.boundingRect((inst==i).astype('u1'))
                    b.append([y+w*.5,u+z0*.5,w,z0])
                seq.append(dict(rgb=x,mask=inst,numbers=which,boxes=np.float32(b)/384.,image_digest=hashlib.sha256(x.tobytes()).hexdigest()))
    assert len(seq)==cfg['count'][role]and sum(len(d['numbers'])for d in seq)==spec['counts']['used']
    return seq
def clean21():
    init20()
    torch.manual_seed(SEED21);random.seed(SEED21);np.random.seed(SEED21)
def cases21(train=False):
    group=samples02('dev')
    control=read09(P/'v04/setup.json')
    assert group[1]['content']==control['development']['content']
    dev=[new21('dev'),group[0],rf21.load('dev')[0],prior_samples('dev')[0]]
    if not train:return dev
    q,sign=samples02('train')
    assert sign==control['training']
    sim=new21('train')
    assert not {r['image_digest']for r in sim+q}&{r['image_digest']for batch in dev for r in batch}
    return sim+q,dev
def score21(net,dev):
    scores=[rf21.validate(net,rows,SETTINGS21['cut'])for rows in dev]
    metrics=[]
    for t in SETTINGS21['cut']:
        record=[q[t]for q in scores]
        utility=sum(v['f1']*k for v,k in zip(record,[.55,.20,.15,.10]))
        metrics.append(dict(cut=t,weighted=round(utility,7),detail=record))
    return dict(table=metrics,best=max(metrics,key=lambda s:(s['weighted'],-abs(s['cut']-.35))))
def report21(a):
    return [a['cut'],round(a['weighted'],4),[k['f1']for k in a['detail']]]
def initial21():
    return dict(settings=SETTINGS21,script=sha09(A/'detect21.py'),rf=sha09(A/'train.py'),
        generated=sha09(SET21),scenes=[sha09(PAPER21/(k+'.json'))for k in ['train','dev']],detector=sha09(START21/'detector.json'),replay=sha09(P/'v04/setup.json'))
def baseline21():
    assert not SEAL21.exists()
    path=EXPERIMENT21/'reference.json';clean21()
    if path.exists():
        assert read09(path)['setup']==initial21()
        return read09(path)
    t=time.perf_counter()
    state=initial21();dev=cases21(False);old=get08()
    scores=score21(old,dev)
    reference=next(q for q in scores['table']if q['cut']==.35)
    recorded=read09(START21/'detector.json')['selected']['dev']
    print('08 control equality',reference['detail'][1:]==recorded,flush=True)
    print('08 dev',report21(scores['best']),round(time.perf_counter()-t,2),flush=True)
    doc=dict(setup=state,dev=scores,legacy=reference,legacy_replayed=reference['detail'][1:]==recorded)
    frozen_file(path,doc);return doc
def refitsettings21():
    method=selection20()['selected']
    return dict(learner=method,identity=sha09(ARM20),base=initial21(),reference=sha09(EXPERIMENT21/'reference.json'),
        weights=selection20()['history'][method]['selected'])
def identity21():
    wrapper,head=loadidentity20(selection20()['selected'])
    net=wrapper.net
    net.backbone.requires_grad_(False).eval()
    for n,p in net.named_parameters():
        if not n.startswith('backbone.'):p.requires_grad_(True)
    return net,head
def trunk21(net):
    return stampweights20({k:v.detach().cpu().contiguous()for k,v in net.backbone.state_dict().items()})
def segment21(net):
    return {k:v.detach().cpu().contiguous().clone()for k,v in net.state_dict().items()if not k.startswith('backbone.')}
def epoch21(model,dev,initial,rec):
    reading=score21(model,dev);n=rec['epoch']
    state=segment21(model)
    assert set(state)==set(initial)
    stats=defaultdict(Counter)
    for k,v in state.items():
        assert torch.isfinite(v).all()
        q=stats[k.split('.')[0]]
        q['tensors']+=1;q['updated']+=int(not torch.equal(v,initial[k]));q['elements']+=v.numel()
    record=dict(rec,dev=reading,changed={k:dict(v)for k,v in stats.items()})
    if n>0:
        p=EXPERIMENT21/f'mask-{n}.safetensors'
        if not p.exists():save_file(state,str(p))
        else:
            seen=load_file(str(p))
            assert all(torch.equal(seen[k],v)for k,v in state.items())
        record.update(file=p.name,sha=sha09(p))
        assert sum(k['updated']for k in stats.values())>10
    frozen_file(EXPERIMENT21/f'mask-{n}.json',record)
    print('instance validation',n,report21(reading['best']),flush=True)
    return record
def train21():
    clean21()
    assert not SEAL21.exists()and not (EXPERIMENT21/'run.json').exists()
    assert read09(EXPERIMENT21/'reference.json')['setup']==initial21()
    setup=refitsettings21();frozen_file(EXPERIMENT21/'params.json',setup)
    tr,dv=cases21(True)
    print('RF single trunk',len(tr),[len(v)for v in dv],flush=True)
    net,head=identity21()
    trunk=trunk21(net)
    before=segment21(net)
    _,criterion=rf21.model(START21/'detector.safetensors');del _
    params=[p for p in net.parameters()if p.requires_grad]
    assert all(not p.requires_grad for p in net.backbone.parameters())
    print('shared with retrieval, frozen trunk',len(params),sum(p.numel()for p in params),flush=True)
    opt=torch.optim.AdamW(params,lr=SETTINGS21['rate'],weight_decay=.0001)
    bs=SETTINGS21['batch'];total=SETTINGS21['epochs']*math.ceil(len(tr)/bs)
    warmup=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=SETTINGS21['rate'],total_steps=total,pct_start=.12,final_div_factor=20)
    log=[epoch21(net,dv,before,dict(epoch=0,updates=0))]
    steps=0;tic=time.perf_counter()
    for ep in range(1,SETTINGS21['epochs']+1):
        net.train()
        for layer in net.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
        net.backbone.eval()
        order=np.random.default_rng(SEED21+ep).permutation(len(tr))
        times=0;losses=torch.zeros(2,device='cuda')
        for j in range(0,len(order),bs):
            inputs,gold=rf21.batch([tr[i]for i in order[j:j+bs]])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=net(inputs);terms=criterion(outputs,gold)
                loss=sum(v*criterion.weight_dict[k]for k,v in terms.items()if k in criterion.weight_dict)
                assert 'loss_mask_dice'in terms
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
            opt.step();warmup.step()
            losses+=torch.stack([loss.detach(),terms['loss_mask_dice'].detach()])
            steps+=1;times+=1
            if times==1 or times%120==0:
                print('masks',steps,total,[round(x,4)for x in (losses/times).tolist()],round(time.perf_counter()-tic,1),flush=True)
        assert trunk21(net)==trunk
        log.append(epoch21(net,dv,before,dict(epoch=ep,updates=steps,loss=(losses/times).tolist(),permutation=hashlib.sha256(order.tobytes()).hexdigest())))
    assert steps==total
    best=max(log,key=lambda v:v['dev']['best']['weighted'])
    frozen_file(EXPERIMENT21/'run.json',dict(setup=setup,history=log,chosen=best,trunk=trunk,updates=steps))
    print('finished masks',steps,'choice',best['epoch'],flush=True)
def record21():
    m=read09(EXPERIMENT21/'run.json')
    assert m['setup']==refitsettings21()
    assert m['chosen']==max(m['history'],key=lambda v:v['dev']['best']['weighted'])
    for row in m['history']:
        if row['epoch']:assert sha09(EXPERIMENT21/row['file'])==row['sha']
    return m
def shared21():
    z=record21();net,h=identity21()
    selected=z['chosen']
    if selected['epoch']:
        delta=load_file(str(EXPERIMENT21/selected['file']))
        assert set(delta)==set(segment21(net))
        result=net.load_state_dict(delta,strict=False)
        assert not result.unexpected_keys and all(k.startswith('backbone.')for k in result.missing_keys)
    assert trunk21(net)==z['trunk']
    return Features20(net.eval()),h.eval()
if __name__=='__main__':
    if 'baseline'in sys.argv:baseline21()
    if 'fit'in sys.argv:train21()

"""Frozen comparison of the entire new assembly vs the genuine parent. UI remains advisory."""
from support71 import *
from target67 import torch,nn,F,seed25,safebytes,raw28,load_file,digest28
MODEL=U/'decision'
RECIPE=dict(seeds=[71009,71015,71021],updates=240,architectures=['geometry','linear','paired'],
            inputs='49 pose/appearance differences and support scores. No stage number, label, filename or true pose.',
            output='Check the assembly added in this step only. Not a specific missing part, completion or approval.',
            risk='Common threshold. On generated dev select most recovered prior states with no more than 5% false alerts among installed states. If equal, minimize false alerts and prefer earlier. Equally calibrate reverse state. No unseen label or public photo in fitting.',
            target_gate='Prior pose support >= .70, positive depth, at least 24 pixels at 192. Group may be outside the source photo; always advisory. Withhold precise overlay for insufficient coverage.',
            automatic=False)
def policy71():
    return dict(method=RECIPE,code=src('decision71','support71','join71'),base=filehash(FOLDER/'recipe.json'))
def samples(z):
    flag=rd(FOLDER/(z+'.json'));assert flag['recipe']==filehash(FOLDER/'recipe.json')and rd(FOLDER/'recipe.json')==lock()
    inputs=defaultdict(list);labels=[]
    for k,h in flag['files'].items():
        f=FOLDER/z/(k+'.npz')
        assert filehash(f)==h
        with np.load(f)as a:
            for key in a.files:
                if key!='alignment':inputs[key].append(a[key])
        _,y=examples71(z,k);labels.extend(y)
    return {key:np.concatenate(v) for key,v in inputs.items()},np.int32(labels)
def network(name):
    return (nn.Linear(49,1)if name=='linear'else nn.Sequential(nn.Linear(49,32),nn.SiLU(),nn.Dropout(.22),
             nn.Linear(32,12),nn.SiLU(),nn.Linear(12,1))).cuda()
def scale(v,ref):
    x=torch.as_tensor(v,dtype=torch.float32,device='cuda')
    return ((x-ref['center'])/ref['spread']).clamp(-4.,4.)
def fit_model(x,y,name,seed):
    seed25(seed);model=network(name)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=.08)
    lr=torch.optim.lr_scheduler.OneCycleLR(optimizer,.023,total_steps=RECIPE['updates'],pct_start=.18)
    t=torch.as_tensor(y,dtype=torch.float32,device='cuda')
    p=model.train();start=digest28(p)
    for j in range(RECIPE['updates']):
        optimizer.zero_grad(set_to_none=True)
        val=model(x+torch.randn_like(x)*.036)[:,0]
        loss=F.binary_cross_entropy_with_logits(val,t*.94+.03)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();lr.step()
    assert digest28(p)!=start
    write(MODEL/(name+'-'+str(seed)+'.safetensors'),safebytes(raw28(p)))
    return p.eval()
def permitted(d):
    prior=(d['prior']>=.70)&d['prev_ok']&d['valid_zone']
    final=(d['goal']>=.70)&d['goal_ok']&d['valid_final']
    return prior,final
def calibrate(y,score,gate):
    pos=y==1;neg=~pos;best=None
    for cut in np.sort(np.unique(np.r_[score[score>0],np.float64(1.e3)])):
        pred=(score>=cut)&gate
        hit=int((pred&pos).sum());bad=int((pred&neg).sum())
        if bad>.05*neg.sum():continue
        row=dict(cut=float(cut),correct=hit,false=bad,n=int(pos.sum()),opposite=int(neg.sum()))
        if best is None or (hit,-bad,cut)>(best['correct'],-best['false'],best['cut']):best=row
    return best
def validate(y,score,d):
    p,n=permitted(d)
    return dict(prior=calibrate(y,score,p),installed=calibrate(1-y,-score,n),zero_cut=int(((score>0)==y).sum()),n=len(y))
def geometry(d):return d['x'][:,0]
@torch.no_grad()
def average(model,x):return torch.stack([m(x)[:,0]for m in model]).mean(0).cpu().numpy()
def training():
    initialize37();save(MODEL/'policy.json',policy71())
    data,y=samples('train');assert len(y)==408
    temp=torch.as_tensor(data['x'],device='cuda')
    values=dict(center=temp.mean(0),spread=temp.std(0).clamp(min=.045))
    write(MODEL/'scale.safetensors',safebytes({k:w.cpu().contiguous() for k,w in values.items()}))
    x=scale(data['x'],values)
    meta={}
    for name in RECIPE['architectures'][1:]:
        for seed in RECIPE['seeds']:
            file=MODEL/(name+'-'+str(seed)+'.safetensors')
            if not file.exists():fit_model(x,y,name,seed)
            meta[file.name]=filehash(file)
        print('fitted',name,flush=True)
    save(MODEL/'fit.json',dict(n=len(y),updates=RECIPE['updates']*len(meta),models=meta,train=filehash(FOLDER/'train.json'),
                normalization=filehash(MODEL/'scale.safetensors'),recipe=filehash(MODEL/'policy.json'),device='cuda'))
@lru_cache(2)
def restore(name):
    data=rd(MODEL/'fit.json')
    assert data['recipe']==filehash(MODEL/'policy.json')and rd(MODEL/'policy.json')==policy71()
    scale_file=MODEL/'scale.safetensors'
    assert filehash(scale_file)==data['normalization']
    models=[]
    for seed in RECIPE['seeds']:
        f=MODEL/(name+'-'+str(seed)+'.safetensors')
        assert filehash(f)==data['models'][f.name]
        m=network(name);m.load_state_dict(load_file(str(f)));models.append(m.eval())
    return models,load_file(str(scale_file),device='cuda')
def estimate(d,tag):
    if tag=='geometry':return geometry(d)
    heads,v=restore(tag)
    return average(heads,scale(d['x'],v))
def develop():
    initialize37();d,y=samples('dev');assert len(y)==204
    report={}
    for name in RECIPE['architectures']:
        scores=estimate(d,name)
        report[name]=validate(y,scores,d)
        print(name,report[name],flush=True)
    best=max(report,key=lambda n:(report[n]['prior']['correct'],-report[n]['prior']['false']))
    save(MODEL/'selected.json',dict(name=best,report=report,dev=filehash(FOLDER/'dev.json'),fit=filehash(MODEL/'fit.json'),automatic=False))
    print('selected',best,flush=True)
def decide(d):
    state=rd(MODEL/'selected.json');tag=state['name']
    assert state['fit']==filehash(MODEL/'fit.json')
    result=state['report'][tag]
    prob=estimate(d,tag)
    allow,ok=permitted(d)
    before=allow&(prob>=result['prior']['cut']);after=ok&(-prob>=result['installed']['cut'])
    assert not (before&after).any()
    return np.where(before,'PARENT',np.where(after,'ASSEMBLED_SHAPE','UNCERTAIN')),prob
if __name__=='__main__':
    if 'train'in sys.argv:training()
    if 'dev'in sys.argv:develop()

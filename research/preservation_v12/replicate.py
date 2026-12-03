import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import Head,loss_fn,gradient_mix,calibrated
from train import select_threshold,iou
from train_cycle import CycleCache,evaluate
from decision import aggregate

def main():
    setup();out=ROOT/'results/replicas';out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing replicas preserved')
    dump(out/'started.json',{'protocol_sha256':sha(ROOT/'replica-protocol.json'),'source_sha256':sha(Path(__file__)),'cuda':True});c=CycleCache();rows=read(ROOT/'cache/records.json');aligns=read(ROOT/'cache/alignments.json');y=torch.tensor([r['label'] for r in rows]).float();plans=read(ROOT/'results/cycle/plans-Pig.json');vi=[i for i,r in enumerate(rows) if r['category']=='Scorpion' and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']=='Scorpion' and r['role']=='calibration'];arm='cycle_guard_sim'
    for seed_value in [20261129,20261130]:
        torch.manual_seed(seed_value);np.random.seed(seed_value);m=Head().cuda();params=list(m.parameters());initial=snapshot(m);opt=torch.optim.AdamW(params,lr=.001,weight_decay=.001);best=None;history=[];seen=set()
        for ep,plan in enumerate(plans,1):
            m.train()
            for ids,sids in zip(plan['real'],plan['sim']):
                seen.update(ids+sids);x,v,t=c.inputs(ids,arm);real=loss_fn(m(x),t,v,y[ids].cuda());sx,sv,st=c.inputs(sids,arm);synthetic=loss_fn(m(sx),st,sv,y[sids].cuda());gr=torch.autograd.grad(real,params);gs=torch.autograd.grad(synthetic,params);mixed,_=gradient_mix(gr,gs,True);opt.zero_grad(set_to_none=True)
                for p,g in zip(params,mixed):p.grad=g
                torch.nn.utils.clip_grad_norm_(params,1);opt.step()
            raw,maps=evaluate(m,c,vi,arm);support,_=evaluate(m,c,ci,arm);scores,_,_=calibrated(raw,support);met=select_threshold(y[vi],scores);loc=float(np.mean([iou(c,i,p) for i,p in zip(vi,maps) if rows[i]['label']]));obj=.5*(loc+met['macro_f1']);key=(obj,-met['false_positive_rate'],met['f1']);history.append({'epoch':ep,'objective':obj,'development':met,'development_iou':loc})
            if best is None or key>best:
                best=key;b={'state':snapshot(m),'seed':seed_value,'arm':arm,'held':'Pig','development':'Scorpion','epoch':ep,'threshold':met['threshold'],'development_metrics':met,'development_iou':loc,'objective':obj,'max_weight_delta':max(float((v.detach().cpu()-initial[n]).abs().max()) for n,v in m.state_dict().items()),'seen_training_paths':[rows[i]['path'] for i in sorted(seen)],'can_advance':False}
        torch.save(b,out/f'{seed_value}.pt');dump(out/f'{seed_value}-history.json',history)
    results={}
    for seed_value in [20261129,20261130]:
        b=torch.load(out/f'{seed_value}.pt',weights_only=True);m=Head().cuda();m.load_state_dict(b['state']);ids=[i for i,r in enumerate(rows) if r['category']=='Pig' and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']=='Pig' and r['role']=='calibration'];raw,maps=evaluate(m,c,ids,arm);support,_=evaluate(m,c,ci,arm);scores,center,scale=calibrated(raw,support);preds=[{'path':rows[i]['path'],'category':'Pig','label':rows[i]['label'],'score':float(s),'raw_map_score':float(rr),'raw_error':bool(s>b['threshold']),'threshold':b['threshold'],'iou':iou(c,i,p) if rows[i]['label'] else None,'registration_success':aligns[i]['original_success'],'can_advance':False} for i,s,rr,p in zip(ids,scores,raw,maps)];met=aggregate(preds);met['positive_iou']=float(np.mean([r['iou'] for r in preds if r['label']]));results[str(seed_value)]=met;dump(out/f'{seed_value}-predictions.json',preds);dump(out/f'{seed_value}-normal-support.json',{'Pig':{'center':center,'scale':scale,'scores':support.tolist(),'paths':[rows[i]['path'] for i in ci],'checkpoint_sha256':sha(out/f'{seed_value}.pt')}});print('REPLICA',seed_value,met['hits'],met['false_alarms'],round(met['positive_iou'],4),flush=True)
    results['20261128']=read(ROOT/'results/cycle/metrics.json')['cycle_guard_sim']['by_category']['Pig'];dump(out/'metrics.json',results)
if __name__=='__main__':main()

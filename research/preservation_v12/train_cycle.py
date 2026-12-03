import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import Head,loss_fn,image_score,calibrated,gradient_mix
from train import select_threshold,iou
from decision import aggregate,group_weights
import time
ARMS=['anchor_only','cycle_real','cycle_guard_sim']

class CycleCache:
    def __init__(self):
        self.x=[torch.load(ROOT/'cache/cycle/anchor.pt',weights_only=True),torch.load(ROOT/'cache/cycle/cycle.pt',weights_only=True)];self.t=torch.load(ROOT/'cache/targets.pt',weights_only=True)
    def inputs(self,ids,arm):return self.x[0 if arm=='anchor_only' else 1][ids].cuda().float(),self.t['valid'][ids].cuda(),self.t['mask'][ids].cuda()

@torch.inference_mode()
def evaluate(m,c,ids,arm):
    scores=[];maps=[];m.eval()
    for j in range(0,len(ids),16):
        x,v,_=c.inputs(ids[j:j+16],arm);p=m(x).sigmoid()*v;scores.append(image_score(p).cpu());maps.append(p.cpu())
    return torch.cat(scores),torch.cat(maps)

def main():
    setup();start=time.monotonic();out=ROOT/'results/cycle';out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing run preserved')
    dump(out/'started.json',{'protocol_sha256':sha(ROOT/'cycle-protocol.json'),'source_sha256':sha(Path(__file__)),'network_sha256':sha(ROOT/'network.py'),'cuda':True,'backbone_frozen':True});c=CycleCache();rows=read(ROOT/'cache/records.json');aligns=read(ROOT/'cache/alignments.json');cats=sorted({r['category'] for r in rows if r['domain']=='real'});y=torch.tensor([r['label'] for r in rows]).float();si=[i for i,r in enumerate(rows) if r['domain']=='synthetic' and aligns[i]['original_success'] and (not r['label'] or bool(c.t['mask'][i].any()))];ws=group_weights(y[si],[rows[i]['category'] for i in si]);folds=[]
    for k,held in enumerate(cats):
        dev=cats[(k+1)%6];ri=[i for i,r in enumerate(rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test'] and aligns[i]['original_success']];vi=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='calibration'];wr=group_weights(y[ri],[rows[i]['category'] for i in ri]);g=torch.Generator().manual_seed(SEED+k);plans=[{'real':torch.tensor(ri)[torch.multinomial(wr,192,replacement=True,generator=g)].reshape(12,16).tolist(),'sim':torch.tensor(si)[torch.multinomial(ws,48,replacement=True,generator=g)].reshape(12,4).tolist()} for _ in range(24)];dump(out/f'plans-{held}.json',plans);folds.append({'held':held,'development':dev,'real_paths':[rows[i]['path'] for i in ri],'sim_paths':[rows[i]['path'] for i in si]})
        for arm in ARMS:
            seed();m=Head().cuda();initial=snapshot(m);params=list(m.parameters());opt=torch.optim.AdamW(params,lr=.001,weight_decay=.001);best=None;history=[];seen=set();grads=[]
            for ep,plan in enumerate(plans,1):
                m.train();losses=[]
                for ids,sids in zip(plan['real'],plan['sim']):
                    seen.update(ids);x,v,t=c.inputs(ids,arm);loss=loss_fn(m(x),t,v,y[ids].cuda());opt.zero_grad(set_to_none=True)
                    if arm=='cycle_guard_sim':
                        seen.update(sids);sx,sv,st=c.inputs(sids,arm);sl=loss_fn(m(sx),st,sv,y[sids].cuda());gr=torch.autograd.grad(loss,params);gs=torch.autograd.grad(sl,params);mixed,info=gradient_mix(gr,gs,True);grads.append(info)
                        for p,grad in zip(params,mixed):p.grad=grad
                        loss=loss+.25*sl
                    else:loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,1);opt.step();losses.append(float(loss.detach()))
                raw,maps=evaluate(m,c,vi,arm);support,_=evaluate(m,c,ci,arm);scores,_,_=calibrated(raw,support);met=select_threshold(y[vi],scores);loc=float(np.mean([iou(c,i,p) for i,p in zip(vi,maps) if rows[i]['label']]));objective=.5*(loc+met['macro_f1']);key=(objective,-met['false_positive_rate'],met['f1']);history.append({'epoch':ep,'loss':float(np.mean(losses)),'development':met,'development_iou':loc,'objective':objective})
                if best is None or key>best:
                    best=key;b={'state':snapshot(m),'arm':arm,'held':held,'development':dev,'epoch':ep,'threshold':met['threshold'],'development_metrics':met,'development_iou':loc,'objective':objective,'parameters':sum(p.numel() for p in params),'max_weight_delta':max(float((v.detach().cpu()-initial[n]).abs().max()) for n,v in m.state_dict().items()),'seen_training_paths':[rows[i]['path'] for i in sorted(seen)],'can_advance':False,'backbone_frozen':True}
            torch.save(b,out/f'{arm}-{held}.pt');dump(out/f'{arm}-{held}-history.json',history);dump(out/f'{arm}-{held}-seen.json',[rows[i]['path'] for i in sorted(seen)])
            if grads:dump(out/f'{arm}-{held}-gradient.json',grads)
            print('cycle selected',arm,held,b['epoch'],round(b['development_iou'],3),flush=True)
    dump(out/'folds.json',folds);results={}
    for arm in ARMS:
        preds=[];supports={}
        for held in cats:
            b=torch.load(out/f'{arm}-{held}.pt',weights_only=True);m=Head().cuda();m.load_state_dict(b['state']);ids=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='calibration'];raw,maps=evaluate(m,c,ids,arm);support,_=evaluate(m,c,ci,arm);scores,center,scale=calibrated(raw,support);supports[held]={'center':center,'scale':scale,'scores':support.tolist(),'paths':[rows[i]['path'] for i in ci],'checkpoint_sha256':sha(out/f'{arm}-{held}.pt')}
            for i,rr,s,p in zip(ids,raw,scores,maps):preds.append({'path':rows[i]['path'],'category':held,'label':rows[i]['label'],'raw_map_score':float(rr),'score':float(s),'threshold':b['threshold'],'raw_error':bool(s>b['threshold']),'registration_success':aligns[i]['original_success'],'iou':iou(c,i,p) if rows[i]['label'] else None,'mask_fraction':rows[i]['mask_fraction'],'can_advance':False})
        met=aggregate(preds);met['positive_iou']=float(np.mean([r['iou'] for r in preds if r['label']]));met['by_category']={cat:{**aggregate([r for r in preds if r['category']==cat]),'positive_iou':float(np.mean([r['iou'] for r in preds if r['category']==cat and r['label']]))} for cat in cats};met['accepted_registration']=aggregate([r for r in preds if r['registration_success']]);small=[r for r in preds if r['label'] and r['mask_fraction']<.005];met['small_defects']={'count':len(small),'hits':sum(r['raw_error'] for r in small),'mean_iou':float(np.mean([r['iou'] for r in small]))};results[arm]=met;dump(out/f'{arm}-predictions.json',preds);dump(out/f'{arm}-normal-support.json',supports);print('CYCLE RESULT',arm,met['hits'],met['false_alarms'],round(met['positive_iou'],4),'Pig',met['by_category']['Pig']['hits'],met['by_category']['Pig']['false_alarms'],flush=True)
    results['seconds']=round(time.monotonic()-start,2);dump(out/'metrics.json',results)
if __name__=='__main__':main()

"""Exposure-controlled GPU experiments; held labels never select models or thresholds."""
from common import *
from network import Head,loss_fn,image_score,calibrated,restore,gradient_mix
from decision import metrics,aggregate,group_weights
from model import auc
import time
ARMS=['matched_real','preserve_real','preserve_replace_sim','preserve_add_sim','preserve_filter_sim','preserve_guard_sim']

class Cache:
    def __init__(self):
        self.x=[torch.load(ROOT/'cache/matched.pt',weights_only=True),torch.load(ROOT/'cache/protected.pt',weights_only=True)];self.t=torch.load(ROOT/'cache/targets.pt',weights_only=True)
    def inputs(self,ids,arm):
        v=0 if arm=='matched_real' else 1;ids=torch.as_tensor(ids,dtype=torch.long);valid=self.t['matched_valid'] if v==0 else self.t['valid']
        return self.x[v][ids].cuda().float(),valid[ids].cuda(),self.t['mask'][ids].cuda()

def select_threshold(y,s):
    y=torch.as_tensor(y);s=torch.as_tensor(s);best=None
    for t in torch.unique(torch.cat((s,torch.tensor([0.,.5,1.])))).tolist():
        m=metrics(y,s,t);m['f1']=2*m['hits']/max(1,m['hits']+m['missing']+m['false_alarms'])
        if m['false_positive_rate']>.2+1e-8:continue
        key=(m['f1'],-m['false_positive_rate'],t)
        if best is None or key>best[0]:best=key,m
    return best[1]

@torch.inference_mode()
def evaluate(m,c,ids,arm):
    m.eval();ss=[];ps=[]
    for j in range(0,len(ids),16):
        x,v,_=c.inputs(ids[j:j+16],arm);p=m(x).sigmoid()*v;ss.append(image_score(p).cpu());ps.append(p.cpu())
    return torch.cat(ss),torch.cat(ps)

def iou(c,i,p):
    pp=restore(p,c.t['sizes'][i])>.5;gt=c.t['full_mask'][i].bool();return float((pp&gt).sum())/max(1,int((pp|gt).sum()))

def main():
    setup();assert torch.cuda.is_available();out=begin('lego',Path(__file__));start=time.monotonic();c=Cache();rows=read(ROOT/'cache/records.json');aligns=read(ROOT/'cache/alignments.json');cats=sorted({r['category'] for r in rows if r['domain']=='real'});y=torch.tensor([r['label'] for r in rows]).float();sim=[i for i,r in enumerate(rows) if r['domain']=='synthetic'];filtered=[i for i in sim if aligns[i]['original_success'] and (not rows[i]['label'] or bool(c.t['mask'][i].any()))];assert filtered and not({rows[i]['category'] for i in sim}&set(cats));ws=group_weights(y[sim],[rows[i]['category'] for i in sim]);wf=group_weights(y[filtered],[rows[i]['category'] for i in filtered]);ledgers=[]
    dump(out/'provenance.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')},'cache_prepared_sha256':sha(ROOT/'cache/prepared.json'),'cuda':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'backbone_frozen':True,'privacy':'public_data_offline_no_identity_metadata'})
    dump(out/'synthetic-quality.json',{'unfiltered':len(sim),'filtered':len(filtered),'unfiltered_positive':int(y[sim].sum()),'filtered_positive':int(y[filtered].sum()),'categories':{cat:{'normal':sum(rows[i]['category']==cat and not rows[i]['label'] for i in filtered),'missing':sum(rows[i]['category']==cat and rows[i]['label'] for i in filtered)} for cat in sorted({rows[i]['category'] for i in sim})},'excluded_paths':[rows[i]['path'] for i in sim if i not in filtered]})
    for k,held in enumerate(cats):
        dev=cats[(k+1)%6];real=[i for i,r in enumerate(rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test']];vi=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='calibration'];wr=group_weights(y[real],[rows[i]['category'] for i in real]);g=torch.Generator().manual_seed(SEED+k);plans=[]
        for ep in range(24):plans.append({'real':torch.tensor(real)[torch.multinomial(wr,192,replacement=True,generator=g)].reshape(12,16).tolist(),'sim':torch.tensor(sim)[torch.multinomial(ws,48,replacement=True,generator=g)].reshape(12,4).tolist(),'filtered':torch.tensor(filtered)[torch.multinomial(wf,48,replacement=True,generator=g)].reshape(12,4).tolist()})
        dump(out/f'plans-{held}.json',plans);ledgers.append({'held':held,'development':dev,'real_fit_paths':[rows[i]['path'] for i in real],'unfiltered_sim_paths':[rows[i]['path'] for i in sim],'filtered_sim_paths':[rows[i]['path'] for i in filtered],'development_paths':[rows[i]['path'] for i in vi],'normal_calibration_paths':[rows[i]['path'] for i in ci]})
        for arm in ARMS:
            seed();m=Head().cuda();initial=snapshot(m);params=list(m.parameters());opt=torch.optim.AdamW(params,lr=.001,weight_decay=.001);best=None;history=[];seen=set();all_grad=[]
            for ep,plan in enumerate(plans,1):
                m.train();losses=[];grad_records=[]
                for rids,sids,fids in zip(plan['real'],plan['sim'],plan['filtered']):
                    if arm=='preserve_replace_sim':rids=rids[:12]+sids
                    seen.update(rids);x,v,t=c.inputs(rids,arm);real_loss=loss_fn(m(x),t,v,y[rids].cuda());opt.zero_grad(set_to_none=True)
                    if arm in ['preserve_add_sim','preserve_filter_sim','preserve_guard_sim']:
                        ids=sids if arm=='preserve_add_sim' else fids;seen.update(ids);sx,sv,st=c.inputs(ids,arm);sim_loss=loss_fn(m(sx),st,sv,y[ids].cuda());gr=torch.autograd.grad(real_loss,params);gs=torch.autograd.grad(sim_loss,params);mixed,info=gradient_mix(gr,gs,arm=='preserve_guard_sim');grad_records.append(info)
                        if arm=='preserve_guard_sim':assert info['dot_after']>=-1e-5*(1+info['real_norm']**2)
                        for p,grad in zip(params,mixed):p.grad=grad
                        loss=real_loss+.25*sim_loss
                    else:real_loss.backward();loss=real_loss
                    torch.nn.utils.clip_grad_norm_(params,1);opt.step();losses.append(float(loss.detach()))
                raw,maps=evaluate(m,c,vi,arm);support,_=evaluate(m,c,ci,arm);scores,center,scale=calibrated(raw,support);met=select_threshold(y[vi],scores);loc=float(np.mean([iou(c,i,p) for i,p in zip(vi,maps) if rows[i]['label']]));objective=.5*(loc+met['macro_f1']);key=(objective,-met['false_positive_rate'],met['f1']);a=auc(y[vi],scores);record={'epoch':ep,'loss':float(np.mean(losses)),'development':met,'development_iou':loc,'objective':objective,'development_auc':a,'normal_center':center,'normal_scale':scale}
                if grad_records:
                    record['gradient']={'updates':len(grad_records),'conflict_fraction':float(np.mean([r['conflict'] for r in grad_records])),'median_synthetic_to_real_norm':float(np.median([r['synthetic_to_real_norm_before'] for r in grad_records])),'mean_cosine_before':float(np.mean([r['cosine_before'] for r in grad_records])),'min_dot_after':min(r['dot_after'] for r in grad_records)};all_grad+=grad_records
                history.append(record)
                if best is None or key>best:
                    best=key;bundle={'state':snapshot(m),'arm':arm,'held':held,'development':dev,'epoch':ep,'threshold':met['threshold'],'development':dev,'development_metrics':met,'development_iou':loc,'development_auc':a,'objective':objective,'parameters':sum(p.numel() for p in params),'max_weight_delta':max(float((v.detach().cpu()-initial[n]).abs().max()) for n,v in m.state_dict().items()),'seen_training_paths':[rows[i]['path'] for i in sorted(seen)],'can_advance':False,'backbone_frozen':True}
            torch.save(bundle,out/f'{arm}-{held}.pt');dump(out/f'{arm}-{held}-history.json',history);dump(out/f'{arm}-{held}-seen.json',[rows[i]['path'] for i in sorted(seen)])
            if all_grad:dump(out/f'{arm}-{held}-gradient.json',all_grad)
            print('selected',arm,held,bundle['epoch'],'devF1',round(bundle['development_metrics']['f1'],3),'IoU',round(bundle['development_iou'],3),flush=True);del m,opt
    dump(out/'folds.json',ledgers)
    # No held scoring before all thirty-six checkpoints were selected.
    results={}
    for arm in ARMS:
        preds=[];supports={}
        for held in cats:
            b=torch.load(out/f'{arm}-{held}.pt',weights_only=True);m=Head().cuda();m.load_state_dict(b['state']);ids=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='calibration'];raw,maps=evaluate(m,c,ids,arm);support,_=evaluate(m,c,ci,arm);scores,center,scale=calibrated(raw,support);supports[held]={'center':center,'scale':scale,'scores':support.tolist(),'paths':[rows[i]['path'] for i in ci],'checkpoint_sha256':sha(out/f'{arm}-{held}.pt')}
            for i,rr,s,p in zip(ids,raw,scores,maps):preds.append({'path':rows[i]['path'],'category':held,'label':rows[i]['label'],'raw_map_score':float(rr),'score':float(s),'threshold':b['threshold'],'raw_error':bool(s>b['threshold']),'registration_success':aligns[i]['original_success'],'iou':iou(c,i,p) if rows[i]['label'] else None,'mask_fraction':rows[i]['mask_fraction'],'can_advance':False})
        met=aggregate(preds);met['positive_iou']=float(np.mean([r['iou'] for r in preds if r['label']]));met['by_category']={cat:{**aggregate([r for r in preds if r['category']==cat]),'positive_iou':float(np.mean([r['iou'] for r in preds if r['category']==cat and r['label']]))} for cat in cats};met['accepted_registration']=aggregate([r for r in preds if r['registration_success']]);small=[r for r in preds if r['label'] and r['mask_fraction']<.005];met['small_defects']={'count':len(small),'hits':sum(r['raw_error'] for r in small),'mean_iou':float(np.mean([r['iou'] for r in small]))};results[arm]=met;dump(out/f'{arm}-predictions.json',preds);dump(out/f'{arm}-normal-support.json',supports);print('RESULT',arm,met['hits'],met['false_alarms'],round(met['positive_iou'],4),'Pig',met['by_category']['Pig']['hits'],met['by_category']['Pig']['false_alarms'],flush=True)
    results['seconds']=round(time.monotonic()-start,2);dump(out/'metrics.json',results);print('DONE',results['seconds'],flush=True)
if __name__=='__main__':main()

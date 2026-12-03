"""Three controlled GPU arms, with all held predictions delayed until model selection finishes."""
from common import *
from network import backbone,Detector,train_mode,image_score,restore96,calibrated
from decision import choose_threshold,aggregate,group_weights
from model import auc
import time
ARMS=['anchor96','matched96','matched_plus_sim']

class Cache:
    def __init__(self):
        self.q=np.load(ROOT/'cache/query.npy',mmap_mode='r');self.refs=[np.load(ROOT/'cache/anchor.npy',mmap_mode='r'),np.load(ROOT/'cache/matched.npy',mmap_mode='r')];self.t=torch.load(ROOT/'cache/targets.pt',weights_only=True)
    def batch(self,ids,arm):
        ids=[int(i) for i in ids];v=0 if arm=='anchor96' else 1
        return torch.from_numpy(self.q[ids].copy()).cuda().float(),torch.from_numpy(self.refs[v][ids].copy()).cuda().float(),self.t['color'][ids,v].cuda().float(),self.t['valid'][ids,v].cuda().float()

@torch.inference_mode()
def evaluate(m,c,ids,arm):
    m.eval();scores=[];maps=[]
    for j in range(0,len(ids),8):
        q,r,color,valid=c.batch(ids[j:j+8],arm);p,_,_=m(q,r,color,valid);p=p.sigmoid()*valid;scores.append(image_score(p).cpu());maps.append(p.cpu())
    return torch.cat(scores),torch.cat(maps)

def iou(c,i,p):
    pp=restore96(p,c.t['sizes'][i])>.5;gt=c.t['full_mask'][i].bool();return float((pp&gt).sum())/max(1,int((pp|gt).sum()))

def main():
    setup();assert torch.cuda.is_available();out=begin('lego',Path(__file__));start=time.monotonic();base=backbone();teacher=base.layer2.cuda().eval().requires_grad_(False);c=Cache();rows=read(ROOT/'cache/records.json');aligns=read(ROOT/'cache/alignments.json');cats=sorted({r['category'] for r in rows if r['domain']=='real'});y=torch.tensor([r['label'] for r in rows]).float();ledgers=[]
    dump(out/'provenance.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')},'cuda':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'pretrained_sha256':sha(R/'lego_mad_v2/weights/resnet18-f37072fd.pth'),'cache_proof_sha256':sha(ROOT/'cache/prepared.json'),'privacy':'public_only_offline_no_tracking'})
    for ci,held in enumerate(cats):
        dev=cats[(ci+1)%6];real=[i for i,r in enumerate(rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test']];sim=[i for i,r in enumerate(rows) if r['domain']=='synthetic'];vi=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='test'];cal=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='calibration'];assert len(cal)==10
        assert not({rows[i]['category'] for i in sim}&set(cats));wr=group_weights(y[real],[rows[i]['category'] for i in real]);ws=group_weights(y[sim],[rows[i]['category'] for i in sim]);ledgers.append({'held':held,'development':dev,'real_fit_paths':[rows[i]['path'] for i in real],'synthetic_fit_paths':[rows[i]['path'] for i in sim],'development_paths':[rows[i]['path'] for i in vi],'calibration_paths':[rows[i]['path'] for i in cal]})
        for arm in ARMS:
            seed();m=Detector(base).cuda();initial=snapshot(m.context);opt=torch.optim.AdamW([{'params':m.decoder.parameters(),'lr':.001},{'params':m.context.parameters(),'lr':.00002}],weight_decay=.001);best=None;history=[];seen=set()
            for epoch in range(1,21):
                train_mode(m);rn=144 if arm=='matched_plus_sim' else 192;sample=torch.tensor(real)[torch.multinomial(wr,rn,replacement=True)]
                if arm=='matched_plus_sim':sample=torch.cat((sample,torch.tensor(sim)[torch.multinomial(ws,48,replacement=True)]));sample=sample[torch.randperm(len(sample))]
                seen.update(int(i) for i in sample);losses=[]
                for j in range(0,len(sample),8):
                    ids=sample[j:j+8];q,r,color,valid=c.batch(ids,arm);target=c.t['mask'][ids].cuda();p,a,b=m(q,r,color,valid);bce=F.binary_cross_entropy_with_logits(p,target,reduction='none');fg=target*valid;bg=(1-target)*valid;fgmean=(bce*fg).sum((1,2,3))/fg.sum((1,2,3)).clamp_min(1);bgmean=(bce*bg).sum((1,2,3))/bg.sum((1,2,3)).clamp_min(1);hard=(bce*bg).flatten(1).topk(461,dim=1).values.mean(1);prob=p.sigmoid()*valid;dice=1-(2*(prob*fg).sum((1,2,3))+1)/((prob+fg).sum((1,2,3))+1);labels=y[ids].cuda();pixel=(labels*(fgmean+.5*hard+.5*dice)+(1-labels)*(bgmean+hard)).mean();im=image_score(prob).clamp(1e-5,1-1e-5)
                    with torch.no_grad():ta=teacher(q);tb=teacher(r)
                    anch=(1-F.cosine_similarity(a,ta,dim=1)).mean()+(1-F.cosine_similarity(b,tb,dim=1)).mean();loss=pixel+.2*F.binary_cross_entropy(im,labels)+.01*anch
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
                raw,maps=evaluate(m,c,vi,arm);support,_=evaluate(m,c,cal,arm);scores,center,scale=calibrated(raw,support);met=choose_threshold(y[vi],scores);a=auc(y[vi],scores);loc=float(np.mean([iou(c,i,p) for i,p in zip(vi,maps) if rows[i]['label']]));key=(met['f2'],-met['false_positive_rate'],loc,a);history.append({'epoch':epoch,'loss':float(np.mean(losses)),'development':met,'development_iou':loc,'development_auc':a,'normal_center':center,'normal_scale':scale})
                if best is None or key>best:
                    best=key;bundle={'state':snapshot(m),'arm':arm,'held':held,'development':dev,'epoch':epoch,'threshold':met['threshold'],'development_metrics':met,'development_iou':loc,'development_auc':a,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'context_delta':{k:float((v.detach().cpu()-initial[k]).abs().max()) for k,v in m.context.state_dict().items() if v.is_floating_point()},'requires_normal_support':10,'can_advance':False,'seen_training_paths':[rows[i]['path'] for i in sorted(seen)]}
            torch.save(bundle,out/f'{arm}-{held}.pt');dump(out/f'{arm}-{held}-history.json',history);dump(out/f'{arm}-{held}-all-seen.json',[rows[i]['path'] for i in sorted(seen)]);print('selected',arm,held,'epoch',bundle['epoch'],'devF2',round(bundle['development_metrics']['f2'],3),'IoU',round(bundle['development_iou'],3),flush=True);del m,opt;torch.cuda.empty_cache()
    dump(out/'folds.json',ledgers)
    # Held labels are first scored here, after all eighteen models are selected.
    results={}
    for arm in ARMS:
        predictions=[];supports={}
        for held in cats:
            bundle=torch.load(out/f'{arm}-{held}.pt',weights_only=True);m=Detector(base).cuda();m.load_state_dict(bundle['state']);ids=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='test'];cal=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='calibration'];raw,maps=evaluate(m,c,ids,arm);support,_=evaluate(m,c,cal,arm);scores,center,scale=calibrated(raw,support);supports[held]={'center':center,'scale':scale,'scores':support.tolist(),'paths':[rows[i]['path'] for i in cal]}
            for i,rr,s,p in zip(ids,raw,scores,maps):predictions.append({'path':rows[i]['path'],'category':held,'label':rows[i]['label'],'raw_map_score':float(rr),'score':float(s),'threshold':bundle['threshold'],'raw_error':bool(s>bundle['threshold']),'registration_success':aligns[i]['original_success'],'matched_success':aligns[i]['matched_success'],'iou':iou(c,i,p) if rows[i]['label'] else None,'mask_fraction':rows[i]['mask_fraction'],'can_advance':False})
            del m;torch.cuda.empty_cache()
        met=aggregate(predictions);met['positive_iou']=float(np.mean([r['iou'] for r in predictions if r['label']]));met['by_category']={cat:{**aggregate([r for r in predictions if r['category']==cat]),'positive_iou':float(np.mean([r['iou'] for r in predictions if r['category']==cat and r['label']]))} for cat in cats};met['accepted_registration']=aggregate([r for r in predictions if r['registration_success']]);small=[r for r in predictions if r['label'] and r['mask_fraction']<.005];met['small_defects']={'count':len(small),'hits':sum(r['raw_error'] for r in small),'mean_iou':float(np.mean([r['iou'] for r in small]))};met['uncalibrated_at_half']=aggregate([{**r,'score':r['raw_map_score'],'raw_error':r['raw_map_score']>.5} for r in predictions]);results[arm]=met;dump(out/f'{arm}-predictions.json',predictions);dump(out/f'{arm}-normal-support.json',supports)
        print('RESULT',arm,met['hits'],met['false_alarms'],round(met['positive_iou'],4),'Pig',met['by_category']['Pig']['hits'],flush=True)
    results['seconds']=round(time.monotonic()-start,2);dump(out/'metrics.json',results);print('TRAINING COMPLETE',results['seconds'],flush=True)
if __name__=='__main__':main()

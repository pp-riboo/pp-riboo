"""Strict held-category GPU experiment; tests cannot affect epoch or threshold selection."""
from common import *
from network import foundation,Lego,Origami,optimizer,anchor,change
from decision import choose_threshold,aggregate,group_weights
from model import auc
from geometry import restore
import time

ARMS=['frozen_dino','tuned_last_block']

def evaluate_lego(m,c,ids):
    ss=[];pp=[];m.eval()
    with torch.inference_mode():
        for i in range(0,len(ids),16):
            ix=ids[i:i+16];s,p,_,_=m(c['q'][ix].cuda(),c['r'][ix].cuda(),c['valid'][ix].cuda())
            ss.append(s.sigmoid().cpu());pp.append((p.sigmoid()*c['valid'][ix].cuda()).cpu())
    return torch.cat(ss),torch.cat(pp)

def evaluate_origami(m,c,ids):
    out=[];m.eval()
    with torch.inference_mode():
        for i in range(0,len(ids),16):out.append(m(c['q'][ids[i:i+16]].cuda())[0].cpu())
    return torch.cat(out)

def provenance():
    return {'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')},'foundation_sha256':sha(ROOT/'weights/dinov2_vits14_reg4_pretrain.pth'),'device':torch.cuda.get_device_name(),'torch':torch.__version__,'privacy':'offline_public_data_only_no_identity_metadata'}

def lego(base):
    start=time.monotonic();out=begin('lego',Path(__file__));dump(out/'provenance.json',provenance())
    c=torch.load(ROOT/'cache/lego.pt',weights_only=True);rows=read(ROOT/'cache/lego-records.json');aligns=read(ROOT/'cache/alignments.json');cats=sorted({r['category'] for r in rows});y=torch.tensor([r['label'] for r in rows]).float()
    ledger=[]
    for heldidx,held in enumerate(cats):
        dev=cats[(heldidx+1)%len(cats)]
        fit=[i for i,r in enumerate(rows) if r['category'] not in [held,dev] and r['role'] in ['fit','test']]
        vi=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='test']
        ti=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='test']
        bypath={r['path']:r for r in rows}
        assert all(bypath[aligns[i]['reference']]['category'] not in [held,dev] for i in fit)
        assert all(bypath[a['reference']]['role']=='fit' and a['reference']!=a['path'] for a in aligns)
        assert not({rows[i]['sha256'] for i in fit}&{rows[i]['sha256'] for i in vi+ti})
        fold={'held':held,'development':dev,'training_categories':[x for x in cats if x not in [held,dev]],'fit_paths':[rows[i]['path'] for i in fit],'fit_reference_paths':sorted({aligns[i]['reference'] for i in fit}),'development_paths':[rows[i]['path'] for i in vi],'test_paths':[rows[i]['path'] for i in ti]};ledger.append(fold)
        weights=group_weights(y[fit],[rows[i]['category'] for i in fit])
        for arm in ARMS:
            seed();m=Lego(base,arm=='tuned_last_block').cuda();initial=snapshot(m.tail);opt=optimizer(m);bestkey=None;history=[]
            for epoch in range(1,17):
                m.train();ix=torch.tensor(fit)[torch.multinomial(weights,256,replacement=True)];losses=[]
                for j in range(0,len(ix),16):
                    ids=ix[j:j+16];target=c['mask'][ids].cuda();valid=c['valid'][ids].cuda()
                    s,p,q,r=m(c['q'][ids].cuda(),c['r'][ids].cuda(),valid)
                    pos=(target*valid).sum();neg=((1-target)*valid).sum();pw=(neg/pos.clamp_min(1)).clamp(1,30)
                    pixel=(F.binary_cross_entropy_with_logits(p,target,reduction='none',pos_weight=pw)*valid).sum()/valid.sum().clamp_min(1)
                    pp=p.sigmoid()*valid;ispos=y[ids].bool().cuda();dice=1-(2*(pp*target).sum((1,2,3))+1)/((pp+target*valid).sum((1,2,3))+1)
                    dl=dice[ispos].mean() if ispos.any() else s.sum()*0
                    loss=F.binary_cross_entropy_with_logits(s,y[ids].cuda())+.5*pixel+.5*dl+.025*(anchor(q,c['qt'][ids].cuda())+anchor(r,c['rt'][ids].cuda()))
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
                scores,_=evaluate_lego(m,c,vi);met=choose_threshold(y[vi],scores);a=auc(y[vi].tolist(),scores.tolist());bce=float(F.binary_cross_entropy(scores.clamp(1e-6,1-1e-6),y[vi]));key=(met['f2'],-met['false_positive_rate'],a,-bce)
                history.append({'epoch':epoch,'loss':float(np.mean(losses)),'development':met,'development_auc':a,'development_bce':bce})
                if bestkey is None or key>bestkey:
                    bestkey=key;bundle={'state':snapshot(m),'arm':arm,'held':held,'development':dev,'epoch':epoch,'threshold':met['threshold'],'development_metrics':met,'development_auc':a,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'tail_delta':change(initial,m),'can_advance':False,'status':'research_only'}
            torch.save(bundle,out/f'{arm}-{held}.pt');dump(out/f'{arm}-{held}-history.json',history)
            print('LEGO selected',arm,held,'epoch',bundle['epoch'],'devF2',round(bundle['development_metrics']['f2'],4),flush=True)
            del m,opt;torch.cuda.empty_cache()
    dump(out/'folds.json',ledger)
    # No held test scoring above this line. All 12 checkpoints already exist.
    results={}
    for arm in ARMS:
        predictions=[]
        for held in cats:
            bundle=torch.load(out/f'{arm}-{held}.pt',weights_only=True);m=Lego(base,arm=='tuned_last_block').cuda();m.load_state_dict(bundle['state']);ids=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='test'];scores,maps=evaluate_lego(m,c,ids)
            for i,s,p in zip(ids,scores,maps):
                restored=restore(F.interpolate(p[None],(48,48),mode='bilinear',align_corners=False)[0],c['sizes'][i]);gt=c['full_mask'][i]>.5;pred=restored>.5;union=int((pred|gt).sum());iou=float((pred&gt).sum())/max(1,union) if rows[i]['label'] else None
                predictions.append({'path':rows[i]['path'],'category':held,'label':int(y[i]),'score':float(s),'threshold':bundle['threshold'],'raw_error':bool(s>bundle['threshold']),'registration_success':aligns[i]['success'],'requires_retake':not aligns[i]['success'],'iou':iou,'mask_fraction':rows[i]['mask_fraction'],'can_advance':False})
            del m;torch.cuda.empty_cache()
        met=aggregate(predictions);met['mean_positive_iou']=float(np.mean([r['iou'] for r in predictions if r['label']]));met['accepted_registration']=aggregate([r for r in predictions if r['registration_success']]);met['by_category']={cat:aggregate([r for r in predictions if r['category']==cat]) for cat in cats}
        results[arm]=met;dump(out/f'{arm}-predictions.json',predictions)
    results['seconds']=round(time.monotonic()-start,2);results['comparison_warning']='Held-category normals were trained in v8/v9, but are excluded in this stricter v10 experiment. Same historical test images have been reused.'
    dump(out/'metrics.json',results);print('LEGO RESULTS',json.dumps(results),flush=True)

def origami(base):
    start=time.monotonic();out=begin('origami',Path(__file__));dump(out/'provenance.json',provenance());c=torch.load(ROOT/'cache/origami.pt',weights_only=True);rows=read(ROOT/'cache/origami-records.json');y=torch.tensor([r['progress'] for r in rows]);ids={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ['train','val','test']}
    for arm in ARMS:
        seed();m=Origami(base,arm=='tuned_last_block').cuda();initial=snapshot(m.tail);opt=optimizer(m);best=float('inf');history=[]
        for epoch in range(1,41):
            m.train();ix=torch.tensor(ids['train'])[torch.randperm(len(ids['train']))];losses=[]
            for j in range(0,len(ix),16):
                batch=ix[j:j+16];p,t=m(c['q'][batch].cuda());loss=F.l1_loss(p,y[batch].cuda())+.05*anchor(t,c['qt'][batch].cuda());opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
            p=evaluate_origami(m,c,ids['val']);mae=float((p-y[ids['val']]).abs().mean());history.append({'epoch':epoch,'loss':float(np.mean(losses)),'development_mae':mae})
            if mae<best:
                best=mae;bundle={'state':snapshot(m),'arm':arm,'epoch':epoch,'development_mae':mae,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'tail_delta':change(initial,m),'can_advance':False,'task':'normal_relative_progress_only','actual_wrong_fold_model':'unavailable'}
        torch.save(bundle,out/f'{arm}.pt');dump(out/f'{arm}-history.json',history);print('ORIGAMI selected',arm,bundle['epoch'],round(best,5),flush=True);del m,opt;torch.cuda.empty_cache()
    results={}
    for arm in ARMS:
        bundle=torch.load(out/f'{arm}.pt',weights_only=True);m=Origami(base,arm=='tuned_last_block').cuda();m.load_state_dict(bundle['state']);p=evaluate_origami(m,c,ids['test']);predictions=[{'path':rows[i]['path'],'sequence':rows[i]['sequence'],'target':float(y[i]),'relative_progress':float(s),'can_advance':False,'correctness_score':None} for i,s in zip(ids['test'],p)];dump(out/f'{arm}-predictions.json',predictions)
        results[arm]={'count':len(p),'mae':float((p-y[ids['test']]).abs().mean()),'rmse':float(((p-y[ids['test']])**2).mean().sqrt()),'by_sequence_mae':{cat:float(np.mean([abs(r['relative_progress']-r['target']) for r in predictions if r['sequence']==cat])) for cat in sorted({r['sequence'] for r in predictions})},'selected_epoch':bundle['epoch'],'development_mae':bundle['development_mae']}
        del m;torch.cuda.empty_cache()
    results['seconds']=round(time.monotonic()-start,2);results['actual_wrong_fold_model']='unavailable';results['old_mobilenet_test_mae']=read(R/'results/progress-baseline/metrics.json')['metrics']['test']['mae'];dump(out/'metrics.json',results);print('ORIGAMI RESULTS',json.dumps(results),flush=True)

if __name__=='__main__':
    setup();assert torch.cuda.is_available();base=foundation()
    requested=sys.argv[1] if len(sys.argv)>1 else 'both'
    if requested in ['lego','both']:lego(base)
    if requested in ['origami','both']:origami(base)

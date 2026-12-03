import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from image_decision import *
from model import auc
import time

def main():
    setup();start=time.monotonic();out=ROOT/'results/image';out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing followup preserved')
    dump(out/'started.json',{'protocol_sha256':sha(ROOT/'image-protocol.json'),'source_sha256':sha(Path(__file__)),'features_sha256':sha(ROOT/'image_decision.py'),'cuda':True,'backbone_frozen':True});c=Cache();raw=torch.zeros(len(c.rows),54)
    real=[i for i,r in enumerate(c.rows) if r['domain']=='real']
    for j in range(0,len(real),16):ids=real[j:j+16];x,v,_=c.inputs(ids);raw[ids]=describe(x,v).cpu()
    torch.save(raw,ROOT/'cache/image-features.pt');selection={};folds=[]
    for k,held in enumerate(c.cats):
        dev=c.cats[(k+1)%6];ri=[i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test'] and c.align[i]['original_success']];groups=[c.rows[i]['category'] for i in ri];cal=[i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role']=='calibration'];pool=(torch.quantile(raw[cal],.75,dim=0)-torch.quantile(raw[cal],.25,dim=0))/1.349;tx=torch.stack([relative(raw[i:i+1],raw[c.ids(c.rows[i]['category'],'calibration')],pool)[0] for i in ri]);center=tx.mean(0);scale=tx.std(0).clamp_min(.2);tx=((tx-center)/scale).clamp(-6,6).cuda().double();vi=c.ids(dev,'test');dx=relative(raw[vi],raw[c.ids(dev,'calibration')],pool);dx=((dx-center)/scale).clamp(-6,6).cuda().double();ty=c.y[ri].cuda().double();dy=c.y[vi].cuda().double();tw=group_weights(ty.cpu(),groups).cuda().double();dw=group_weights(dy.cpu(),['dev']*len(dy)).cuda().double();pairs=[]
        for cat in sorted(set(groups)):
            pos=[i for i,g in enumerate(groups) if g==cat and ty[i]>0];neg=[i for i,g in enumerate(groups) if g==cat and ty[i]==0];pairs.append((pos,neg))
        folds.append({'held':held,'development':dev,'training_paths':[c.rows[i]['path'] for i in ri],'training_normal_support_paths':[c.rows[i]['path'] for i in cal]})
        for sv in SEEDS:
            best=None;records=[]
            for reg in [.01,.1,1.]:
                torch.manual_seed(sv);m=torch.nn.Linear(108,1).cuda().double();initial=snapshot(m);opt=torch.optim.LBFGS(m.parameters(),lr=1.,max_iter=400,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');calls=[0]
                def closure():
                    opt.zero_grad();logit=m(tx).flatten();bce=(F.binary_cross_entropy_with_logits(logit,ty,reduction='none')*tw).sum();rank=torch.stack([F.softplus(1-logit[p,None]+logit[n][None,:]).mean() for p,n in pairs]).mean();loss=bce+.2*rank+reg/2*sum(p.square().sum() for p in m.parameters());loss.backward();calls[0]+=1;return loss
                before=float(closure().detach());opt.step(closure);after=float(closure().detach());grad=max(float(p.grad.abs().max()) for p in m.parameters())
                with torch.no_grad():ds=m(dx).flatten().sigmoid().cpu();devbce=float((F.binary_cross_entropy_with_logits(m(dx).flatten(),dy,reduction='none')*dw).sum())
                area=auc(c.y[vi],ds);met=choose(c.y[vi],ds);name=f'{held}-{sv}-{reg}.pt';b={'weight':m.weight.detach().cpu().flatten(),'bias':m.bias.detach().cpu().reshape(()),'center':center,'scale':scale,'pooled_scale':pool,'normal_features':raw[c.ids(held,'calibration')],'held':held,'development':dev,'seed':sv,'lambda':reg,'threshold':met['threshold'],'development_auc':area,'development_bce':devbce,'development_metrics':met,'training_paths':[c.rows[i]['path'] for i in ri],'normal_support_paths':[c.rows[i]['path'] for i in c.ids(held,'calibration')],'parameters':109,'max_weight_delta':max(float((p.detach().cpu()-initial[n]).abs().max()) for n,p in m.state_dict().items()),'initial_objective':before,'final_objective':after,'gradient_max':grad,'closure_calls':calls[0],'can_advance':False};torch.save(b,out/name);records.append({key:b[key] for key in ['lambda','development_auc','development_bce','gradient_max','initial_objective','final_objective','closure_calls']});key=(area,-devbce,reg)
                if best is None or key>best:best=key;selected=name
            selection.setdefault(str(sv),{})[held]={'checkpoint':selected,'sha256':sha(out/selected)};dump(out/f'{held}-{sv}-history.json',records);print('image selected',held,sv,selected,flush=True)
    dump(out/'folds.json',folds);dump(out/'selection.json',selection)
    # Lock development decision rules and support for all routes before test prediction.
    decisions={}
    for held in c.cats:
        vi=c.ids(c.cats[(c.cats.index(held)+1)%6],'test');ci=c.ids(held,'calibration');devcal=c.ids(c.cats[(c.cats.index(held)+1)%6],'calibration');dv=[];hs=[];dcal=[]
        for sv in SEEDS:
            b=torch.load(out/selection[str(sv)][held]['checkpoint'],weights_only=True);hs.append(predict_image(b,raw[ci]));b['normal_features']=raw[devcal];dv.append(predict_image(b,raw[vi]));dcal.append(predict_image(b,raw[devcal]))
        for index,name in [(i,str(s)) for i,s in enumerate(SEEDS)]+[(None,'ensemble')]:
            ds=(dv[index] if index is not None else torch.stack(dv).mean(0)).sigmoid().float();ss=(hs[index] if index is not None else torch.stack(hs).mean(0)).sigmoid().float();dc=(dcal[index] if index is not None else torch.stack(dcal).mean(0)).sigmoid().float()
            for floor in [False,True]:
                route=f'image-{name}-'+('floor' if floor else 'original');met=choose(c.y[vi],ds,float(torch.quantile(dc,.9)) if floor else 0.);threshold=max(met['threshold'],float(torch.quantile(ss,.9))) if floor else met['threshold'];decisions.setdefault(route,{})[held]={'threshold':threshold,'development_metrics':met,'normal_scores':ss.tolist(),'members':[selection[str(sv)][held] for sv in SEEDS] if index is None else [selection[str(SEEDS[index])][held]],'can_advance':False}
    dump(out/'decisions.json',decisions);results={};predictions={}
    for route,bycat in decisions.items():
        pred=[]
        for held,b in bycat.items():
            ids=c.ids(held,'test');logits=[]
            for member in b['members']:bundle=torch.load(out/member['checkpoint'],weights_only=True);logits.append(predict_image(bundle,raw[ids]))
            scores=torch.stack(logits).mean(0).sigmoid();loc=read(ROOT/'results/baseline-ensemble-original-predictions.json');loc={r['path']:r for r in loc}
            for i,s in zip(ids,scores):pred.append({'path':c.rows[i]['path'],'category':held,'label':c.rows[i]['label'],'score':float(s),'threshold':b['threshold'],'raw_error':bool(s>b['threshold']),'registration_success':c.align[i]['original_success'],'iou':loc[c.rows[i]['path']]['iou'],'can_advance':False})
        results[route]=summarize(pred);predictions[route]=pred;dump(out/f'{route}-predictions.json',pred);m=results[route];print('IMAGE RESULT',route,m['hits'],m['false_alarms'],round(m['category_mean_auc'],4),'Pig',m['by_category']['Pig']['hits'],m['by_category']['Pig']['false_alarms'],flush=True)
    variance={}
    for rule in ['original','floor']:
        pp=[predictions[f'image-{sv}-{rule}'] for sv in SEEDS];sc=np.array([[r['score'] for r in p] for p in pp]);dd=np.array([[r['raw_error'] for r in p] for p in pp]);variance[rule]={'mean_score_std':float(sc.std(0).mean()),'disagreement_images':int(np.any(dd!=dd[0],axis=0).sum()),'by_category':{cat:{'hits':[results[f'image-{sv}-{rule}']['by_category'][cat]['hits'] for sv in SEEDS],'false_alarms':[results[f'image-{sv}-{rule}']['by_category'][cat]['false_alarms'] for sv in SEEDS]} for cat in c.cats}}
    dump(out/'metrics.json',results);dump(out/'variance.json',variance);dump(out/'complete.json',{'models':54,'seconds':round(time.monotonic()-start,2),'all_models_and_decisions_locked_before_followup_held_predictions':True})
if __name__=='__main__':main()

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from experiment import *
import time

def pixel_data(c,ids):
    gen=torch.Generator().manual_seed(SEED);xs=[];ys=[];ws=[];imageweights=group_weights(c.y[ids],[c.rows[i]['category'] for i in ids]);used=[]
    for i,iw in zip(ids,imageweights):
        x,v,t=c.inputs([i]);x=torch.cat((x,F.avg_pool2d(x,3,1,1)),1)[0].flatten(1).t().cpu();valid=v[0].flatten().cpu().bool();label=t[0].flatten().cpu().bool();pos=torch.where(valid&label)[0];neg=torch.where(valid&~label)[0]
        if not len(neg) or (c.rows[i]['label'] and not len(pos)):continue
        sets=[]
        if len(pos):sets.append((pos[torch.randperm(len(pos),generator=gen)[:128]],.5))
        random=neg[torch.randperm(len(neg),generator=gen)[:128]];hard=neg[x[neg,:9].mean(1).topk(min(64,len(neg))).indices];sets += [(random,.25 if len(pos) else .5),(hard,.25 if len(pos) else .5)]
        for inds,mass in sets:xs.append(x[inds]);ys.append(label[inds].float());ws.append(torch.full((len(inds),),float(iw)*mass/len(inds)))
        used.append(i)
    xx=torch.cat(xs).cuda().double();yy=torch.cat(ys).cuda().double();ww=torch.cat(ws).cuda().double();ww/=ww.sum();return xx,yy,ww,used

def main():
    setup();assert torch.cuda.is_available();out=begin('models',Path(__file__));start=time.monotonic();c=Cache();dump(out/'provenance.json',{'cuda':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')},'input_hashes':{n:sha(V12/n) for n in ['cache/cycle/cycle.pt','cache/targets.pt','cache/records.json','cache/alignments.json','results/cycle-normalization.json']},'backbone_frozen':True});folds=[]
    for k,held in enumerate(c.cats):
        dev=c.cats[(k+1)%6];plans=read(V12/'results/cycle'/f'plans-{held}.json');ri=[i for i,r in enumerate(c.rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test'] and c.align[i]['original_success']];vi=c.ids(dev,'test');ci=c.ids(dev,'calibration');xx,yy,ww,pixelids=pixel_data(c,ri);folds.append({'held':held,'development':dev,'pixel_training_paths':[c.rows[i]['path'] for i in pixelids],'plans_sha256':sha(V12/'results/cycle'/f'plans-{held}.json'),'pixel_count':len(xx)})
        for arm in ARMS:
            for sv in SEEDS:
                torch.manual_seed(sv);np.random.seed(sv);m=make(arm).cuda();initial=snapshot(m);history=[];seen=set();best=None
                if arm=='convex':
                    m=m.double();params=list(m.parameters());opt=torch.optim.LBFGS(params,lr=1.,max_iter=400,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe');calls=[0]
                    def closure():
                        opt.zero_grad();logit=F.linear(xx,m.linear.weight.flatten(1),m.linear.bias).flatten();loss=(F.binary_cross_entropy_with_logits(logit,yy,reduction='none')*ww).sum()+.025*sum(p.square().sum() for p in params);loss.backward();calls[0]+=1;return loss
                    before=float(closure().detach());opt.step(closure);after=float(closure().detach());grad=max(float(p.grad.abs().max()) for p in params);seen.update(pixelids);history=[{'initial_objective':before,'final_objective':after,'gradient_max':grad,'closure_calls':calls[0],'pixel_count':len(xx)}];m=m.float();state=snapshot(m);epoch=None
                else:
                    params=list(m.parameters());opt=torch.optim.AdamW(params,lr=.001 if arm=='baseline' else .0005,weight_decay=.001 if arm=='baseline' else .02);averages=[]
                    for ep in range(1,25 if arm=='baseline' else 33):
                        m.train();losses=[]
                        for ids,sids in zip(plans[(ep-1)%24]['real'],plans[(ep-1)%24]['sim']):
                            seen.update(ids);x,v,t=c.inputs(ids);loss=(loss_fn if arm=='baseline' else stable_loss)(m(x),t,v,c.y[ids].cuda());opt.zero_grad(set_to_none=True)
                            if arm=='baseline':
                                seen.update(sids);sx,svv,st=c.inputs(sids);sl=loss_fn(m(sx),st,svv,c.y[sids].cuda());gr=torch.autograd.grad(loss,params);gs=torch.autograd.grad(sl,params);mixed,_=gradient_mix(gr,gs,True)
                                for p,g in zip(params,mixed):p.grad=g
                            else:loss.backward()
                            torch.nn.utils.clip_grad_norm_(params,1);opt.step();losses.append(float(loss.detach()))
                        rec={'epoch':ep,'loss':float(np.mean(losses))}
                        if arm=='baseline':
                            raw,maps=evaluate(m,c,vi);support,_=evaluate(m,c,ci);scores,_,_=calibrated(raw,support);met=choose(c.y[vi],scores);loc=float(np.mean([iou(c,i,p) for i,p in zip(vi,maps) if c.rows[i]['label']]));obj=.5*(loc+met['macro_f1']);key=(obj,-met['false_positive_rate'],met['f1']);rec.update(objective=obj,development=met,development_iou=loc)
                            if best is None or key>best:best=key;state=snapshot(m);epoch=ep
                        elif ep>=25:averages.append(snapshot(m))
                        history.append(rec)
                    if arm=='stable_cnn':state={n:torch.stack([a[n] for a in averages]).mean(0) for n in averages[0]};epoch=32
                b={'arm':arm,'seed':sv,'held':held,'development':dev,'state':state,'epoch':epoch,'parameters':sum(p.numel() for p in m.parameters()),'max_weight_delta':max(float((v-initial[n]).abs().max()) for n,v in state.items()),'seen_training_paths':[c.rows[i]['path'] for i in sorted(seen)],'backbone_frozen':True,'can_advance':False};torch.save(b,out/f'{arm}-{held}-{sv}.pt');dump(out/f'{arm}-{held}-{sv}-history.json',history);print('trained',arm,held,sv,'epoch',epoch,flush=True)
    dump(out/'folds.json',folds);dump(out/'complete.json',{'models':54,'seconds':round(time.monotonic()-start,2),'all_checkpoints_locked_before_v13_held_scoring':True});print('training complete',flush=True)
if __name__=='__main__':main()

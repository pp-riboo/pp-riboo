"""Explicit known-category view-block adaptation, separate from unseen-category v9."""
from common import *
from network import EarlyEncoder,Comparator,inputs,infer
from geometry import rgb,warp,crop_box,restore
from decision import choose_threshold,aggregate
from model import auc
from train import deltas
import math,time

def group(record):
    number=int(Path(record['path']).stem)
    return min(2,number//8) if record['label'] else min(2,number//2)

def main():
    setup();start=time.monotonic();out=ROOT/'results/lego';dest=ROOT/'results/adaptation';dest.mkdir(exist_ok=True)
    if (dest/'started.json').exists():raise RuntimeError('Existing adaptation preserved')
    dump(dest/'started.json',{'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'adaptation-protocol.json'),'cuda':True,'seed':SEED})
    records=read(out/'records.json');oldalign=read(R/'pose_v6/results/lego/alignments.json');newalign=read(out/'alignments.json');lookup={r['path']:i for i,r in enumerate(records)};cache=torch.load(ROOT/'cache/early.pt',weights_only=True);enc=EarlyEncoder(torch.load(out/'encoder.pt',weights_only=True)['state']).cuda().eval().requires_grad_(False)
    references=[];valids=[];counts=[];ledger=[]
    for i,r in enumerate(records):
        a=oldalign[i];ref,_=rgb(R/a['reference']);registered,valid=warp(ref,a)
        with torch.inference_mode():
            z=torch.from_numpy(registered.copy()).permute(2,0,1)[None].cuda().float();early=enc(F.interpolate(z,size=(288,288),mode='bilinear',align_corners=False))[0].half().cpu()
        rr=[early];vv=[F.interpolate(torch.from_numpy(valid.copy()).float()[None,None],size=(18,18),mode='nearest')[0]];paths=[a['reference']]
        for j,n in enumerate(newalign[i]['references']):
            if len(rr)==3:break
            if n['success'] and n['path'] not in paths:rr.append(cache['reference'][i,j]);vv.append(cache['valid'][i,j]);paths.append(n['path'])
        count=[1.]*len(rr)+[0.]*(3-len(rr))
        while len(rr)<3:rr.append(torch.zeros_like(rr[0]));vv.append(torch.zeros_like(vv[0]))
        references.append(torch.stack(rr));valids.append(torch.stack(vv));counts.append(torch.tensor(count));ledger.append({'path':r['path'],'references':paths,'operational_alignment_success':a['success']})
    cache={'query':cache['query'],'reference':torch.stack(references),'valid':torch.stack(valids),'counts':torch.stack(counts)};torch.save(cache,ROOT/'cache/anchored.pt');dump(dest/'references.json',ledger);del enc;torch.cuda.empty_cache()
    y=torch.tensor([r['label'] for r in records]);target=[];sizes=[];full=[]
    for r in records:
        with Image.open(R/r['path']) as im:size=im.size;sizes.append(size)
        if r['label']:
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');x=torch.from_numpy((np.array(im.crop(crop_box(size)).resize((192,192),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None];target.append(F.max_pool2d(x,4)[0]);full.append(torch.from_numpy(np.array(im.resize((96,96),Image.Resampling.NEAREST))>127)[None])
        else:target.append(torch.zeros(1,48,48));full.append(torch.zeros(1,96,96,dtype=torch.bool))
    target=torch.stack(target);template=next(f for f in read(out/'folds.json') if f['held_out']=='Scorpion' and f['arm']=='finetuned_layer3');warm=out/'finetuned_layer3-Scorpion.pt';source=[lookup[p] for p in template['fit_paths']];scorp=[i for i,r in enumerate(records) if r['category']=='Scorpion' and r['role']=='test'];cal=[i for i,r in enumerate(records) if r['category']=='Scorpion' and r['role']=='calibration'];scorpnormal=torch.tensor([i for i,r in enumerate(records) if r['category']=='Scorpion' and r['role']=='fit']);sourcepos=torch.tensor([i for i in source if y[i]]);sourceneg=torch.tensor([i for i in source if not y[i] and i not in scorpnormal.tolist()]);folds=[]
    for held in range(3):
        devgroup=(held+1)%3;traingroup=(held+2)%3;train_extra=[i for i in scorp if group(records[i])==traingroup];dev=torch.tensor([i for i in scorp if group(records[i])==devgroup]+cal);test=[i for i in scorp if group(records[i])==held];fit=source+train_extra
        assert not(set(fit)&set(dev.tolist()) or set(fit)&set(test) or set(dev.tolist())&set(test));scorppos=torch.tensor([i for i in train_extra if y[i]])
        seed();model=Comparator(finetune=True).cuda();model.load_state_dict(torch.load(warm,weights_only=True)['state']);before=snapshot(model);headparams=[p for n,p in model.named_parameters() if not n.startswith('block.')];opt=torch.optim.AdamW([{'params':headparams,'lr':.0003},{'params':model.block.parameters(),'lr':.00001}],weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.000001);scaler=torch.amp.GradScaler('cuda');best=None;history=[];gradient=False
        for epoch in range(20):
            model.train();total=0.;steps=math.ceil(len(fit)/4)
            for _ in range(steps):
                ix=torch.cat([pool[torch.randint(len(pool),(1,))] for pool in [scorppos,sourcepos,scorpnormal,sourceneg]]);flip=bool(torch.rand(())<.5);args=inputs(cache,ix,flip=flip);truth=target[ix].cuda();truth=truth.flip(-1) if flip else truth;valid=F.interpolate((args[2]*args[3][:,:,None,None,None]).sum(1).clamp(0,1),size=(48,48),mode='nearest');truth=truth*valid;opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):logit,mask=model(*args)
                logit=logit.float();mask=mask.float();bce=F.binary_cross_entropy_with_logits(logit,y[ix].cuda().float(),reduction='none');pixel=F.binary_cross_entropy_with_logits(mask,truth,reduction='none');dims=(1,2,3);fg=(pixel*truth).sum(dims)/truth.sum(dims).clamp_min(1);bg=(pixel*(valid-truth)).sum(dims)/(valid-truth).sum(dims).clamp_min(1);prob=mask.sigmoid()*valid;dice=1-(2*(prob[:2]*truth[:2]).sum(dims)+1)/(prob[:2].sum(dims)+truth[:2].sum(dims)+1);loss=.6*bce[:2].mean()+.4*bce[2:].mean()+.25*(fg[:2].mean()+bg.mean())+.25*dice.mean();assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);gradient=gradient or bool(model.block[0].conv1.weight.grad.abs().sum()>0);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
            schedule.step()
            if (epoch+1)%2==0:
                ds,_=infer(model,cache,dev);op=choose_threshold(y[dev],ds);area=auc(y[dev],ds);lossdev=float(F.binary_cross_entropy(ds.clamp(1e-6,1-1e-6),y[dev].float()));key=(op['f2'],-op['false_positive_rate'],area,-lossdev);history.append({'epoch':epoch+1,'train_loss':total/steps,'development_operating':op,'development_auc':area,'development_bce':lossdev})
                if best is None or key>best:best=key;saved=snapshot(model);selected=epoch+1;threshold=op['threshold']
        model.load_state_dict(saved);change=deltas(before,model,'block.');assert gradient and change['changed_tensors']>0;ck=dest/f'scorpion-viewfold-{held}.pt';torch.save({'state':saved,'threshold':threshold,'held_view_group':held,'selected_epoch':selected,'can_advance':False},ck)
        actual_fit=source+scorppos.tolist();folds.append({'held_view_group':held,'development_group':devgroup,'training_group':traingroup,'fit_paths':[records[i]['path'] for i in actual_fit],'development_paths':[records[i]['path'] for i in dev.tolist()],'evaluation_paths':[records[i]['path'] for i in test],'threshold':threshold,'selected_epoch':selected,'history':history,'checkpoint_sha256':sha(ck),'warm_checkpoint_sha256':sha(warm),'proof':{'cuda':True,'layer3_gradients':gradient,'layer3_change':change}});dump(dest/'folds.json',folds);print('adaptation trained',held,'epoch',selected,flush=True)
    dump(dest/'selection-lock.json',{'folds_sha256':sha(dest/'folds.json'),'all3locked_before_evaluation':True,'cache_sha256':sha(ROOT/'cache/anchored.pt')})
    baseline=read(R/'recall_v8/results/lego/comparison.json')['rows']['v8_retrained_development_threshold'];old={r['path']:r for r in baseline};rows=[]
    for f in folds:
        ids=torch.tensor([lookup[p] for p in f['evaluation_paths']]);model=Comparator(finetune=False).cuda().eval();model.load_state_dict(torch.load(dest/f"scorpion-viewfold-{f['held_view_group']}.pt",weights_only=True)['state']);ds,dp=infer(model,cache,ids)
        for i,s,p in zip(ids.tolist(),ds,dp):
            r=records[i];pred=restore(p,sizes[i])>.5;iou=float((pred&full[i]).sum()/(pred|full[i]).sum().clamp_min(1)) if r['label'] else None;rows.append({**old[r['path']],'score':float(s),'raw_error':bool(s>f['threshold']),'threshold':f['threshold'],'held_view_group':f['held_view_group'],'references':ledger[i]['references'],'new_dense_mask_iou':iou})
    merged=[r for r in baseline if r['category']!='Scorpion']+rows
    report={'task':'known-public-category view-block adaptation, not unseen-category evaluation','scorpion':aggregate(rows),'v8_same_scorpion':aggregate([r for r in baseline if r['category']=='Scorpion']),'scorpion_accepted':aggregate([r for r in rows if r['alignment_success']]),'v8_same_accepted':aggregate([r for r in baseline if r['category']=='Scorpion' and r['alignment_success']]),'other_five_v8_unchanged':True,'hypothetical_oof_mixed_total':aggregate(merged),'new_scorpion_dense_iou':float(np.mean([r['new_dense_mask_iou'] for r in rows if r['label']])),'rows':rows,'seconds':time.monotonic()-start,'evaluation_reused':True,'physical_session_independence_verified':False,'deployment_model':False,'can_advance':False};dump(dest/'comparison.json',report);print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':main()

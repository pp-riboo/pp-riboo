"""One predefined CNN+quality-head run; selection then separate calibration."""
from common_calibrated50 import *
from selection50 import top_choice_ap,calibration_gates
import time


def measure(rows,all_scores,gate):
    correct=wrong=absent=0;types={}
    for row,scores in zip(rows,all_scores):
        ix=selected_index(scores,gate);quality=0 if ix is None else row['quality'][ix]
        correct+=quality>=.5;wrong+=ix is not None and quality<.5;absent+=ix is not None and not row['present']
        types.setdefault(row['kind'],dict(count=0,correct=0,wrong=0));t=types[row['kind']];t['count']+=1;t['correct']+=quality>=.5;t['wrong']+=ix is not None and quality<.5
    return dict(count=len(rows),correct=int(correct),wrong=int(wrong),absent_wrong=int(absent),by_kind=types)


def main():
    assert not (HERE/'frozen.json').exists();setup(5002);start=time.monotonic();lock=read(DATA/'data-frozen.json');protocol=read(HERE/'protocol.json')
    newlock=read(HERE/'source-lock.json')
    assert sha(HERE/'protocol.json')==newlock['protocol_sha256'] and sha(DATA/'data-frozen.json')==newlock['data_freeze_sha256']
    for n,d in newlock['sources'].items():assert sha(HERE/n)==d
    for n,d in lock['files'].items():assert sha(DATA/n)==d
    for n,d in lock['sources'].items():assert sha(DATA/n)==d
    for item in read(DATA/'cache-manifest.json'):
        path=(DATA/item['path']).resolve();assert path.is_relative_to(DATA);assert sha(path)==item['sha256']
    rows=read(DATA/'rows.json');scenes={s['id']:s for s in read(DATA/'scenes.json')};banks=torch.load(DATA/'banks.pt',weights_only=True)
    for s in scenes.values():
        for pkey,hkey in [('image','image_sha256'),('masks','masks_sha256')]:
            path=(DATA/s[pkey]).resolve();assert path.is_relative_to(DATA);assert sha(path)==s[hkey]
        assert s['role']==protocol['roles'][s['source_sequence']]
    assert all(r['role']==scenes[r['scene']]['role']==protocol['roles'][r['target']] for r in rows)
    banks={k:{a:b.cuda() for a,b in v.items()} for k,v in banks.items()};model=query_parent();initial=snap(model);head=QualityHead().cuda();head_initial=snap(head)
    for n,p in model.named_parameters():p.requires_grad_(n.startswith(('backbone.encoder.layer4','backbone.spatial','backbone.projector')))
    opt=torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.requires_grad],lr=2e-6),dict(params=head.parameters(),lr=3e-4)],weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda');rng=np.random.default_rng(5002);train=[r for r in rows if r['role']=='train'];selection=[r for r in rows if r['role']=='selection'];calibration=[r for r in rows if r['role']=='calibration'];replay=torch.load(DATA/'replay.pt',weights_only=True)
    def cache(row):return torch.load(DATA/scenes[row['scene']]['cache'],weights_only=True)
    @torch.inference_mode()
    def assess(records):
        model.eval();head.eval();predictions=[];losses=[]
        for row in records:
            c=cache(row)
            if not len(c['lower']):predictions.append([]);continue
            zz=[];tt=[]
            for b in c['lower'].split(32):
                z,t=upper(model,b.cuda().float());zz.append(z);tt.append(t)
            logits=head(pair_features(torch.cat(zz),torch.cat(tt),banks[row['target']],c['geom'].cuda()));scores=logits.sigmoid().cpu().tolist();predictions.append(scores)
            y=torch.tensor(np.asarray(row['quality'])>=.5,device='cuda',dtype=torch.float32);losses.append(float(F.binary_cross_entropy_with_logits(logits,y)))
        positive=[i for i,r in enumerate(records) if r['present']];negative=[i for i,r in enumerate(records) if not r['present']]
        bykind={}
        for i in positive:
            key=records[i]['kind'];bykind.setdefault(key,[]);bykind[key].append(bool(predictions[i]) and records[i]['quality'][int(np.argmax(predictions[i]))]>=.5)
        raw=float(np.mean([np.mean(v) for v in bykind.values()]))
        absent=np.mean([max(predictions[i],default=0) for i in negative]) if negative else 0
        return dict(raw_correct_rate=raw,raw_correct_by_kind={k:int(sum(v)) for k,v in bykind.items()},good_candidate_available=sum(max(r['quality'],default=0)>=.5 for r in records),target_present_without_good_candidate=sum(r['present'] and max(r['quality'],default=0)<.5 for r in records),absent_max_mean=float(absent),bce=float(np.mean(losses)),at_half=measure(records,predictions,.5),**top_choice_ap(records,predictions)),predictions
    before,_=assess(selection);write(HERE/'before.json',dict(scope='random untrained quality head on inherited v49 CNN; not v49 baseline',**before));history=[];best=None;steps=0;seen_candidates=0;gradient_nonzero=False;replay_used=set()
    for epoch in range(1,9):
        model.train();head.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        losses=[]
        for ri in rng.permutation(len(train)):
            row=train[int(ri)];c=cache(row);q=np.asarray(row['quality']);n=len(q)
            if n==0:continue
            pos=np.where(q>=.5)[0];neg=np.where(q<.5)[0];positive=sorted(pos,key=lambda i:-q[i])[:8]
            hard=sorted(neg,key=lambda i:-row['parent_context_scores'][i])[:max(0,12-len(positive))]
            rest=[i for i in range(n) if i not in positive+hard];rng.shuffle(rest);ix=positive+hard+rest[:max(0,16-len(positive)-len(hard))]
            ix=torch.tensor(ix);target=torch.from_numpy(q[ix.numpy()]).cuda().float();label=target>=.5;opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.float16):
                z,t=upper(model,c['lower'][ix].cuda());logits=head(pair_features(z.float(),t.float(),banks[row['target']],c['geom'][ix].cuda()))
                element=F.binary_cross_entropy_with_logits(logits,label.float(),reduction='none');terms=[]
                if label.any():terms.append(element[label].mean())
                if (~label).any():terms.append(element[~label].mean())
                bce=torch.stack(terms).mean();ranking=(torch.logsumexp(logits,0)-torch.logsumexp(logits[label],0)) if label.any() and (~label).any() else logits.sum()*0
                quality=F.mse_loss(logits.sigmoid(),target);keep=(1-(z.float()*c['teacher_z'][ix].cuda()).sum(1)).mean()
                loss=bce+.5*ranking+.5*quality+.5*keep
                if steps%4==0:
                    j=torch.tensor(rng.choice(len(replay['lower']),8,replace=False));replay_used.update(j.tolist());rz,_=upper(model,replay['lower'][j].cuda());loss=loss+.5*(1-(rz.float()*replay['teacher_z'][j].cuda()).sum(1)).mean()
            scaler.scale(loss).backward();scaler.unscale_(opt);gradient_nonzero|=any(p.grad is not None and bool(p.grad.abs().sum()>0) for n,p in model.named_parameters() if n.startswith('backbone.encoder.layer4'))
            torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),2);scaler.step(opt);scaler.update();steps+=1;seen_candidates+=len(ix);losses.append(float(loss.detach()))
        metrics,_=assess(selection);key=(metrics['selection_objective'],metrics['top_choice_ap'],-metrics['bce']);history.append(dict(epoch=epoch,loss=float(np.mean(losses)),**metrics));write(HERE/'history.json',history)
        (HERE/'epochs').mkdir(exist_ok=True)
        torch.save(dict(state=snap(model),head=snap(head),epoch=epoch,selection=metrics),HERE/'epochs'/f'epoch-{epoch}.pt')
        if best is None or key>best:best=key;torch.save(dict(state=snap(model),head=snap(head),epoch=epoch,selection=metrics),HERE/'model.pt')
        print('v50 epoch',epoch,'objective',round(metrics['selection_objective'],4),'raw',round(metrics['raw_correct_rate'],4),'half',metrics['at_half']['correct'],metrics['at_half']['wrong'],flush=True)
    torch.save(dict(state=snap(model),head=snap(head),epoch=8),HERE/'last-trained.pt');ck=torch.load(HERE/'model.pt',weights_only=True);model.load_state_dict(ck['state']);head.load_state_dict(ck['head'])
    final_selection,selection_scores=assess(selection);calibration_metrics,calibration_scores=assess(calibration);grid=[]
    for gate in calibration_gates(calibration_scores):
        item=measure(calibration,calibration_scores,gate);item.update(gate=gate,objective=item['correct']-2*item['wrong']);grid.append(item)
    chosen=max(grid,key=lambda r:(r['objective'],r['correct'],r['gate']));write(HERE/'development.json',dict(selection=final_selection,calibration=calibration_metrics,grid=grid,chosen=chosen,test_read=False))
    write(HERE/'development-rows.json',dict(selection=[dict(r,scores=s) for r,s in zip(selection,selection_scores)],calibration=[dict(r,scores=s) for r,s in zip(calibration,calibration_scores)]))
    changed=[n for n,v in model.state_dict().items() if not torch.equal(initial[n],v.cpu())];head_changed=[n for n,v in head.state_dict().items() if not torch.equal(head_initial[n],v.cpu())]
    write(HERE/'training.json',dict(epochs=8,steps=steps,candidate_training_exposures=seen_candidates,selected_epoch=ck['epoch'],trainable_cnn_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),head_parameters=sum(p.numel() for p in head.parameters()),changed_cnn_tensors=changed,changed_head_tensors=head_changed,nonzero_layer4_gradient=gradient_nonzero,replay_masked_images_seen=sum(i<replay['masked_count'] for i in replay_used),replay_part_images_seen=sum(i>=replay['masked_count'] for i in replay_used),seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),trained_from_test=False,app_applied=False))
    write(HERE/'preserve.json',read(RESEARCH/'parts_v47_train/preserve.json'))
    write(HERE/'frozen.json',dict(policy=dict(gate=chosen['gate'],fallback=False),model_sha256=sha(HERE/'model.pt'),last_trained_sha256=sha(HERE/'last-trained.pt'),parent_sha256=sha(RESEARCH/'proposals_v49_native/model.pt'),reference_sha256=sha(RESEARCH/'proposals_v49_native/model.pt'),data_freeze_path='target_v50/data-frozen.json',data_freeze_sha256=sha(DATA/'data-frozen.json'),original_freeze_sha256=sha(DATA/'frozen.json'),protocol_sha256=sha(HERE/'protocol.json'),source_lock_sha256=sha(HERE/'source-lock.json'),development_sha256=sha(HERE/'development.json'),development_rows_sha256=sha(HERE/'development-rows.json'),training_sha256=sha(HERE/'training.json'),evaluation_selection_sha256=sha(RESEARCH/'target_v50_eval/selection-frozen.json'),sources=source_hashes(),shared_proposal_sha256=sha(SHARED),test_images_read=False,test_answers_read=False,app_applied=False))
    print('V50 FROZEN',chosen,flush=True)


if __name__=='__main__':main()

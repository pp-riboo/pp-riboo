"""Fine-tune v47 on intact context crops while preserving masked and part features."""
from common49 import *
import time


def main():
    setup(4902);assert not(V49/'cnn-frozen.json').exists();manifest=read(V49/'context-manifest.json')
    assert manifest['input_long_edge']==640 and manifest['source_to_runtime_resolution_matched'] is True
    assert sha(V49/'context-data.pt')==manifest['cache_sha256']
    for name,digest in manifest['sources'].items():assert sha(V49/name)==digest
    context=torch.load(V49/'context-data.pt',weights_only=True)
    assembly=torch.load(RESEARCH/'vision_v46/data.pt',weights_only=True)
    assert manifest['source_sha256']==read(RESEARCH/'vision_v46/data-manifest.json')['source_rows_sha256']
    d=dict(assembly);d['dev']=context['selection'];dc=dict(d);dc['query']=context['context']
    records=prior.samples('train')+prior.samples('dev');pdata=prior.load_images(records)
    ids=[prior.identity(r) for r in records];roles=[r['split'] for r in records];domains=[r['domain'] for r in records]
    families=sorted({ids[i] for i,r in enumerate(records) if r['split']=='train'})
    photos={s:[i for i,r in enumerate(records) if r['split']=='train' and r['domain']=='photo' and ids[i]==s] for s in families}
    renders={s:[i for i,r in enumerate(records) if r['split']=='train' and r['domain']=='render' and ids[i]==s] for s in families}
    model=load_parent();initial=snap(model)
    with torch.inference_mode():
        teacher_q=prior.embeddings(model,assembly['query'],'query')
        teacher_r=prior.embeddings(model,assembly['near'],'reference')
    def assess():
        return dict(context=prior.assembly_assess(model,dc),masked=prior.assembly_assess(model,d),
                    parts=prior.part_assess(model,pdata,ids,roles,domains,'dev'))
    baseline=assess();write(V49/'cnn-baseline-development.json',baseline)
    for name,p in model.named_parameters():p.requires_grad_(name.startswith(('backbone.encoder.layer4','backbone.spatial','backbone.projector')))
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.encoder')],lr=2e-6),
            dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.encoder')],lr=5e-6)]
    optimizer=torch.optim.AdamW(groups,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');rng=np.random.default_rng(4902)
    protocol=dict(seed=4902,epochs=12,parent='parts_v47_train/model.pt',parent_sha256=sha(RESEARCH/'parts_v47_train/model.pt'),
         train_real=3429,selection_real=240,calibration_real=240,part_train_images=828,
         input_long_edge=640,source_to_runtime_resolution_matched=True,
         restarted_from_same_v47_parent=True,not_warm_started_from_original_v49=True,
         objective='context contrastive +0.5 masked contrastive +0.25 part contrastive +2 masked/reference cosine distillation +0.5 context-to-masked teacher distillation',
         mask_used_as_training_box_label_only=True,reference_role='reference',BN_frozen=True,
         selection='highest context CAD top1 with masked top1>=parent-.03 and part dev accuracy>=parent-.04, then masked accuracy; no test use',
         trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),test_read=False,app_applied=False)
    write(V49/'cnn-protocol.json',protocol);history=[];best=None;steps=0;start=time.monotonic()
    for epoch in range(1,13):
        model.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        losses=[]
        for index in assembly['train'][torch.randperm(len(assembly['train']))].split(16):
            ctx=(context['context'] if rng.random()<.5 else context['jitter'])[index].cuda().float()
            ctx=(ctx*torch.empty(len(ctx),3,1,1,device='cuda').uniform_(.9,1.1)).clamp(0,255)
            masked=assembly['query'][index].cuda().float();refs=assembly['near'][index].cuda().float()
            chosen=rng.choice(families,8,replace=False);pi=[int(rng.choice(photos[s])) for s in chosen];ri=[int(rng.choice(renders[s])) for s in chosen]
            labels=assembly['labels'][index];positive=(labels[:,None]==labels[None,:]).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.float16):
                cq=model(ctx,'query').float();mq=model(masked,'query').float();rr=model(refs,'reference').float()
                pq=model(pdata[pi].cuda().float(),'query').float();pr=model(pdata[ri].cuda().float(),'reference').float()
                matching=prior.contrastive(cq@rr.T/.07,positive)+.5*prior.contrastive(mq@rr.T/.07,positive)
                parts=prior.contrastive(pq@pr.T/.07,torch.eye(len(pi),dtype=torch.bool,device='cuda'))
                keep=(1-(mq*teacher_q[index].cuda()).sum(1)).mean()+(1-(rr*teacher_r[index].cuda()).sum(1)).mean()
                context_keep=(1-(cq*teacher_q[index].cuda()).sum(1)).mean()
                loss=matching+.25*parts+2*keep+.5*context_keep
            scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            scaler.step(optimizer);scaler.update();steps+=1;losses.append(float(loss.detach()))
        metrics=assess();eligible=metrics['masked']['target_top1']>=baseline['masked']['target_top1']-.03 and metrics['parts']['accuracy']>=baseline['parts']['accuracy']-.04
        key=(int(eligible),metrics['context']['target_top1'],metrics['masked']['target_top1'])
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),eligible=eligible,**metrics));write(V49/'cnn-history.json',history)
        if best is None or key>best:
            best=key;torch.save(dict(state=snap(model),epoch=epoch,eligible=eligible,development=metrics),V49/'model.pt')
        print('v49 CNN',epoch,'context',round(metrics['context']['target_top1'],4),'masked',round(metrics['masked']['target_top1'],4),'parts',round(metrics['parts']['accuracy'],4),'eligible',eligible,flush=True)
    torch.save(dict(state=snap(model),epoch=12,development=metrics),V49/'last-trained.pt')
    checkpoint=torch.load(V49/'model.pt',weights_only=True);model.load_state_dict(checkpoint['state']);changed=[k for k,v in model.state_dict().items() if not torch.equal(initial[k],v.cpu())]
    write(V49/'cnn-training.json',dict(epochs=12,steps=steps,selected_epoch=checkpoint['epoch'],eligible=checkpoint['eligible'],
         parameters=protocol['trainable_parameters'],changed_tensors=changed,seconds=time.monotonic()-start,
         gpu=torch.cuda.get_device_name(),development=checkpoint['development'],test_read=False,app_applied=False))
    write(V49/'cnn-frozen.json',dict(model_sha256=sha(V49/'model.pt'),last_trained_sha256=sha(V49/'last-trained.pt'),
         parent_sha256=protocol['parent_sha256'],manifest_sha256=sha(V49/'context-manifest.json'),protocol_sha256=sha(V49/'cnn-protocol.json'),
         sources={n:sha(V49/n) for n in ['common49.py','prepare_cnn.py','train_cnn.py']},test_read=False,app_applied=False))
    print('V49 CNN FROZEN',flush=True)


if __name__=='__main__':main()

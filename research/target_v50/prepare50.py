"""Freeze protocol, mine actual proposals, then assign train/development labels."""
from common50 import *
from scenes50 import scene
import time
from collections import Counter


def main():
    assert not (HERE/'data-frozen.json').exists();setup(5001);start=time.monotonic()
    source=read(RESEARCH/'alignment_v24/source/real-records.json');roles=read(RESEARCH/'target_v48/protocol.json')['development_roles']
    sequences=sorted(roles);rng=np.random.default_rng(5001);selected=[]
    for seq in sequences:
        ids=[i for i,r in enumerate(source) if r['sequence']==seq]
        # Fixed approximately spaced frames, selected before visual access.
        for pos in np.linspace(0,len(ids)-1,2 if roles[seq]=='train' else 4).round().astype(int):selected.append(ids[pos])
    protocol=dict(seed=5001,training_seed=5002,epochs=8,train_objects=100,selection_objects=10,calibration_objects=10,
      requested_rows=dict(train=dict(real=200,synthetic=400,wrong_cad=100,background=100),selection=dict(real=40,synthetic=80,wrong_cad=20,background=20),calibration=dict(real=40,synthetic=80,wrong_cad=20,background=20)),
      selected_source_indices=selected,roles=roles,input_long_edge=640,proposal_source_sha256=sha(SHARED),
      train_max_candidates=16,training_sampling='up to8 highest-IoU positive proposals; remaining highest parent similarity negatives plus deterministic random negatives; runtime all<=60',
      positive_iou=.5,quality_target='bbox IoU with full target silhouette before occlusion; wrong-CAD/background zero',
      optimizer=dict(query_lr=2e-6,head_lr=3e-4,weight_decay=1e-4),reference_branch_frozen=True,
      objective='balanced BCE on IoU>=.5 + 0.5 positive-vs-negative listwise logsumexp + 0.5 soft-IoU MSE + 0.5 query teacher cosine distillation; masked and MOST replay 0.5 cosine distillation every4steps',
      checkpoint_selection='selection positive-kind macro raw top1 correct - 0.5 absent mean maximum sigmoid; tie lower BCE; no calibration or test for epoch',
      calibration_gates=[.2,.3,.4,.5,.6,.7,.8,.9],calibration_objective='maximize correct-2*wrong; tie correct then lower wrong; standalone sigmoid gate, no fallback',
      test_images_read=False,test_answers_read=False,app_applied=False)
    write(HERE/'protocol.json',protocol);write(HERE/'source-lock.json',dict(source_hashes=source_hashes(),source_rows_sha256=sha(RESEARCH/'alignment_v24/source/real-records.json'),parent_sha256=sha(RESEARCH/'proposals_v49_native/model.pt'),evaluation_selection_sha256=sha(RESEARCH/'target_v50_eval/selection-frozen.json')))
    # Only original official YCB train subset; its dev scene is not used for selection/calibration.
    sys.path.insert(0,str(RESEARCH/'sources_v50'));from generic_data import GenericTrainBank
    ybank=GenericTrainBank();ynames=ybank.image_names;assert len(ynames)==12
    yimages=[ybank.load_image(n) for n in ynames]
    write(HERE/'generic-source.json',dict(images={n:sha(RESEARCH/'sources_v49/ycbv_scene_subset'/n) for n in ynames},loader_sha256=sha(RESEARCH/'sources_v50/generic_data.py'),data_lock_sha256=sha(RESEARCH/'sources_v50/data-lock.json'),used_as='train-only backgrounds; not LEGO/assembly error positives',dev_images_used=False))
    model=query_parent();regions=runtime49.old.load_selected()[0];generator=shared.ProposalGenerator(use_sam=True)
    templates=read(RESEARCH/'alignment_v20/source/templates-development.json')['records'];banks={}
    for seq in sequences:
        paths=[(RESEARCH/'alignment_v20'/t['path']).resolve() for t in templates[seq]['templates'] if t['roll_quarter_turns']==0]
        banks[seq]={k:v.cpu() for k,v in reference_bank(model,paths).items()}
    torch.save(banks,HERE/'banks.pt');(HERE/'scenes').mkdir(exist_ok=True);(HERE/'cache').mkdir(exist_ok=True)
    records=[];scenes=[];per_role=Counter();cache_rows=[]
    def consume(rgb,mask,target,role,kind,src_index,metadata,wrong=None,visible=None):
        scene_id=f'{len(scenes):04d}';image_path=HERE/'scenes'/f'{scene_id}.png';Image.fromarray(rgb).save(image_path)
        small=cv2.resize(rgb,(256,256));prob=regions.probabilities(tensor(small)[None])[0];base=regions.proposals(small,prob,.5)
        props=generator.generate(rgb,prob,base);g=geom(props,prob);h,w=rgb.shape[:2]
        boxes=[np.asarray(p['box'],dtype=float).tolist() for p in props];gold=bbox(cv2.resize(mask.astype('uint8'),(256,256),interpolation=cv2.INTER_NEAREST)>0)
        if props:
            arrays=torch.stack([tensor(context_crop(rgb,np.asarray(p['box'])*np.array([w,h,w,h])/256)) for p in props]);ll=[];zz=[];tt=[]
            with torch.inference_mode():
                for b in arrays.split(32):
                    low=lower(model,b.cuda().float());z,t=upper(model,low);ll.append(low.half().cpu());zz.append(z.cpu());tt.append(t.cpu())
            cache=dict(lower=torch.cat(ll),teacher_z=torch.cat(zz),teacher_tokens=torch.cat(tt),geom=g)
        else:cache=dict(lower=torch.empty(0,256,14,14,dtype=torch.float16),teacher_z=torch.empty(0,256),teacher_tokens=torch.empty(0,16,32),geom=g)
        path=HERE/'cache'/f'{scene_id}.pt';torch.save(cache,path);cache_rows.append(dict(path=path.relative_to(HERE).as_posix(),sha256=sha(path)))
        visible=mask if visible is None else visible
        mask_path=HERE/'scenes'/f'{scene_id}-masks.npz';np.savez_compressed(mask_path,full=mask,visible=visible)
        meta=dict(id=scene_id,image=image_path.relative_to(HERE).as_posix(),image_sha256=sha(image_path),masks=mask_path.relative_to(HERE).as_posix(),masks_sha256=sha(mask_path),cache=path.relative_to(HERE).as_posix(),role=role,source_index=src_index,source_sequence=source[src_index]['sequence'],kind=kind,boxes=boxes,sources=[p.get('source','baseline') for p in props],baseline_count=len(base),augmentation=metadata,gt_used_for_proposals=False)
        scenes.append(meta)
        for key,truth,tag in [(target,gold,kind)]+([(wrong,None,'wrong_cad')] if wrong else []):
            quality=[runtime49.old.overlap(b,truth) for b in boxes]
            scores=(cache['teacher_z']@banks[key]['z'].T).topk(3,1).values.mean(1).tolist() if props else []
            records.append(dict(scene=scene_id,target=key,role=role,kind=tag,present=truth is not None,quality=quality,parent_context_scores=scores));per_role[(role,tag)]+=1
    for pos,src_index in enumerate(selected):
        row=source[src_index];role=roles[row['sequence']];rgb,mask=native_pair(row)
        candidates=[i for i in selected if roles[source[i]['sequence']]==role and source[i]['sequence']!=row['sequence']]
        donor_index=int(rng.choice(candidates));donor,dm=native_pair(source[donor_index]);wrong=source[donor_index]['sequence'] if pos%2==0 else None
        consume(rgb,mask,row['sequence'],role,'real',src_index,{},wrong)
        bg=background_crop(rgb,mask,rng)
        if pos%2==0 and bg is not None:consume(bg[0],np.zeros(bg[0].shape[:2],bool),row['sequence'],role,'background',src_index,bg[1])
        db=background_crop(donor,dm,rng);background=db[0] if db is not None else np.full((480,640,3),238,np.uint8)
        for mode in ['relocated','occluded']:
            use_ycb=role=='train' and (pos%2==0)
            yn=int(rng.integers(len(yimages))) if use_ycb else None
            back=yimages[yn] if use_ycb else background
            out,full,visible,metadata=scene(rgb,mask,donor,dm,back,rng,mode);metadata.update(donor_source_index=donor_index,donor_identity=source[donor_index]['sequence'],background_source='YCB train/'+ynames[yn] if use_ycb else ('same-role MobileBrick background strip' if db is not None else 'neutral synthetic canvas'),same_role_donor=True)
            consume(out,full,row['sequence'],role,'synthetic_'+mode,src_index,metadata,visible=visible)
        if (pos+1)%20==0:print('v50 prepare',pos+1,'/',len(selected),'scenes',len(scenes),flush=True)
    write(HERE/'scenes.json',scenes);write(HERE/'rows.json',records);write(HERE/'cache-manifest.json',cache_rows)
    # Masked and part replay only uses their explicitly marked train partitions.
    assembly=torch.load(RESEARCH/'vision_v46/data.pt',weights_only=True);mi=assembly['train'][::max(1,len(assembly['train'])//200)][:200]
    partrows=prior.samples('train');partdata=prior.load_images(partrows)
    replay_rgb=torch.cat([assembly['query'][mi],partdata]);replay_role=['query']*len(mi)+[r['domain'] for r in partrows]
    low=[];teacher=[]
    with torch.inference_mode():
        for b in replay_rgb.split(32):
            l=lower(model,b.cuda().float());z,t=upper(model,l);low.append(l.half().cpu());teacher.append(z.cpu())
    torch.save(dict(lower=torch.cat(low),teacher_z=torch.cat(teacher),masked_count=len(mi),part_images=len(partrows),query_distillation_only=True),HERE/'replay.pt')
    write(HERE/'prepare-summary.json',dict(scene_count=len(scenes),request_counts={f'{a}/{b}':c for (a,b),c in per_role.items()},actual_training_source_photos=sum(roles[source[i]['sequence']]=='train' for i in selected),scene_candidate_counts=[len(s['boxes']) for s in scenes],seconds=time.monotonic()-start,app_applied=False))
    write(HERE/'data-frozen.json',dict(files={n:sha(HERE/n) for n in ['protocol.json','source-lock.json','generic-source.json','banks.pt','scenes.json','rows.json','cache-manifest.json','replay.pt','prepare-summary.json']},sources=source_hashes(),test_read=False))
    print('V50 DATA FROZEN',len(scenes),len(records),flush=True)


if __name__=='__main__':main()

"""Choose a bounded proposal policy on calibration objects only, before test RGB."""
from runtime49 import *
sys.path.insert(0,str(RESEARCH/'target_v48'))
from scenes48 import make_scene,background_crop
from collections import Counter
import time


def native_pair(row):
    rgb=np.array(Image.open((RESEARCH/row['path']).resolve()).convert('RGB'))
    mask=np.array(Image.open((RESEARCH/row['mask']).resolve()).convert('L'))>0
    h,w=mask.shape;size=(round(w*640/max(w,h)),round(h*640/max(w,h)))
    return cv2.resize(rgb,size),cv2.resize(mask.astype('uint8'),size,interpolation=cv2.INTER_NEAREST)>0


def measure(rows,policy=None,method='scores'):
    correct=wrong=absent=0;real=[];available=0;counts=[];switched=0
    for r in rows:
        if policy is None:index=r['baseline_index']
        else:
            _,index=choose_context(r['baseline_scores'],r[method],policy)
            switched+=index!=r['baseline_index']
        quality=r['quality'][index] if index is not None else 0.
        correct+=quality>=.5;wrong+=index is not None and quality<.5;absent+=index is not None and not r['present']
        if r['kind']=='real':real.append(quality)
        available+=max(r['quality'] if policy else r['quality'][:len(r['baseline_scores'])],default=0)>=.5
        counts.append(len(r['quality']) if policy else len(r['baseline_scores']))
    return dict(count=len(rows),correct=int(correct),wrong=int(wrong),absent_accepted=int(absent),
                real_iou=float(np.mean(real)),good_candidate_available=int(available),
                mean_candidates=float(np.mean(counts)),switched=int(switched))


def main():
    assert not(V49/'frozen.json').exists();setup(4903);start=time.monotonic()
    source=read(RESEARCH/'alignment_v24/source/real-records.json');roles=read(RESEARCH/'target_v48/protocol.json')['development_roles']
    ids=[i for i,r in enumerate(source) if roles[r['sequence']]=='calibration'];assert len(ids)==240
    model=ProposalMatcher49(load_policy=False);templates=read(RESEARCH/'alignment_v20/source/templates-development.json')['records']
    sequences=sorted({source[i]['sequence'] for i in ids})
    for seq in sequences:model.bank(seq,[(RESEARCH/'alignment_v20'/t['path']).resolve() for t in templates[seq]['templates'] if t['roll_quarter_turns']==0])
    protocol=dict(calibration_objects=sequences,original_real=240,synthetic_clutter=120,
       wrong_cad_requests=80,real_background_crops=80,seed=4903,
       policy='preserve v47 fallback; replace only when context CNN top3 cosine exceeds gate and parent best by margin',
       constraints='correct>=parent and wrong<=parent and real_iou>=parent-.01 and absent<=parent',
       selection='maximize correct-2*wrong then correct then real_iou; preserve failed candidate for frozen research comparison without app promotion',
       gates=[.5030017197132111,.55,.6,.65,.7,.75,.8,.85,.9],margins=[0,.025,.05,.1,.15,.2,.3],
       candidate_budget=dict(baseline_max=20,additional_max=40),source_sam='existing frozen v22 ViT-B weights, not newly trained',
       input_long_edge=640,source_to_runtime_resolution_matched=True,
       shared_proposal_path=SHARED_SOURCE_PATH,shared_proposal_sha256=verify_shared_source(),
       no_test_images=True,no_test_answers=True,app_applied=False)
    write(V49/'development-protocol.json',protocol);records=[];rng=np.random.default_rng(4903)
    def consume(rgb,mask,target,kind,source_index,wrong=None):
        small=cv2.resize(rgb,(256,256));prob=model.regions.probabilities(tensor(small)[None])[0]
        base=model.regions.proposals(small,prob,.5);gold=cv2.resize(mask.astype('uint8'),(256,256),interpolation=cv2.INTER_NEAREST)>0
        truth=old.box_from_mask(gold,pad=0)
        for key,box,tag in [(target,truth,kind)]+([(wrong,None,'wrong_cad')] if wrong else []):
            out=model.analyze(rgb,base,prob,key)
            records.append(dict(kind=tag,source_index=source_index,target=key,present=box is not None,
                 quality=[old.overlap(p['box'],box) for p in out['proposals']],
                 candidate_sources=[p.get('source','baseline') for p in out['proposals']],
                 **{k:out[k] for k in ['baseline_scores','scores','parent_context_scores','baseline_index']}))
    for position,index in enumerate(ids):
        row=source[index];rgb,mask=native_pair(row);options=[s for s in sequences if s!=row['sequence']]
        consume(rgb,mask,row['sequence'],'real',index,str(rng.choice(options)) if position%3==0 else None)
        if position%3==0:
            item=background_crop(rgb,mask,rng)
            if item is not None:consume(item[0],np.zeros(item[0].shape[:2],bool),row['sequence'],'real_background_crop',index)
        if position%2==0:
            donor_index=int(rng.choice([j for j in ids if source[j]['sequence']!=row['sequence']]))
            donor,dm=native_pair(source[donor_index]);rgb2,mask2,metadata=make_scene(rgb,mask,donor,dm,rng)
            consume(rgb2,mask2,row['sequence'],'synthetic_clutter',index)
        if (position+1)%40==0:print('v49 development',position+1,'/240','requests',len(records),flush=True)
    write(V49/'development-rows.json',records);baseline=measure(records);grids={};winners={}
    for method in ['parent_context_scores','scores']:
        grid=[]
        for gate in protocol['gates']:
            for margin in protocol['margins']:
                p=dict(gate=gate,margin=margin);metric=measure(records,p,method)
                eligible=metric['correct']>=baseline['correct'] and metric['wrong']<=baseline['wrong'] and metric['real_iou']>=baseline['real_iou']-.01 and metric['absent_accepted']<=baseline['absent_accepted']
                metric.update(p,eligible=eligible,objective=metric['correct']-2*metric['wrong']);grid.append(metric)
        eligible=[r for r in grid if r['eligible']]
        winner=max(eligible or grid,key=lambda r:(r['objective'],r['correct'],r['real_iou']))
        winners[method]=winner;grids[method]=grid
    chosen=winners['scores'];improved=chosen['eligible'] and chosen['objective']>baseline['correct']-2*baseline['wrong']
    policy=dict(gate=chosen['gate'],margin=chosen['margin'])
    # Preserve failed candidate for evaluation, but never automatically deploy it.
    write(V49/'development.json',dict(baseline=baseline,winners=winners,grids=grids,chosen=chosen,
          improvement_over_baseline=improved,request_counts=dict(Counter(r['kind'] for r in records)),
          seconds=time.monotonic()-start,test_read=False,app_applied=False))
    write(V49/'preserve.json',read(RESEARCH/'parts_v47_train/preserve.json'))
    write(V49/'frozen.json',dict(policy=policy,development_improved=improved,cnn_freeze_sha256=sha(V49/'cnn-frozen.json'),
          development_sha256=sha(V49/'development.json'),development_rows_sha256=sha(V49/'development-rows.json'),
          protocol_sha256=sha(V49/'development-protocol.json'),evaluation_selection_sha256=sha(RESEARCH/'proposals_v49_eval/selection-frozen.json'),
          sam_weights_sha256=sha(RESEARCH/'alignment_v22/weights/sam_vit_b_01ec64.pth'),
          shared_proposal_path=SHARED_SOURCE_PATH,shared_proposal_sha256=verify_shared_source(),
          original_v49_freeze_sha256=sha(RESEARCH/'proposals_v49/frozen.json'),
          sources={n:sha(V49/n) for n in ['runtime49.py','proposals49.py','develop.py']},test_images_read=False,app_applied=False))
    print('V49 FINAL FROZEN',baseline,chosen,flush=True)


if __name__=='__main__':main()

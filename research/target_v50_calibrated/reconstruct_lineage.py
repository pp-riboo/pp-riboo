"""CPU replay of fixed NumPy sampling, no model training or test access."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;DATA=HERE.parent/'target_v50';RESEARCH=HERE.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[r for r in read(DATA/'rows.json') if r['role']=='train'];training=read(HERE/'training.json');rng=np.random.default_rng(5002)
# Mmap reads replay metadata/index arrays only; image/feature payloads are not used.
replay=torch.load(DATA/'replay.pt',map_location='cpu',weights_only=True,mmap=True)
masked_count=int(replay['masked_count']);part_count=int(replay['part_images']);total=masked_count+part_count
assert len(replay['lower'])==total
del replay
used=set();steps=exposures=draws=0;epochs=[];selected_snapshot=None
for epoch in range(1,9):
    for ri in rng.permutation(len(rows)):
        row=rows[int(ri)];quality=np.asarray(row['quality']);n=len(quality)
        if n==0:continue
        pos=np.where(quality>=.5)[0];neg=np.where(quality<.5)[0]
        positive=sorted(pos,key=lambda i:-quality[i])[:8]
        hard=sorted(neg,key=lambda i:-row['parent_context_scores'][i])[:max(0,12-len(positive))]
        rest=[i for i in range(n) if i not in positive+hard];rng.shuffle(rest)
        indices=positive+hard+rest[:max(0,16-len(positive)-len(hard))]
        if steps%4==0:
            j=rng.choice(total,8,replace=False);used.update(j.tolist());draws+=len(j)
        steps+=1;exposures+=len(indices)
    item=dict(epoch=epoch,cumulative_steps=steps,cumulative_candidate_exposures=exposures,cumulative_replay_draws=draws,
              unique_masked_replay_images=sum(i<masked_count for i in used),unique_part_replay_images=sum(i>=masked_count for i in used))
    epochs.append(item)
    if epoch==training['selected_epoch']:selected_snapshot=(dict(item),sorted(used))
assert steps==training['steps'] and exposures==training['candidate_training_exposures']
assert epochs[-1]['unique_masked_replay_images']==training['replay_masked_images_seen']
assert epochs[-1]['unique_part_replay_images']==training['replay_part_images_seen']
assembly=torch.load(RESEARCH/'vision_v46/data.pt',map_location='cpu',weights_only=True,mmap=True)
mi=assembly['train'][::max(1,len(assembly['train'])//200)][:200].tolist();del assembly
source=read(RESEARCH/'alignment_v24/source/real-records.json');parts=read(RESEARCH/'parts_v47/manifest.json');parts=parts if isinstance(parts,list) else parts['rows'];parts=[r for r in parts if r['split']=='train'];assert len(parts)==part_count
summary,indices=selected_snapshot
selected_masked=[dict(replay_index=i,source_index=mi[i],path=source[mi[i]]['path'],sequence=source[mi[i]]['sequence']) for i in indices if i<masked_count]
selected_parts=[dict(replay_index=i,path=parts[i-masked_count]['path'],domain=parts[i-masked_count]['domain'],split=parts[i-masked_count]['split']) for i in indices if i>=masked_count]
scenes={s['id']:s for s in read(DATA/'scenes.json')}
proposal_source_indices=sorted({scenes[r['scene']]['source_index'] for r in rows if len(r['quality'])})
selected_image_union=set(proposal_source_indices)|{r['source_index'] for r in selected_masked}
result=dict(method='exact CPU replay of NumPy sampler from seed and preserved rows; not per-step logs',seed=5002,
            fixed_inputs={n:sha(p) for n,p in [('rows',DATA/'rows.json'),('training',HERE/'training.json'),('trainer',HERE/'train50.py')]},
            selected_checkpoint_epoch=training['selected_epoch'],selected_checkpoint_coverage=summary,full_run_coverage=epochs[-1],per_epoch=epochs,
            selected_masked_replay=selected_masked,selected_part_replay=selected_parts,proposal_source_photo_count=len(proposal_source_indices),
            selected_unique_mobilebrick_photos_in_proposal_or_masked_replay=len(selected_image_union),
            inherited_parent='v49 native; previous training influence remains, even for photos not resampled here',
            full_run_counts_match_logged_training=True,test_read=False,model_changed=False,app_applied=False)
(HERE/'lineage.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(dict(selected=summary,full=epochs[-1],proposal_source_photos=len(proposal_source_indices),selected_unique_mobilebrick_photos=len(selected_image_union))))

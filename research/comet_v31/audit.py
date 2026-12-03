"""Post-evaluation accounting; never changes weights, thresholds or approvals."""
from pathlib import Path
from collections import defaultdict
import json,hashlib
from PIL import Image,ImageChops
import numpy as np
area=Path(__file__).resolve().parent;root=area.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
rows=read(area/'render-records.json')['records'];ev=read(area/'results/evaluation.json');by={r['id']:r for r in rows};hashes=defaultdict(list)
for r in rows:
    with Image.open(area/r['image']) as im:h=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
    hashes[h].append(r)
overlaps=[rs for rs in hashes.values() if len({r['split'] for r in rs})>1]
duplicate_ids={r['id'] for group in overlaps for r in group if r['split']=='test'}
poses={s:{(r['yaw'],r['pitch']) for r in rows if r['split']==s} for s in ('train','dev','test')}
assert not poses['train']&poses['test'] and not poses['dev']&poses['test']
old={r['id']:r for r in ev['v29']}
def metric(records):
    normal=[r for r in records if r['truth']==0];target=[r for r in records if r['truth']==1];other=[r for r in records if r['truth']==2]
    return dict(total=len(records),normal=len(normal),visible_target_missing=len(target),other_or_unobservable=len(other),
        v29_target_detected=sum(old[r['id']]['error'] for r in target),v31_target_detected=sum(r['decision']=='target_missing' for r in target),
        v29_normal_false_alarm=sum(old[r['id']]['error'] for r in normal),v31_normal_false_alarm=sum(r['decision']=='target_missing' for r in normal),
        v31_normal_candidates=sum(r['decision']=='normal_candidate' for r in normal),
        v31_other_wrong_normal_candidates=sum(r['decision']=='normal_candidate' for r in other),v31_other_wrong_part_guidance=sum(r['decision']=='target_missing' for r in other))
ious=[]
for r in ev['records']:
    if r['truth']!=1 or r['decision']!='target_missing':continue
    s=by[r['id']]
    with Image.open(area/s['image']) as a,Image.open(area/s['normal']) as b:
        box=ImageChops.difference(a.convert('RGB'),b.convert('RGB')).convert('L').point(lambda v:255 if v>8 else 0).getbbox()
    q=r['bbox'];p=(q['x']*320,q['y']*320,(q['x']+q['width'])*320,(q['y']+q['height'])*320)
    ix=max(0,min(p[2],box[2])-max(p[0],box[0]));iy=max(0,min(p[3],box[3])-max(p[1],box[1]));intersection=ix*iy
    union=(p[2]-p[0])*(p[3]-p[1])+(box[2]-box[0])*(box[3]-box[1])-intersection
    ious.append(intersection/max(union,1))
report=dict(render_counts={s:sum(r['split']==s for r in rows) for s in poses},camera_pose_overlap=0,
    cross_split_exact_pixel_groups=len(overlaps),test_duplicate_ids=sorted(duplicate_ids),
    complete_held_render_set=metric(ev['records']),deduplicated_held_render_set=metric([r for r in ev['records'] if r['id'] not in duplicate_ids]),
    correct_target_guidance_bbox_iou_mean=float(np.mean(ious)),correct_target_guidance_bbox_iou_median=float(np.median(ious)),
    public_normal_photos=4,public_normal_accepted=0,real_missing_photos=0,automatic_real_approval=False,
    false_normal_candidate_breakdown={'invisible_or_tiny_difference':sum(r['truth']==2 and r['decision']=='normal_candidate' and r['visible_difference']<=.001 for r in ev['records']),'visible_other_omission':sum(r['truth']==2 and r['decision']=='normal_candidate' and r['visible_difference']>.001 for r in ev['records'])},
    class2_guidance_explanation='All eight class-2 guidance outputs are target-connector omissions below the preset visibility cutoff, not proven different-part-ID confusion. Step 2 specific correction is disabled in app release; frozen model metrics are not changed.',
    limitation='Same object CAD viewpoint holdout, not independent real-photo performance. Duplicate blank images excluded only in the secondary accounting; model and thresholds unchanged.')
(area/'results/audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))

"""Standalone test-only supplied-box evaluation. No optimization nor adaptation."""
from collections import Counter,defaultdict
import hashlib
import json
from math import floor,ceil
from pathlib import Path
import sys
from PIL import Image

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text('utf-8'))
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(edition):
    if edition=='v57':
        d=HERE.parent/'assembled_part_model57';sys.path.insert(0,str(d));from adapter import AssembledRecognizer as Model
    elif edition=='v58':
        d=HERE.parent/'part_shape58';sys.path.insert(0,str(d));from recognizer import ShapeRecognizer as Model
    else:raise ValueError(edition)
    lock=read(d/'release.json');strict=lock['strict_gate'];classifier=Model('candidate')
    index={it['design_id'] for it in read(ROOT/'assets/guides/truck31146/part-manual-map.json')['designs']}
    inputs=read(HERE/'inventory.json'); categories={c['name'].split('_')[0] for g in inputs['files'] for c in g['categories']}
    if categories.intersection(classifier.ids):raise ValueError('This protocol assumes the source has zero registered classes')
    results=[];groups=defaultdict(Counter)
    for row in inputs['rows']:
        name=Path(row['group']).parent.name; summary=groups[name];summary['scenes']+=1
        with Image.open(HERE/row['path']) as im:
            assert not im.getexif();data=im.convert('RGB'); w,h=im.size
        boxes=[];crops=[]
        for a in row['boxes']:
            x,y,bw,bh=a['bbox_xywh'];l,t=max(0,floor(x)),max(0,floor(y));r,b=min(w,ceil(x+bw)),min(h,ceil(y+bh))
            if r-l<2 or b-t<2: summary['invalid_boxes']+=1;continue
            crops.append(data.crop((l,t,r,b)));boxes.append(a)
        counts=Counter()
        for a,p in zip(boxes,classifier.predict_many(crops),strict=True):
            candidate=p['observed_design'];top=p['top_design']; confirmed=top if p['probability']>=strict['prob'] and p['margin']>=strict['margin'] else None
            counts['valid_boxes']+=1
            for tag,v in [('candidate',candidate),('strict',confirmed)]:
                counts[tag+'_false_identifications']+=v is not None; counts[tag+'_wrong_manual_page_offers']+=v in index; counts[tag+'_false_3001']+=v=='3001';counts[tag+'_false_3020']+=v=='3020'
            results.append(dict(scene=row['source_image_id'],domain=name,id=a['annotation_id'],truth=a['design_category'],top=top,candidate=candidate,strict=confirmed))
        for tag in ('candidate','strict'):counts[tag+'_scenes_with_false_id']=int(counts[tag+'_false_identifications']>0)
        summary.update(counts)
    out=dict(edition=edition,local_weights_sha=sha(d/'model.pt'),policy_release_sha=sha(d/'release.json'),archive_sha=inputs['archive_sha256'],precommit=sha(HERE/'protocol.json'),open_set_plan_sha=sha(HERE/'open-set-plan.json'),registered_designs_present=sorted(categories&set(classifier.ids)),domain={k:dict(v) for k,v in groups.items()},totals=dict(sum(groups.values(),Counter())),records=results)
    dump(HERE/(edition+'-results.json'),out);print(edition,out['totals'],flush=True)

if __name__=='__main__':run(sys.argv[1])

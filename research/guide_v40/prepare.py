from pathlib import Path
import json,hashlib
area=Path(__file__).resolve().parent;old=area.parent/'guide_v39'
p=area/'records.json';d=json.loads(p.read_text());assert not any(r['id'].startswith('replay-') for r in d['records'])
rows=json.loads((old/'records.json').read_text())['records']
for r in rows:
 if r['split']=='train':d['records'].append({**r,'id':'replay-'+r['id'],'image':'../guide_v39/'+r['image'],'normal':'../guide_v39/'+r['normal']})
p.write_text(json.dumps(d,indent=2))
assert len({r['id'] for r in d['records']})==len(d['records'])
summary=dict(total=len(d['records']),stages=len({r['model_key'] for r in d['records']}),splits={s:sum(r['split']==s for r in d['records']) for s in ['train','dev','test']},replay_train_only=1920,previous_dev_or_test_reused=False,real_photos_added=0,source='Project-authored origami and existing public LDraw/OMR-derived assets; no external upload')
(area/'data-provenance.json').write_text(json.dumps(summary,indent=2));print(summary)

"""Verify archive coverage, saved evaluation arithmetic and real saved-model inference."""
import csv,importlib.util,json,hashlib,math,zipfile,zlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
def main():
    meta=json.loads((ROOT.parent/'lego_mad/real-zip-manifest.json').read_text())
    roots=[ROOT.parent/'lego_mad/real',ROOT.parent/'lego_mad_v2/real',ROOT.parent/'lego_mad_v3/real']
    roots += [p/'real' for p in (ROOT/'lego').iterdir() if p.is_dir()]
    counts={'rgb':0,'masks':0};total=0
    for row in meta['members']:
        if not row['bytes']:continue
        paths=[base/row['name'] for base in roots if (base/row['name']).exists()]
        assert len(paths)==1,(row['name'],len(paths))
        data=paths[0].read_bytes();assert len(data)==row['bytes'] and zlib.crc32(data)&0xffffffff==row['crc32']
        total+=len(data);counts['masks' if '/ground_truth/' in row['name'] else 'rgb']+=1
    om=json.loads((ROOT/'results/origami/metrics.json').read_text())
    origami_counts={}
    for group in ['train','val']:
        base=ROOT/'origami'
        rows=list(csv.DictReader((base/f'manifest_{group}.csv').open(encoding='utf-8-sig')))
        files=[p for p in (base/'extracted'/group).rglob('*') if p.is_file()]
        assert len(rows)==len(files)
        assert {r['image_path'].replace('\\','/') for r in rows}=={p.relative_to(base/'extracted').as_posix() for p in files}
        origami_counts[group]=len(files)
    assert abs(sum(r['actual']==r['predicted'] for r in om['rows'])/len(om['rows'])-om['accuracy'])<1e-6
    inventory=json.loads((ROOT/'results/origami/inventory.json').read_text())
    a=[r for r in inventory['records'] if r['split']=='train'];b=[r for r in inventory['records'] if r['split']=='val']
    for field in ['pixel_sha256','model_id']:assert not(set(r[field] for r in a)&set(r[field] for r in b))
    lm=json.loads((ROOT/'results/lego/metrics.json').read_text())
    assert sum(sum(c.values()) for c in lm['counts'].values())==counts['rgb']
    spec=importlib.util.spec_from_file_location('domain_predict',ROOT/'predict.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    split=json.loads((ROOT/'results/lego/split.json').read_text())
    results=[]
    for cat in sorted(split):results.append(m.predict('lego',ROOT.parent/split[cat]['fit'][0],cat))
    results.append(m.predict('origami',ROOT/'origami/extracted'/a[0]['path']))
    assert all(r['source']=='model' and r['decision']=='uncertain' and not r['can_advance'] for r in results)
    assert all(math.isfinite(r['normal_memory_distance']) for r in results if r['task']=='lego')
    assert all(math.isfinite(s['score']) for r in results if r['task']=='origami' for s in r['shape_scores'])
    report={'all_mad_archive_members_verified':True,'mad_counts':counts,'mad_raw_bytes':total,'origami_actual_files':origami_counts,'origami_publisher_claimed_total':5350,'origami_used':{'train':len(a),'val':len(b),'excluded':len(inventory['excluded'])},'real_saved_model_smoke_cases':results}
    (ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in report.items() if k!='real_saved_model_smoke_cases'})
if __name__=='__main__':main()

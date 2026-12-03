"""Acquisition integrity and leakage audit; no model inference or test performance."""
from pathlib import Path
import json,hashlib,collections,os
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 rows=json.loads((HERE/'manifest.json').read_text());maps={k:collections.defaultdict(set) for k in ['canonical_family','source_group','original_group','pixel_sha256','source_sha256']};render_timestamps=collections.defaultdict(set);counts=collections.Counter();resolution=collections.defaultdict(list);classes=collections.defaultdict(collections.Counter);bad=[]
 for r in rows:
  p=(HERE/r['path']).resolve();assert p.is_relative_to(HERE.resolve()) and sha(p.read_bytes())==r['sha256'];im=Image.open(p);im.load();assert not im.getexif();a=im.convert('RGB');assert sha(a.size[0].to_bytes(4,'little')+a.size[1].to_bytes(4,'little')+a.tobytes())==r['pixel_sha256'];assert r['crc32_valid'];counts[(r['split'],r['domain'])]+=1;classes[r['part_id']][r['domain']]+=1;resolution[r['domain']].append(min(a.size))
  if np.asarray(a).std()<2:bad.append(dict(path=r['path'],reason='near-flat image; report only'))
  for key in maps:maps[key][r[key]].add(r['split'])
  if r['domain']=='render':render_timestamps[r['source_member'].rsplit('_',1)[-1].split('.')[0]].add(r['split'])
 leaks={k:sum(len(v)>1 for v in d.values()) for k,d in maps.items()};leaks['render_global_timestamp']=sum(len(v)>1 for v in render_timestamps.values());assert all(n==0 for n in leaks.values());assert all(v['photo']>=2 and v['render']>=2 for v in classes.values())
 unused=len({p.relative_to(HERE).as_posix() for p in (HERE/'images').glob('*.png')}-{r['path'] for r in rows})
 report=dict(images=len(rows),parts=len(classes),counts={f'{s}/{d}':n for (s,d),n in sorted(counts.items())},cross_split_leakage=leaks,resolution={d:dict(count=len(v),min_short_side=min(v),median_short_side=float(np.median(v)),short_side_below64=sum(n<64 for n in v),short_side_at_least64=sum(n>=64 for n in v)) for d,v in resolution.items()},low_information_flags=bad,unselected_image_files_preserved=unused,training_must_use_manifest_only=True,crc_decode_exif_hash_verified=True,test_performance_measured=False,trained=False)
 tokens=[os.environ.get(k,'').lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];tokens=[k for k in tokens if len(k)>2];private=[]
 for p in HERE.rglob('*'):
  if p.is_file() and p.suffix in ['.json','.py','.md','.txt'] and any(k in p.read_text(encoding='utf-8',errors='replace').lower() for k in tokens):private.append(p.relative_to(HERE).as_posix())
 report['user_identifier_files']=private;assert not private;(HERE/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
if __name__=='__main__':main()

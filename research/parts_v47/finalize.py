"""Deduplicate same-part pixels and exclude incomplete paired classes before learning."""
from pathlib import Path
import json,collections
HERE=Path(__file__).resolve().parent
def main():
 p=HERE/'manifest.json';rows=json.loads(p.read_text());original=HERE/'manifest.acquired.json'
 if not original.exists():original.write_text(json.dumps(rows,indent=2),encoding='utf-8')
 seen=set();unique=[]
 for r in sorted(rows,key=lambda x:x['source_member']):
  key=(r['canonical_family'],r['domain'],r['pixel_sha256'])
  if key not in seen:unique.append(r);seen.add(key)
 counts=collections.defaultdict(collections.Counter)
 for r in unique:counts[r['canonical_family']][r['domain']]+=1
 valid={k for k,v in counts.items() if v['photo']>=2 and v['render']>=2};kept=[r for r in unique if r['canonical_family'] in valid];p.write_text(json.dumps(kept,indent=2),encoding='utf-8')
 note=dict(original_images=len(rows),same_part_domain_pixel_duplicates_removed=len(rows)-len(unique),incomplete_families_removed=sorted(set(counts)-valid),images_kept=len(kept),canonical_families=len(valid),split_parts={s:len({r['canonical_family'] for r in kept if r['split']==s}) for s in ['train','dev','test']},filtering_before_any_training=True)
 (HERE/'finalization.json').write_text(json.dumps(note,indent=2),encoding='utf-8');print(json.dumps(note))
if __name__=='__main__':main()

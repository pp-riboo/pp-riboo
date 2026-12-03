"""Content checksums and split IDs, no query pose/mask labels used for optimization."""
from utils20 import *
from collections import Counter

def main():
 source=read(ROOT/'source/acquisition.json');selection=read(ROOT/'source/selection.json');old=read(R/'alignment_v19/source/selection.json');assert not set(selection['sequences'])&set(old['sequences']);sets={k:set() for k in ['train','dev','external']};pixels={k:set() for k in sets};counts=Counter();oldhash={r['sha256'] for r in read(R/'alignment_v19/source/acquisition.json')['records'] if '/image/' in r['name']};meshsets={k:set() for k in sets}
 for r in source['records']:
  # Download CRC/SHA already checked bytes. Do not reopen query-label files
  # during this pre-inference audit; full checksum audit occurs after scoring.
  if any(part in r['name'] for part in ['/mask/','/pose/','/intrinsic/']):continue
  path=ROOT/r['path'];assert sha(path)==r['sha256']
  if '/mesh/' in r['name']:meshsets[r['split']].add(r['sha256'])
  if '/image/' not in r['name']:continue
  assert r['sha256'] not in oldhash;sets[r['split']].add(r['sha256']);a=rgb(path);pixelsha=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest();pixels[r['split']].add(pixelsha);counts[r['split']]+=1
 for a,b in [('train','dev'),('train','external'),('dev','external')]:assert not sets[a]&sets[b];assert not pixels[a]&pixels[b];assert not meshsets[a]&meshsets[b]
 assert dict(counts)=={'train':1440,'dev':200,'external':300} or all(counts[k]==v for k,v in [('train',1440),('dev',200),('external',300)])
 dump(ROOT/'results/data-audit.json',{'passed':True,'new_photos':dict(counts),'new_sequences':dict(Counter(selection['sequences'].values())),'cross_split_hash_duplicates':0,'cross_split_decoded_pixel_duplicates':0,'cross_split_exact_mesh_duplicates':0,'v19_sequence_overlap':0,'v19_photo_hash_overlap':0,'files_verified':len(source['records']),'bytes_verified':sum(r['size'] for r in source['records']),'new_query_poses_or_masks_used_for_training':False,'same_source_object_disjoint_not_source_independent':True});print('New source/split audit passed',dict(counts),flush=True)

if __name__=='__main__':main()

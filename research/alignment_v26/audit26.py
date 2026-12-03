"""Input role/hash checks; does not open evaluation ground truth."""
from utils26 import *

def main():
 rows=read(ROOT/'source/selected.json');old=read(V24/'source/selected.json')
 assert rows==old
 roles={s:{r['sequence'] for r in rows if r['split']==s} for s in ['train','dev']}
 paths={s:{r['path'] for r in rows if r['split']==s} for s in roles}
 hashes={s:{sha(R/p) for p in paths[s]} for s in roles}
 test=read(V21/'results/test-predictions.json');testseq={r['sequence'] for r in test};testhash={r['sha256'] for r in test}
 assert not roles['train']&roles['dev'];assert not hashes['train']&hashes['dev']
 for s in roles:assert not roles[s]&testseq;assert not hashes[s]&testhash
 for r in rows:
  for key in ['path','mesh','mask']:
   p=Path(r[key]);assert not p.is_absolute();resolved=(R/p).resolve();assert resolved.is_relative_to(R.resolve()) and resolved.is_file()
 dump(ROOT/'results/data-audit.json',{'passed':True,'same_selection_as_v24':True,'photos':{s:len(paths[s]) for s in roles},'objects':{s:len(roles[s]) for s in roles},'external_test_images':len(test),'train_dev_object_overlap':0,'train_dev_hash_overlap':0,'external_object_or_hash_overlap':0,'selection_sha256':sha(ROOT/'source/selected.json'),'test_ground_truth_read':False,'new_downloads':0,'uploads':False})
 print('Data role/hash audit passed',flush=True)

if __name__=='__main__':main()

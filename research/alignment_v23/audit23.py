from utils23 import *
def main():
 assert read(V22/'results/data-audit.json')['passed'];rows=read(ROOT/'source/selected.json');allowed={r['path']:r for r in read(V22/'source/development-records.json')};test=read(V22/'results/test-predictions.json');test_hash={r['sha256'] for r in test};test_objects={r['sequence'] for r in test};roles={};hashes={};pixels={}
 for r in rows:
  assert r['path'] in allowed and r['split']==allowed[r['path']]['split'];assert r['split'] in ['train','dev'] and r['sequence'] not in test_objects;digest=sha(R/r['path']);assert digest not in test_hash;pixel=hashlib.sha256(rgb(R/r['path']).tobytes()).hexdigest()
  for key,table in [(r['sequence'],roles),(digest,hashes),(pixel,pixels)]:
   assert key not in table or table[key]==r['split'];table[key]=r['split']
 dump(ROOT/'results/data-audit.json',{'passed':True,'photos':{s:sum(r['split']==s for r in rows) for s in ['train','dev']},'objects':{s:sum(v==s for v in roles.values()) for s in ['train','dev']},'cross_role_object_file_pixel_overlap':0,'test_object_or_file_overlap':0,'test_labels_read':False,'parent_full_pixel_audit_passed':True,'public_source':'https://github.com/ActiveVisionLab/MobileBrick','new_downloads':0,'selected_sha256':sha(ROOT/'source/selected.json')});print('v23 data split audit passed',flush=True)
if __name__=='__main__':main()

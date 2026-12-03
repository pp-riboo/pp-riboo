from utils24 import *
from audit_lineage24 import digest
from collections import Counter

def main():
 audit=read(ROOT/'results/lineage-audit.json');checks=[]
 sources=[(p,p.parent) for p in (R/'domain_expansion').glob('**/acquisition.json')]
 sources += [(R/'origamitrace/dataset.json',R/'origamitrace'),(R/'origamitrace/source-provenance.json',R/'origamitrace'),(R/'video_errors/video-manifest.json',R/'video_errors'),(R/'lego_mad/subset-Bird.json',R/'lego_mad'),(R/'domain_expansion/results/origami/inventory.json',R/'domain_expansion/origami/extracted')]
 for manifest,base in sources:
  obj=read(manifest);items=obj if isinstance(obj,list) else obj.get('records',obj.get('files',[]))
  for item in items:
   if not isinstance(item,dict) or not item.get('path') or not item.get('sha256'):continue
   p=base/item['path'];status='present_hash_match' if p.is_file() and digest(p)==item['sha256'] else 'missing_or_mismatch_requires_review';checks.append({'manifest':manifest.relative_to(R).as_posix(),'path':p.relative_to(R).as_posix(),'sha256':item['sha256'],'status':status})
 # The upstream foundation is not a v10 task-trained checkpoint.
 dino=read(R/'generalization_v10/acquisition.json');foundations=[]
 for filename,expected,role in [('generalization_v10/weights/dinov2_vits14_reg4_pretrain.pth',dino['weights_sha256'],'retained upstream DINOv2, not loaded by v23/v24'),('alignment_v22/weights/sam_vit_b_01ec64.pth',read(V23/'results/frozen.json')['dependencies']['alignment_v22/weights/sam_vit_b_01ec64.pth'],'frozen SAM used by v23/v24')]:
  actual=digest(R/filename);assert actual==expected;foundations.append({'path':filename,'sha256':actual,'role':role})
 allrecords=audit['acquisition_records']+checks;unique={r['path']:r for r in allrecords};baseline=read(R/'results/progress-baseline/verification.json');assert baseline['checks']=='passed';assert baseline['checkpoint_sha256']==digest(R/'results/progress-baseline/research-progress-mobilenetv3.pt')
 for family in audit['families']:
  if family['family']=='results':family['training_status']='artifact and completed verification exist';family['training_evidence_files']=['results/progress-baseline/verification.json','results/progress-baseline/history.json','results/progress-baseline/metrics.json']
 output={'supplementary_records':checks,'combined_unique_paths':len(unique),'combined_status':dict(Counter(r['status'] for r in unique.values())),'extensions':dict(Counter(Path(r['path']).suffix.lower() for r in unique.values())),'foundations':foundations,'families':audit['families'],'not_loaded_does_not_mean_deleted':True,'coverage_limit':'Only recorded acquisitions/inventories with SHA256 can prove unchanged retention; current directory counts do not prove every historical deletion or training use.'};dump(ROOT/'results/lineage-supplement.json',output);print({k:output[k] for k in ['combined_unique_paths','combined_status','extensions']},flush=True)
if __name__=='__main__':main()

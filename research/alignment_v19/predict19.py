"""Local research inference from a new photograph and supplied correct PLY geometry."""
from pipeline19 import *
from render19 import read_mesh,templates
from baseline18 import Frozen18
import argparse

def main():
 parser=argparse.ArgumentParser();parser.add_argument('photo');parser.add_argument('--mesh',required=True,help='Known correct target geometry in binary little-endian triangular PLY format');args=parser.parse_args();setup();meshpath=Path(args.mesh);geometry_id=sha(meshpath);folder=ROOT/'cache/inference-geometry'/geometry_id;manifest=folder/'manifest.json';folder.mkdir(parents=True,exist_ok=True)
 if manifest.exists():data=read(manifest);assert data['mesh_sha256']==geometry_id and data['renderer_sha256']==sha(ROOT/'render19.py')
 else:
  mesh=read_mesh(meshpath);data={'mesh_sha256':geometry_id,'renderer_sha256':sha(ROOT/'render19.py'),'templates':templates(mesh,folder),'center':mesh['center'].tolist(),'diameter':mesh['diameter']};dump(manifest,data)
 model=Pipeline();result=model.predict(Path(args.photo),'provided_target',data['templates']);reg,ref=sift_refine(result['color_crop'],result['reference_crop']);baseline=Frozen18();pair=torch.cat([tensor(result['color_crop']),tensor(ref)],0)[None];score=float(baseline.scores(pair)[0]);reference=data['templates'][result['template']];selection=model.selection;status='uncertain' if result['view_supported'] and reg['success'] else 'needs_retake'
 print(json.dumps({'model':'v19-research','foreground_found':result['crop']['found'],'foreground_bbox_normalized':result['crop']['bbox'],'coarse_view_direction':reference['direction'],'coarse_camera_rotation':reference['rotation'],'view_similarity':result['similarity'],'view_supported_by_development_gate':result['view_supported'],'view_embedding':model.kind,'sift_registration_success':reg['success'],'sift_registration_reason':reg['reason'],'research_v18_error_score_after_preprocessing':score,'research_error_flag':score>=selection['v18_error_threshold'],'scores_are_calibrated_probabilities':False,'status':status,'can_advance':False,'full6d_pose_available':False,'defect_localization_available':False,'limitations':['Requires a supplied correct target geometry.','Object/view model trained on normal LEGO captures; missing-part recall and origami error detection are not validated.','Error score uses the frozen v18 classifier, not a newly trained defect classifier.'],'uploads':False},ensure_ascii=False,indent=2))
if __name__=='__main__':main()

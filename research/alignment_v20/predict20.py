"""Offline research CLI; known normal mesh required, no automatic approvals."""
from pipeline20 import *
from render20 import read_mesh,templates
import argparse
sys.path.insert(0,str(R/'alignment_v19'))
from baseline18 import Frozen18
from pipeline19 import sift_refine

def main():
 parser=argparse.ArgumentParser();parser.add_argument('photo');parser.add_argument('--mesh',required=True);a=parser.parse_args();setup();mesh=Path(a.mesh);h=sha(mesh);folder=ROOT/'cache/inference-geometry'/h;folder.mkdir(parents=True,exist_ok=True);path=folder/'manifest.json'
 if path.exists():data=read(path);assert data['mesh_sha256']==h and data['renderer_sha256']==sha(ROOT/'render20.py')
 else:
  geometry=read_mesh(mesh);data={'mesh_sha256':h,'renderer_sha256':sha(ROOT/'render20.py'),'templates':templates(geometry,folder)};dump(path,data)
 model=Pipeline20();result=model.predict(Path(a.photo),'provided',data['templates']);reg,ref=sift_refine(result['color_crop'],result['reference_crop']);old=Frozen18();score=float(old.scores(torch.cat([tensor(result['color_crop']),tensor(ref)],0)[None])[0]);template=data['templates'][result['template']];print(json.dumps({'model':'v20-research','foreground_found':result['crop']['found'],'foreground_bbox_normalized':result['crop']['bbox'],'coarse_view_direction':template['direction'],'coarse_camera_rotation':template['rotation'],'view_similarity':result['similarity'],'development_gate_passed':result['view_supported'],'sift_registration_success':reg['success'],'sift_registration_reason':reg['reason'],'frozen_v18_research_error_score':score,'research_error_flag':score>=model.selection['v18_error_threshold'],'scores_are_calibrated_probabilities':False,'status':'uncertain' if reg['success'] and result['view_supported'] else 'needs_retake','can_advance':False,'full6d_pose_available':False,'defect_localization_available':False,'limitations':['Supplied known-correct geometry required.','Training on normal LEGO geometry; actual missing-part recall and origami error detection are not validated.','Image/render coarse view selection is distinct from successful registration.','The development gate is not a guaranteed reliability estimate on new domains.'],'uploads':False},indent=2))

if __name__=='__main__':main()

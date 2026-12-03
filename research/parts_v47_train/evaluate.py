"""Only after model freeze: evaluate unseen-in-this-run part families."""
from common47 import *

def main():
 lock=read(HERE/'frozen.json');assert sha(HERE/'model.pt')==lock['model_sha256'];assert sha(DATA/'manifest.json')==lock['manifest_sha256'];assert sha(RESEARCH/'vision_v46/model.pt')==lock['parent_sha256']
 for p,h in lock['sources'].items():assert sha(HERE/p)==h
 write(HERE/'evaluation-lock.json',dict(frozen_sha256=sha(HERE/'frozen.json'),script_sha256=sha(Path(__file__)),selection_from_test=False));records=samples('test');assert records;data=load_images(records);part_ids=[identity(r) for r in records];roles=[r['split'] for r in records];domains=[r['domain'] for r in records];parent=cnn46.load_model();candidate=cnn46.load_model();candidate.load_state_dict(torch.load(HERE/'model.pt',weights_only=True,map_location='cpu')['state']);results={}
 for name,model in [('v46',parent),('v47',candidate)]:results[name]=part_assess(model,data,part_ids,roles,domains,'test')
 write(HERE/'comparison.json',dict(test=results,held_out_part_families=True,novel_to_all_prior_pretraining=False,assembly_error_detection_measured=False,test_used_for_training=False,app_applied=False));print(json.dumps(results),flush=True)
if __name__=='__main__':main()

"""Load the development-selected research candidate, never the unselected first trial."""
from spatial import *

def load_selected():
 selected=read(OUT/'selected.json')
 assert sha(OUT/selected['model_file'])==selected['scorer_sha256']
 for name,digest in selected['sources'].items():assert sha(OUT/name)==digest
 for name,digest in selected['parents'].items():assert sha(RESEARCH/name)==digest
 model=SpatialRegions(False);checkpoint=torch.load(OUT/selected['model_file'],weights_only=True,map_location='cpu');model.head=Scorer(checkpoint['dimension']).cuda().eval();model.head.load_state_dict(checkpoint['state'])
 return model,selected['policy']['gate']

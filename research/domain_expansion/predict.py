"""Offline research inference. Never approves a guide or manufactures an error."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
from PIL import Image,ImageOps
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import functional as TF
ROOT=Path(__file__).resolve().parent
def predict(task,path,category=None):
    torch.set_num_threads(2)
    out=ROOT/'results'/task
    metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    checkpoint=out/('normal-memory.pt' if task=='lego' else 'shape-classifier.pt')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=metrics['checkpoint_sha256']:raise ValueError('checkpoint mismatch')
    bundle=torch.load(checkpoint,map_location='cpu',weights_only=True)
    with Image.open(path) as original:im=ImageOps.exif_transpose(original).convert('RGB')
    result={'source':'model','task':task,'decision':'uncertain','can_advance':False,'regions':[]}
    if task=='lego':
        sys.path.insert(0,str(ROOT.parent/'lego_mad_v2'))
        from train import raw
        from predict import FeatureEncoder
        if category not in bundle['categories']:raise ValueError('Specify an exact learned category')
        score,_,_=raw(FeatureEncoder(bundle['backbone_state']),bundle['categories'][category],im,.99)
        result.update(category=category,normal_memory_distance=score,reason='Normal-memory distance, not calibrated error probability or assembly-stage approval.')
    else:
        model=mobilenet_v3_small(weights=None).eval();model.load_state_dict(bundle['backbone_state'])
        x=TF.normalize(TF.to_tensor(ImageOps.pad(im,(224,224))),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0)
        head=torch.nn.Linear(576,len(bundle['classes']));head.load_state_dict(bundle['head'])
        with torch.inference_mode():
            f=model.avgpool(model.features(x)).flatten(1)
            probabilities=head((f-bundle['mean'])/bundle['std']).softmax(1)[0]
        names={v:k for k,v in bundle['classes'].items()}
        result.update(shape_scores=[{'label':names[int(i)],'score':float(probabilities[i])} for i in probabilities.argsort(descending=True)[:5]],
            reason='Finished-shape categories only, not fold progress, correctness, or calibrated confidence.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['lego','origami']);p.add_argument('image');p.add_argument('--category');a=p.parse_args()
    print(json.dumps(predict(a.task,a.image,a.category),ensure_ascii=False,indent=2))

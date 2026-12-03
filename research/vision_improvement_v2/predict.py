"""Saved research models. No approvals, network, raw reference media, or user identity."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torchvision.models import resnet18
ROOT=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('improvement_model',ROOT/'run.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def predict(task,path,category=None,device='cpu'):
    out=ROOT/'results'/task;report=m.read(out/'comparison.json');torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        im=ImageOps.pad(im,(256,256)) if task=='origami' else im.resize((256,256),Image.Resampling.BILINEAR)
        x=torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).unsqueeze(0).to(device,dtype=torch.float32);x=m.old.normalize(x)
    response={'source':'model','task':task,'decision':'uncertain','can_advance':False,'regions':[]}
    with torch.inference_mode():
        if task=='origami':
            ck=out/(report['selected']+'.pt');expected=report['checkpoint_sha256']
            if m.sha(ck)!=expected:raise ValueError('Checkpoint checksum mismatch')
            bundle=torch.load(ck,map_location='cpu',weights_only=True);model=m.Shape().to(device).eval();model.load_state_dict(bundle['state'])
            ps=model(x).softmax(1)[0].cpu();names={v:k for k,v in bundle['classes'].items()}
            response['scores']=[{'label':names[int(i)],'score':float(ps[i])} for i in ps.argsort(descending=True)[:5]]
            response['limitation']='Finished shape, not fold correctness. Scores are not calibrated confidence.'
        else:
            folds=m.read(out/'folds.json');fold=next((f for f in folds if f['held_out']==category),None)
            if fold is None:raise ValueError('An exact supported category is required')
            ck=out/(category+'.pt')
            if m.sha(ck)!=fold['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
            bundle=torch.load(ck,map_location='cpu',weights_only=True);model=m.Pair().to(device).eval();model.load_state_dict(bundle['state'])
            retrieval=resnet18(weights=None).to(device).eval();retrieval.load_state_dict(torch.load(out/'retrieval-encoder.pt',map_location='cpu',weights_only=True)['state']);retrieval.fc=torch.nn.Identity()
            key=torch.nn.functional.normalize(retrieval(x),dim=1);idx=int((key@bundle['reference_keys'].to(device).T).argmax())
            a=model.encoder(x);b=bundle['adapted_references'][idx:idx+1].to(device)
            score=float(model.head(torch.cat((a,(a-b).abs()),dim=1)).softmax(1)[0,1])
            response.update(category=category,raw_defect_score=score,raw_threshold=bundle['threshold'],raw_error=score>bundle['threshold'],
                limitation='Category-held-out research model using real defects from other categories; not a validated guide approver or calibrated probability.')
    return response
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['origami','lego']);p.add_argument('image');p.add_argument('--category');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    print(json.dumps(predict(a.task,a.image,a.category,a.device),ensure_ascii=False,indent=2))

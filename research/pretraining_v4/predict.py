"""Actual saved model inference, never guide approval or invented fold errors."""
from common import *
import argparse

@torch.inference_mode()
def predict(task,image,reference=None,category=None,device=None):
    setup();device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out=ROOT/'results'/task
    if task=='origami':
        report=read(out/'comparison.json');ck=out/'encoder.pt'
        if sha(ck)!=report['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        bundle=torch.load(ck,weights_only=True,map_location='cpu');m=encoder().to(device).eval();m.load_state_dict(bundle['encoder'])
        x=images([image],256,True).to(device).float();embedding=F.normalize(m(normalize(x)),dim=1)[0].cpu()
        return {'source':'model','task':'origami_feature_encoder','embedding':embedding.tolist(),'dimensions':512,
                'fold_error_source':'unavailable','fold_error_score':None,'can_advance':False,
                'limitation':'Self-supervised feature initialization; not a fold correctness prediction.'}
    if reference is None:raise ValueError('A same-stage normal reference photo is required')
    fold=next((f for f in read(out/'folds.json') if f['held_out']==category),None)
    if fold is None:raise ValueError('Use one of the six recorded LEGO research categories')
    ck=out/(category+'.pt')
    if sha(ck)!=fold['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
    bundle=torch.load(ck,weights_only=True,map_location='cpu');m=ReferenceMask().to(device).eval();m.load_state_dict(bundle['state'])
    x=images([image,reference],384).to(device).float();p=m(normalize(x[:1]),normalize(x[1:])).sigmoid().flatten()
    score=float(p.topk(p.numel()//100).values.mean())
    return {'source':'model','task':'lego_missing_with_reference','category':category,'score':score,
            'threshold':bundle['threshold'],'raw_missing_prediction':score>bundle['threshold'],
            'status':'uncertain','can_advance':False,'approved_regions':[],
            'limitation':'Exploratory benchmark model; reference selection affects output. Not a validated step or AR correction.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['lego','origami']);p.add_argument('image',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--category');p.add_argument('--device',choices=['cpu','cuda']);a=p.parse_args()
    response=predict(a.task,a.image,a.reference,a.category,a.device)
    if 'embedding' in response:
        e=response.pop('embedding');response['embedding_norm']=float(np.linalg.norm(e));response['embedding_preview']=e[:8]
    print(json.dumps(response,ensure_ascii=False,indent=2))

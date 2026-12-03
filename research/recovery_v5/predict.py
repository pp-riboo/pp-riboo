"""Offline candidate inference. No guide approval, fabricated errors, or personal metadata."""
from common import *
from patches import PatchEncoder,PatchHead,extract,correspond
import argparse

@torch.inference_mode()
def predict(task,path,category=None,device=None):
    setup();device=device or ('cuda' if torch.cuda.is_available() else 'cpu');out=ROOT/'results'/task;report=read(out/'comparison.json')
    if task=='origami':
        ck=out/'encoder.pt'
        if sha(ck)!=report['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
        bundle=torch.load(ck,weights_only=True,map_location='cpu');m=encoder().to(device).eval();m.load_state_dict(bundle['encoder'])
        e=F.normalize(m(normalize(images([path],256,True).to(device).float())),dim=1)[0].cpu()
        return {'source':'model','task':'candidate_origami_features','embedding':e.tolist(),'dimensions':512,
                'promote_based_on_development':report['promote_based_on_development'],'fold_error_source':'unavailable','fold_error_score':None,'can_advance':False}
    fold=next((f for f in read(out/'folds.json') if f['held_out']==category),None)
    if fold is None:raise ValueError('Supported research category required')
    ck=out/(category+'.pt');bank_path=out/(category+'-normal-bank.pt');encoder_path=out/'encoder.pt'
    if sha(ck)!=fold['checkpoint_sha256'] or sha(bank_path)!=fold['bank_sha256'] or sha(encoder_path)!=report['encoder_sha256']:raise ValueError('Checkpoint hash mismatch')
    m=PatchEncoder().to(device).eval();m.load_state_dict(torch.load(encoder_path,weights_only=True,map_location='cpu')['state'])
    bank=torch.load(bank_path,weights_only=True,map_location='cpu')['features'].to(device);query=extract(m,path,device);x=correspond(query,bank).float()
    bundle=torch.load(ck,weights_only=True,map_location='cpu');head=PatchHead().to(device).eval();head.load_state_dict(bundle['state'])
    p=head((x-bundle['mean'].to(device))/bundle['std'].to(device)).sigmoid();score=float(p.topk(10).values.mean())
    return {'source':'model','task':'candidate_LEGO_missing','category':category,'score':score,'threshold':bundle['threshold'],
            'raw_missing_prediction':score>bundle['threshold'],'status':'uncertain','can_advance':False,'approved_regions':[],
            'backbone_frozen':True,'trained_component':'patch error head','limitation':'Exploratory candidate, not a validated guide or AR correction.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('task',choices=['lego','origami']);parser.add_argument('image',type=Path);parser.add_argument('--category');parser.add_argument('--device',choices=['cpu','cuda']);a=parser.parse_args()
    response=predict(a.task,a.image,a.category,a.device)
    if 'embedding' in response:
        e=response.pop('embedding');response['embedding_norm']=float(np.linalg.norm(e));response['embedding_preview']=e[:8]
    print(json.dumps(response,ensure_ascii=False,indent=2))

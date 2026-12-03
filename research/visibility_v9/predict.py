"""Real multi-reference inference with explicit registration failure and no approval."""
from common import *
from geometry import rgb,warp
from matching import descriptor,choose_many
from network import EarlyEncoder,Comparator
import argparse

@torch.inference_mode()
def predict(path,references,category,arm='finetuned_layer3',allow_research_fallback=False,device=None):
    setup();device=device or ('cuda' if torch.cuda.is_available() else 'cpu');out=ROOT/'results/lego'
    fold=next((f for f in read(out/'folds.json') if f['held_out']==category and f['arm']==arm),None)
    if fold is None:raise ValueError('Supported research category and arm required')
    if not references:raise ValueError('At least one same-work normal reference required')
    q,_=rgb(path);refs=[rgb(p)[0] for p in references];chosen=choose_many(descriptor(q),[descriptor(a) for a in refs],list(range(len(refs))))
    success=chosen[0][1]['success']
    if not success and not allow_research_fallback:return {'source':'unavailable','status':'needs_retake','alignment_success':False,'score':None,'can_advance':False,'approved_regions':[],'reason':chosen[0][1]['reason']}
    ck=out/f'{arm}-{category}.pt';encoder_path=out/'encoder.pt';prepared=read(out/'prepared.json')
    if sha(ck)!=fold['checkpoint_sha256'] or sha(encoder_path)!=prepared['encoder_sha256']:raise ValueError('Checkpoint hash mismatch')
    early=EarlyEncoder(torch.load(encoder_path,weights_only=True,map_location='cpu')['state']).to(device).eval()
    def encode(a):
        x=torch.from_numpy(a.copy()).permute(2,0,1)[None].to(device).float();return early(F.interpolate(x,size=(288,288),mode='bilinear',align_corners=False))[0].half().float()
    qx=encode(q);rx=[];vx=[]
    for i,a in chosen:
        registered,valid=warp(refs[i],a);rx.append(encode(registered));vx.append(F.interpolate(torch.from_numpy(valid.copy()).float()[None,None],size=(18,18),mode='nearest')[0].to(device))
    counts=[1.]*len(rx)+[0.]*(3-len(rx))
    while len(rx)<3:rx.append(torch.zeros_like(rx[0]));vx.append(torch.zeros_like(vx[0]))
    model=Comparator(finetune=False).to(device).eval();bundle=torch.load(ck,weights_only=True,map_location='cpu');model.load_state_dict(bundle['state']);logit,_=model(qx[None],torch.stack(rx)[None],torch.stack(vx)[None],torch.tensor([counts],device=device));score=float(logit.sigmoid()[0])
    return {'source':'model','status':'uncertain','category':category,'arm':arm,'score':score,'threshold':bundle['threshold'],'raw_missing_prediction':score>bundle['threshold'],'alignment_success':success,'reference_count':len(chosen),'research_identity_fallback':not success,'score_is_calibrated_probability':False,'can_advance':False,'approved_regions':[],'limitation':'Approximate2D alignment and reference disagreement; no occlusion truth,3D part identification or stage approval. Central80percent crop.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('image',type=Path);parser.add_argument('--reference',action='append',type=Path,required=True);parser.add_argument('--category',required=True);parser.add_argument('--arm',choices=['frozen_layer3','finetuned_layer3'],default='finetuned_layer3');parser.add_argument('--research-fallback',action='store_true');a=parser.parse_args()
    print(json.dumps(predict(a.image,a.reference,a.category,a.arm,a.research_fallback),ensure_ascii=False,indent=2))

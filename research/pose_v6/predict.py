"""Saved spatial decoder plus real 2D registration; failure is not an approved inspection."""
from common import *
from geometry import rgb,descriptor,align,warp
from model import Encoder,SpatialHead,pair_features,image_score
import argparse

@torch.inference_mode()
def predict(path,reference,category,arm='aligned',allow_research_fallback=False,device=None):
    setup();device=device or ('cuda' if torch.cuda.is_available() else 'cpu');out=ROOT/'results/lego'
    fold=next((f for f in read(out/'folds.json') if f['held_out']==category and f['arm']==arm),None)
    if fold is None:raise ValueError('Supported research category and arm required')
    q,_=rgb(path);r,_=rgb(reference);registration=align(descriptor(q),descriptor(r))
    if not registration['success'] and not allow_research_fallback:
        return {'source':'unavailable','status':'needs_retake','alignment_success':False,'reason':registration['reason'],'score':None,'can_advance':False,'approved_regions':[]}
    ck=out/(arm+'-'+category+'.pt');report=read(out/'comparison.json');enc_ck=out/'encoder.pt'
    if sha(ck)!=fold['checkpoint_sha256'] or sha(enc_ck)!=report['encoder_sha256']:raise ValueError('Checkpoint hash mismatch')
    enc=Encoder().to(device).eval();enc.load_state_dict(torch.load(enc_ck,weights_only=True,map_location='cpu')['state'])
    registered,valid=warp(r,registration)
    if arm=='unaligned_same_reference':registered=r;valid=np.ones((384,384),np.uint8)
    x=pair_features(enc,q,registered,valid,device)[None].to(device).float()
    bundle=torch.load(ck,weights_only=True,map_location='cpu');head=SpatialHead().to(device).eval();head.load_state_dict(bundle['state']);p=head(x).sigmoid()*x[:,-1:];score=float(image_score(p)[0])
    return {'source':'model','status':'uncertain','category':category,'arm':arm,'alignment_success':registration['success'],
            'registration':registration,'research_identity_fallback':not registration['success'],'score':score,'threshold':bundle['threshold'],
            'raw_missing_prediction':score>bundle['threshold'],'can_advance':False,'approved_regions':[],
            'limitation':'Approximate 2D affine and region-neighbor features, not 3D part identification or validated step approval.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('image',type=Path);parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--category',required=True);parser.add_argument('--arm',choices=['aligned','unaligned_same_reference'],default='aligned');parser.add_argument('--research-fallback',action='store_true');a=parser.parse_args()
    print(json.dumps(predict(a.image,a.reference,a.category,a.arm,a.research_fallback),ensure_ascii=False,indent=2))

"""Local research inference. Unknown works cannot be approved by these six folds."""
from common import *
from geometry import rgb,descriptor,align,warp
from model import Encoder,SpatialHead,pair_features
from aggregation import feature_vector,support_mask
from decision import score as classify
import argparse

@torch.inference_mode()
def predict(path,reference,category,allow_research_fallback=False,device=None):
    setup();device=device or ('cuda' if torch.cuda.is_available() else 'cpu');out=ROOT/'results/lego'
    fold=next((f for f in read(out/'folds.json') if f['held_out']==category),None)
    if fold is None:raise ValueError('Supported research category required; new works need their own normal calibration and validation')
    q,_=rgb(path);r,_=rgb(reference);a=align(descriptor(q),descriptor(r))
    if not a['success'] and not allow_research_fallback:
        return {'source':'unavailable','status':'needs_retake','reason':a['reason'],'alignment_success':False,'score':None,'can_advance':False,'approved_regions':[]}
    ck=out/f'image-{category}.pt';localizer=out/f'localizer-{category}.pt';encoder_path=out/'encoder.pt'
    if sha(ck)!=fold['classifier_sha256'] or sha(localizer)!=fold['localizer_sha256'] or sha(encoder_path)!=read(out/'comparison.json')['encoder_sha256']:raise ValueError('Checkpoint hash mismatch')
    enc=Encoder().to(device).eval();enc.load_state_dict(torch.load(encoder_path,weights_only=True,map_location='cpu')['state'])
    registered,valid=warp(r,a);x=pair_features(enc,q,registered,valid,device);ux=pair_features(enc,q,r,np.ones((384,384),np.uint8),device)
    head=SpatialHead().to(device).eval();head.load_state_dict(torch.load(localizer,weights_only=True,map_location='cpu')['state'])
    p=(head(x[None].to(device).float()).sigmoid()*x[None,-1:].to(device).float()).cpu()[0,0].numpy()
    u=head(ux[None].to(device).float()).sigmoid().cpu()[0,0].numpy()
    raw=feature_vector(p,u,x,support_mask(r,a),a)[None];bundle=torch.load(ck,weights_only=True,map_location='cpu');score=float(classify(bundle,raw,device)[0])
    return {'source':'model','status':'uncertain','category':category,'score':score,'threshold':bundle['threshold'],'raw_missing_prediction':score>bundle['threshold'],'alignment_success':a['success'],'research_identity_fallback':not a['success'],'can_advance':False,'approved_regions':[],
            'score_is_calibrated_probability':False,'localization':'unchanged v6 spatial decoder','limitation':'Research category-specific normal calibration and approximate2D alignment; no verified step, part ID, or correction approval. Central80percent crop, not coverage of every original-image pixel.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('image',type=Path);parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--category',required=True);parser.add_argument('--research-fallback',action='store_true');a=parser.parse_args()
    print(json.dumps(predict(a.image,a.reference,a.category,a.research_fallback),ensure_ascii=False,indent=2))
